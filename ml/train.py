"""Deterministic E2E policy training (Agent B).

Training is CPU-deterministic: ``seed_all`` + ``torch.set_num_threads(1)`` +
a seeded ``torch.Generator`` drive the weighted sampling, so two runs with the
same seed and dataset produce bit-identical weights.

Artifacts written to ``out_dir``: ``model.pt``, ``config.json``,
``manifest.json``, ``metrics.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import E2EConfig
from .contracts import EMBARGO_MS, PURGE_MS
from .dataset import (
    SequenceDataset,
    build_sample_indices,
    build_validation_indices,
    gather_windows,
)
from .models import build_model, count_parameters, predict_windows, seed_all

__all__ = [
    "compute_loss",
    "fit_fold",
    "train_on_cutoff",
    "predict_for_panel",
    "make_synthetic_data",
    "NoEligibleSamples",
    "main",
]


class NoEligibleSamples(ValueError):
    """Raised when a fold cutoff admits no matured training label.

    Mirrors the frozen ``autoresearch.port_strategy._fit_fold`` contract: the
    caller degrades to the native SMC gate instead of crashing the sweep.
    """

_NET_R_CLIP = 5.0


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def compute_loss(model, batch, cfg: E2EConfig) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted BCE(win) + ``loss_reg_weight`` * Huber(clipped net R).

    Per-direction terms are averaged over valid directions; the sample weight is
    the recency * uniqueness weight from ``build_sample_indices``.
    """
    x, win, net_r, dir_mask, weight = batch
    out = model(x)                             # [B, 4]
    logits = out[:, :2]                        # [B, 2] (long, short)
    er = out[:, 2:]                            # [B, 2]

    n_valid = dir_mask.sum(dim=1).clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(logits, win, reduction="none")
    bce = (bce * dir_mask).sum(dim=1) / n_valid

    net_r_clipped = net_r.clamp(-_NET_R_CLIP, _NET_R_CLIP)
    huber = F.smooth_l1_loss(er, net_r_clipped, reduction="none", beta=cfg.huber_beta)
    huber = (huber * dir_mask).sum(dim=1) / n_valid

    loss = (bce + cfg.loss_reg_weight * huber) * weight
    loss = loss.mean()
    return loss, {
        "bce": float(bce.mean().detach()),
        "huber": float(huber.mean().detach()),
    }


def _collate(dataset: SequenceDataset, ids) -> tuple[torch.Tensor, ...]:
    """Vectorised batch gather (no per-sample Python loop)."""
    ids = np.asarray(ids, dtype=np.int64)
    indices = dataset.indices[ids]                          # [B, 2]
    x = torch.from_numpy(gather_windows(dataset.X, indices, dataset.context_len))
    win = torch.from_numpy(np.ascontiguousarray(dataset.win[ids]))
    net_r = torch.from_numpy(np.ascontiguousarray(dataset.net_r[ids]))
    dir_mask = torch.from_numpy(np.ascontiguousarray(dataset.dir_mask[ids]))
    weight = torch.from_numpy(np.ascontiguousarray(dataset.weight[ids]))
    return x, win, net_r, dir_mask, weight


def _eval_loss(model, dataset: SequenceDataset, cfg: E2EConfig) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for i in range(0, len(dataset), cfg.batch_size):
            ids = torch.arange(i, min(i + cfg.batch_size, len(dataset)))
            batch = _collate(dataset, ids)
            loss, _ = compute_loss(model, batch, cfg)
            total += float(loss.detach()) * len(ids)
            n += len(ids)
    return total / max(n, 1)


# --------------------------------------------------------------------------- #
# Hashing / metadata
# --------------------------------------------------------------------------- #
def _dataset_hash(panel, labels) -> str:
    h = hashlib.sha256()
    for arr in (
        panel.X,
        labels.close_ms,
        labels.net_r,
        labels.win,
        labels.valid,
        labels.outcome_close_ms,
        labels.frequency,
    ):
        h.update(np.ascontiguousarray(np.asarray(arr)).tobytes())
    return h.hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return ""


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_on_cutoff(
    cfg: E2EConfig,
    panel,
    labels,
    cutoff_ms: int,
    weighted_windows: Sequence[dict],
    val_range: tuple[int, int] | None = None,
    out_dir: str | Path | None = None,
    val_matured_by_cutoff: bool = True,
) -> dict[str, Any]:
    """Train one policy on the weighted windows available at ``cutoff_ms``.

    ``val_matured_by_cutoff=True`` (default) keeps the validation set
    leak-free: only labels that matured before ``cutoff_ms - embargo_ms`` are
    scored.  ``False`` is the "just eval" mode for an OOS segment whose labels
    necessarily matured after the fold cutoff — the segment is scored, never
    trained on.
    """
    cfg.validate()
    seed_all(cfg.seed)
    torch.set_num_threads(cfg.threads)
    device = "cpu"

    data = build_sample_indices(
        panel, labels, weighted_windows, cutoff_ms,
        purge_ms=PURGE_MS, embargo_ms=EMBARGO_MS,
    )
    n_train = len(data["indices"])

    val_data = None
    if val_range is not None:
        val_data = build_validation_indices(
            panel, labels, val_range[0], val_range[1], cutoff_ms,
            purge_ms=PURGE_MS, embargo_ms=EMBARGO_MS,
            matured_by_cutoff=val_matured_by_cutoff,
        )

    if n_train == 0:
        # Fail-closed, mirroring the frozen ``port_strategy._fit_fold`` path:
        # a fold without eligible matured labels yields no model (the caller
        # falls back to the native SMC gate) instead of crashing the sweep.
        raise NoEligibleSamples(
            f"no eligible training samples at cutoff {cutoff_ms} "
            f"(n_train=0, n_val={0 if val_data is None else len(val_data['indices'])})"
        )

    feature_dim = int(panel.X.shape[2])
    model = build_model(cfg, feature_dim=feature_dim)
    model.to(device)

    dataset = SequenceDataset(
        panel, data["indices"], cfg.context_len,
        win=data["win"], net_r=data["net_r"],
        dir_mask=data["dir_valid"], weight=data["weight"],
    )
    val_dataset = None
    if val_data is not None and len(val_data["indices"]) > 0:
        val_dataset = SequenceDataset(
            panel, val_data["indices"], cfg.context_len,
            win=val_data["win"], net_r=val_data["net_r"],
            dir_mask=val_data["dir_valid"], weight=val_data["weight"],
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    # Deterministic weighted sampling sequence (respects cfg.seed only).
    gen = torch.Generator().manual_seed(cfg.seed)
    w_tensor = torch.as_tensor(data["weight"], dtype=torch.float64)
    sample_ids = torch.multinomial(
        w_tensor, cfg.steps * cfg.batch_size, replacement=True, generator=gen
    )

    hist: dict[str, list[float]] = {"train_loss": [], "train_bce": [], "train_huber": [], "val_loss": []}
    log_every = max(1, cfg.steps // 20)
    t0 = time.time()

    for step in range(cfg.steps):
        model.train()
        ids = sample_ids[step * cfg.batch_size:(step + 1) * cfg.batch_size]
        batch = _collate(dataset, ids)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = compute_loss(model, batch, cfg)
        loss.backward()
        if cfg.gradient_clip is not None and cfg.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        optimizer.step()

        if step % log_every == 0 or step == cfg.steps - 1:
            hist["train_loss"].append(float(loss.detach()))
            hist["train_bce"].append(parts["bce"])
            hist["train_huber"].append(parts["huber"])
            if val_dataset is not None:
                hist["val_loss"].append(_eval_loss(model, val_dataset, cfg))

    elapsed = time.time() - t0
    params_count = count_parameters(model)
    dataset_sha256 = _dataset_hash(panel, labels)

    metrics: dict[str, Any] = {
        "params_count": params_count,
        "steps": cfg.steps,
        "seed": cfg.seed,
        "elapsed_seconds": round(elapsed, 3),
        "n_train_samples": n_train,
        "n_val_samples": 0 if val_dataset is None else len(val_dataset),
        "cutoff_ms": int(cutoff_ms),
        "dataset_sha256": dataset_sha256,
        "feature_schema_hash": getattr(panel, "feature_schema_hash", ""),
        "cfg_hash": cfg.hash(),
        "label_schema": getattr(labels, "schema_version", ""),
        "tp2_fill_mode": cfg.tp2_fill_mode,
        "history": hist,
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "arch": cfg.arch,
                "feature_dim": feature_dim,
                "config": cfg.to_dict(),
            },
            out_dir / "model.pt",
        )
        (out_dir / "config.json").write_text(
            json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifest = {
            "git_sha": _git_sha(),
            "dataset_sha256": dataset_sha256,
            "feature_schema_hash": metrics["feature_schema_hash"],
            "seed": cfg.seed,
            "params_count": params_count,
            "cutoff_ms": int(cutoff_ms),
            "cfg_hash": metrics["cfg_hash"],
            "label_schema": metrics["label_schema"],
            "tp2_mode": cfg.tp2_fill_mode,
            "steps": cfg.steps,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        metrics["out_dir"] = str(out_dir)

    metrics["model"] = model
    return metrics


def fit_fold(
    cfg: E2EConfig,
    panel,
    labels,
    folds: Sequence[dict],
    fold: int | dict,
    out_dir: str | Path | None = None,
    seed: int | None = None,
    weighted_windows: Sequence[dict] | None = None,
) -> dict[str, Any]:
    """Train the fold selected by index (or dict) from ``fold_definitions``.

    ``seed`` overrides ``cfg.seed`` for this run (used by the scaling sweep to
    vary the seed per cell without mutating the shared config).

    ``weighted_windows`` is the pooled training pool.  When omitted it is
    derived from ``folds``: every weighted (non-holdout) fold window, trimmed
    at ``fold_cutoff_ms``.  This mirrors the repo's frozen protocol, where a
    fold cutoff selects *which matured labels are eligible*, while the
    training pool is the whole weighted pack (recency-weighted).
    """
    f = folds[fold] if isinstance(fold, int) else fold
    if seed is not None:
        cfg = replace(cfg, seed=int(seed))
    cutoff_ms = int(f["fold_cutoff_ms"])

    if weighted_windows is None:
        weighted_windows = _pooled_weighted_windows(folds, cutoff_ms)
    try:
        metrics = train_on_cutoff(
            cfg, panel, labels, cutoff_ms, weighted_windows,
            val_range=(int(f.get("eval_start_ms", f["window_start_ms"])),
                       int(f.get("eval_end_ms", f["window_end_ms"]))),
            val_matured_by_cutoff=(str(f.get("split")) == "IS"),
            out_dir=out_dir,
        )
    except NoEligibleSamples as exc:
        # Fail-closed: no matured training label at this cutoff -> no model.
        # The caller falls back to the native SMC gate (B0) instead of crashing.
        return {
            "model": None,
            "status": "no_eligible_samples",
            "reason": str(exc),
            "cutoff_ms": cutoff_ms,
            "seed": cfg.seed,
            "steps": cfg.steps,
            "n_train_samples": 0,
            "n_samples": 0,
            "n_bars": int(np.asarray(panel.close_ms).shape[0]),
            "params_count": 0,
            "train_loss": float("nan"),
            "val_loss": float("nan"),
            "history": {"train_loss": [], "train_bce": [], "train_huber": [], "val_loss": []},
        }
    # Flat aliases consumed by ml.scaling / ml.evaluate.
    metrics.setdefault("n_samples", metrics.get("n_train_samples", 0))
    metrics.setdefault("n_bars", int(np.asarray(panel.close_ms).shape[0]))
    history = metrics.get("history", {})
    tl = history.get("train_loss") or []
    vl = history.get("val_loss") or []
    metrics.setdefault("train_loss", float(tl[-1]) if tl else float("nan"))
    metrics.setdefault("val_loss", float(vl[-1]) if vl else float("nan"))
    return metrics


def _pooled_weighted_windows(folds: Sequence[dict], cutoff_ms: int) -> list[dict]:
    """Weighted training pool: every weighted fold window trimmed at the cutoff.

    HOLDOUT windows (weight 0) never enter the pool.  Windows are keyed by
    ``(window_start_ms, window_end_ms)`` so the IS/OOS pair of one weighted
    window collapses into a single entry.
    """
    pooled: dict[tuple[int, int], float] = {}
    for f in folds:
        if str(f.get("stage")) == "HOLDOUT":
            continue
        weight = float(f.get("weight", 1.0))
        if weight <= 0:
            continue
        ws = int(f["window_start_ms"])
        we = int(f["window_end_ms"])
        key = (ws, we)
        pooled[key] = max(pooled.get(key, 0.0), weight)
    out: list[dict] = []
    for (ws, we), weight in pooled.items():
        end = min(we, cutoff_ms)
        if end <= ws:
            continue
        out.append({"window_start_ms": ws, "window_end_ms": end, "weight": weight})
    out.sort(key=lambda w: w["window_start_ms"])
    return out


def predict_for_panel(
    model,
    panel,
    start_ms: int,
    end_ms: int,
    device: str = "cpu",
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluation predictions for every symbol on bars in ``[start_ms, end_ms)``.

    Returns ``close_ms``, ``dirs`` (``+1``/``-1`` by argmax net R), ``probs``
    ``[T, S, 2]``, and ``ev`` ``[T, S, 2]`` (expected net R per direction).
    """
    close_ms = np.asarray(panel.close_ms, dtype=np.int64)
    t_sel = np.flatnonzero((close_ms >= start_ms) & (close_ms < end_ms))
    S = len(panel.symbols)
    if len(t_sel) == 0 or S == 0:
        return {
            "close_ms": close_ms[t_sel],
            "dirs": np.zeros((len(t_sel), S), dtype=np.int64),
            "probs": np.zeros((len(t_sel), S, 2), dtype=np.float32),
            "ev": np.zeros((len(t_sel), S, 2), dtype=np.float32),
        }

    indices = np.stack([
        np.repeat(t_sel, S),
        np.tile(np.arange(S), len(t_sel)),
    ], axis=1)
    pred = predict_windows(model, panel, indices, device=device, batch_size=batch_size)
    pred = pred.reshape(len(t_sel), S, 4)
    logits = pred[:, :, :2]
    ev = pred[:, :, 2:]
    probs = 1.0 / (1.0 + np.exp(-logits))
    dirs = np.where(ev[:, :, 0] >= ev[:, :, 1], 1, -1)
    return {
        "close_ms": close_ms[t_sel],
        "dirs": dirs.astype(np.int64),
        "probs": probs.astype(np.float32),
        "ev": ev.astype(np.float32),
    }


# --------------------------------------------------------------------------- #
# Synthetic data (smoke / tests until the data layer lands)
# --------------------------------------------------------------------------- #
def make_synthetic_data(
    seed: int = 0,
    T: int = 256,
    S: int = 2,
    F: int = 12,
    hold_bars: int = 8,
) -> tuple[Any, Any]:
    """Build a small ``(FeaturePanel, LabelSet)`` with learnable structure.

    ``net_r`` is a deterministic function of ``X`` (plus noise fixed by ``seed``),
    so a trained model can drive the loss below its initial value.
    """
    from .contracts import FeaturePanel, LabelSet

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, S, F)).astype(np.float32)
    close_ms = (np.arange(T, dtype=np.int64) * 900_000)
    symbols = tuple(f"SYM{i}" for i in range(S))
    feature_names = tuple(f"f{i}" for i in range(F))

    # Deterministic signal: net R driven by a small linear combination.
    coeff = rng.normal(size=(F, 2)).astype(np.float32)
    base = X @ coeff                    # [T, S, 2]
    noise = rng.normal(0, 0.1, size=(T, S, 2)).astype(np.float32)
    net_r = (base + noise).astype(np.float32)
    win = (net_r > 0).astype(np.float32)

    valid = np.ones((T, S, 2), dtype=bool)
    # last ``hold_bars`` bars cannot mature -> outcome label incomplete.
    outcome_close_ms = np.empty((T, S, 2), dtype=np.int64)
    for t in range(T):
        outcome_close_ms[t] = close_ms[min(t + hold_bars, T - 1)]
    matured = np.zeros((T, S, 2), dtype=bool)
    matured[:T - hold_bars] = True
    valid &= matured

    frequency = np.ones((T, S, 2), dtype=np.float32)

    panel = FeaturePanel(
        symbols=symbols,
        feature_names=feature_names,
        close_ms=close_ms,
        X=X,
        open=np.zeros((T, S), dtype=np.float64),
        high=np.zeros((T, S), dtype=np.float64),
        low=np.zeros((T, S), dtype=np.float64),
        close=np.zeros((T, S), dtype=np.float64),
        volume=np.zeros((T, S), dtype=np.float64),
        atr14=np.ones((T, S), dtype=np.float64),
        funding_rate=np.zeros((T, S), dtype=np.float64),
        funding_available=np.zeros((T, S), dtype=bool),
        valid=np.ones(T, dtype=bool),
        manifest={},
        feature_schema_hash="synthetic",
    )
    labels = LabelSet(
        symbols=symbols,
        close_ms=close_ms,
        net_r=net_r,
        win=win,
        entry_close_ms=np.full((T, S, 2), 0, dtype=np.int64),
        outcome_close_ms=outcome_close_ms,
        frequency=frequency,
        valid=valid,
        funding_complete=np.zeros((T, S, 2), dtype=bool),
        funding_cost=np.zeros((T, S, 2), dtype=np.float64),
        manifest={},
        schema_version="synthetic",
    )
    return panel, labels


def _quick_synthetic_fold(T: int) -> dict:
    bar = 900_000
    return {
        "stage": "quick",
        "split": "0",
        "fold_cutoff_ms": int(T * 0.8) * bar,
        "eval_start_ms": int(T * 0.8) * bar,
        "eval_end_ms": T * bar,
        "window_start_ms": 0,
        "window_end_ms": int(T * 0.8) * bar,
        "weight": 1.0,
    }


def _funding_start_ms(funding: dict) -> int:
    """First settlement timestamp across funding frames (E2E anchor)."""
    starts = []
    for df in funding.values():
        if df is not None and len(df):
            starts.append(int(df["ts_event"].iloc[0]))
    return min(starts) if starts else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ml.train", description="Train an E2E policy fold.")
    p.add_argument("--fold", default=None, help="'stage:split' selector, e.g. 'IS:0'")
    p.add_argument("--out", default=None, help="output directory for artifacts")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--arch", default=None, choices=["mlp", "tcn", "transformer"])
    p.add_argument("--quick", action="store_true", help="tiny synthetic smoke run")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    cfg = E2EConfig()
    if args.steps is not None:
        cfg.steps = args.steps
    if args.seed is not None:
        cfg.seed = args.seed
    if args.arch is not None:
        cfg.arch = args.arch

    if args.quick:
        cfg.hidden = min(cfg.hidden, 16)
        cfg.layers = min(cfg.layers, 2)
        cfg.steps = min(cfg.steps, 10)
        cfg.batch_size = min(cfg.batch_size, 64)
        cfg.context_len = min(cfg.context_len, 16)
        panel, labels = make_synthetic_data(seed=cfg.seed, T=128, S=2, F=12)
        folds = [_quick_synthetic_fold(128)]
        fold = 0
    else:
        if args.fold is None:
            raise SystemExit("--fold is required unless --quick is set")
        # Lazy imports: the data layer is owned by a sibling module.
        from autoresearch.bench_recent import load_funding
        from .features import load_panel
        from .labels import build_trade_labels
        from .windows_e2e import fold_definitions, funded_pack_windows

        panel = load_panel(symbols=list(cfg.symbols))
        labels = build_trade_labels(panel, tp2_fill_mode=cfg.tp2_fill_mode,
                                    include_funding=cfg.include_funding,
                                    max_hold_bars=cfg.max_hold_bars)
        funding = load_funding()
        fund_start = _funding_start_ms(funding)
        pack = funded_pack_windows(int(panel.close_ms[-1]), funding_start_ms=fund_start)
        folds = fold_definitions(pack)
        stage, split = args.fold.split(":", 1)
        fold = next(
            i for i, f in enumerate(folds)
            if str(f.get("stage")) == stage and str(f.get("split")) == split
        )

    metrics = fit_fold(cfg, panel, labels, folds, fold, out_dir=args.out)
    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "model"},
        indent=2, default=str, ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
