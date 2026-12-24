"""Scaling-law sweep (frozen for the E2E v1 foundation).

Axes and levels (constitution decision 5):

* ``model_size`` -- hidden/layers (params scale): 32/1, 64/2, 128/4, 256/6
* ``data_size``  -- chronological prefix fraction of the funded IS span:
                    0.25, 0.5, 0.75, 1.0
* ``compute``    -- optimizer steps: 200, 1000, 4000
* ``market``     -- symbol subset: BTC / BTC+ETH / BTC+ETH+BNB

Every sweep cell trains on the weighted windows matured before the validation
start (honest: cutoff = validation start) and is judged on the VALIDATION
window simulation + validation loss only.  HOLDOUT is never touched.  The
fitted scaling law is ``L(N) = L_inf + a * N^-alpha`` on positive losses.

``generate_matrix`` / ``fit_power_law`` / ``analyze`` are torch-free; only
``run_matrix`` touches the training stack (lazy import).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

# --- repo bootstrap: clean-v1 helpers live at the repo root, not inside ml/ ---
_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("BYBIT_LAB_ROOT", str(_ROOT / "bybit_lab"))
for _p in (str(_ROOT), str(_ROOT / "bybit_lab"), str(_ROOT / "autoresearch")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .config import E2EConfig  # noqa: E402

__all__ = [
    "AXES",
    "DEFAULT_LEVELS",
    "generate_matrix",
    "run_matrix",
    "fit_power_law",
    "analyze",
    "size_metric",
]

AXES: tuple[str, ...] = ("model_size", "data_size", "compute", "market")

DEFAULT_LEVELS: dict[str, list] = {
    "model_size": [(32, 1), (64, 2), (128, 4), (256, 6)],
    "data_size": [0.25, 0.5, 0.75, 1.0],
    "compute": [200, 1000, 4000],
    "market": [["BTCUSDT"], ["BTCUSDT", "ETHUSDT"], ["BTCUSDT", "ETHUSDT", "BNBUSDT"]],
}

# Sweep records these fields per cell (honest, never HOLDOUT).
RECORD_FIELDS = [
    "axis", "level", "seed", "params", "n_bars", "n_samples", "steps",
    "train_loss", "val_loss", "val_trades", "val_net_expectancy", "val_net_pnl",
    "val_profit_factor", "val_max_drawdown_pct", "val_sharpe",
    "val_turnover_return_pct", "elapsed_sec", "config_hash", "dataset_hash",
    "cell_id", "ev_threshold", "threshold_reason", "threshold_n_selected",
]


def _level_label(axis: str, level: Any) -> str:
    if axis == "model_size":
        h, l = level
        return f"h{h}_l{l}"
    if axis == "data_size":
        return f"frac{level:g}"
    if axis == "compute":
        return f"steps{level}"
    if axis == "market":
        return "+".join(level)
    return str(level)


def _config_overrides(axis: str, level: Any) -> dict[str, Any]:
    if axis == "model_size":
        h, l = level
        return {"hidden": int(h), "layers": int(l)}
    if axis == "data_size":
        return {"data_fraction": float(level)}
    if axis == "compute":
        return {"steps": int(level)}
    if axis == "market":
        return {"symbols": [str(s) for s in level]}
    raise ValueError(f"unknown axis {axis!r}")


def generate_matrix(axes: str | Sequence[str], levels: Any = None,
                    seeds: int | Sequence[int] = (0, 1, 2)) -> list[dict]:
    """Expand axes x levels x seeds into a list of sweep cells.

    ``levels`` may be None (use per-axis defaults), a dict ``{axis: [...]}``,
    or a single list when ``axes`` is one axis name.  Each cell carries the
    config overrides applied on top of the base :class:`E2EConfig`.
    """
    if isinstance(axes, str):
        axes = [axes]
    axes = list(axes)
    if not axes:
        raise ValueError("axes must not be empty")

    if isinstance(seeds, int):
        seeds = [seeds]
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("seeds must not be empty")

    for a in axes:
        if a not in AXES:
            raise ValueError(f"unknown axis {a!r}; choose from {AXES}")

    if levels is None:
        lv = {a: list(DEFAULT_LEVELS[a]) for a in axes}
    elif isinstance(levels, dict):
        lv = {a: list(levels[a]) if a in levels else list(DEFAULT_LEVELS[a]) for a in axes}
    else:
        if len(axes) != 1:
            raise ValueError("levels as a bare list requires exactly one axis")
        lv = {axes[0]: list(levels)}

    cells: list[dict] = []
    for a in axes:
        for level in lv[a]:
            label = _level_label(a, level)
            for seed in seeds:
                cells.append({
                    "axis": a,
                    "level": label,
                    "level_value": level,
                    "seed": seed,
                    "config": _config_overrides(a, level),
                    "cell_id": f"{a}__{label}__s{seed}",
                })
    return cells


# --------------------------------------------------------------------------- #
# power-law fit (torch-free)
# --------------------------------------------------------------------------- #
def fit_power_law(L: Sequence[float], N: Sequence[float], eps: float = 1e-3) -> dict:
    """Fit ``L(N) = L_inf + a * N^-alpha`` on positive losses.

    ``L`` are positive validation losses; ``N`` the matching size metric
    (params / samples / steps).  ``eps`` floors ``N`` (and guards the exponent)
    so small sizes never produce a degenerate power.  Returns L_inf, a, alpha
    plus fit diagnostics (rmse, r2, n_points).
    """
    L = np.asarray(L, dtype=np.float64).ravel()
    N = np.asarray(N, dtype=np.float64).ravel()
    if L.shape != N.shape:
        raise ValueError("L and N must have the same length")
    N = np.maximum(N, float(eps))
    mask = (L > 0) & np.isfinite(L) & np.isfinite(N)
    L = L[mask]
    N = N[mask]
    n = len(L)
    if n < 3:
        raise ValueError(f"need >= 3 positive-loss points, got {n}")

    def _solve(alpha: float) -> dict:
        X = N ** (-alpha)
        A = np.column_stack([np.ones(n), X])
        coef, *_ = np.linalg.lstsq(A, L, rcond=None)
        L_inf, a = float(coef[0]), float(coef[1])
        resid = L - (L_inf + a * X)
        return {"alpha": float(alpha), "L_inf": L_inf, "a": a,
                "rmse": float(np.sqrt(np.mean(resid ** 2)))}

    best = _solve(0.02)
    for alpha in np.linspace(0.02, 3.0, 120):
        cand = _solve(alpha)
        if cand["rmse"] < best["rmse"]:
            best = cand
    # refine around the coarse optimum
    a0 = best["alpha"]
    for alpha in np.linspace(max(0.01, a0 - 0.10), a0 + 0.10, 200):
        cand = _solve(alpha)
        if cand["rmse"] < best["rmse"]:
            best = cand

    pred = best["L_inf"] + best["a"] * (N ** (-best["alpha"]))
    ss_res = float(np.sum((L - pred) ** 2))
    ss_tot = float(np.sum((L - L.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {
        "L_inf": best["L_inf"],
        "a": best["a"],
        "alpha": best["alpha"],
        "rmse": best["rmse"],
        "r2": r2,
        "n_points": n,
        "eps": float(eps),
    }


def size_metric(axis: str, cell: dict) -> float:
    """The canonical x-axis (``N``) for each sweep axis."""
    if axis == "model_size":
        return float(cell.get("params", 0.0))
    if axis == "compute":
        return float(cell.get("steps", 0.0))
    # data_size and market scale with the training pool size.
    return float(cell.get("n_samples", 0.0) or cell.get("n_bars", 0.0))


# --------------------------------------------------------------------------- #
# sweep runner (lazy torch / data imports)
# --------------------------------------------------------------------------- #
def _default_train_cell(cell: dict, cfg: E2EConfig, ctx: dict) -> dict:
    """Honest per-cell training + validation-window evaluation.

    Training pool = the funded weighted windows matured before the validation
    start (cutoff = validation start); judged on the VALIDATION window
    simulation + validation loss only.  HOLDOUT is never used.

    Uses ``ml.train.train_on_cutoff`` (Agent B) and ``ml.evaluate`` helpers.
    """
    try:
        from ml.train import train_on_cutoff  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on siblings
        raise ImportError(
            "ml.train is unavailable (Agent B not landed or torch missing). "
            "pass fit_fn=... to run_matrix, or retry once those land."
        ) from exc

    from autoresearch.bench_recent import summarize
    from .evaluate import build_signal_fn, default_params, predict_panel_for_eval, run_segment

    panel = ctx["panel"]
    labels = ctx["labels"]
    market = ctx["market"]
    funding = ctx["funding"]
    pack = ctx["pack"]

    # validation window [D-32, D-3); training pool cutoff = validation start.
    v_start = int(pack["windows"]["VALIDATION"]["start_ms"])
    v_end = int(pack["windows"]["VALIDATION"]["end_ms"])

    # Pooled weighted-window training range (never touches HOLDOUT/VALIDATION).
    weighted = [
        {"window_start_ms": int(w["start_ms"]), "window_end_ms": int(w["end_ms"]),
         "weight": float(w.get("weight", 1.0))}
        for name, w in pack["windows"].items()
        if name not in ("VALIDATION", "HOLDOUT") and float(w.get("weight", 0.0)) > 0.0
    ]
    if not weighted:
        raise ValueError("no funded weighted windows available for the scaling pool")

    # data_size axis: chronological prefix of the funded IS span.
    frac = float(cell.get("config", {}).get("data_fraction", 1.0))
    if frac < 1.0:
        span_start = min(w["window_start_ms"] for w in weighted)
        span_end = max(w["window_end_ms"] for w in weighted)
        cut = int(span_start + (span_end - span_start) * frac)
        weighted = [w for w in weighted if w["window_start_ms"] < cut]
        if weighted:
            weighted[-1] = {**weighted[-1], "window_end_ms": cut}

    # Training stays strictly causal: cutoff = validation start, so no
    # validation-window bar (or its label) can enter the training pool.
    t0 = time.time()
    fit = train_on_cutoff(cfg, panel, labels, int(v_start), weighted, val_range=None)
    elapsed = time.time() - t0

    hist = fit.get("history", {}) or {}
    train_hist = list(hist.get("train_loss", []))

    # Validation loss is a *measurement* on the held-out validation window,
    # not an input to training: it needs its own (later) maturity bound so the
    # validation labels can actually mature.  The maturity bound is the
    # validation end, so no holdout outcome can leak in.
    val_loss = _validation_loss(cfg, fit["model"], panel, labels,
                                int(v_start), int(v_end), int(v_end))

    # Validation-window simulation (the honest selection metric).
    # The threshold is selected on the causal tail that ends at the validation
    # start (never on the validation window itself), and predictions are
    # computed only for the validation window (a full-panel sweep costs
    # minutes per cell and buys nothing here).
    params = default_params(cfg)
    from dataclasses import replace

    from ml.selection import select_ev_threshold
    from ml.train import predict_for_panel

    sel = select_ev_threshold(fit["model"], panel, labels, cfg, int(v_start))
    threshold = float(sel.get("threshold", float("inf")))
    cell_cfg = replace(cfg, ev_threshold=threshold)
    out = predict_for_panel(fit["model"], panel, int(v_start), int(v_end))
    close = np.asarray(out["close_ms"], dtype=np.int64)
    dirs = np.asarray(out["dirs"], dtype=np.int64)
    probs = np.asarray(out["probs"], dtype=np.float64)
    ev = np.asarray(out["ev"], dtype=np.float64)
    preds: dict[str, dict] = {}
    for k, sym in enumerate(panel.symbols):
        prob_long = probs[:, k, 0] if probs.ndim == 3 else probs[:, 0]
        prob_short = probs[:, k, 1] if probs.ndim == 3 else probs[:, 1]
        ev_long = ev[:, k, 0] if ev.ndim == 3 else ev[:, 0]
        ev_short = ev[:, k, 1] if ev.ndim == 3 else ev[:, 1]
        prob_chosen = np.where(dirs[:, k] == 1, prob_long,
                               np.where(dirs[:, k] == -1, prob_short, 0.0))
        preds[sym] = {
            "dir": dirs[:, k],
            "priority": 100.0 * prob_chosen,
            "prob_long": prob_long,
            "prob_short": prob_short,
            "ev_long": ev_long,
            "ev_short": ev_short,
            "close_ms": close,
        }
    signal_fn = build_signal_fn(preds, panel, cell_cfg)
    seg = {"stage": "VALIDATION", "split": "OOS",
           "eval_start_ms": int(v_start), "eval_end_ms": int(v_end)}
    rows, _seg, _eq = run_segment(market, funding, seg, signal_fn, params, 100000.0)
    sim = summarize(rows)

    # Bars covered by the (possibly fraction-truncated) training pool.
    pool_bars = int(sum(
        max(0, min(w["window_end_ms"], int(v_start)) - w["window_start_ms"])
        for w in weighted
    ) // 900_000)

    return {
        "params": int(fit.get("params_count", 0)),
        "n_bars": pool_bars,
        "ev_threshold": threshold,
        "threshold_reason": sel.get("reason"),
        "threshold_n_selected": int(sel.get("n_selected") or 0),
        "n_samples": int(fit.get("n_train_samples", 0)),
        "steps": int(cfg.steps),
        "train_loss": float(train_hist[-1]) if train_hist else float("nan"),
        "val_loss": float(val_loss),
        "val_trades": int(sim["trades"]),
        "val_net_expectancy": float(sim["net_expectancy"]),
        "val_net_pnl": float(sim["net_pnl"]),
        "val_profit_factor": float(sim["profit_factor"]),
        "val_max_drawdown_pct": float(sim["max_drawdown_pct"]),
        "val_sharpe": float(sim["sharpe"]),
        "val_turnover_return_pct": float(sim["turnover_return_pct"]),
        "elapsed_sec": round(elapsed, 3),
        "dataset_hash": str(fit.get("dataset_sha256", "")),
    }


def _validation_loss(cfg: E2EConfig, model: Any, panel: Any, labels: Any,
                     val_start_ms: int, val_end_ms: int,
                     maturity_cutoff_ms: int) -> float:
    """Weighted loss over the validation window (measurement only).

    ``maturity_cutoff_ms`` bounds when a validation label may have matured;
    it must be >= ``val_end_ms`` so the validation outcomes exist, and it is
    capped at the validation end so no holdout outcome can leak in.
    """
    import torch
    from ml.dataset import SequenceDataset, build_validation_indices, gather_windows
    from ml.train import compute_loss

    data = build_validation_indices(panel, labels, int(val_start_ms),
                                    int(val_end_ms), int(maturity_cutoff_ms))
    if len(data["indices"]) == 0:
        return float("nan")
    ds = SequenceDataset(panel, data["indices"], cfg.context_len,
                         win=data["win"], net_r=data["net_r"],
                         dir_mask=data["dir_valid"], weight=data["weight"])
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for i in range(0, len(ds), cfg.batch_size):
            ids = np.arange(i, min(i + cfg.batch_size, len(ds)))
            x = torch.from_numpy(gather_windows(panel.X, ds.indices[ids], cfg.context_len))
            win = torch.from_numpy(np.ascontiguousarray(ds.win[ids]))
            net_r = torch.from_numpy(np.ascontiguousarray(ds.net_r[ids]))
            dir_mask = torch.from_numpy(np.ascontiguousarray(ds.dir_mask[ids]))
            weight = torch.from_numpy(np.ascontiguousarray(ds.weight[ids]))
            loss, _ = compute_loss(model, (x, win, net_r, dir_mask, weight), cfg)
            total += float(loss.detach()) * len(ids)
            n += len(ids)
    return total / max(n, 1)


def run_matrix(matrix: Sequence[dict], out_dir: str | Path,
               validation_only: bool = True, *,
               fit_fn: Callable | None = None,
               data: dict | None = None) -> list[dict]:
    """Run every cell and record the scaling metrics; returns the results list.

    ``fit_fn(cell, cfg, ctx) -> dict`` overrides the default honest training
    path (used by tests / smoke runs).  ``data`` injects a prebuilt context
    ``{market, funding, panel, labels, pack, dataset_hash, folds}`` to skip the
    lazy lake load.  ``validation_only=True`` (always) keeps HOLDOUT untouched.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = dict(data) if data else None
    results: list[dict] = []

    for cell in matrix:
        overrides = dict(cell.get("config", {}))
        # ``data_fraction`` is a sweep knob, not an E2EConfig field: keep the
        # frozen config untouched and carry the knob in ``extra``.
        extra: dict[str, Any] = {}
        if "data_fraction" in overrides:
            extra["data_fraction"] = overrides.pop("data_fraction")
        cfg = E2EConfig(**overrides)
        if extra:
            cfg.extra.update(extra)
        cfg.validate()
        seed = int(cell["seed"])
        cfg.seed = seed
        config_hash = cfg.hash()

        rec = {"axis": cell["axis"], "level": cell["level"], "seed": seed,
               "cell_id": cell["cell_id"], "config_hash": config_hash}
        try:
            if fit_fn is not None:
                m = dict(fit_fn(cell, cfg, ctx))
            else:
                if ctx is None:
                    ctx = _load_e2e_data(cfg)
                m = _default_train_cell(cell, cfg, ctx)
        except Exception as exc:  # fail-closed: record the failure, keep going
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["status"] = "failed"
            results.append(rec)
            continue

        for k in RECORD_FIELDS:
            if k in m:
                rec[k] = m[k]
        rec["status"] = "ok"
        rec["dataset_hash"] = m.get("dataset_hash", (ctx or {}).get("dataset_hash", ""))
        results.append(rec)

    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return results


def _load_e2e_data(cfg: E2EConfig | None = None) -> dict:
    """Lazy load the funded panel/labels/market for one scaling sweep."""
    try:
        from smc import data as smc_data, simulator  # noqa: F401
        from autoresearch.bench_recent import load_funding
        from ml.features import load_panel  # type: ignore
        from ml.labels import build_trade_labels  # type: ignore
        from ml.windows_e2e import fold_definitions, funded_pack_windows  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on siblings
        raise ImportError(
            "ml.features / ml.labels / ml.windows_e2e unavailable (Agent A not "
            "landed). pass data={...} to run_matrix to inject a prebuilt context."
        ) from exc

    cfg = cfg or E2EConfig()
    symbols = list(cfg.symbols)
    frames = {s: smc_data.load_features(s, "15m") for s in symbols}
    market = simulator.MarketData.from_frames(frames)
    funding = load_funding()
    panel = load_panel(symbols=symbols)
    labels = build_trade_labels(
        panel,
        tp2_fill_mode=cfg.tp2_fill_mode,
        include_funding=cfg.include_funding,
        max_hold_bars=cfg.max_hold_bars,
    )
    t_close = int(panel.close_ms[-1])
    pack = funded_pack_windows(t_close, funding_start_ms=funding_start_ms(funding))
    folds = fold_definitions(pack)
    dataset_hash = panel.dataset_sha256 or ""
    return {"market": market, "funding": funding, "panel": panel, "labels": labels,
            "pack": pack, "folds": folds, "dataset_hash": dataset_hash}


def funding_start_ms(funding: dict) -> int:
    """First settlement timestamp across the funding frames (E2E anchor)."""
    starts = []
    for df in funding.values():
        if df is not None and len(df):
            starts.append(int(df["ts_event"].iloc[0]))
    return min(starts) if starts else 0


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def analyze(results_path: str | Path, out_dir: str | Path | None = None) -> dict:
    """Fit scaling laws per axis and write ``scaling_report.{json,md,csv}``.

    ``results_path`` is either a JSON file (list of cell result dicts) or a
    directory containing ``results.json``.  Returns the report dict.
    """
    rp = Path(results_path)
    if rp.is_dir():
        rp = rp / "results.json"
    if not rp.exists():
        raise FileNotFoundError(f"no results at {rp}")
    raw = json.loads(rp.read_text(encoding="utf-8"))
    results = [r for r in raw if r.get("status") == "ok"]

    out_dir = Path(out_dir) if out_dir else rp.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"axes": {}, "n_cells": len(results)}
    csv_rows: list[dict] = []

    for axis in AXES:
        cells = [r for r in results if r.get("axis") == axis]
        if not cells:
            continue
        # aggregate per level (mean over seeds)
        levels: dict[str, dict] = {}
        for c in cells:
            level = c["level"]
            levels.setdefault(level, {"val_loss": [], "size": [], "seeds": [],
                                      "val_net_expectancy": [], "val_sharpe": []})
            lv = levels[level]
            if c.get("val_loss") is not None and np.isfinite(float(c["val_loss"])):
                lv["val_loss"].append(float(c["val_loss"]))
            lv["size"].append(size_metric(axis, c))
            lv["seeds"].append(int(c["seed"]))
            if c.get("val_net_expectancy") is not None:
                lv["val_net_expectancy"].append(float(c["val_net_expectancy"]))
            if c.get("val_sharpe") is not None:
                lv["val_sharpe"].append(float(c["val_sharpe"]))

        order = sorted(levels, key=lambda lv: float(np.mean(levels[lv]["size"])))
        N = [float(np.mean(levels[lv]["size"])) for lv in order]
        L = [float(np.mean(levels[lv]["val_loss"])) for lv in order if levels[lv]["val_loss"]]

        fitted = None
        if len(L) >= 3 and all(v > 0 for v in L):
            fitted = fit_power_law(L, N[:len(L)])

        axis_report = {"levels": []}
        for lv in order:
            l = levels[lv]
            row = {
                "axis": axis, "level": lv,
                "size": float(np.mean(l["size"])),
                "mean_val_loss": float(np.mean(l["val_loss"])) if l["val_loss"] else None,
                "mean_val_net_expectancy": float(np.mean(l["val_net_expectancy"])) if l["val_net_expectancy"] else None,
                "mean_val_sharpe": float(np.mean(l["val_sharpe"])) if l["val_sharpe"] else None,
                "seeds": sorted(l["seeds"]),
            }
            axis_report["levels"].append(row)
            csv_rows.append(row)
        axis_report["power_law"] = fitted
        report["axes"][axis] = axis_report

    report["power_law_notes"] = ("L(N) = L_inf + a * N^-alpha fit on positive mean "
                                 "validation losses; HOLDOUT never used.")
    (out_dir / "scaling_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(out_dir / "scaling_report.csv", index=False)

    (out_dir / "scaling_report.md").write_text(_render_scaling_md(report), encoding="utf-8")
    return report


def _render_scaling_md(report: dict) -> str:
    lines = ["# Scaling-law report", ""]
    for axis, a in report["axes"].items():
        lines += [f"## {axis}", ""]
        if a["levels"]:
            lines += ["| level | size | mean val loss | mean val EV | mean val Sharpe |",
                      "|---|---|---|---|---|"]
            for lv in a["levels"]:
                lines.append(
                    f"| {lv['level']} | {lv['size']:,.0f} | "
                    f"{_fmt(lv['mean_val_loss'])} | {_fmt(lv['mean_val_net_expectancy'])} | "
                    f"{_fmt(lv['mean_val_sharpe'])} |")
        pl = a["power_law"]
        if pl:
            lines += ["", f"Fit: L_inf={pl['L_inf']:.4f}, a={pl['a']:.4f}, "
                          f"alpha={pl['alpha']:.4f} (r2={pl['r2']:.4f}, rmse={pl['rmse']:.4f})", ""]
        lines += [""]
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    if x is None:
        return "—"
    return f"{float(x):.4f}"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ml.scaling", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a scaling sweep (validation only)")
    r.add_argument("--axis", action="append", required=True,
                   help="axis (data/data_size, size/model/model_size, compute, market)")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--levels", nargs="+", default=None,
                   help="override levels for a single axis (--axis X only)")
    r.add_argument("--outdir", default="ml_runs/scaling")
    r.add_argument("--quick", action="store_true",
                   help="smoke: inject a synthetic data context (no lake/torch)")

    a = sub.add_parser("analyze", help="fit scaling laws from a results file")
    a.add_argument("--outdir", default=None)
    a.add_argument("results", nargs="?", default="ml_runs/scaling")
    return p


_AXIS_ALIASES = {
    "data": "data_size",
    "size": "model_size",
    "model": "model_size",
    "compute": "compute",
    "market": "market",
}


def _normalize_axis(a: str) -> str:
    a = a.strip().lower()
    return _AXIS_ALIASES.get(a, a)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.command == "run":
        axes = [_normalize_axis(a) for a in args.axis]
        levels = args.levels
        if len(axes) > 1 and levels is not None:
            raise SystemExit("--levels is only valid with a single --axis")
        if len(axes) == 1 and levels is not None:
            axis = axes[0]
            if axis == "model_size":
                levels = [tuple(int(x) for x in lv.split("/")) for lv in levels]
            elif axis == "data_size":
                levels = [float(x) for x in levels]
            elif axis == "compute":
                levels = [int(x) for x in levels]
            else:
                levels = [lv.split("+") for lv in levels]
        matrix = generate_matrix(axes, levels=levels, seeds=args.seeds)
        data = _quick_synthetic_data() if args.quick else None
        fit_fn = _quick_fit_fn if args.quick else None
        results = run_matrix(matrix, args.outdir, data=data, fit_fn=fit_fn)
        print(f"ran {len(results)} cells -> {args.outdir}")
        return 0
    if args.command == "analyze":
        report = analyze(args.results, out_dir=args.outdir)
        print(json.dumps({a: (r.get("power_law") or {}) for a, r in report["axes"].items()},
                         indent=2, default=str))
        return 0
    return 2


def _quick_synthetic_data() -> dict:
    """Tiny synthetic context for `--quick` smoke runs (torch-free)."""
    from smc import simulator, specs
    n = 400
    close_ms = (np.arange(n) * 900_000 + 1_700_000_000_000).astype(np.int64)
    frames = {}
    for s in specs.SYMBOLS:
        frames[s] = pd.DataFrame({
            "close_ms": close_ms,
            "open": np.full(n, 100.0), "high": np.full(n, 105.0),
            "low": np.full(n, 95.0), "close": np.full(n, 100.0),
            "volume": np.full(n, 1.0), "atr14": np.full(n, 10.0),
            "score_long": np.full(n, 60.0), "score_short": np.full(n, 60.0),
            "u": np.full(n, 0.3), "C": np.full(n, 0.3),
            "b_bull": np.full(n, 0.5), "b_bear": np.full(n, 0.5),
            "ready": np.ones(n, dtype=bool),
        })
    market = simulator.MarketData.from_frames(frames)
    funding = {}
    return {"market": market, "funding": funding, "panel": None, "labels": None,
            "pack": None, "folds": [], "dataset_hash": "synthetic-quick"}


def _quick_fit_fn(cell: dict, cfg: E2EConfig, ctx: dict) -> dict:
    """Deterministic fake metric record for `--quick` (exercises the plumbing)."""
    rng = np.random.default_rng(int(cell["seed"]) * 1000 + hash(cell["axis"]) % 1000)
    n_samples = int(5000 * float(cell["config"].get("data_fraction", 1.0)))
    if "hidden" in cell["config"]:
        n_params = int(cell["config"]["hidden"]) ** 2
    elif "steps" in cell["config"]:
        n_params = int(cell["config"]["steps"])
    else:
        n_params = n_samples
    return {
        "params": int(n_params),
        "n_bars": n_samples // 10,
        "n_samples": n_samples,
        "steps": int(cfg.steps),
        "train_loss": float(rng.gamma(1.0, 0.5)),
        "val_loss": float(0.2 + 1.5 * n_params ** (-0.6) + rng.normal(0, 0.02)),
        "val_trades": int(rng.integers(5, 40)),
        "val_net_expectancy": float(rng.normal(0.0, 1.0)),
        "val_net_pnl": float(rng.normal(0.0, 100.0)),
        "val_profit_factor": float(rng.normal(1.0, 0.2)),
        "val_max_drawdown_pct": float(rng.uniform(0.0, 30.0)),
        "val_sharpe": float(rng.normal(0.0, 0.5)),
        "val_turnover_return_pct": float(rng.uniform(0.0, 5.0)),
        "elapsed_sec": 0.01,
        "dataset_hash": ctx.get("dataset_hash", ""),
    }


if __name__ == "__main__":
    raise SystemExit(main())
