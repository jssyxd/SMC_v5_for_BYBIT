#!/usr/bin/env python3
"""Deterministic E2E research cycle (no LLM in the loop).

Stages (all fail-closed, all hashed):

    DATA      load the governed Bybit lake -> causal panel + triple-barrier labels
    TRAIN     fit the E2E policy per funded fold (matured labels only)
    EVALUATE  run the frozen SMC execution simulator per fold -> rounds/metrics
    GATE      apply the frozen 9 promotion gates (ml.gates)
    REGISTER  publish the candidate into the immutable registry (never auto-activate)
    INFER     emit demo-only decision JSONL from the published artifact

Usage
-----
    python scripts/e2e_cycle.py folds    --out ml_runs/cycle --steps 200
    python scripts/e2e_cycle.py scaling  --out ml_runs/scaling --steps 100
    python scripts/e2e_cycle.py infer    --artifact ml_runs/cycle/artifact --out decisions.jsonl
    python scripts/e2e_cycle.py status   --registry ml_runs/registry --db ml_runs/ledger.sqlite3

Environment: BYBIT_DATA_ROOT / BYBIT_FUNDING_ROOT point at the governed lake.
No secrets are read or written by this script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "bybit_lab"), str(_ROOT / "autoresearch")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("BYBIT_LAB_ROOT", str(_ROOT / "bybit_lab"))

import numpy as np  # noqa: E402

from ml.config import E2EConfig  # noqa: E402
from ml.contracts import INITIAL_EQUITY  # noqa: E402


def _log(msg: str) -> None:
    print(f"[e2e-cycle] {msg}", flush=True)


def _load_context(cfg: E2EConfig, protocol: str = "auto") -> dict:
    """Load panel, labels, market, funding and the window pack.

    ``protocol`` selects the time-window contract:

    * ``full``  -> ``e2e_full_windows_v1`` (clean-v1 pack geometry; requires a
      funding history that covers the earliest weighted window);
    * ``funded``-> ``e2e_funded_windows_v1`` (460-day span; works with a short
      funding history);
    * ``auto``  -> ``full`` when the funding lake covers the full pack,
      ``funded`` otherwise.
    """
    from autoresearch.bench_recent import load_funding
    from smc import data as smc_data, simulator

    from ml.features import load_panel
    from ml.labels import build_trade_labels
    from ml.windows_e2e import fold_definitions as funded_folds
    from ml.windows_e2e import funded_pack_windows
    from ml.windows_full import fold_definitions as full_folds
    from ml.windows_full import full_pack_windows

    t0 = time.time()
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
    starts = [int(df["ts_event"].iloc[0]) for df in funding.values() if df is not None and len(df)]
    if not starts:
        raise SystemExit("funding lake is empty: E2E requires funded windows")
    funding_start = min(starts)
    t_close = int(panel.close_ms[-1])

    chosen = protocol
    if chosen == "auto":
        try:
            full_pack_windows(t_close, funding_start_ms=funding_start,
                              data_start_ms=int(panel.close_ms[0]))
            chosen = "full"
        except ValueError:
            chosen = "funded"
    if chosen == "full":
        pack = full_pack_windows(t_close, funding_start_ms=funding_start,
                                 data_start_ms=int(panel.close_ms[0]))
        folds = full_folds(pack)
    else:
        pack = funded_pack_windows(t_close, funding_start_ms=funding_start)
        folds = funded_folds(pack)
    _log(f"panel {panel.X.shape} labels {labels.net_r.shape} folds={len(folds)} "
         f"protocol={pack.get('protocol', chosen)} funding_start={funding_start} "
         f"({time.time() - t0:.1f}s)")
    return {
        "panel": panel,
        "labels": labels,
        "market": market,
        "funding": funding,
        "pack": pack,
        "folds": folds,
        "protocol": chosen,
        "dataset_hash": panel.dataset_sha256,
    }

def _fit_and_signal(fold: dict, cfg: E2EConfig, ctx: dict,
                    artifact_dir: Path | None = None):
    """Fit one fold, select its abstention threshold, and build a signal_fn.

    The threshold is chosen on the causal validation tail that ends at the fold
    cutoff (see ``ml.selection``); the OOS segment itself is never used for
    selection.  When no threshold can be selected the fold abstains and the
    native SMC gate is used instead.
    """
    from dataclasses import replace

    from ml.evaluate import build_signal_fn
    from ml.selection import select_ev_threshold
    from ml.train import fit_fold, predict_for_panel

    fit = fit_fold(cfg, ctx["panel"], ctx["labels"], ctx["folds"], fold,
                   out_dir=artifact_dir)
    model = fit.get("model")
    if model is None:
        _log(f"fold {fold.get('stage')}:{fold.get('split')} -> no eligible model "
             f"({fit.get('reason', fit.get('status'))}); native SMC gate")
        return None

    sel = select_ev_threshold(model, ctx["panel"], ctx["labels"], cfg,
                               int(fold["fold_cutoff_ms"]))
    threshold = float(sel.get("threshold", float("inf")))
    fold_cfg = replace(cfg, ev_threshold=threshold)
    _log(f"fold {fold.get('stage')}:{fold.get('split')} -> threshold={threshold:.6f} "
         f"({sel.get('reason')}, n_val={sel.get('n_validation')}, "
         f"n_sel={sel.get('n_selected')})")

    out = predict_for_panel(model, ctx["panel"],
                            int(fold["eval_start_ms"]), int(fold["eval_end_ms"]))
    close = np.asarray(out["close_ms"], dtype=np.int64)
    dirs = np.asarray(out["dirs"], dtype=np.int64)
    probs = np.asarray(out["probs"], dtype=np.float64)
    ev = np.asarray(out["ev"], dtype=np.float64)
    preds: dict[str, dict] = {}
    for k, sym in enumerate(ctx["panel"].symbols):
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
    _log(f"fold {fold.get('stage')}:{fold.get('split')} -> model "
         f"params={fit.get('params_count')} steps={fit.get('steps')} "
         f"train_loss={fit.get('train_loss')} val_loss={fit.get('val_loss')}")
    if artifact_dir is not None:
        ctx.setdefault("artifacts", {})[
            f"{fold.get('stage')}:{fold.get('split')}"] = artifact_dir
        ctx.setdefault("thresholds", {})[
            f"{fold.get('stage')}:{fold.get('split')}"] = sel
    return build_signal_fn(preds, ctx["panel"], fold_cfg)




def cmd_folds(args: argparse.Namespace) -> int:
    from ml.evaluate import run_folds
    from ml.ledger import Ledger
    from ml.registry import Registry

    cfg = E2EConfig()
    cfg.steps = args.steps
    cfg.seed = args.seed
    cfg.arch = args.arch
    cfg.hidden = args.hidden
    cfg.layers = args.layers
    cfg.context_len = args.context_len
    cfg.batch_size = args.batch_size
    cfg.validate()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(args.db) if args.db else None
    experiment_id = args.experiment_id or f"e2e-{time.strftime('%Y%m%d-%H%M%S')}"

    ctx = _load_context(cfg, protocol=args.protocol)
    run_id = None
    if ledger is not None:
        run_id = ledger.start_run(experiment_id, config_hash=cfg.hash(),
                                  dataset_sha256=str(ctx["dataset_hash"]),
                                  notes=f"arch={cfg.arch} steps={cfg.steps} seed={cfg.seed}")

    def fit_fn(fold: dict):
        tag = f"{fold.get('stage')}-{fold.get('split')}"
        return _fit_and_signal(fold, cfg, ctx, artifacts_dir / tag)

    t0 = time.time()
    summary = run_folds(
        ctx["panel"], ctx["market"], ctx["funding"], ctx["labels"], ctx["folds"],
        fit_fn=fit_fn, cfg=cfg, equity_start=INITIAL_EQUITY, out_dir=out_dir,
    )
    summary["experiment_id"] = experiment_id
    summary["config"] = cfg.to_dict()
    summary["thresholds"] = ctx.get("thresholds", {})
    summary["protocol_name"] = ctx.get("protocol")
    _log(f"gates: {json.dumps(summary['gate']['checks'])}")
    _log(f"gate pass = {summary['gate']['pass']}  oos_trades="
         f"{summary['overall_oos']['trades']}  oos_ev={summary['overall_oos']['net_expectancy']:.4f}")

    # (thresholds/protocol are attached above; the summary is rewritten after
    # registration so the artifact on disk matches the ledger and registry.)

    # Register the trained fold artifacts as *candidates* (never activated).
    registry = Registry(args.registry)
    for tag, artifact_dir in sorted(ctx.get("artifacts", {}).items()):
        manifest = registry.promote(
            f"{experiment_id}-{tag.replace(':', '-')}", artifact_dir,
            strategy_version="e2e-v1", candidate_id=experiment_id,
            model_id=f"{cfg.arch}-h{cfg.hidden}-l{cfg.layers}",
            feature_schema_hash=ctx["panel"].feature_schema_hash,
            dataset_sha256=str(ctx["dataset_hash"]),
            source_commit=_git_sha(),
            seed=cfg.seed, config_hash=cfg.hash(),
            label_schema=ctx["labels"].schema_version,
            release_status="candidate",
            gate_report=summary["gate"],
        )
        _log(f"registered candidate {manifest['strategy_version']} "
             f"(active pointer untouched)")

    # Rewrite the summary so the file on disk carries the thresholds, the
    # protocol name and the registered candidate versions.
    summary["registered_versions"] = sorted(
        f"{experiment_id}-{tag.replace(':', '-')}" for tag in ctx.get("artifacts", {}))
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    if ledger is not None and run_id is not None:
        verdict = "PASS" if summary["gate"]["pass"] else "REJECT"
        ledger.finish_run(run_id, "completed", verdict=verdict,
                          notes=f"elapsed={time.time() - t0:.1f}s")
        ledger.record_decision(_utc_now(), "gate", verdict,
                               json.dumps(summary["gate"]["checks"]))
    return 0


def _git_sha() -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(_ROOT),
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cmd_scaling(args: argparse.Namespace) -> int:
    from ml.scaling import analyze, generate_matrix, run_matrix

    cfg = E2EConfig()
    cfg.steps = args.steps
    cfg.seed = args.seed
    cfg.hidden = args.hidden
    cfg.layers = args.layers
    cfg.context_len = args.context_len
    cfg.batch_size = args.batch_size

    ctx = _load_context(cfg, protocol=args.protocol)
    axes = list(args.axis or ["data_size"])
    levels = None
    if args.levels and len(axes) == 1:
        axis = axes[0]
        if axis == "data_size":
            levels = [float(x) for x in args.levels]
        elif axis == "model_size":
            levels = [tuple(int(v) for v in lv.split("/")) for lv in args.levels]
        elif axis == "compute":
            levels = [int(x) for x in args.levels]
        else:
            levels = [lv.split("+") for lv in args.levels]
    matrix = generate_matrix(axes, levels=levels, seeds=args.seeds)
    base = {"steps": cfg.steps, "hidden": cfg.hidden, "layers": cfg.layers,
            "context_len": cfg.context_len, "batch_size": cfg.batch_size}
    for cell in matrix:
        merged = dict(base)
        merged.update(cell["config"])
        cell["config"] = merged

    out_dir = Path(args.out)
    t0 = time.time()
    results = run_matrix(matrix, out_dir, data=ctx)
    ok = [r for r in results if r.get("status") == "ok"]
    _log(f"cells: {len(ok)}/{len(results)} ok ({time.time() - t0:.1f}s)")
    report = analyze(out_dir / "results.json", out_dir=out_dir)
    for axis, payload in report.get("axes", {}).items():
        _log(f"axis {axis}: {json.dumps(payload.get('power_law') or {})}")
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    from ml.infer import _cli as infer_cli

    argv = ["--artifact", args.artifact, "--out", args.out]
    if args.symbols:
        argv += ["--symbols", *args.symbols]
    return infer_cli(argv)


def cmd_status(args: argparse.Namespace) -> int:
    from ml.ledger import Ledger
    from ml.registry import list_versions

    versions = list_versions(registry_root=args.registry)
    payload = {"registry": args.registry, "versions": versions}
    if args.db and Path(args.db).exists():
        payload["ledger"] = Ledger(args.db).snapshot()
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python scripts/e2e_cycle.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("folds", help="train + evaluate the funded fold protocol")
    f.add_argument("--out", default="ml_runs/cycle")
    f.add_argument("--steps", type=int, default=200)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--arch", default="tcn")
    f.add_argument("--hidden", type=int, default=32)
    f.add_argument("--layers", type=int, default=2)
    f.add_argument("--context-len", type=int, default=32)
    f.add_argument("--batch-size", type=int, default=256)
    f.add_argument("--experiment-id", default=None)
    f.add_argument("--registry", default="ml_runs/registry")
    f.add_argument("--db", default="ml_runs/ledger.sqlite3")
    f.add_argument("--protocol", default="auto",
                   choices=("auto", "full", "funded"),
                   help="time-window protocol: full (clean-v1 pack, needs complete "
                        "funding history), funded (460-day span), auto (detect)")
    f.set_defaults(func=cmd_folds)

    s = sub.add_parser("scaling", help="validation-only scaling sweep (no holdout)")
    s.add_argument("--out", default="ml_runs/scaling")
    s.add_argument("--axis", action="append", default=None,
                   help="axis to sweep: data_size | model_size | compute | market "
                        "(repeatable; default data_size)")
    s.add_argument("--levels", nargs="+", default=None)
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    s.add_argument("--steps", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--hidden", type=int, default=16)
    s.add_argument("--layers", type=int, default=2)
    s.add_argument("--context-len", type=int, default=32)
    s.add_argument("--batch-size", type=int, default=256)
    s.add_argument("--protocol", default="auto",
                   choices=("auto", "full", "funded"),
                   help="time-window protocol (see folds)")
    s.set_defaults(func=cmd_scaling)

    i = sub.add_parser("infer", help="emit demo-only decisions from a published artifact")
    i.add_argument("--artifact", required=True)
    i.add_argument("--out", default="decisions.jsonl")
    i.add_argument("--symbols", nargs="*", default=None)
    i.set_defaults(func=cmd_infer)

    st = sub.add_parser("status", help="registry + ledger snapshot")
    st.add_argument("--registry", default="ml_runs/registry")
    st.add_argument("--db", default="ml_runs/ledger.sqlite3")
    st.set_defaults(func=cmd_status)

    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
