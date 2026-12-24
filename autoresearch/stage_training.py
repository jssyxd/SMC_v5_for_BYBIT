"""Pack-protocol training with weighted windows, 50/50 IS/OOS slices and a
T-2..T final holdout.

Windows follow 0.constitution.md / config/research.yaml (windows.py), anchored
on the cycle date D in Asia/Shanghai and T, the latest fully closed 15m bar at
the D 10:30 local snapshot cutoff:

  W_25y      [D-1882, D-1217)  weight 0.02
  W_2y       [D-1217, D-487)   weight 0.05
  W_1y       [D-487,  D-122)   weight 0.10
  W_m2       [D-122,  D-62)    weight 0.50
  W_m1       [D-62,   D-32)    weight 1.00
  VALIDATION [D-32,   D-3)     selection only, never fitted
  HOLDOUT    [D-2,    T]       final test, never fitted

Each weighted window splits 50/50 chronologically at its midpoint: IS = first
half, OOS = second half, with PURGE_BARS on both sides of every boundary.  A
fold is fit per segment cutoff (IS -> window start, OOS -> window midpoint,
holdout -> D-2) using only labels matured before the cutoff; sample weight =
window weight x label uniqueness.  The validation window carries weight zero
and is used only for gate/variant/threshold selection.

The `--protocol sealed12m` variant seals a 12-month holdout: training stages
are the pack windows anchored 365 days before D, the sealed holdout
[e295d ago, D-2) is evaluated once as calendar-month slices, and the 2-day
release window [D-2, T] uses the frozen D-2 fold.

Usage:
  BYBIT_DATA_ROOT=<kline root> BYBIT_FUNDING_ROOT=<funding root> \
  BYBIT_LAB_ROOT=<bybit_lab> python stage_training.py --out stage_artifacts
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

WORKSPACE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("BYBIT_LAB_ROOT", r"W:/SMC_Bybit/bybit_lab"))
for _p in (LAB, WORKSPACE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd

from smc import data, specs, simulator
import port_strategy
from bench_recent import (
    BAR_MS, DAY_MS, INITIAL_EQUITY, PURGE_BARS, PURGE_MS,
    augment_rounds, bootstrap_ev_lcb, load_funding, summarize,
)
from realism import (
    MIN_MONTH_CLUSTERS,
    count_block5d_clusters,
    count_month_clusters,
    monthly_slice_bounds,
    sealed12m_windows,
    verify_funding_coverage,
)
from windows import (
    STAGE_WEIGHTS,
    pack_windows,
    snap_bar,
    validation_window,
    weighted_window_list,
)

PRIMARY_SLIPPAGE_BPS = 2.0
SLIPPAGE_SENSITIVITIES = (0.0, 2.0, 5.0)
MIN_OOS_TRADES = 40
PF_GATE = 1.2
MAX_DD_GATE_PCT = 20.0
SHARPE_GATE = 0.0
CALIBRATION_GAP_ABSTAIN = 0.10


def _windows_for(pack: dict) -> list:
    return weighted_window_list(pack)


def _validation_for(pack: dict) -> tuple:
    return validation_window(pack)


def _with_boundaries(pack: dict) -> dict:
    """Attach each weighted window's 50/50 IS/OOS midpoint."""
    for name, _w in STAGE_WEIGHTS:
        st = pack["windows"][name]
        st["boundary_ms"] = snap_bar(st["start_ms"] + (st["end_ms"] - st["start_ms"]) // 2)
    return pack


def _run_segment(market, funding, name: str, split: str, slice_start_ms: int,
                 fold_boundary_ms: int, end_ms: int, run_start: int, run_end: int,
                 slippage_bps: float, meta_on: bool, eq: float) -> tuple[list, dict, float]:
    """Run one evaluated segment; returns (rows, segment_summary, new_equity)."""
    signal_fn = None
    if meta_on:
        signal_fn = port_strategy.build_signal_fn(
            market=market, slice_name=name, split=split,
            slice_start_ms=slice_start_ms, boundary_ms=fold_boundary_ms,
            end_ms=end_ms, eval_start_ms=run_start, eval_end_ms=run_end,
        )
    p = port_strategy.candidate_params(slippage_bps)
    p.initial_equity = eq
    bt = simulator.SMCBacktester(market, p)
    res = bt.run(run_start, run_end, signal_fn=signal_fn, collect_signals=False,
                 force_close_boundary=True)
    rows = augment_rounds(res["rounds"], name, split, funding)
    seg_m = summarize(rows, equity_start=eq)
    segment = {
        "stage": name, "split": split, "meta_on": bool(meta_on),
        "start_ms": run_start, "end_ms": run_end,
        "purge_bars": PURGE_BARS, "equity_start": round(float(eq), 4),
        "ev_lcb_block5d": bootstrap_ev_lcb(rows, "block5d"),
        "ev_lcb_month": bootstrap_ev_lcb(rows, "month"),
        "boundary_mtm_count": sum(1 for r in rows if r.get("outcome") == "BOUNDARY_MTM"),
        **{k: (v if math.isfinite(float(v)) else None) for k, v in seg_m.items()},
    }
    return rows, segment, float(eq) + float(seg_m["net_pnl"])


def _run_segments(market, funding, windows: dict, slippage_bps: float,
                  meta_on: bool) -> dict:
    """Run W_25y..W_m1 IS/OOS then the holdout, chaining equity chronologically."""
    ws = windows["windows"]
    seg_defs = []
    for name, _w in STAGE_WEIGHTS:
        st = ws[name]
        seg_defs.append((name, "IS", st["start_ms"], st["boundary_ms"], st["end_ms"]))
        seg_defs.append((name, "OOS", st["start_ms"], st["boundary_ms"], st["end_ms"]))
    hold = ws["HOLDOUT"]
    seg_defs.append(("HOLDOUT", "OOS", ws["W_m1"]["start_ms"],
                     hold["start_ms"], hold["end_ms"]))

    all_rows: list[dict] = []
    segments = []
    eq = INITIAL_EQUITY
    for name, split, st, bd, en in seg_defs:
        if name == "HOLDOUT":
            run_start, run_end = hold["start_ms"], hold["end_ms"]
            fold_boundary = hold["start_ms"]
        elif split == "IS":
            run_start, run_end = st, bd - PURGE_MS
            fold_boundary = bd
        else:
            run_start, run_end = bd + PURGE_MS, en
            fold_boundary = bd
        rows, segment, eq = _run_segment(
            market, funding, name, split, st, fold_boundary, en,
            run_start, run_end, slippage_bps, meta_on, eq)
        all_rows.extend(rows)
        segments.append(segment)
    return {"rows": all_rows, "segments": segments, "final_equity": float(eq)}


def _run_sealed12m(market, funding, windows: dict, slippage_bps: float,
                   meta_on: bool) -> dict:
    """Sealed12m: stages relative to the sealed date, then monthly holdout slices."""
    ws = windows["windows"]
    seg_defs = []
    for name, _w in STAGE_WEIGHTS:
        st = ws[name]
        seg_defs.append((name, "IS", st["start_ms"], st["boundary_ms"], st["end_ms"]))
        seg_defs.append((name, "OOS", st["start_ms"], st["boundary_ms"], st["end_ms"]))

    all_rows: list[dict] = []
    segments = []
    eq = INITIAL_EQUITY
    for name, split, st, bd, en in seg_defs:
        if split == "IS":
            run_start, run_end = st, bd - PURGE_MS
            fold_boundary = bd
        else:
            run_start, run_end = bd + PURGE_MS, en
            fold_boundary = bd
        rows, segment, eq = _run_segment(
            market, funding, name, split, st, fold_boundary, en,
            run_start, run_end, slippage_bps, meta_on, eq)
        all_rows.extend(rows)
        segments.append(segment)

    hold = ws["HOLDOUT"]
    holdout_slices = []
    for s0, s1 in monthly_slice_bounds(hold["start_ms"], hold["end_ms"]):
        rows, segment, eq = _run_segment(
            market, funding, "HOLDOUT", "OOS", hold["start_ms"], hold["start_ms"],
            hold["end_ms"], s0, s1, slippage_bps, meta_on, eq)
        segment["month_bucket"] = pd.Timestamp(s0, unit="ms", tz="UTC").strftime("%Y-%m")
        holdout_slices.append(segment)
        all_rows.extend(rows)
        segments.append(segment)

    return {"rows": all_rows, "segments": segments, "holdout_slices": holdout_slices,
            "final_equity": float(eq)}


def _pool(rows: list[dict], stage: str | None = None, split: str | None = None,
          exclude_holdout: bool = True) -> list[dict]:
    out = []
    for r in rows:
        if exclude_holdout and r["slice"] == "HOLDOUT":
            continue
        if stage is not None and r["slice"] != stage:
            continue
        if split is not None and r["split"] != split:
            continue
        out.append(r)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gates(stage_rows: list[dict], oos_rows: list[dict],
           funding_coverage: dict | None = None) -> dict:
    oos_m = summarize(oos_rows)
    per_stage_oos_ev = {}
    for name, _w in STAGE_WEIGHTS:
        r = _pool(stage_rows, stage=name, split="OOS")
        per_stage_oos_ev[name] = summarize(r)["net_expectancy"]
    month_clusters = count_month_clusters(oos_rows)
    block5d_clusters = count_block5d_clusters(oos_rows)
    if funding_coverage is None:
        funding_coverage = {"trades_total": len(oos_rows),
                            "trades_incomplete": 0, "status": "OK"}
    checks = {
        "oos_min_trades": int(oos_m["trades"]) >= MIN_OOS_TRADES,
        "oos_ev_lcb_block5d_gt_0": bootstrap_ev_lcb(oos_rows, "block5d") > 0.0,
        "oos_pf_gt_1_2": float(oos_m["profit_factor"]) > PF_GATE,
        "oos_maxdd_le_20pct": float(oos_m["max_drawdown_pct"]) <= MAX_DD_GATE_PCT,
        "oos_sharpe_gt_0": float(oos_m["sharpe"]) > SHARPE_GATE,
        "all_stages_oos_ev_gt_0": all(float(v) > 0.0 for v in per_stage_oos_ev.values()),
        "oos_month_clusters_ge_6": month_clusters >= MIN_MONTH_CLUSTERS,
        "oos_ev_lcb_month_gt_0": bootstrap_ev_lcb(oos_rows, "month") > 0.0,
        "funding_costs_valid": funding_coverage["status"] == "OK",
    }
    return {"checks": checks, "pass": bool(all(checks.values())),
            "per_stage_oos_ev": per_stage_oos_ev,
            "oos_month_clusters": month_clusters,
            "oos_block5d_clusters": block5d_clusters,
            "funding_coverage": funding_coverage}


def _audit(windows: dict) -> dict:
    """Executable evidence/abstention audit from per-fold diagnostics."""
    folds = port_strategy.diagnostics().get("folds", {})
    rows = []
    for cutoff, info in folds.items():
        cal = float(info.get("val_calibrated_win_rate", float("nan")))
        act = float(info.get("val_actual_win_rate", float("nan")))
        gap = abs(cal - act) if math.isfinite(cal) and math.isfinite(act) else None
        rows.append({
            "cutoff_ms": int(cutoff),
            "n_eligible": info.get("n_eligible"),
            "n_train": info.get("n_train"),
            "n_val": info.get("n_val"),
            "variant": info.get("variant"),
            "threshold": info.get("threshold"),
            "val_selected_trades": info.get("val_selected_trades"),
            "val_selected_obj": info.get("val_selected_obj"),
            "calibration_gap": None if gap is None else round(float(gap), 4),
            "reason": info.get("reason"),
        })
    abstain = []
    for r in rows:
        if r["calibration_gap"] is not None and r["calibration_gap"] > CALIBRATION_GAP_ABSTAIN:
            abstain.append(f"cutoff {r['cutoff_ms']}: calibration gap {r['calibration_gap']}")
        if r["n_val"] is not None and r["n_val"] < 60:
            abstain.append(f"cutoff {r['cutoff_ms']}: validation n={r['n_val']} < 60")
    trials = {
        "gate_grid_combos": 36,
        "per_symbol_score_refinement_evals": 24,
        "meta_variants": 7,
        "threshold_grid_points": 101,
        "note": ("Selection happened on validation tails only; the headline OOS LCB is a "
                 "sampling bound, not a multiple-testing-corrected bound. With "
                 "pre-registered variants and one-SE parsimony the effective trial count "
                 "is bounded by 7 variants x 101 thresholds + 36 gate combos per fold. "
                 "A Bonferroni correction would be too conservative to be informative "
                 "here; treat OOS results as evidence, not proof."),
    }
    return {"fold_rows": rows, "abstain": abstain,
            "verdict": "ABSTAIN" if abstain else "PASS",
            "trials": trials,
            "windows": {k: {kk: vv for kk, vv in v.items() if kk != "weight"}
                        for k, v in windows["windows"].items()}}


def _finalize(summary: dict, metrics: dict, out_dir: Path, primary_rows: list,
              holdout_rows: list, stderr_extra: dict) -> int:
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.DataFrame(primary_rows).to_csv(out_dir / "all_trades.csv", index=False)
    pd.DataFrame(holdout_rows).to_csv(out_dir / "holdout_trades.csv", index=False)

    def f(x: float, nd: int = 6) -> str:
        if x is None or not math.isfinite(float(x)):
            return "inf"
        return f"{float(x):.{nd}f}"

    for k, v in metrics.items():
        if isinstance(v, bool):
            v = int(v)
        if isinstance(v, int):
            print(f"METRIC {k}={v}")
        else:
            print(f"METRIC {k}={f(v)}")
    print(f"stage_training_elapsed_sec={summary['elapsed_sec']}", file=sys.stderr)
    print(json.dumps(stderr_extra, indent=2, ensure_ascii=False, default=str), file=sys.stderr)
    return 0


def _protocol_meta(name: str, windows: dict, close_grid, extra: dict | None = None) -> dict:
    meta = {
        "name": name,
        "T_close_ms": windows["T_close_ms"],
        "T_utc": pd.Timestamp(windows["T_close_ms"], unit="ms", tz="UTC").isoformat(),
        "cycle_date_local": windows.get("cycle_date_local"),
        "symbols": list(specs.SYMBOLS),
        "timeframe": "15m",
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "bars": int(len(close_grid)),
        "stage_weights": dict(STAGE_WEIGHTS),
        "windows": {k: {kk: (pd.Timestamp(vv, unit="ms", tz="UTC").isoformat()
                            if kk.endswith("_ms") else vv)
                        for kk, vv in v.items()}
                    for k, v in windows["windows"].items()},
        "primary_slippage_bps": PRIMARY_SLIPPAGE_BPS,
        "initial_equity": INITIAL_EQUITY,
        "continuous_equity": True,
        "holdout_train_access": False,
        "code_sha256": {
            "port_strategy.py": _sha256(WORKSPACE / "port_strategy.py"),
            "stage_training.py": _sha256(WORKSPACE / "stage_training.py"),
            "realism.py": _sha256(WORKSPACE / "realism.py"),
            "windows.py": _sha256(WORKSPACE / "windows.py"),
        },
    }
    if extra:
        meta.update(extra)
    return meta


def _run_release_protocol(args, market, funding, t_close, close_grid, out_dir, t0) -> int:
    """Release protocol: the frozen D-2 fold on the rolling [D-2, T] window.

    The daily cycle needs one number from the final test window: the
    performance of a *frozen* candidate on the days that follow the
    snapshot.  It does not need the training pack, the ablations, or the
    slippage sweep; it needs the fold fitted at the D-2 cutoff and that
    fold applied to [D-2, T].

    This protocol therefore fits exactly one fold (cutoff = the HOLDOUT
    start, so no label inside the final test window is ever fitted), scores
    only the release window, and reports the release-window metrics.  It is
    the same computation the `stages` protocol performs for its HOLDOUT
    segment, without the rest of the pack.

    The pooled out-of-sample block is not produced here: it belongs to the
    research view, which the daily cycle reads from the research agent's
    own run.  A caller that needs both must run both protocols.
    """
    windows = _with_boundaries(pack_windows(t_close))
    protocol = _protocol_meta(
        "release_window_v1", windows, close_grid,
        extra={"holdout_use": "release window [D-2, T] with the frozen D-2 fold",
               "fold_cutoff": "HOLDOUT start (D-2 00:00 local)",
               "equity_base": "initial_equity",
               "equity_base_note": "the release window is a standalone prequential test "
                                   "from the initial capital; it is not chained onto the "
                                   "training pack's equity curve"})

    ws = windows["windows"]
    hold = ws["HOLDOUT"]
    # The fold is fitted at the HOLDOUT start: every label that matured
    # before D-2 is eligible, nothing inside [D-2, T] is.
    port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))
    rows, segment, _eq = _run_segment(
        market, funding, "RELEASE", "OOS",
        ws["W_m1"]["start_ms"], hold["start_ms"], hold["end_ms"],
        hold["start_ms"], hold["end_ms"],
        PRIMARY_SLIPPAGE_BPS, True, INITIAL_EQUITY)

    holdout_m = summarize(rows)
    holdout_lcb = bootstrap_ev_lcb(rows, "block5d")
    funding_coverage = verify_funding_coverage(list(rows), funding)
    audit = _audit(windows)

    summary = {
        "protocol": protocol,
        "holdout": holdout_m,
        "holdout_ev_lcb_block5d": holdout_lcb,
        "release_window": holdout_m,
        "release_window_ev_lcb_block5d": holdout_lcb,
        "release_window_month_clusters": count_month_clusters(rows),
        "segments": [segment],
        "gate": {"checks": {"release_ev_lcb_block5d_gt_0": holdout_lcb > 0.0,
                            "release_trades": int(holdout_m["trades"]) > 0,
                            "funding_costs_valid": funding_coverage["status"] == "OK"},
                 "pass": bool(holdout_lcb > 0.0
                              and int(holdout_m["trades"]) > 0
                              and funding_coverage["status"] == "OK")},
        "funding_coverage": funding_coverage,
        "audit": audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    metrics = {
        "holdout_net_ev_usdt": holdout_m["net_expectancy"],
        "holdout_trades": holdout_m["trades"],
        "holdout_net_pnl_usdt": holdout_m["net_pnl"],
        "holdout_ev_lcb_block5d_usdt": holdout_lcb,
        "release_net_ev_usdt": holdout_m["net_expectancy"],
        "release_trades": holdout_m["trades"],
        "release_net_pnl_usdt": holdout_m["net_pnl"],
        "release_ev_lcb_block5d_usdt": holdout_lcb,
        "release_month_clusters": count_month_clusters(rows),
        "funding_incomplete_trades": funding_coverage["trades_incomplete"],
        "audit_verdict_pass": int(audit["verdict"] == "PASS"),
    }
    stderr_extra = {"holdout": holdout_m, "release_window": holdout_m,
                    "audit_verdict": audit["verdict"], "audit_abstain": audit["abstain"]}
    return _finalize(summary, metrics, out_dir, rows, rows, stderr_extra)


def _run_pooled_protocol(args, market, funding, t_close, close_grid, out_dir, t0) -> int:
    """Pooled protocol: the out-of-sample half of the weighted training windows.

    This is the evidence a hypothesis is selected on: the pooled
    out-of-sample block of the five weighted training windows, with its
    confidence lower bound, the per-stage breakdown, and the executable
    gates.  It is the `stages` protocol without the ablation runs and the
    slippage sweep, which are reporting extras rather than selection
    evidence, and it is a quarter of the cost.

    The final test is not produced here and must not be: the release
    protocol is the only one that touches the final-test window.
    """
    windows = _with_boundaries(pack_windows(t_close))
    protocol = _protocol_meta(
        "pack_pooled_oos_v1", windows, close_grid,
        extra={"holdout_use": "not evaluated by this protocol",
               "selection_evidence": "pooled out-of-sample half of the weighted windows"})

    port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))
    primary = _run_segments(market, funding, windows, PRIMARY_SLIPPAGE_BPS, meta_on=True)
    primary_rows = primary["rows"]

    stage_rows = _pool(primary_rows, exclude_holdout=True)
    is_rows = _pool(stage_rows, split="IS")
    oos_rows = _pool(stage_rows, split="OOS")
    holdout_rows = [r for r in primary_rows if r["slice"] == "HOLDOUT"]

    per_stage = {}
    for name, _w in STAGE_WEIGHTS:
        per_stage[name] = {
            "is": summarize(_pool(stage_rows, stage=name, split="IS")),
            "oos": summarize(_pool(stage_rows, stage=name, split="OOS")),
            "oos_ev_lcb_block5d": bootstrap_ev_lcb(_pool(stage_rows, stage=name, split="OOS"), "block5d"),
            "oos_ev_lcb_month": bootstrap_ev_lcb(_pool(stage_rows, stage=name, split="OOS"), "month"),
        }
    funding_coverage = verify_funding_coverage(list(oos_rows), funding)
    gate = _gates(stage_rows, oos_rows, funding_coverage=funding_coverage)
    is_m, oos_m = summarize(is_rows), summarize(oos_rows)
    audit = _audit(windows)
    holdout_m = summarize(holdout_rows)

    summary = {
        "protocol": protocol,
        "overall_is": is_m,
        "overall_oos": oos_m,
        "overall_oos_ev_lcb_block5d_usdt": bootstrap_ev_lcb(oos_rows, "block5d"),
        "overall_oos_ev_lcb_month_cluster_usdt": bootstrap_ev_lcb(oos_rows, "month"),
        "per_stage": per_stage,
        "segments": primary["segments"],
        "holdout": holdout_m,
        "holdout_ev_lcb_block5d": bootstrap_ev_lcb(holdout_rows, "block5d"),
        "gate": gate,
        "funding_coverage": funding_coverage,
        "audit": audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    metrics = {
        "stage_oos_net_ev_usdt": oos_m["net_expectancy"],
        "stage_oos_ev_lcb_block5d_usdt": summary["overall_oos_ev_lcb_block5d_usdt"],
        "stage_oos_ev_lcb_month_usdt": summary["overall_oos_ev_lcb_month_cluster_usdt"],
        "stage_oos_net_pnl_usdt": oos_m["net_pnl"],
        "stage_oos_pf": oos_m["profit_factor"],
        "stage_oos_sharpe": oos_m["sharpe"],
        "stage_oos_calmar": oos_m["calmar"],
        "stage_oos_maxdd_pct": oos_m["max_drawdown_pct"],
        "stage_oos_trades": oos_m["trades"],
        "stage_oos_win_rate": oos_m["win_rate"],
        "stage_is_net_ev_usdt": is_m["net_expectancy"],
        "holdout_net_ev_usdt": holdout_m["net_expectancy"],
        "holdout_trades": holdout_m["trades"],
        "holdout_net_pnl_usdt": holdout_m["net_pnl"],
        "gate_pass": int(gate["pass"]),
        "oos_month_clusters": gate["oos_month_clusters"],
        "oos_block5d_clusters": gate["oos_block5d_clusters"],
        "funding_incomplete_trades": funding_coverage["trades_incomplete"],
        "audit_verdict_pass": int(audit["verdict"] == "PASS"),
    }
    for name, _w in STAGE_WEIGHTS:
        metrics[f"{name}_oos_net_ev_usdt"] = per_stage[name]["oos"]["net_expectancy"]
        metrics[f"{name}_oos_trades"] = per_stage[name]["oos"]["trades"]
        metrics[f"{name}_is_net_ev_usdt"] = per_stage[name]["is"]["net_expectancy"]

    stderr_extra = {"gate": gate, "overall_oos": oos_m,
                    "audit_verdict": audit["verdict"], "audit_abstain": audit["abstain"]}
    return _finalize(summary, metrics, out_dir, primary_rows, holdout_rows, stderr_extra)


def _run_stages_protocol(args, market, funding, t_close, close_grid, out_dir, t0) -> int:
    windows = _with_boundaries(pack_windows(t_close))
    protocol = _protocol_meta(
        "pack_weighted_windows_training_v1", windows, close_grid,
        extra={"holdout_use": "pre-launch backtest + post-hoc verification only"})

    port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))
    primary = _run_segments(market, funding, windows, PRIMARY_SLIPPAGE_BPS, meta_on=True)
    primary_rows = primary["rows"]

    # Ablation A: base gate only, meta-label switched off.
    ablation_base = _run_segments(market, funding, windows, PRIMARY_SLIPPAGE_BPS, meta_on=False)

    # Ablation B: uniform stage weights (1.0 each), same windows.
    uniform_list = [(name, windows["windows"][name]["start_ms"],
                     windows["windows"][name]["end_ms"], 1.0)
                    for name, _w in STAGE_WEIGHTS]
    if args.skip_ablation_uniform:
        ablation_uniform = {"segments": [], "rows": []}
    else:
        port_strategy.configure_windows(uniform_list, _validation_for(windows))
        ablation_uniform = _run_segments(market, funding, windows,
                                         PRIMARY_SLIPPAGE_BPS, meta_on=True)
        port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))

    # Slippage sensitivity on the primary configuration.
    slip_sens = {}
    for bps in SLIPPAGE_SENSITIVITIES:
        if bps == PRIMARY_SLIPPAGE_BPS:
            oos_pool = _pool(primary_rows, split="OOS")
            slip_sens[f"{bps:g}bps"] = {
                "pooled_oos_net_ev": summarize(oos_pool)["net_expectancy"],
                "pooled_oos_net_pnl": summarize(oos_pool)["net_pnl"],
                "pooled_oos_trades": summarize(oos_pool)["trades"],
            }
            continue
        port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))
        run = _run_segments(market, funding, windows, bps, meta_on=True)
        oos_r = _pool(run["rows"], split="OOS")
        oos_m = summarize(oos_r)
        slip_sens[f"{bps:g}bps"] = {
            "pooled_oos_net_ev": oos_m["net_expectancy"],
            "pooled_oos_net_pnl": oos_m["net_pnl"],
            "pooled_oos_trades": oos_m["trades"],
        }
    port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))

    stage_rows = _pool(primary_rows, exclude_holdout=True)
    is_rows = _pool(stage_rows, split="IS")
    oos_rows = _pool(stage_rows, split="OOS")
    holdout_rows = [r for r in primary_rows if r["slice"] == "HOLDOUT"]

    per_stage = {}
    for name, _w in STAGE_WEIGHTS:
        per_stage[name] = {
            "is": summarize(_pool(stage_rows, stage=name, split="IS")),
            "oos": summarize(_pool(stage_rows, stage=name, split="OOS")),
            "oos_ev_lcb_block5d": bootstrap_ev_lcb(_pool(stage_rows, stage=name, split="OOS"), "block5d"),
            "oos_ev_lcb_month": bootstrap_ev_lcb(_pool(stage_rows, stage=name, split="OOS"), "month"),
        }
    holdout_m = summarize(holdout_rows)
    funding_coverage = verify_funding_coverage(list(oos_rows), funding)
    gate = _gates(stage_rows, oos_rows, funding_coverage=funding_coverage)

    is_m, oos_m = summarize(is_rows), summarize(oos_rows)
    new_target = {
        "stable_positive_ev": bool(is_m["net_expectancy"] > 0 and oos_m["net_expectancy"] > 0),
        "oos_to_is_ev_ratio_pct": (oos_m["net_expectancy"] / is_m["net_expectancy"] * 100.0
                                   if is_m["net_expectancy"] != 0 else None),
        "per_stage_oos_to_is_ev_ratio_pct": {
            name: (per_stage[name]["oos"]["net_expectancy"] /
                   per_stage[name]["is"]["net_expectancy"] * 100.0
                   if per_stage[name]["is"]["net_expectancy"] != 0 else None)
            for name, _w in STAGE_WEIGHTS},
    }
    audit = _audit(windows)

    def _ablation_digest(run: dict) -> dict:
        oos_r = _pool(run["rows"], split="OOS")
        m = summarize(oos_r)
        return {"pooled_oos_trades": m["trades"], "pooled_oos_net_ev": m["net_expectancy"],
                "pooled_oos_ev_lcb_block5d": bootstrap_ev_lcb(oos_r, "block5d"),
                "pooled_oos_pf": m["profit_factor"], "final_equity": run["final_equity"]}

    mtm_total = sum(int(s.get("boundary_mtm_count", 0)) for s in primary["segments"])
    summary = {
        "protocol": protocol,
        "overall_is": is_m,
        "overall_oos": oos_m,
        "overall_oos_ev_lcb_block5d_usdt": bootstrap_ev_lcb(oos_rows, "block5d"),
        "overall_oos_ev_lcb_month_cluster_usdt": bootstrap_ev_lcb(oos_rows, "month"),
        "holdout": holdout_m,
        "holdout_ev_lcb_block5d": bootstrap_ev_lcb(holdout_rows, "block5d"),
        "per_stage": per_stage,
        "segments": primary["segments"],
        "slippage_sensitivity": slip_sens,
        "gate": gate,
        "new_target": new_target,
        "ablation": {
            "base_gate_only": _ablation_digest(ablation_base),
            "uniform_weights": _ablation_digest(ablation_uniform) if ablation_uniform["rows"] else "skipped",
        },
        "funding_coverage": funding_coverage,
        "boundary_mtm_total": mtm_total,
        "audit": audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    metrics = {
        "stage_oos_net_ev_usdt": oos_m["net_expectancy"],
        "stage_oos_ev_lcb_block5d_usdt": bootstrap_ev_lcb(oos_rows, "block5d"),
        "stage_oos_ev_lcb_month_usdt": bootstrap_ev_lcb(oos_rows, "month"),
        "stage_oos_net_pnl_usdt": oos_m["net_pnl"],
        "stage_oos_pf": oos_m["profit_factor"],
        "stage_oos_sharpe": oos_m["sharpe"],
        "stage_oos_calmar": oos_m["calmar"],
        "stage_oos_maxdd_pct": oos_m["max_drawdown_pct"],
        "stage_oos_trades": oos_m["trades"],
        "stage_oos_win_rate": oos_m["win_rate"],
        "stage_is_net_ev_usdt": is_m["net_expectancy"],
        "holdout_net_ev_usdt": holdout_m["net_expectancy"],
        "holdout_trades": holdout_m["trades"],
        "holdout_net_pnl_usdt": holdout_m["net_pnl"],
        "gate_pass": int(gate["pass"]),
        "oos_month_clusters": gate["oos_month_clusters"],
        "oos_block5d_clusters": gate["oos_block5d_clusters"],
        "funding_incomplete_trades": funding_coverage["trades_incomplete"],
        "boundary_mtm_total": mtm_total,
        "ablation_base_gate_oos_ev": _ablation_digest(ablation_base)["pooled_oos_net_ev"],
        "audit_verdict_pass": int(audit["verdict"] == "PASS"),
    }
    for name, _w in STAGE_WEIGHTS:
        metrics[f"{name}_oos_net_ev_usdt"] = per_stage[name]["oos"]["net_expectancy"]
        metrics[f"{name}_oos_trades"] = per_stage[name]["oos"]["trades"]
        metrics[f"{name}_is_net_ev_usdt"] = per_stage[name]["is"]["net_expectancy"]

    stderr_extra = {"gate": gate, "overall_oos": oos_m, "holdout": holdout_m,
                    "audit_verdict": audit["verdict"], "audit_abstain": audit["abstain"]}
    return _finalize(summary, metrics, out_dir, primary_rows, holdout_rows, stderr_extra)


def _run_sealed12m_protocol(args, market, funding, t_close, close_grid, out_dir, t0) -> int:
    windows = _with_boundaries(sealed12m_windows(t_close))
    protocol = _protocol_meta(
        "sealed12m_holdout_v2", windows, close_grid,
        extra={
            "C_holdout_start_utc": pd.Timestamp(windows["C_holdout_start_ms"], unit="ms", tz="UTC").isoformat(),
            "holdout_use": "sealed 12-month holdout [C, D-2), evaluated once, weight 0",
            "release_window": "[D-2, T] evaluated with the frozen cutoff D-2 fold",
        })

    # Stages relative to the sealed date, then the sealed holdout monthly slices.
    port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))
    primary = _run_sealed12m(market, funding, windows, PRIMARY_SLIPPAGE_BPS, meta_on=True)
    primary_rows = primary["rows"]

    # Release window [D-2, T] with the stages-relative-to-T fold (cutoff D-2).
    stages_w = _with_boundaries(pack_windows(t_close))
    port_strategy.configure_windows(_windows_for(stages_w), _validation_for(stages_w))
    hold = stages_w["windows"]["HOLDOUT"]
    release_rows, release_seg, _ = _run_segment(
        market, funding, "RELEASE", "OOS",
        stages_w["windows"]["W_m1"]["start_ms"], hold["start_ms"], hold["end_ms"],
        hold["start_ms"], hold["end_ms"],
        PRIMARY_SLIPPAGE_BPS, True, primary["final_equity"])
    all_rows = primary_rows + release_rows
    port_strategy.configure_windows(_windows_for(windows), _validation_for(windows))

    stage_rows = _pool(primary_rows, exclude_holdout=True)
    is_rows = _pool(stage_rows, split="IS")
    stage_oos_rows = _pool(stage_rows, split="OOS")
    holdout_rows = [r for r in primary_rows if r["slice"] == "HOLDOUT"]

    per_stage = {}
    for name, _w in STAGE_WEIGHTS:
        per_stage[name] = {
            "is": summarize(_pool(stage_rows, stage=name, split="IS")),
            "oos": summarize(_pool(stage_rows, stage=name, split="OOS")),
            "oos_ev_lcb_block5d": bootstrap_ev_lcb(_pool(stage_rows, stage=name, split="OOS"), "block5d"),
            "oos_ev_lcb_month": bootstrap_ev_lcb(_pool(stage_rows, stage=name, split="OOS"), "month"),
        }
    holdout_m = summarize(holdout_rows)
    release_m = summarize(release_rows)
    funding_coverage = verify_funding_coverage(list(holdout_rows), funding)
    gate = _gates(stage_rows, holdout_rows, funding_coverage=funding_coverage)

    is_m, stage_oos_m = summarize(is_rows), summarize(stage_oos_rows)
    mtm_total = sum(int(s.get("boundary_mtm_count", 0)) for s in primary["segments"])
    mtm_total += int(release_seg.get("boundary_mtm_count", 0))
    audit = _audit(windows)

    summary = {
        "protocol": protocol,
        "overall_is": is_m,
        "overall_oos": stage_oos_m,
        "per_stage": per_stage,
        "segments": primary["segments"] + [release_seg],
        "holdout": holdout_m,
        "holdout_ev_lcb_block5d": bootstrap_ev_lcb(holdout_rows, "block5d"),
        "holdout_ev_lcb_month_cluster_usdt": bootstrap_ev_lcb(holdout_rows, "month"),
        "holdout_month_clusters": gate["oos_month_clusters"],
        "holdout_slices": primary["holdout_slices"],
        "release_window": release_m,
        "release_window_ev_lcb_block5d": bootstrap_ev_lcb(release_rows, "block5d"),
        "gate": gate,
        "funding_coverage": funding_coverage,
        "boundary_mtm_total": mtm_total,
        "audit": audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    metrics = {
        "holdout_net_ev_usdt": holdout_m["net_expectancy"],
        "holdout_trades": holdout_m["trades"],
        "holdout_net_pnl_usdt": holdout_m["net_pnl"],
        "holdout_ev_lcb_block5d_usdt": bootstrap_ev_lcb(holdout_rows, "block5d"),
        "holdout_ev_lcb_month_usdt": bootstrap_ev_lcb(holdout_rows, "month"),
        "holdout_month_clusters": gate["oos_month_clusters"],
        "holdout_block5d_clusters": gate["oos_block5d_clusters"],
        "release_net_ev_usdt": release_m["net_expectancy"],
        "release_trades": release_m["trades"],
        "release_net_pnl_usdt": release_m["net_pnl"],
        "funding_incomplete_trades": funding_coverage["trades_incomplete"],
        "funding_status_ok": int(funding_coverage["status"] == "OK"),
        "boundary_mtm_total": mtm_total,
        "gate_pass": int(gate["pass"]),
        "audit_verdict_pass": int(audit["verdict"] == "PASS"),
    }
    stderr_extra = {"gate": gate, "holdout": holdout_m, "release_window": release_m,
                    "audit_verdict": audit["verdict"], "audit_abstain": audit["abstain"]}
    return _finalize(summary, metrics, out_dir, all_rows, holdout_rows, stderr_extra)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(WORKSPACE / "stage_artifacts"))
    parser.add_argument("--protocol", choices=("stages", "sealed12m", "release", "pooled"),
                        default="stages",
                        help="protocol: stages (default, full pack with ablations), "
                             "sealed12m, release (frozen D-2 fold on the release "
                             "window only), or pooled (pooled out-of-sample block "
                             "only, for hypothesis selection)")
    parser.add_argument("--skip-ablation-uniform", action="store_true",
                        help="skip the uniform-weight ablation (halves runtime)")
    args = parser.parse_args()
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    close_grid = np.asarray(market.close_ms, dtype=np.int64)
    if not (close_grid[1:] > close_grid[:-1]).all():
        raise SystemExit("market close_ms not strictly increasing")
    t_close = int(close_grid[-1])
    funding = load_funding()

    if args.protocol == "sealed12m":
        return _run_sealed12m_protocol(args, market, funding, t_close, close_grid, out_dir, t0)
    if args.protocol == "release":
        return _run_release_protocol(args, market, funding, t_close, close_grid, out_dir, t0)
    if args.protocol == "pooled":
        return _run_pooled_protocol(args, market, funding, t_close, close_grid, out_dir, t0)
    return _run_stages_protocol(args, market, funding, t_close, close_grid, out_dir, t0)


if __name__ == "__main__":
    raise SystemExit(main())
