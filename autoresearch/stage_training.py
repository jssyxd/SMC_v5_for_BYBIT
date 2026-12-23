"""Weighted three-stage training with 50/50 IS/OOS splits and a T-2..T holdout.

Stage windows are relative to T, the latest fully closed 15m bar close time in
the Bybit data snapshot (bar-close convention, UTC):

  S1  [T-32d, T-2d)   weight 1.00   recent month, highest weight
  S2  [T-63d, T-33d)  weight 0.50
  S3  [T-430d, T-64d) weight 0.10

The holdout [T-2d, T] carries weight zero, never enters any fit, feature
selection, calibration, or threshold step, and is evaluated exactly once per
frozen candidate as the pre-launch backtest (post-hoc verification against live
execution happens separately).

Each stage splits 50/50 chronologically at its midpoint: IS = first half,
OOS = second half, with PURGE_BARS on both sides of every boundary.  A fold is
fit per segment cutoff (IS -> stage start, OOS -> stage midpoint, holdout ->
T-2d) using only labels matured before the cutoff; sample weight = stage
weight x label uniqueness.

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

PRIMARY_SLIPPAGE_BPS = 2.0
SLIPPAGE_SENSITIVITIES = (0.0, 2.0, 5.0)
MIN_OOS_TRADES = 40
PF_GATE = 1.2
MAX_DD_GATE_PCT = 20.0
SHARPE_GATE = 0.0
CALIBRATION_GAP_ABSTAIN = 0.10

STAGE_WEIGHTS = (("S1", 1.00), ("S2", 0.50), ("S3", 0.10))


def _snap_bar(ms: int) -> int:
    return int(ms // BAR_MS) * BAR_MS


def stage_windows(t_ms: int) -> dict:
    """Compute the three training stages plus the holdout, relative to T."""
    s1_start = _snap_bar(t_ms - 32 * DAY_MS)
    s1_end = _snap_bar(t_ms - 2 * DAY_MS)
    s2_start = _snap_bar(t_ms - 63 * DAY_MS)
    s2_end = _snap_bar(t_ms - 33 * DAY_MS)
    s3_start = _snap_bar(t_ms - 430 * DAY_MS)
    s3_end = _snap_bar(t_ms - 64 * DAY_MS)
    holdout_start = s1_end
    return {
        "T_close_ms": int(t_ms),
        "holdout": {"start_ms": holdout_start, "end_ms": int(t_ms), "weight": 0.0},
        "S1": {"start_ms": s1_start, "end_ms": s1_end,
               "boundary_ms": _snap_bar(s1_start + (s1_end - s1_start) // 2), "weight": 1.00},
        "S2": {"start_ms": s2_start, "end_ms": s2_end,
               "boundary_ms": _snap_bar(s2_start + (s2_end - s2_start) // 2), "weight": 0.50},
        "S3": {"start_ms": s3_start, "end_ms": s3_end,
               "boundary_ms": _snap_bar(s3_start + (s3_end - s3_start) // 2), "weight": 0.10},
    }


def _windows_for(w: dict) -> list:
    return [(name, w[name]["start_ms"], w[name]["end_ms"], w[name]["weight"])
            for name, _w in STAGE_WEIGHTS]


def _run_segments(market, funding, windows: dict, slippage_bps: float,
                  meta_on: bool) -> dict:
    """Run S3..S1 IS/OOS then the holdout, chaining equity chronologically."""
    seg_defs = []
    for name, _w in STAGE_WEIGHTS:
        st = windows[name]
        seg_defs.append((name, "IS", st["start_ms"], st["boundary_ms"], st["end_ms"]))
        seg_defs.append((name, "OOS", st["start_ms"], st["boundary_ms"], st["end_ms"]))
    hold = windows["holdout"]
    seg_defs.append(("HOLDOUT", "OOS", windows["S1"]["start_ms"],
                     hold["start_ms"], hold["end_ms"]))

    all_rows: list[dict] = []
    segments = []
    eq = INITIAL_EQUITY
    for name, split, st, bd, en in seg_defs:
        if name == "HOLDOUT":
            run_start, run_end = hold["start_ms"], hold["end_ms"]
        elif split == "IS":
            run_start, run_end = st, bd - PURGE_MS
        else:
            run_start, run_end = bd + PURGE_MS, en
        signal_fn = None
        if meta_on:
            signal_fn = port_strategy.build_signal_fn(
                market=market, slice_name=name, split=split,
                slice_start_ms=st, boundary_ms=(hold["start_ms"] if name == "HOLDOUT" else bd),
                end_ms=en, eval_start_ms=run_start, eval_end_ms=run_end,
            )
        p = port_strategy.candidate_params(slippage_bps)
        p.initial_equity = eq
        bt = simulator.SMCBacktester(market, p)
        res = bt.run(run_start, run_end, signal_fn=signal_fn, collect_signals=False)
        rows = augment_rounds(res["rounds"], name, split, funding)
        seg_m = summarize(rows, equity_start=eq)
        segments.append({
            "stage": name, "split": split, "meta_on": bool(meta_on),
            "start_ms": run_start, "end_ms": run_end,
            "purge_bars": PURGE_BARS, "equity_start": round(float(eq), 4),
            "ev_lcb_block5d": bootstrap_ev_lcb(rows, "block5d"),
            "ev_lcb_month": bootstrap_ev_lcb(rows, "month"),
            **{k: (v if math.isfinite(float(v)) else None) for k, v in seg_m.items()},
        })
        all_rows.extend(rows)
        eq = float(eq) + float(seg_m["net_pnl"])
    return {"rows": all_rows, "segments": segments, "final_equity": float(eq)}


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


def _gates(stage_rows: list[dict], oos_rows: list[dict]) -> dict:
    oos_m = summarize(oos_rows)
    per_stage_oos_ev = {}
    for name, _w in STAGE_WEIGHTS:
        r = _pool(stage_rows, stage=name, split="OOS")
        per_stage_oos_ev[name] = summarize(r)["net_expectancy"]
    checks = {
        "oos_min_trades": int(oos_m["trades"]) >= MIN_OOS_TRADES,
        "oos_ev_lcb_block5d_gt_0": bootstrap_ev_lcb(oos_rows, "block5d") > 0.0,
        "oos_pf_gt_1_2": float(oos_m["profit_factor"]) > PF_GATE,
        "oos_maxdd_le_20pct": float(oos_m["max_drawdown_pct"]) <= MAX_DD_GATE_PCT,
        "oos_sharpe_gt_0": float(oos_m["sharpe"]) > SHARPE_GATE,
        "all_stages_oos_ev_gt_0": all(float(v) > 0.0 for v in per_stage_oos_ev.values()),
    }
    return {"checks": checks, "pass": bool(all(checks.values())),
            "per_stage_oos_ev": per_stage_oos_ev}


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
                        for k, v in windows.items() if isinstance(v, dict)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(WORKSPACE / "stage_artifacts"))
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
    windows = stage_windows(t_close)
    funding = load_funding()

    protocol = {
        "name": "weighted_three_stage_training_v1",
        "T_close_ms": windows["T_close_ms"],
        "T_utc": pd.Timestamp(windows["T_close_ms"], unit="ms", tz="UTC").isoformat(),
        "symbols": list(specs.SYMBOLS),
        "timeframe": "15m",
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "bars": int(len(close_grid)),
        "stage_weights": dict(STAGE_WEIGHTS),
        "windows": {k: {kk: (pd.Timestamp(vv, unit="ms", tz="UTC").isoformat()
                            if kk.endswith("_ms") else vv)
                        for kk, vv in v.items()}
                    for k, v in windows.items() if isinstance(v, dict)},
        "primary_slippage_bps": PRIMARY_SLIPPAGE_BPS,
        "initial_equity": INITIAL_EQUITY,
        "continuous_equity": True,
        "holdout_train_access": False,
        "holdout_use": "pre-launch backtest + post-hoc verification only",
        "code_sha256": {
            "port_strategy.py": _sha256(WORKSPACE / "port_strategy.py"),
            "stage_training.py": _sha256(WORKSPACE / "stage_training.py"),
        },
    }

    port_strategy.configure_windows(_windows_for(windows))
    primary = _run_segments(market, funding, windows, PRIMARY_SLIPPAGE_BPS, meta_on=True)
    primary_rows = primary["rows"]

    # Ablation A: base gate only, meta-label switched off.
    ablation_base = _run_segments(market, funding, windows, PRIMARY_SLIPPAGE_BPS, meta_on=False)

    # Ablation B: uniform stage weights (1.0 each), same windows.
    uniform_windows = {k: dict(v) for k, v in windows.items() if isinstance(v, dict)}
    for name, _w in STAGE_WEIGHTS:
        uniform_windows[name]["weight"] = 1.0
    if args.skip_ablation_uniform:
        ablation_uniform = {"segments": [], "rows": []}
    else:
        port_strategy.configure_windows(_windows_for(uniform_windows))
        ablation_uniform = _run_segments(market, funding, windows,
                                         PRIMARY_SLIPPAGE_BPS, meta_on=True)
        port_strategy.configure_windows(_windows_for(windows))

    # Slippage sensitivity on the primary configuration.
    slip_sens = {}
    for bps in SLIPPAGE_SENSITIVITIES:
        if bps == PRIMARY_SLIPPAGE_BPS:
            slip_sens[f"{bps:g}bps"] = {
                "pooled_oos_net_ev": summarize(_pool(primary_rows, split="OOS"))["net_expectancy"],
                "pooled_oos_net_pnl": summarize(_pool(primary_rows, split="OOS"))["net_pnl"],
                "pooled_oos_trades": summarize(_pool(primary_rows, split="OOS"))["trades"],
            }
            continue
        port_strategy.configure_windows(_windows_for(windows))
        run = _run_segments(market, funding, windows, bps, meta_on=True)
        oos_r = _pool(run["rows"], split="OOS")
        oos_m = summarize(oos_r)
        slip_sens[f"{bps:g}bps"] = {
            "pooled_oos_net_ev": oos_m["net_expectancy"],
            "pooled_oos_net_pnl": oos_m["net_pnl"],
            "pooled_oos_trades": oos_m["trades"],
        }
    port_strategy.configure_windows(_windows_for(windows))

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
    gate = _gates(stage_rows, oos_rows)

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
        "audit": audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.DataFrame(primary_rows).to_csv(out_dir / "all_trades.csv", index=False)
    pd.DataFrame(holdout_rows).to_csv(out_dir / "holdout_trades.csv", index=False)

    def f(x: float, nd: int = 6) -> str:
        if x is None or not math.isfinite(float(x)):
            return "inf"
        return f"{float(x):.{nd}f}"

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
        "ablation_base_gate_oos_ev": _ablation_digest(ablation_base)["pooled_oos_net_ev"],
        "audit_verdict_pass": int(audit["verdict"] == "PASS"),
    }
    for name, _w in STAGE_WEIGHTS:
        metrics[f"{name}_oos_net_ev_usdt"] = per_stage[name]["oos"]["net_expectancy"]
        metrics[f"{name}_oos_trades"] = per_stage[name]["oos"]["trades"]
        metrics[f"{name}_is_net_ev_usdt"] = per_stage[name]["is"]["net_expectancy"]
    for k, v in metrics.items():
        if isinstance(v, bool):
            v = int(v)
        if isinstance(v, int):
            print(f"METRIC {k}={v}")
        else:
            print(f"METRIC {k}={f(v)}")
    print(f"stage_training_elapsed_sec={summary['elapsed_sec']}", file=sys.stderr)
    print(json.dumps({"gate": gate, "overall_oos": oos_m, "holdout": holdout_m,
                      "audit_verdict": audit["verdict"], "audit_abstain": audit["abstain"]},
                     indent=2, ensure_ascii=False, default=str), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
