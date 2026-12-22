#!/usr/bin/env python3
"""Two-slice SMC/ML-gate weight and leakage ablation (independent cross-check).

Protocol (UTC, half-open [start, end)):
  S1 IS [2026-10-20, 2026-11-05), OOS [2026-11-05, 2026-11-20)
  S2 IS [2026-11-20, 2026-12-05), OOS [2026-12-05, 2026-12-20)
  Training windows: W_m1 [2026-11-20,2026-12-20) w=1.0,
                    W_m2 [2026-09-20,2026-11-20) w=0.5,
                    W_1y [2025-09-20,2026-09-20) w=0.1
  H=4, purge_bars=4, causal cutoff T=OOS start; eligible iff feature close_ms
  in a window, outcome_close_ms < T - max(0,purge-H)*BAR_MS, close_ms < T - H*BAR_MS.
  Model: StandardScaler + SGDClassifier(log_loss, alpha=1e-4, max_iter=2000,
  tol=1e-4, class_weight='balanced', random_state=0), pooled symbols, window
  sample_weight; direction label; frozen SMC geometry/gate params (baseline_params).
  Variants: recency (1.0/0.5/0.1), uniform (1/1/1), steep (1.0/0.25/0.05),
            leaky_full_windows (diagnostic ONLY: no causal cutoff, recency weights).

Outputs (default: artifacts/rework/slices_ablation): summary.json,
training_ingest.csv, trades_<slice>_<variant>_<split>.csv, causality.json,
REPORT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from branches.rework_online.features import (  # noqa: E402
    _symbol_features, build_features,
)
from branches.rework_online.gate import make_gated_signal_fn  # noqa: E402
from branches.rework_online.model import build_market  # noqa: E402
from branches.rework_slices_ablation import protocol as P  # noqa: E402
from smc import causality as C  # noqa: E402
from smc import data as D  # noqa: E402
from smc import metrics, params, purge, simulator, specs  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

OUT_DEFAULT = Path(specs.ARTIFACTS_DIR) / "rework" / "slices_ablation"
GATE_THRESHOLD = 0.5
ROUND_COLUMNS = [
    "symbol", "direction", "signal_ts_ms", "entry_ts_ms", "exit_ts_ms", "entry_px",
    "qty_total", "qty_tp1", "qty_tp2", "sl", "tp1", "tp2", "sl_dist", "atr_signal",
    "score", "u", "c", "exit_policy", "tp2_fill_mode", "gross_pnl", "fees", "net_pnl",
    "r_net", "win", "outcome", "legs", "n_legs", "holding_bars", "mfe_r", "mae_r",
    "post_tp1_mfe_r", "post_tp1_mae_r", "tp1_fill_ts_ms", "params_hash", "u_max",
    "c_max", "min_score", "slice", "variant", "split", "leaky", "slippage_bps",
    "trained_cutoff_T_ms", "purged_boundary",
]
MODEL_SPEC = {
    "scaler": "StandardScaler",
    "estimator": "SGDClassifier",
    "loss": "log_loss",
    "alpha": 1e-4,
    "max_iter": 2000,
    "tol": 1e-4,
    "class_weight": "balanced",
    "random_state": 0,
    "shuffle": False,
    "label": "direction (sign of H=4 forward close return)",
    "pooled_symbols": True,
    "gate_threshold": GATE_THRESHOLD,
    "fit_order": "(feature_close_ms asc, symbol_rank asc)",
    "fit_order_sha256_format": "sha256 over C-order int64 array of [feature_close_ms, symbol_rank] "
                               "rows in exact fit order",
}


class GateVariant:
    """Minimal variant object consumed by make_gated_signal_fn."""

    def __init__(self, name: str, threshold: float = GATE_THRESHOLD):
        self.name = name
        self.threshold = float(threshold)


def metrics_with_fee(rounds: list[dict]) -> dict:
    m = metrics.round_metrics(rounds, initial_equity=P.INITIAL_EQUITY)
    m["fee_per_trade"] = float(m["fees"] / m["trades"]) if m["trades"] else 0.0
    return m


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def fit_logistic(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray):
    """StandardScaler + SGDClassifier per frozen protocol. Deterministic."""
    if not np.all(np.isfinite(X)):
        raise ValueError("non-finite training features")
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = SGDClassifier(
        loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-4,
        class_weight="balanced", random_state=0, shuffle=False,
    )
    clf.fit(Xs, y, sample_weight=sample_weight)
    return scaler, clf


def predict_plong(scaler, clf, feats: dict, lo: int, hi: int) -> dict:
    """P(long/up direction label) for every bar in [lo, hi) per symbol."""
    classes = np.asarray(clf.classes_)
    pos_col = int(np.flatnonzero(classes == 1)[0]) if np.any(classes == 1) else None
    out = {}
    for s in specs.SYMBOLS:
        X = feats[s]["X"][lo:hi]
        Xs = scaler.transform(X)
        if pos_col is None:
            p = np.full(len(X), 1.0 if (len(classes) and classes[0] == 1) else 0.0, dtype=float)
        else:
            p = clf.predict_proba(Xs)[:, pos_col]
        out[s] = p.astype(float)
    return out


def trim_split_rounds(rounds: list[dict], spec: dict, split: str):
    """Apply the boundary purge to a split's rounds (smc.purge.boundary_trim_trades)."""
    if split == "IS":
        return purge.boundary_trim_trades(
            rounds, spec["is_start_ms"], spec["is_end_ms"], "is",
            P.PRIMARY_PURGE_BARS, bar_ms=P.BAR_MS)
    return purge.boundary_trim_trades(
        rounds, spec["oos_start_ms"], spec["oos_end_ms"], "oos",
        P.PRIMARY_PURGE_BARS, bar_ms=P.BAR_MS)


def run_backtest(market, feats, scaler, clf, spec, variant, split, slip_bps):
    if split == "IS":
        start_ms, end_ms = spec["is_start_ms"], spec["is_end_ms"]
    else:
        start_ms, end_ms = spec["oos_start_ms"], spec["oos_end_ms"]
    lo, hi = market.window(start_ms, end_ms)
    plong = predict_plong(scaler, clf, feats, lo, hi)
    fn = make_gated_signal_fn(plong, lo, GateVariant(variant_name(variant)))
    p = params.baseline_params(taker_slippage_bps=float(slip_bps))
    bt = simulator.SMCBacktester(market, p, swing_cache={})
    res = bt.run(start_ms, end_ms, signal_fn=fn, collect_signals=False)
    raw = res["rounds"]
    kept, dropped = trim_split_rounds(raw, spec, split)
    leaky = variant == P.LEAKY_VARIANT
    for r in kept:
        r["slice"] = spec["name"]
        r["variant"] = variant
        r["split"] = split
        r["leaky"] = bool(leaky)
        r["slippage_bps"] = float(slip_bps)
        r["trained_cutoff_T_ms"] = int(spec["T_ms"])
        r["purged_boundary"] = True
    return {
        "rounds": kept,
        "n_rounds_raw": int(len(raw)),
        "n_rounds_used": int(len(kept)),
        "n_dropped_by_purge": int(len(dropped)),
        "metrics": metrics_with_fee(kept),
        "params_hash": p.hash(),
    }


def run_no_ml_split(market, spec: dict, split: str, slip_bps: float) -> dict:
    """No-ML baseline: frozen SMC gate only (signal_fn=None), same costs/purge."""
    if split == "IS":
        start_ms, end_ms = spec["is_start_ms"], spec["is_end_ms"]
    else:
        start_ms, end_ms = spec["oos_start_ms"], spec["oos_end_ms"]
    p = params.baseline_params(taker_slippage_bps=float(slip_bps))
    bt = simulator.SMCBacktester(market, p, swing_cache={})
    res = bt.run(start_ms, end_ms, signal_fn=None, collect_signals=True)
    raw = res["rounds"]
    kept, dropped = trim_split_rounds(raw, spec, split)
    for r in kept:
        r["slice"] = spec["name"]
        r["variant"] = P.NO_ML_VARIANT
        r["split"] = split
        r["leaky"] = False
        r["slippage_bps"] = float(slip_bps)
        r["trained_cutoff_T_ms"] = int(spec["T_ms"])
        r["purged_boundary"] = True
    signals = res["signals"]
    n_smc_candidate_signals = sum(1 for x in signals if x.get("passed"))
    return {
        "rounds": kept,
        "n_rounds_raw": int(len(raw)),
        "n_rounds_used": int(len(kept)),
        "n_dropped_by_purge": int(len(dropped)),
        "metrics": metrics_with_fee(kept),
        "params_hash": p.hash(),
        "n_smc_candidate_signals_in_sim": int(n_smc_candidate_signals),
        "n_score_signals_total_in_sim": int(len(signals)),
    }


def smc_gate_diagnostics(market, feats, spec: dict, split: str,
                         scaler, clf, variant: str) -> dict:
    """Bar-level SMC candidate counts and ML gate rejection counts for a split.

    Counts every (symbol, bar) that passes READY + frozen SMC score/u/C/belief
    filters (raw SMC candidate), then splits into ML-gate pass/reject by
    direction (long requires p>0.5, short requires p<0.5).
    """
    if split == "IS":
        start_ms, end_ms = spec["is_start_ms"], spec["is_end_ms"]
    else:
        start_ms, end_ms = spec["oos_start_ms"], spec["oos_end_ms"]
    lo, hi = market.window(start_ms, end_ms)
    plong = predict_plong(scaler, clf, feats, lo, hi)
    p = params.baseline_params()
    n_smc = n_pass = n_pass_long = n_pass_short = 0
    n_long = n_short = 0
    rej_long = rej_short = 0
    for sym in specs.SYMBOLS:
        c = market.cols[sym]
        sl = c["score_long"][lo:hi]
        ss = c["score_short"][lo:hi]
        min_sc = p.min_score_for(sym)
        d = np.where((sl >= min_sc) & (sl > ss), 1,
                     np.where((ss >= min_sc) & (ss > sl), -1, 0))
        ok = ((c["u"][lo:hi] <= p.u_max) & (c["C"][lo:hi] < p.c_max)
              & (np.maximum(c["b_bull"][lo:hi], c["b_bear"][lo:hi]) >= p.max_belief_min)
              & c["ready"][lo:hi])
        smc = (d != 0) & ok
        prob = plong[sym]
        ok_long = (d == 1) & smc
        ok_short = (d == -1) & smc
        gate_long = ok_long & (prob > GATE_THRESHOLD)
        gate_short = ok_short & (prob < GATE_THRESHOLD)
        n_smc += int(smc.sum())
        n_long += int(ok_long.sum())
        n_short += int(ok_short.sum())
        n_pass_long += int(gate_long.sum())
        n_pass_short += int(gate_short.sum())
        n_pass += int((gate_long | gate_short).sum())
        rej_long += int((ok_long & ~(prob > GATE_THRESHOLD)).sum())
        rej_short += int((ok_short & ~(prob < GATE_THRESHOLD)).sum())
    return {
        "slice": spec["name"], "split": split, "variant": variant,
        "n_smc_candidate_bars": int(n_smc),
        "n_smc_candidate_bars_long": int(n_long),
        "n_smc_candidate_bars_short": int(n_short),
        "n_ml_gate_passed_bars": int(n_pass),
        "n_ml_gate_passed_bars_long": int(n_pass_long),
        "n_ml_gate_passed_bars_short": int(n_pass_short),
        "n_ml_gate_rejected_bars": int(n_smc - n_pass),
        "n_ml_gate_rejected_bars_long": int(rej_long),
        "n_ml_gate_rejected_bars_short": int(rej_short),
        "ml_gate_reject_rate": float((n_smc - n_pass) / n_smc) if n_smc else 0.0,
        "note": "bar-level over all 4 symbols in the slice window (pre portfolio "
                "concurrency/cooldown); raw SMC rounds are the no_ml variant.",
    }


def variant_name(variant: str) -> str:
    return variant


def maturity_probe_for_ingest(ing: dict) -> dict:
    decision_ts = int(ing["decision_ts_ms"])
    ocs = ing["outcome_close_ms"]
    rec_gen = ({"decision_ts_ms": decision_ts, "outcome_close_ms": int(oc)} for oc in ocs)
    return C.label_maturity_probe(rec_gen)


def feature_mutilation_rework_features(feats: dict, symbol: str = "BTCUSDT",
                                        probes: tuple[int, ...] = (0,)) -> dict:
    """Mutate all 15m bars after each probe and check rework_online X features.

    Only feature rows at or before the probe may be used by a causal model;
    they must be unchanged. Labels are forward-looking by construction and are
    checked separately by the label-maturity probe.
    """
    df = D.load_bars(symbol, "15m")
    htf1 = D.load_higher_tf("1h")[symbol]
    htf4 = D.load_higher_tf("4h")[symbol]
    base = _symbol_features(D.compute_raw_features(df), htf1, htf4,
                            label_horizon=P.HORIZON, with_outcome=True)
    failures = []
    for p in probes:
        p = int(p)
        d2 = df.copy()
        if p + 1 < len(d2):
            cols = ["open", "high", "low", "close", "volume", "quote_volume"]
            d2.loc[p + 1:, cols] = d2.loc[p + 1:, cols].to_numpy(dtype=float) * 3.7
        alt = _symbol_features(D.compute_raw_features(d2), htf1, htf4,
                               label_horizon=P.HORIZON, with_outcome=True)
        a = base["X"][:p + 1]
        b = alt["X"][:p + 1]
        if not np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True):
            diff = np.abs(a - b)
            bad_rows = np.flatnonzero(np.any(diff > 1e-9, axis=1))
            failures.append({
                "probe": p, "n_bad_rows": int(len(bad_rows)),
                "first_bad_row": int(bad_rows[0]) if len(bad_rows) else None,
                "max_abs_diff": float(diff.max()),
            })
    return {
        "symbol": symbol,
        "feature_names": list(base["feature_names"]),
        "probes": [int(p) for p in probes],
        "baseline_matches_build_features": bool(
            np.allclose(base["X"], feats[symbol]["X"], rtol=1e-9, atol=1e-9)),
        "failures": failures,
        "n_failures": len(failures),
        "pass": not failures,
    }


def collect_trade_causality(results_by_variant: dict, specs_by_slice: dict) -> dict:
    out = {}
    all_pass = True
    for variant, slices in results_by_variant.items():
        out[variant] = {}
        for sname, splits in slices.items():
            sp = specs_by_slice[sname]
            out[variant][sname] = {}
            for split, payload in splits.items():
                rounds = payload["rounds_primary"]
                boundary = sp["boundary_ms"]
                ck = C.check_trade_causality(
                    rounds, split=split, boundary_ms=boundary,
                    purge_bars=P.PRIMARY_PURGE_BARS, bar_ms=P.BAR_MS)
                out[variant][sname][split] = {
                    **ck,
                    "n_rounds_full_window": payload["n_rounds_raw"],
                    "n_rounds_trimmed": payload["n_rounds_used"],
                    "n_dropped_by_purge": payload["n_dropped_by_purge"],
                    "boundary_ms": int(boundary),
                }
                all_pass = all_pass and bool(ck["pass"])
    return {"variants": out, "pass": bool(all_pass)}


def write_report(out_dir: Path, summary: dict):
    L = []
    pr = summary["protocol"]
    L.append("# Two-slice SMC/ML-gate weight & leakage ablation")
    L.append("")
    L.append(f"Artifacts: `{out_dir}`")
    L.append("")
    L.append("## Protocol (frozen)")
    L.append("")
    L.append(f"- Data: Bybit 15m, symbols {', '.join(specs.SYMBOLS)}; bar_ms={pr['bar_ms']}.")
    for name, sp in summary["slices"].items():
        L.append(f"- {name}: IS `{sp['is_window_utc'][0]}` .. `{sp['is_window_utc'][1]}` (excl), "
                 f"OOS `{sp['oos_window_utc'][0]}` .. `{sp['oos_window_utc'][1]}` (excl); "
                 f"T=OOS start={sp['T_ms']} ms; label_cutoff={sp['label_cutoff_ms']} ms.")
    L.append(f"- Training windows: W_m1 [2026-11-20, 2026-12-20) w=1.0, "
             f"W_m2 [2026-09-20, 2026-11-20) w=0.5, W_1y [2025-09-20, 2026-09-20) w=0.1 "
             f"(same windows for S1 and S2).")
    L.append(f"- Causal admissions: feature close_ms in a window AND direction-label "
             f"outcome_close_ms < label_cutoff_ms AND close_ms < T - H*BAR_MS "
             f"(H={pr['horizon']}, purge_bars={pr['purge_bars']}).")
    L.append("- Model: StandardScaler + SGDClassifier(loss='log_loss', alpha=1e-4, "
             "max_iter=2000, tol=1e-4, class_weight='balanced', random_state=0, "
             "shuffle=False), pooled symbols, sample_weight = window weight, direction label.")
    L.append("- Canonical fit order: pooled rows sorted by `(feature_close_ms asc, "
             "symbol_rank asc)`; `fit_order_sha256` hashes the C-order int64 "
             "`[feature_close_ms, symbol_rank]` matrix in exact fit order. This removes "
             "symbol-major vs window-major ordering sensitivity.")
    L.append("- Gate: threshold 0.5, same `make_gated_signal_fn` semantics as core "
             "(long p>0.5, short p<0.5, frozen SMC filters + `params.baseline_params()` "
             "geometry/gate values).")
    L.append("- Costs: maker 2.0 bps / taker 5.5 bps per leg, slippage 0 bps primary "
             "+ 2/5 bps taker slippage sensitivity; initial_equity=100000.")
    L.append(f"- Boundary purge ({P.PRIMARY_PURGE_BARS} bars): IS trades exit <= boundary - purge, "
             f"OOS trades enter >= boundary + purge (`smc.purge.boundary_trim_trades`).")
    L.append("- `leaky_full_windows` is a **LEAKY diagnostic only** (ignores the causal cutoff "
             "and fits on all rows in the literal three windows, including rows after OOS start); "
             "it is NOT an accepted variant.")
    L.append("- `no_ml` baseline: frozen SMC params/geometry only (`signal_fn=None`, same costs, "
             "slippage and boundary purge); no model is trained.")
    L.append("")
    L.append("## Exact commands")
    L.append("```bash")
    L.append("cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/slice-ablation")
    L.append("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\")
    L.append("  python3 -m unittest branches.rework_slices_ablation.test_ablation -v")
    L.append("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\")
    L.append(f"  python3 branches/rework_slices_ablation/run_ablation.py --out {out_dir}")
    L.append("```")
    L.append("")
    L.append("## Training ingest counts")
    L.append("")
    L.append("| slice | variant | leaky | n_ingested | pos_rate | max_outcome-T (bars) | n_outcome after cutoff |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for row in summary["training_summary"]["totals"]:
        L.append(f"| {row['slice']} | {row['variant']} | {row['leaky']} | {row['n_ingested']} | "
                 f"{row['pos_rate']:.4f} | {row['max_lead_bars']:.2f} | "
                 f"{row['n_outcome_on_or_after_cutoff']} |")
    L.append("")
    L.append("## Model fit order (canonical, `shuffle=False`)")
    L.append("")
    L.append("| slice | variant | n_ingested | n_iter | fit_order_sha256 | coef_sha256 |")
    L.append("|---|---|---:|---:|---|---|")
    for key, mf in summary["model_fits"].items():
        L.append(f"| {key.split('_')[0]} | {key.split('_', 1)[1]} | {mf['n_ingested']} | "
                 f"{mf['n_iter']} | `{mf['fit_order_sha256']}` | `{mf['coef_sha256']}` |")
    L.append("")
    L.append("## Raw SMC candidates and ML gate rejections")
    L.append("")
    L.append("| slice | split | no_ml raw rounds | no_ml used rounds | variant | "
             "SMC candidate bars | gate passed bars | gate rejected bars (long/short) |")
    L.append("|---|---|---:|---:|---|---:|---:|---|")
    for sname in summary["slices"]:
        for split in ("IS", "OOS"):
            nm = summary["variants"][P.NO_ML_VARIANT][sname][split]["raw_smc_candidate_rounds"]
            for variant in P.TRAINED_VARIANTS:
                gd = summary["variants"][variant][sname][split].get("ml_gate_diagnostics", {})
                if not gd:
                    continue
                L.append(
                    f"| {sname} | {split} | {nm['n_rounds_raw']} | {nm['n_rounds_used']} | "
                    f"{variant} | {gd['n_smc_candidate_bars']} | "
                    f"{gd['n_ml_gate_passed_bars']} | {gd['n_ml_gate_rejected_bars']} "
                    f"({gd['n_ml_gate_rejected_bars_long']}/{gd['n_ml_gate_rejected_bars_short']}) |")
    L.append("")
    L.append("## Per-slice / per-split metrics (slippage 0 bps)")
    L.append("")
    for sname in summary["slices"]:
        for split in ("IS", "OOS"):
            L.append(f"### {sname} {split}")
            L.append("")
            L.append("| variant | trades | wins | win_rate | gross_pnl | fees | net_pnl | "
                     "net_exp | net_exp_wilson_lb | PF | maxDD% | return% | fee/trade |")
            L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for variant in P.VARIANTS:
                m = summary["variants"][variant][sname][split]["metrics"]
                tag = "**LEAKY** " if variant == P.LEAKY_VARIANT else ""
                L.append(
                    f"| {tag}{variant} | {m['trades']} | {m['wins']} | {m['win_rate']:.4f} | "
                    f"{m['gross_pnl']:.2f} | {m['fees']:.2f} | {m['net_pnl']:.2f} | "
                    f"{m['net_expectancy']:.2f} | {m['net_expectancy_wilson_lb']:.2f} | "
                    f"{m['profit_factor'] if m['profit_factor'] is not None else 'inf'} | "
                    f"{m['max_drawdown_pct']:.2f} | {m['total_return_pct']:.2f} | "
                    f"{m['fee_per_trade']:.2f} |"
                )
            L.append("")
    L.append("## Leaky lookahead delta vs causal recency")
    L.append("")
    L.append("| slice | split | delta trades | delta net_pnl | delta net_exp | "
             "delta net_exp_wilson_lb | delta win_rate | delta return% |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sname in summary["slices"]:
        for split in ("IS", "OOS"):
            d = summary["variants"][P.LEAKY_VARIANT]["vs_causal_recency"][sname][split]
            L.append(f"| {sname} | {split} | {d['delta_trades']} | {d['delta_net_pnl']:.2f} | "
                     f"{d['delta_net_expectancy']:.2f} | "
                     f"{d['delta_net_expectancy_wilson_lb']:.2f} | "
                     f"{d['delta_win_rate']:.4f} | {d['delta_total_return_pct']:.2f} |")
    L.append("")
    L.append("## Slippage sensitivity (net_pnl / net_exp / return%)")
    L.append("")
    L.append("| slice | split | variant | 0 bps | 2 bps | 5 bps |")
    L.append("|---|---|---|---|---|---|")
    for sname in summary["slices"]:
        for split in ("IS", "OOS"):
            for variant in P.VARIANTS:
                ss = summary["variants"][variant][sname][split]["slippage_sensitivity"]
                cells = []
                for key in ("0.0_bps", "2.0_bps", "5.0_bps"):
                    m = ss[key]
                    cells.append(f"{m['net_pnl']:.0f} / {m['net_expectancy']:.2f} / "
                                 f"{m['total_return_pct']:.2f}")
                tag = "**LEAKY** " if variant == P.LEAKY_VARIANT else ""
                L.append(f"| {sname} | {split} | {tag}{variant} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## Chained compounding (slippage 0 bps)")
    L.append("")
    L.append("| variant | chain | start equity | end equity | return% |")
    L.append("|---|---|---:|---:|---:|")
    for variant in P.VARIANTS:
        for chain_name, cr in summary["chained_returns"][variant].items():
            L.append(f"| {variant} | {chain_name} | {cr['start_equity']:.0f} | "
                     f"{cr['end_equity']:.2f} | {cr['return_pct']:.2f} |")
    L.append("")
    L.append("## Causality checks")
    L.append("")
    lm = summary["causality"]["label_maturity_probe"]
    L.append("| probe | n | n_failures | max_lead_bars | pass | note |")
    L.append("|---|---:|---:|---:|---|---|")
    for key, p in lm.items():
        note = "LEAKY diagnostic (expected fail)" if p.get("expected_fail") else "causal"
        L.append(f"| {key} | {p['n']} | {p['n_failures']} | {p['max_lead_bars']:.3f} | "
                 f"{p['pass']} | {note} |")
    L.append("")
    st = summary["causality"]["maturity_mutation_selftest"]
    L.append(f"- `maturity_mutation_selftest`: pass={st['pass']} "
             f"(leaky_detected={st['leaky_detected']}, correct_passes={st['correct_passes']}).")
    fc = summary["causality"]["feature_causality_smc"]
    L.append(f"- `smc.causality.check_feature_causality`: pass={fc['pass']} "
             f"(probes={fc['probes']}, n_failures={len(fc.get('failures', []))}).")
    fm = summary["causality"]["feature_future_mutilation_rework"]
    L.append(f"- rework_online feature future-mutilation: pass={fm['pass']} "
             f"(probes={fm['probes']}, n_failures={fm['n_failures']}).")
    tc = summary["causality"]["trade_causality"]
    L.append(f"- `check_trade_causality` with boundary purge (4 bars): pass={tc['pass']}.")
    L.append(f"- **overall causality pass (excluding known-leaky diagnostic): "
             f"{summary['causality']['pass']}**.")
    L.append("")
    L.append("## Artifacts")
    L.append("")
    for name in summary["artifacts"]["files"]:
        L.append(f"- `{name}`")
    L.append("")
    L.append("## Limitations / notes")
    L.append("")
    for note in summary.get("notes", []):
        L.append(f"- {note}")
    L.append("")
    (out_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(OUT_DEFAULT))
    ap.add_argument("--skip-causality", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("loading features and market ...", flush=True)
    feats = build_features(use_cache=True, label_horizon=P.HORIZON, with_outcome=True)
    market = build_market(use_cache=True)
    # feature layout consistency across symbols
    names0 = feats[specs.SYMBOLS[0]]["feature_names"]
    for s in specs.SYMBOLS:
        if feats[s]["feature_names"] != names0:
            raise ValueError(f"feature names mismatch for {s}")
    print(f"features ready in {time.time() - t0:.1f}s; n_features={len(names0)}", flush=True)

    specs_by_slice = {name: P.slice_spec(name) for name in ("S1", "S2")}

    # ---- training ingestion (all slices, all trained variants) -------------
    ingestions = {}
    ingest_rows = []
    totals_rows = []
    for sname in ("S1", "S2"):
        sp = specs_by_slice[sname]
        for variant in P.TRAINED_VARIANTS:
            ing = P.build_ingest(feats, sp, variant)
            ingestions[(sname, variant)] = ing
            ingest_rows.extend(ing["meta_rows"])
            n_oc_cut = sum(int(r["n_outcome_on_or_after_cutoff"]) for r in ing["meta_rows"])
            max_lead_ms = ing["max_lead_ms"]
            totals_rows.append({
                "slice": sname, "variant": variant, "leaky": not ing["causal"],
                "T_ms": int(sp["T_ms"]), "label_cutoff_ms": int(sp["label_cutoff_ms"]),
                "n_ingested": ing["n_ingested"],
                "pos_rate": ing["pos_rate"],
                "max_lead_ms": max_lead_ms,
                "max_lead_bars": (max_lead_ms / P.BAR_MS) if max_lead_ms is not None else None,
                "n_outcome_on_or_after_cutoff": n_oc_cut,
                "n_feature_close_on_or_after_T": sum(
                    int(r["n_feature_close_on_or_after_T"]) for r in ing["meta_rows"]),
            })
    training_df = pd.DataFrame(ingest_rows)
    training_df.to_csv(out_dir / "training_ingest.csv", index=False)
    training_summary = {
        "totals": totals_rows,
        "by_window_symbol_rows": int(len(ingest_rows)),
        "fit_order_sha256": {
            f"{s}_{v}": ingestions[(s, v)]["fit_order_sha256"]
            for s in ("S1", "S2") for v in P.TRAINED_VARIANTS
        },
        "fit_order_key": "(feature_close_ms asc, symbol_rank asc)",
        "fit_order_sha256_format": MODEL_SPEC["fit_order_sha256_format"],
    }
    print("training ingest built:", {(r["slice"], r["variant"]): r["n_ingested"]
                                    for r in totals_rows}, flush=True)

    # ---- fit + backtest ----------------------------------------------------
    results = {}       # variant -> slice -> split -> payload (with rounds)
    summary_variants = {v: {} for v in P.VARIANTS}
    model_fits = {}
    gate_diagnostics = {}
    for sname in ("S1", "S2"):
        sp = specs_by_slice[sname]
        for variant in P.TRAINED_VARIANTS:
            ing = ingestions[(sname, variant)]
            if ing["n_ingested"] == 0:
                raise RuntimeError(f"empty training set for {sname}/{variant}")
            tf0 = time.time()
            scaler, clf = fit_logistic(ing["X"], ing["y"], ing["sample_weight"])
            fit_sec = time.time() - tf0
            model_fits[f"{sname}_{variant}"] = {
                "n_ingested": ing["n_ingested"],
                "n_features": int(ing["X"].shape[1]),
                "classes": [int(c) for c in clf.classes_],
                "n_iter": int(np.max(clf.n_iter_)),
                "fit_sec": round(fit_sec, 2),
                "pos_rate": ing["pos_rate"],
                "leaky": variant == P.LEAKY_VARIANT,
                "shuffle": False,
                "fit_order_key": ing["fit_order_key"],
                "fit_order_sha256": ing["fit_order_sha256"],
                "coef_l2": float(np.linalg.norm(clf.coef_)),
                "coef_sha256": hashlib.sha256(
                    np.asarray(clf.coef_, dtype=np.float64).tobytes()).hexdigest(),
            }
            results[variant] = results.get(variant, {})
            summary_variants[variant].setdefault(sname, {})
            for split in ("IS", "OOS"):
                gate_diagnostics.setdefault(sname, {}).setdefault(split, {})[variant] = (
                    smc_gate_diagnostics(market, feats, sp, split, scaler, clf, variant))
                slip_metrics = {}
                payload_primary = None
                for slip in P.SLIPPAGE_BPS:
                    rb = run_backtest(market, feats, scaler, clf, sp, variant, split, slip)
                    key = f"{float(slip):.1f}_bps"
                    slip_metrics[key] = rb["metrics"]
                    if slip == 0.0:
                        payload_primary = rb
                # recompute causality metadata on primary rounds
                payload = {
                    "rounds_primary": payload_primary["rounds"],
                    "n_rounds_raw": payload_primary["n_rounds_raw"],
                    "n_rounds_used": payload_primary["n_rounds_used"],
                    "n_dropped_by_purge": payload_primary["n_dropped_by_purge"],
                }
                results[variant][sname] = results[variant].get(sname, {})
                results[variant][sname][split] = payload
                summary_variants[variant][sname][split] = {
                    "metrics": payload_primary["metrics"],
                    "slippage_sensitivity": slip_metrics,
                    "n_rounds_raw": payload_primary["n_rounds_raw"],
                    "n_rounds_used": payload_primary["n_rounds_used"],
                    "n_dropped_by_purge": payload_primary["n_dropped_by_purge"],
                    "params_hash_slippage0": payload_primary["params_hash"],
                    "ml_gate_diagnostics": gate_diagnostics[sname][split][variant],
                }
                # write per-slice/variant/split trade CSV at primary slippage
                csv_name = f"trades_{sname}_{variant}_{split}.csv"
                if payload_primary["rounds"]:
                    pd.DataFrame(payload_primary["rounds"]).to_csv(
                        out_dir / csv_name, index=False)
                else:
                    pd.DataFrame(columns=ROUND_COLUMNS).to_csv(
                        out_dir / csv_name, index=False)
                print(f"{sname} {variant:22s} {split:3s} n_raw={payload_primary['n_rounds_raw']} "
                      f"n_used={payload_primary['n_rounds_used']} "
                      f"wr={payload_primary['metrics']['win_rate']:.3f} "
                      f"net_ev={payload_primary['metrics']['net_expectancy']:.2f} "
                      f"lcb={payload_primary['metrics']['net_expectancy_wilson_lb']:.2f}",
                      flush=True)

    # ---- no-ML baseline (frozen SMC gate only) ----------------------------
    no_ml_diag = {}
    for sname in ("S1", "S2"):
        sp = specs_by_slice[sname]
        variant = P.NO_ML_VARIANT
        results[variant] = results.get(variant, {})
        results[variant].setdefault(sname, {})
        summary_variants[variant].setdefault(sname, {})
        for split in ("IS", "OOS"):
            slip_metrics = {}
            payload_primary = None
            raw_candidate_rounds = None
            for slip in P.SLIPPAGE_BPS:
                rb = run_no_ml_split(market, sp, split, slip)
                key = f"{float(slip):.1f}_bps"
                slip_metrics[key] = rb["metrics"]
                if slip == 0.0:
                    payload_primary = rb
                    raw_candidate_rounds = {
                        "n_rounds_raw": rb["n_rounds_raw"],
                        "n_rounds_used": rb["n_rounds_used"],
                        "n_dropped_by_purge": rb["n_dropped_by_purge"],
                        "n_smc_candidate_signals_in_sim": rb["n_smc_candidate_signals_in_sim"],
                        "n_score_signals_total_in_sim": rb["n_score_signals_total_in_sim"],
                    }
            payload = {
                "rounds_primary": payload_primary["rounds"],
                "n_rounds_raw": payload_primary["n_rounds_raw"],
                "n_rounds_used": payload_primary["n_rounds_used"],
                "n_dropped_by_purge": payload_primary["n_dropped_by_purge"],
            }
            results[variant][sname][split] = payload
            no_ml_diag.setdefault(sname, {})[split] = raw_candidate_rounds
            summary_variants[variant][sname][split] = {
                "metrics": payload_primary["metrics"],
                "slippage_sensitivity": slip_metrics,
                "n_rounds_raw": payload_primary["n_rounds_raw"],
                "n_rounds_used": payload_primary["n_rounds_used"],
                "n_dropped_by_purge": payload_primary["n_dropped_by_purge"],
                "params_hash_slippage0": payload_primary["params_hash"],
                "raw_smc_candidate_rounds": raw_candidate_rounds,
            }
            csv_name = f"trades_{sname}_{variant}_{split}.csv"
            if payload_primary["rounds"]:
                pd.DataFrame(payload_primary["rounds"]).to_csv(
                    out_dir / csv_name, index=False)
            else:
                pd.DataFrame(columns=ROUND_COLUMNS).to_csv(
                    out_dir / csv_name, index=False)
            print(f"{sname} {variant:22s} {split:3s} n_raw={payload_primary['n_rounds_raw']} "
                  f"n_used={payload_primary['n_rounds_used']} "
                  f"wr={payload_primary['metrics']['win_rate']:.3f} "
                  f"net_ev={payload_primary['metrics']['net_expectancy']:.2f} "
                  f"lcb={payload_primary['metrics']['net_expectancy_wilson_lb']:.2f}",
                  flush=True)

    # ---- leaky vs causal recency delta ------------------------------------
    leaky_delta = {}
    for sname in ("S1", "S2"):
        leaky_delta[sname] = {}
        for split in ("IS", "OOS"):
            rec = summary_variants["recency"][sname][split]["metrics"]
            lk = summary_variants[P.LEAKY_VARIANT][sname][split]["metrics"]
            leaky_delta[sname][split] = {
                "delta_trades": int(lk["trades"] - rec["trades"]),
                "delta_net_pnl": float(lk["net_pnl"] - rec["net_pnl"]),
                "delta_net_expectancy": float(lk["net_expectancy"] - rec["net_expectancy"]),
                "delta_net_expectancy_wilson_lb": float(
                    lk["net_expectancy_wilson_lb"] - rec["net_expectancy_wilson_lb"]),
                "delta_win_rate": float(lk["win_rate"] - rec["win_rate"]),
                "delta_total_return_pct": float(
                    lk["total_return_pct"] - rec["total_return_pct"]),
                "recency": rec,
                "leaky": lk,
                "note": "leaky minus causal recency; leaky is diagnostic only, not accepted",
            }
    summary_variants[P.LEAKY_VARIANT]["vs_causal_recency"] = leaky_delta

    # ---- chained compounding ---------------------------------------------
    chained = {}
    for variant in P.VARIANTS:
        s1_oos = summary_variants[variant]["S1"]["OOS"]["metrics"]
        s2_oos = summary_variants[variant]["S2"]["OOS"]["metrics"]
        s1_is = summary_variants[variant]["S1"]["IS"]["metrics"]
        s2_is = summary_variants[variant]["S2"]["IS"]["metrics"]

        def chain(seq):
            eq = P.INITIAL_EQUITY
            for m in seq:
                eq *= (1.0 + m["total_return_pct"] / 100.0)
            return {"start_equity": P.INITIAL_EQUITY, "end_equity": float(eq),
                    "return_pct": float((eq / P.INITIAL_EQUITY - 1.0) * 100.0)}

        chained[variant] = {
            "OOS_S1_then_S2": chain([s1_oos, s2_oos]),
            "IS_then_OOS_S1": chain([s1_is, s1_oos]),
            "IS_then_OOS_S2": chain([s2_is, s2_oos]),
            "IS_OOS_sequence_S1_then_IS_OOS_S2": chain([s1_is, s1_oos, s2_is, s2_oos]),
        }

    # ---- causality checks -------------------------------------------------
    causality = {}
    if not args.skip_causality:
        print("running causality checks ...", flush=True)
        lm = {}
        for sname in ("S1", "S2"):
            # causal variants share the same admitted rows; probe every slice once
            ing_c = ingestions[(sname, "recency")]
            probe = maturity_probe_for_ingest(ing_c)
            probe["expected_fail"] = False
            probe["variants_sharing_mask"] = list(P.CAUSAL_VARIANTS)
            probe["decision_ts_ms"] = int(ing_c["decision_ts_ms"])
            lm[f"{sname}_causal"] = probe
            ing_l = ingestions[(sname, P.LEAKY_VARIANT)]
            probe_l = maturity_probe_for_ingest(ing_l)
            probe_l["expected_fail"] = True
            probe_l["decision_ts_ms"] = int(ing_l["decision_ts_ms"])
            probe_l["note"] = "LEAKY diagnostic: rows ingested after OOS start are expected to fail"
            lm[f"{sname}_{P.LEAKY_VARIANT}_EXPECTED_FAIL"] = probe_l
        causality["label_maturity_probe"] = lm
        causality["maturity_mutation_selftest"] = C.maturity_mutation_selftest()
        causality["feature_causality_smc"] = C.check_feature_causality("BTCUSDT", n_probe=4)
        # deterministic probe bar indices inside/near the evaluated slices
        df_btc = D.load_bars("BTCUSDT", "15m")
        cs = (df_btc["timestamp"].to_numpy(dtype=np.int64) + P.BAR_MS)
        probes = tuple(int(np.searchsorted(cs, P.utc_ms(ts), side="left")) for ts in (
            "2026-10-25T00:00:00Z", "2026-11-25T00:00:00Z", "2026-12-10T00:00:00Z"))
        causality["feature_future_mutilation_rework"] = feature_mutilation_rework_features(
            feats, "BTCUSDT", probes)
        tc = collect_trade_causality(results, specs_by_slice)
        causality["trade_causality"] = tc

        causal_lm_ok = all(lm[f"{s}_causal"]["pass"]
                           and lm[f"{s}_causal"]["n_failures"] == 0
                           and lm[f"{s}_causal"]["max_lead_ms"] <= 0
                           for s in ("S1", "S2"))
        leaky_lm_caught = all(
            (not lm[f"{s}_{P.LEAKY_VARIANT}_EXPECTED_FAIL"]["pass"])
            and lm[f"{s}_{P.LEAKY_VARIANT}_EXPECTED_FAIL"]["n_failures"] > 0
            and lm[f"{s}_{P.LEAKY_VARIANT}_EXPECTED_FAIL"]["max_lead_ms"] > 0
            for s in ("S1", "S2"))
        causality["pass"] = bool(
            causal_lm_ok
            and causality["maturity_mutation_selftest"]["pass"]
            and causality["feature_causality_smc"]["pass"]
            and causality["feature_future_mutilation_rework"]["pass"]
            and causality["trade_causality"]["pass"]
            and leaky_lm_caught
        )
        causality["causal_components"] = {
            "label_maturity_probe_causal_pass": bool(causal_lm_ok),
            "maturity_mutation_selftest_pass": bool(causality["maturity_mutation_selftest"]["pass"]),
            "feature_causality_smc_pass": bool(causality["feature_causality_smc"]["pass"]),
            "feature_future_mutilation_rework_pass": bool(
                causality["feature_future_mutilation_rework"]["pass"]),
            "trade_causality_pass": bool(tc["pass"]),
            "leaky_probe_caught_as_expected": bool(leaky_lm_caught),
        }
        (out_dir / "causality.json").write_text(
            json.dumps(json_safe(causality), indent=2), encoding="utf-8")
    else:
        causality = {"skipped": True, "pass": None}

    # ---- assemble summary -------------------------------------------------
    artifact_files = sorted([
        "summary.json", "training_ingest.csv", "causality.json", "REPORT.md",
    ] + [f"trades_{s}_{v}_{sp}.csv" for s in ("S1", "S2") for v in P.VARIANTS
         for sp in ("IS", "OOS")])
    summary = {
        "protocol": {
            "bar_ms": P.BAR_MS,
            "horizon": P.HORIZON,
            "purge_bars": P.PRIMARY_PURGE_BARS,
            "symbols": list(specs.SYMBOLS),
            "initial_equity": P.INITIAL_EQUITY,
            "fees": {"maker_bps": P.MAKER_FEE_RATE * 1e4,
                     "taker_bps": P.TAKER_FEE_RATE * 1e4},
            "slippage_bps": list(P.SLIPPAGE_BPS),
            "window_weights": P.WINDOW_WEIGHTS,
            "windows_utc": {name: [a, b] for name, a, b in P.WINDOWS},
            "model": MODEL_SPEC,
            "gate_semantics": "make_gated_signal_fn threshold=0.5; long p>0.5, "
                              "short p<0.5; frozen SMC filters; params.baseline_params()",
            "no_ml_baseline": {
                "name": P.NO_ML_VARIANT,
                "definition": "frozen SMC params/geometry only (signal_fn=None); same "
                              "costs, slippage sensitivity and boundary purge as ML variants",
            },
            "fit_order": {
                "key": "(feature_close_ms asc, symbol_rank asc)",
                "shuffle": False,
                "sha256_format": MODEL_SPEC["fit_order_sha256_format"],
                "sha256_by_slice_variant": {
                    f"{s}_{v}": ingestions[(s, v)]["fit_order_sha256"]
                    for s in ("S1", "S2") for v in P.TRAINED_VARIANTS
                },
            },
            "leaky_variant": {
                "name": P.LEAKY_VARIANT, "diagnostic_only": True, "accepted": False,
                "definition": "ignore causal cutoff; fit on all valid-label rows in the "
                              "literal three full windows (includes rows after OOS start); "
                              "recency weights 1.0/0.5/0.1",
            },
            "boundary_purge": "IS exit <= boundary - 4*bar_ms; OOS entry >= boundary + 4*bar_ms "
                              "(smc.purge.boundary_trim_trades applied to reported trades "
                              "and trade-causality checks)",
            "runtime_sec": None,
        },
        "slices": specs_by_slice,
        "training_summary": training_summary,
        "model_fits": model_fits,
        "gate_diagnostics": gate_diagnostics,
        "raw_smc_candidate_rounds": no_ml_diag,
        "variants": summary_variants,
        "chained_returns": chained,
        "causality": causality,
        "artifacts": {"dir": str(out_dir), "files": artifact_files},
        "notes": [
            "S1 and S2 use the same fixed training windows; causal truncation at T means "
            "S1 causal training has only W_1y (full) + W_m2 head, while S2 causal training "
            "has W_1y + W_m2 + W_m1 head.",
            "IS metrics are evaluated with the model trained up to its own OOS-start cutoff T; "
            "for S1 the IS window precedes T so IS labels are inside the causal training set "
            "(in-sample-like), while S2 IS [2026-11-20,2026-12-05) also precedes T.",
            "Reported trades are purged at the IS/OOS boundary (4 bars) via "
            "smc.purge.boundary_trim_trades; raw window counts and dropped counts are in summary.json.",
            "leaky_full_windows is a lookahead-bias diagnostic only; its metrics must never "
            "be used as an accepted result.",
            "Chained OOS_S1_then_S2 compounds S1 OOS return then S2 OOS return "
            "multiplicatively; the S2 IS period between them is not traded, and each "
            "slice backtest is sized from initial_equity=100000 rather than rescaling the "
            "second slice by the first slice's ending equity.",
            "Slippage sensitivity uses StrategyParams.taker_slippage_bps (taker/market exits "
            "only; maker entries/TP fills unchanged); funding is not modelled.",
            "Pooled training rows are canonically sorted by (feature_close_ms asc, "
            "symbol_rank asc) and SGDClassifier uses shuffle=False, so coefficients no longer "
            "depend on symbol-major vs window-major construction order; fit_order_sha256 and "
            "coef_sha256 are recorded per slice/variant.",
            "ML gate rejection counts are bar-level over all four symbols in each slice "
            "window (before portfolio concurrency/cooldown); raw SMC candidate rounds are the "
            "no_ml baseline rounds (raw and boundary-purged).",
        ],
    }
    summary["protocol"]["runtime_sec"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    write_report(out_dir, summary)
    print(f"done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    print(f"causality_pass={summary['causality'].get('pass')}", flush=True)


if __name__ == "__main__":
    main()
