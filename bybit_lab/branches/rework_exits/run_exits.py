#!/usr/bin/env python3
"""Rework exits: single-source spec + purged monthly WF exit hypothesis tests.

Variants (see branches/rework_exits/frozen_spec.json):
  a_v5A_limit_30_70_noBE  v5 TP1 30% / TP2 70% limit, TP1 fallback, no BE
  b_v4_50_BE              v4 TP1 50% + breakeven after TP1, rest TP2
  c_tp1_100_single        TP1 100% single target
  d_v5A_tp2_market        v5 A with TP2 taker/market fills

Primary evidence: 12 representative months evenly spaced across 2022-01..2026-10,
  IS = H1 [month_start, mid - 4 bars] (purged), OOS = H2 [mid, next month_start].
  u_max/c_max/min_score grid selected on purged IS only; OOS frozen.
Secondary evidence: full 58 months under the same purged windows with gate params
  frozen from artifacts/baseline_monthly (inherited, not variant-specific).

Writes artifacts/rework/exits/{summary.json,variant_summary.json,is_trades.csv,
oos_trades.csv,all_trades.csv,legs.csv,variant_all_trades.csv,frozen_spec.json,
min_order_analysis.json,causality.json,REPORT.md,...}.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smc import causality, data, metrics, params, rolling, simulator, specs  # noqa: E402
import constraint_analysis  # noqa: E402
import sim as rework_sim  # noqa: E402
import spec as rework_spec  # noqa: E402

BRANCH_DIR = Path(__file__).resolve().parent
ART = specs.ARTIFACTS_DIR / "rework" / "exits"
BASELINE_SEL = specs.ARTIFACTS_DIR / "baseline_monthly" / "selected_params_by_block.json"
BASELINE_SUMMARY = specs.ARTIFACTS_DIR / "baseline_monthly" / "summary.json"

SPEC = rework_spec.load_spec()
VARIANTS = rework_spec.variants(SPEC)
VARIANT_NAMES = list(VARIANTS.keys())
PURGE_BARS = int(SPEC["protocol"]["purge_bars"])
MIN_TRADES_SELECT = 20
MIN_IS_EVIDENCE = int(SPEC["protocol"]["evidence_thresholds"]["min_is_trades"])
MIN_OOS_EVIDENCE = int(SPEC["protocol"]["evidence_thresholds"]["min_oos_trades"])
WIN_THRESHOLD_LEGACY = float(SPEC["protocol"]["win_threshold_legacy_for_audit_compat"])
REP_N = 12

W: dict = {}


def _init_worker():
    frames = data.load_all_features(use_cache=True)
    W["market"] = simulator.MarketData.from_frames(frames)
    W["swing"] = {}


def is_window(block) -> tuple[int, int]:
    s, e = block.is_windows[0]
    return int(s), int(e - PURGE_BARS * specs.BAR_MS)


def oos_window(block) -> tuple[int, int]:
    s, e = block.oos_windows[0]
    return int(s), int(e)


def representative_blocks(blocks: list, n: int = REP_N) -> tuple[list, list[int]]:
    idx = sorted({round(i * (len(blocks) - 1) / (n - 1)) for i in range(n)})
    return [blocks[i] for i in idx], idx


def _run_worker(job):
    block, vname = job
    m = W["market"]
    swing = W["swing"]
    grid = params.grid_params()
    cfgs = [rework_spec.make_params(SPEC, g.to_dict(), vname) for g in grid]
    bt = rework_sim.ReworkBacktester(m, cfgs[0], swing_cache=swing)
    istart, iend = is_window(block)
    rows = []
    for cfg in cfgs:
        bt.p = cfg
        res = bt.run(istart, iend, collect_signals=False)
        rows.append((cfg, metrics.round_metrics(res["rounds"], cfg.initial_equity)))
    eligible = [r for r in rows if r[1]["trades"] >= MIN_TRADES_SELECT] or rows
    best_cfg, best_m = max(
        eligible,
        key=lambda r: (r[1]["net_expectancy_wilson_lb"], r[1]["net_pnl"], r[1]["win_rate"]),
    )
    bt.p = best_cfg
    res_is = bt.run(istart, iend, collect_signals=False)
    ostart, oend = oos_window(block)
    res_oos = bt.run(ostart, oend, collect_signals=False)
    return {
        "block": block.to_dict(),
        "block_index": block.index,
        "variant": vname,
        "selected_params": best_cfg.to_dict(),
        "selected_hash": best_cfg.hash(),
        "is_window": [istart, iend],
        "oos_window": [ostart, oend],
        "is_rounds": res_is["rounds"], "is_legs": res_is["legs"],
        "oos_rounds": res_oos["rounds"], "oos_legs": res_oos["legs"],
        "is_metrics": metrics.round_metrics(res_is["rounds"], best_cfg.initial_equity),
        "oos_metrics": metrics.round_metrics(res_oos["rounds"], best_cfg.initial_equity),
        "n_grid": len(cfgs), "n_eligible": len(eligible),
        "grid_best_is_lcb": float(best_m["net_expectancy_wilson_lb"]),
    }


def attach_meta(rounds: list, legs: list, block, split: str, vname: str,
                window: tuple[int, int]) -> None:
    label = block.to_dict()["label"]
    key_to_rid = {}
    for r in rounds:
        rid = f"{vname}_{label}_{split}_{r['symbol']}_{r['entry_ts_ms']}"
        r["round_id"] = rid
        r["variant"] = vname
        r["split"] = split
        r["block"] = label
        r["window_start_ms"] = int(window[0])
        r["window_end_ms"] = int(window[1])
        key_to_rid[(r["symbol"], r["entry_ts_ms"])] = rid
    for l in legs:
        l["variant"] = vname
        l["split"] = split
        l["block"] = label
        l["round_id"] = key_to_rid.get((l["symbol"], l["entry_ts_ms"]))


def _stat(a: np.ndarray) -> dict:
    if len(a) == 0:
        return {"sum": 0.0, "mean": 0.0, "median": 0.0, "p90": 0.0}
    return {"sum": float(a.sum()), "mean": float(a.mean()),
            "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def fee_breakdown(rounds: list[dict], legs: list[dict]) -> dict:
    n = len(rounds)
    fees = np.array([r["fees"] for r in rounds], dtype=float) if n else np.array([])
    gross = np.array([r["gross_pnl"] for r in rounds], dtype=float) if n else np.array([])
    net = np.array([r["net_pnl"] for r in rounds], dtype=float) if n else np.array([])
    entry_fee = np.array([r.get("entry_fee", 0.0) for r in rounds], dtype=float) if n else np.array([])
    exit_fee = np.array([r.get("exit_fees", 0.0) for r in rounds], dtype=float) if n else np.array([])
    entry_notional = np.array([r["entry_px"] * r["qty_total"] for r in rounds], dtype=float) if n else np.array([])
    by_reason: dict[str, dict] = {}
    for l in legs:
        reason = l["reason"]
        d = by_reason.setdefault(reason, {
            "n_legs": 0, "maker": bool(l["maker"]),
            "total_fee": 0.0, "total_notional": 0.0,
            "total_gross": 0.0, "total_net": 0.0,
        })
        d["n_legs"] += 1
        d["total_fee"] += float(l["fee"])
        d["total_notional"] += float(l["exit_px"]) * float(l["qty"])
        d["total_gross"] += float(l["gross_pnl"])
        d["total_net"] += float(l["net_pnl"])
    for reason, d in by_reason.items():
        d["fee_per_leg"] = d["total_fee"] / d["n_legs"] if d["n_legs"] else 0.0
        d["fee_bps_of_leg_notional"] = (d["total_fee"] / d["total_notional"] * 1e4) if d["total_notional"] > 0 else 0.0
    total_entry_fee = float(entry_fee.sum()) if n else 0.0
    total_exit_fee = float(exit_fee.sum()) if n else 0.0
    total_fee = float(fees.sum()) if n else 0.0
    total_notional = float(entry_notional.sum()) if n else 0.0
    exit_leg_fee = sum(float(l["fee"]) for l in legs)
    return {
        "n_rounds": n,
        "entry": {
            "n_legs": n,
            "total_fee": total_entry_fee,
            "fee_per_round": total_entry_fee / n if n else 0.0,
            "fee_bps_of_entry_notional": (total_entry_fee / total_notional * 1e4) if total_notional > 0 else 0.0,
        },
        "exit_by_reason": by_reason,
        "totals": {
            "total_fee": total_fee,
            "entry_fee_total": total_entry_fee,
            "exit_fee_total": total_exit_fee,
            "exit_leg_fee_sum": exit_leg_fee,
            "gross_pnl": float(gross.sum()) if n else 0.0,
            "net_pnl": float(net.sum()) if n else 0.0,
            "fee_per_round_mean": float(fees.mean()) if n else 0.0,
            "fee_per_round_median": float(np.median(fees)) if n else 0.0,
            "fee_per_round_p90": float(np.percentile(fees, 90)) if n else 0.0,
            "entry_fee_per_round": total_entry_fee / n if n else 0.0,
            "exit_fee_per_round": total_exit_fee / n if n else 0.0,
            "n_exit_legs": len(legs),
            "exit_fee_per_leg": (exit_leg_fee / len(legs)) if legs else 0.0,
            "fees_bps_of_entry_notional": (total_fee / total_notional * 1e4) if total_notional > 0 else 0.0,
            "fee_to_abs_gross_ratio": (total_fee / abs(float(gross.sum()))) if n and abs(float(gross.sum())) > 0 else None,
        },
        "round_fee_summary": {
            "total_fees": _stat(fees),
            "entry_fees": _stat(entry_fee),
            "exit_fees": _stat(exit_fee),
        },
    }


def acceptance_verdict(m_is: dict, m_oos: dict) -> dict:
    checks = {
        "is_trades_ge_200": m_is["trades"] >= MIN_IS_EVIDENCE,
        "oos_trades_ge_50": m_oos["trades"] >= MIN_OOS_EVIDENCE,
        "is_net_ev_lcb_gt_0": m_is["net_expectancy_wilson_lb"] > 0.0,
        "oos_net_ev_lcb_gt_0": m_oos["net_expectancy_wilson_lb"] > 0.0,
    }
    return {"pass": all(checks.values()), "checks": checks,
            "criterion": "net_expectancy_wilson_lb > 0 on IS and OOS + evidence thresholds",
            "evidence_thresholds": {"min_is_trades": MIN_IS_EVIDENCE, "min_oos_trades": MIN_OOS_EVIDENCE}}


def parity_check(block, market, swing_main) -> dict:
    """ReworkBacktester vs shared SMCBacktester for non-BE variants (a, d).

    Variant c (single TP, tp1_fraction=1.0) is excluded from bit-parity because
    shared split_exit_qty re-splits 100% into (qty-min_qty, min_qty); instead its
    structural single-leg invariant is asserted below.
    """
    shared_p0 = params.baseline_params(
        u_max=0.30, c_max=0.30,
        min_score={s: 50.0 for s in specs.SYMBOLS},
    )
    start, end = oos_window(block)
    out = {}
    for vname in ("a_v5A_limit_30_70_noBE", "d_v5A_tp2_market"):
        v = VARIANTS[vname]
        sp = params.baseline_params(**{
            **{k: val for k, val in shared_p0.to_dict().items() if k in params.StrategyParams.__dataclass_fields__},
            "tp1_fraction": float(v["tp1_fraction"]),
            "exit_policy": str(v["exit_policy"]),
            "tp2_fill_mode": str(v["tp2_fill_mode"]),
        })
        rp = rework_spec.make_params(SPEC, shared_p0.to_dict(), vname)
        shared_bt = simulator.SMCBacktester(market, sp, swing_cache=swing_main)
        rework_bt = rework_sim.ReworkBacktester(market, rp, swing_cache=swing_main)
        a = shared_bt.run(start, end, collect_signals=False)
        b = rework_bt.run(start, end, collect_signals=False)
        keys = ("symbol", "direction", "signal_ts_ms", "entry_ts_ms", "exit_ts_ms", "entry_px",
                "qty_total", "qty_tp1", "qty_tp2", "sl", "tp1", "tp2", "gross_pnl", "fees",
                "net_pnl", "win", "legs", "outcome", "mfe_r", "mae_r", "n_legs")
        mismatches = []
        if len(a["rounds"]) != len(b["rounds"]):
            mismatches.append({"n_shared": len(a["rounds"]), "n_rework": len(b["rounds"])})
        else:
            for i, (ra, rb) in enumerate(zip(a["rounds"], b["rounds"])):
                for k in keys:
                    va, vb = ra.get(k), rb.get(k)
                    if isinstance(va, float) or isinstance(vb, float):
                        if abs(float(va) - float(vb)) > 1e-9:
                            mismatches.append({"i": i, "key": k, "shared": va, "rework": vb})
                    elif va != vb:
                        mismatches.append({"i": i, "key": k, "shared": va, "rework": vb})
                if len(mismatches) > 10:
                    break
        if len(a["legs"]) != len(b["legs"]):
            mismatches.append({"n_legs_shared": len(a["legs"]), "n_legs_rework": len(b["legs"])})
        else:
            lkeys = ("symbol", "direction", "entry_ts_ms", "exit_ts_ms", "exit_px", "qty",
                     "reason", "maker", "gross_pnl", "fee", "net_pnl")
            for i, (la, lb) in enumerate(zip(a["legs"], b["legs"])):
                for k in lkeys:
                    va, vb = la.get(k), lb.get(k)
                    if isinstance(va, float) or isinstance(vb, float):
                        if abs(float(va) - float(vb)) > 1e-9:
                            mismatches.append({"leg_i": i, "key": k, "shared": va, "rework": vb})
                    elif va != vb:
                        mismatches.append({"leg_i": i, "key": k, "shared": va, "rework": vb})
                if len(mismatches) > 10:
                    break
        out[vname] = {"n_rounds": len(a["rounds"]), "n_legs": len(a["legs"]),
                      "mismatches": mismatches[:10], "pass": not mismatches}
    # variant c: genuine single TP1 (100%) structural invariant on the same window
    vc_cfg = rework_spec.make_params(SPEC, shared_p0.to_dict(), "c_tp1_100_single")
    c_res = rework_sim.ReworkBacktester(market, vc_cfg, swing_cache=swing_main).run(
        start, end, collect_signals=False)
    c_bad = [
        {"symbol": r["symbol"], "qty_total": r["qty_total"], "qty_tp1": r["qty_tp1"],
         "qty_tp2": r["qty_tp2"], "n_legs": r["n_legs"], "outcome": r["outcome"]}
        for r in c_res["rounds"]
        if abs(r["qty_tp2"]) > 1e-12 or r["n_legs"] != 1
        or r["outcome"] not in ("TP1", "STOP_LOSS")
    ]
    out["c_tp1_100_single"] = {
        "n_rounds": len(c_res["rounds"]),
        "n_legs": len(c_res["legs"]),
        "invariant_violations": c_bad[:10],
        "note": "structural single-TP invariant (qty_tp2=0, one leg, outcome TP1/STOP_LOSS); "
                "shared split_exit_qty cannot represent tp1_fraction=1.0",
        "pass": (not c_bad) and len(c_res["rounds"]) > 0,
    }
    return {"block": block.to_dict()["label"], "window": "OOS", "variants": out,
            "pass": all(v["pass"] for v in out.values())}


def be_exit_causality(market, swing_main) -> dict:
    """Future-mutation test for the branch-local breakeven-after-TP1 delta."""
    blocks = rolling.generate_monthly_blocks(2022, 1, 2026, 10)
    block = next(b for b in blocks if b.to_dict()["label"] == "2025-03")
    start, end = oos_window(block)
    p = rework_spec.make_params(
        SPEC,
        {"u_max": 0.30, "c_max": 0.30, "min_score": {s: 50.0 for s in specs.SYMBOLS}},
        "b_v4_50_BE",
    )
    base = rework_sim.ReworkBacktester(market, p, swing_cache=swing_main).run(start, end, collect_signals=False)
    rounds = base["rounds"]
    if not rounds:
        return {"policy": "b_v4_50_BE", "window": block.to_dict()["label"], "pass": False,
                "error": "no base rounds"}
    probe_ts = int(rounds[len(rounds) // 2]["exit_ts_ms"])
    raw = {s: data.load_bars(s, "15m") for s in specs.SYMBOLS}
    mutated_frames = {}
    for s in specs.SYMBOLS:
        d = raw[s].copy()
        d.loc[d["close_ms"] > probe_ts, ["open", "high", "low", "close", "volume"]] *= 3.7
        mutated_frames[s] = data.compute_raw_features(d)
    mkt2 = simulator.MarketData.from_frames(mutated_frames)
    alt = rework_sim.ReworkBacktester(mkt2, p, swing_cache={}).run(start, end, collect_signals=False)

    def key(r):
        return (r["symbol"], r["direction"], r["signal_ts_ms"], r["entry_ts_ms"], r["exit_ts_ms"],
                round(float(r["entry_px"]), 6), round(float(r["net_pnl"]), 6), r["legs"])

    before = sorted(key(r) for r in rounds if r["exit_ts_ms"] <= probe_ts)
    alt_before = sorted(key(r) for r in alt["rounds"] if r["exit_ts_ms"] <= probe_ts)
    return {
        "policy": "b_v4_50_BE", "window": block.to_dict()["label"],
        "probe_ts_ms": probe_ts, "n_before": len(before), "n_alt_before": len(alt_before),
        "failures": [] if before == alt_before else [{"n_before": len(before), "n_alt": len(alt_before)}],
        "pass": bool(before == alt_before and len(before) > 0),
    }


def purge_boundary_check(records: list[dict], rep_blocks: list) -> dict:
    oos_start = {b.to_dict()["label"]: int(b.oos_windows[0][0]) for b in rep_blocks}
    failures = []
    for r in records:
        label = r.get("block")
        if label not in oos_start:
            continue
        os_ = oos_start[label]
        exp_is_end = os_ - PURGE_BARS * specs.BAR_MS
        if not (r["signal_ts_ms"] < r["entry_ts_ms"] <= r["exit_ts_ms"]):
            failures.append({"type": "timestamp_order", "block": label, "symbol": r["symbol"]})
        if r["split"] == "IS":
            if int(r["window_end_ms"]) != exp_is_end:
                failures.append({"type": "is_window_end_not_purged", "block": label})
            if r["exit_ts_ms"] > exp_is_end:
                failures.append({"type": "is_trade_crosses_purge_boundary", "block": label,
                                 "symbol": r["symbol"], "exit_ts_ms": r["exit_ts_ms"]})
            if r["entry_ts_ms"] < int(r["window_start_ms"]):
                failures.append({"type": "is_entry_before_window", "block": label})
        else:
            if int(r["window_start_ms"]) != os_:
                failures.append({"type": "oos_window_start_mismatch", "block": label})
            if r["signal_ts_ms"] < os_:
                failures.append({"type": "oos_signal_before_boundary", "block": label})
            if r["exit_ts_ms"] > int(r["window_end_ms"]):
                failures.append({"type": "oos_exit_after_window", "block": label})
    return {"n_records": len(records), "purge_bars": PURGE_BARS,
            "purge_bars_ms": PURGE_BARS * specs.BAR_MS,
            "n_failures": len(failures), "failures": failures[:20],
            "pass": not failures}


# --------------------------------------------------------------------------- report

def render_report(summary: dict, vs: dict, min_order: dict, caus: dict, blocks_rep: list) -> str:
    L = []
    A = L.append
    A("# Rework exits — single-source exit/cost spec + purged monthly WF")
    A("")
    A(f"Generated: {summary['generated_utc']}  ")
    A(f"Branch code: `branches/rework_exits/`  ")
    A(f"Artifacts: `{ART}`")
    A("")
    A("## 1. Goal and v4 vs v5 resolution")
    A("")
    A("- **v4 claim** (`SMC_v4/configs/frozen_params.json:15-18`, `SMC_v4/docs/LESSONS_TP_FITTING.md:35-37`, "
      "`SMC_v4/docs/OPTIMIZATION_LOG.md:104-113,132-134`, `SMC_v4/CHANGELOG.md:64-67`): "
      "TP1 = 1.5R closes **50%**, remaining stop moved to **breakeven**, rest to TP2 = 2.0R.")
    A("- **v5 claim** (`SMC_v4/v5/README.md:8-18`, `SMC_v4/v5/configs/frozen_params.json:16-24`, "
      "`SMC_v4/CHANGELOG.md:6-9`, `bybit_lab/README.md:24-26`, `bybit_lab/smc/params.py:25-27,48-49`): "
      "TP1 = 1.5R closes **30%** limit, TP2 = 2.0R closes **70%** limit, TP1 fallback market, **no breakeven**.")
    A("- **Resolution:** treated as competing exit **hypotheses**, not frozen truth. Both are tested on the same "
      "simulator state machine under the purged monthly WF. Discrepancy sources: (1) `LESSONS_TP_FITTING.md:36` "
      "was not updated after v5 changed geometry; (2) v4 IF-1b evidence is 161 OKX rounds with optimistic intrabar "
      "matching (`OPTIMIZATION_LOG.md:102-109`), not Bybit purged WF; (3) `LESSONS_TP_FITTING.md:46-54` defines "
      "net-EV acceptance with IS>=200/OOS>=50 while `bybit_lab/README.md:31-33` keeps WR>60%; this rework accepts "
      "on net EV LCB and retains `protocol.win_threshold=0.60` only for audit compatibility.")
    A("- Single source of truth: `branches/rework_exits/frozen_spec.json` + loader `branches/rework_exits/spec.py` "
      "(validates spec against `smc/specs.py`).")
    A("")
    A("## 2. Protocol")
    P = summary["protocol"]
    A(f"- Primary evidence: **{P['blocks']} representative months** {P['block_labels'][0]}..{P['block_labels'][-1]} "
      f"(indices {P['representative_indices']} of 58 months 2022-01..2026-10).")
    A(f"- IS = H1 days 1-15 with **purge boundary H={P['purge_bars']} bars**: IS window ends at mid - 4×15m; "
      "OOS = H2 day 16-end. Each slice starts flat; features strictly causal.")
    A("- Retrainable per block on IS only: `u_max` × `c_max` × `min_score` (150-config grid, same as baseline), "
      "objective max `net_expectancy_wilson_lb` with >=20 IS trades; OOS frozen and evaluated once.")
    A(f"- Evidence thresholds: IS >= {P['evidence_thresholds']['min_is_trades']}, "
      f"OOS >= {P['evidence_thresholds']['min_oos_trades']}. Acceptance = net EV LCB > 0 on both IS and OOS.")
    A("- Secondary evidence: all 58 months under the same purged windows with gate params inherited from "
      "`artifacts/baseline_monthly/selected_params_by_block.json` (not variant-specific; selection done under "
      "non-purged IS) — labeled reference only.")
    A("- Costs: Bybit maker 2.0 bps / taker 5.5 bps per side; funding data **ABSENT** (OHLCV only) -> excluded and disclosed.")
    A("- Slippage: 0 bps primary; 2/5 bps sensitivity applied adversely to all taker/market legs only (SL, BREAKEVEN, "
      "TP1_FALLBACK, TP2_MARKET); maker limit legs unchanged; params frozen from 0 bps IS selection.")
    A(f"- Commands:")
    A("```bash")
    A("cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/exits-sot")
    A("python3 branches/rework_exits/spec.py")
    A("python3 branches/rework_exits/constraint_analysis.py")
    A("python3 branches/rework_exits/run_exits.py")
    A("python3 -c \"from smc import causality; ...\"  # audit/trade causality also run inside run_exits.py")
    A("python3 smc/causality.py")
    A("```")
    A("")
    A("## 3. Variant results (primary 12-month purged WF, 0 bps slippage)")
    A("")
    A("| variant | IS trades | IS net EV | IS EV LCB | IS WR | IS fees | IS PF | IS maxDD | OOS trades | OOS net EV | OOS EV LCB | OOS WR | OOS fees | OOS PF | OOS maxDD | accept |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for vname in summary["variant_ranking_is_net_ev_lcb"]:
        v = vs["variants"][vname]
        i, o = v["overall_is"], v["overall_oos"]
        A(f"| {vname} | {i['trades']} | {i['net_expectancy']:.2f} | {i['net_expectancy_wilson_lb']:.2f} | "
          f"{i['win_rate']:.4f} | {i['fees']:,.0f} | {i['profit_factor']:.3f} | {i['max_drawdown']:,.0f} | "
          f"{o['trades']} | {o['net_expectancy']:.2f} | {o['net_expectancy_wilson_lb']:.2f} | "
          f"{o['win_rate']:.4f} | {o['fees']:,.0f} | {o['profit_factor']:.3f} | {o['max_drawdown']:,.0f} | "
          f"{'PASS' if v['acceptance']['pass'] else 'FAIL'} |")
    A("")
    A(f"- **Best exit by pre-registered IS-only ranking:** `{summary['best_variant']}` "
      f"({summary['best_variant_selection_note']}).")
    A(f"- OOS descriptive ranking (not used to choose): {', '.join(summary['variant_ranking_oos_net_ev_lcb_descriptive'])}.")
    A(f"- Legacy WR>60% gate (audit compatibility only): headline pass={summary['legacy_gate']['pass']}, "
      f"months passing both IS/OOS WR>60% = {summary['blocks_gate_pass']}/{len(blocks_rep)}.")
    A("")
    A("## 4. Slippage sensitivity (0 / 2 / 5 bps; params fixed from 0 bps IS selection)")
    A("")
    A("| variant | slip bps | IS net EV | IS EV LCB | IS WR | OOS net EV | OOS EV LCB | OOS WR |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for vname in VARIANT_NAMES:
        ss = vs["variants"][vname]["slippage_sensitivity"]
        for slip in ("0", "2", "5"):
            i, o = ss[slip]["is"], ss[slip]["oos"]
            A(f"| {vname} | {slip} | {i['net_expectancy']:.2f} | {i['net_expectancy_wilson_lb']:.2f} | "
              f"{i['win_rate']:.4f} | {o['net_expectancy']:.2f} | {o['net_expectancy_wilson_lb']:.2f} | "
              f"{o['win_rate']:.4f} |")
    A("")
    A("## 5. Fees per leg and per round")
    A("")
    for split in ("is", "oos"):
        fb = vs["variants"][summary["best_variant"]]["fees"][split]
        t = fb["totals"]
        A(f"### Headline `{summary['best_variant']}` — {split.upper()}")
        A(f"- rounds={fb['n_rounds']}, total fees={t['total_fee']:,.2f} USDT, entry fees={t['entry_fee_total']:,.2f}, "
          f"exit fees={t['exit_fee_total']:,.2f}; fee/round mean={t['fee_per_round_mean']:.2f}, "
          f"median={t['fee_per_round_median']:.2f}, p90={t['fee_per_round_p90']:.2f}; "
          f"entry fee/round={t['entry_fee_per_round']:.2f}, exit fee/round={t['exit_fee_per_round']:.2f}, "
          f"exit fee/leg={t['exit_fee_per_leg']:.2f}; fees={t['fees_bps_of_entry_notional']:.2f} bps of entry notional; "
          f"fee/|gross|={t['fee_to_abs_gross_ratio']:.3f}.")
        A("")
        A("| exit leg reason | n legs | maker/taker | fee/leg USDT | total fee USDT | bps of leg notional |")
        A("|---|---:|---|---:|---:|---:|")
        for reason, d in sorted(fb["exit_by_reason"].items()):
            A(f"| {reason} | {d['n_legs']} | {'maker' if d['maker'] else 'taker'} | "
              f"{d['fee_per_leg']:.4f} | {d['total_fee']:,.2f} | {d['fee_bps_of_leg_notional']:.2f} |")
        A("")
    A("Funding: historical funding feed is absent from the governed lake; all metrics exclude funding PnL.")
    A("")
    A("## 6. Small-account / min-order geometry")
    A("")
    A("Finding: `split_exit_qty` (`smc/simulator.py:144-164`; live OKX mirror "
      "`SMC_v4/v5/strategy/smc_live_trader_logparams.py:435-455`) silently returns `tp2=0` (100% TP1) when "
      "entry qty is at/below min size or cannot fit two minimum legs; the 30/70 version identity is not changed. "
      "The simulator entry gate (`smc/simulator.py:566`) checks min_qty + min_notional on the **entry only**, "
      "not on TP1/TP2 exit legs, so a TP1 30% leg below 5 USDT on Bybit can be simulated as filled though the "
      "venue would reject/skip it.")
    A("")
    A("Bybit (min_qty / min_notional 5 USDT) and OKX (lot-aware contract minSz) equity table "
      "(sample share of historical trades; full JSON in `min_order_analysis.json`):")
    A("")
    A("| venue | equity USDT | skip entry | collapse to 100% TP1 | leg below min_notional | fraction distorted | healthy 30/70 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for venue in ("bybit", "okx"):
        for e in (1.55, 10.0, 50.0, 389.0, 400.0, 1000.0, 10000.0):
            row = next(r for r in min_order["equity_tables"][venue]["equity_table"]
                       if abs(r["equity_usdt"] - e) < 1e-9)
            sh = row["shares"]
            A(f"| {venue} | {e} | {sh.get('skip_entry_min_qty',0)+sh.get('skip_entry_min_notional',0)+sh.get('skip_entry_min_sz_or_margin',0):.3f} | "
              f"{sh.get('collapse_to_100pct_tp1',0):.3f} | {sh.get('leg_below_min_notional',0):.3f} | "
              f"{sh.get('fraction_distorted_lot_rounding',0):.3f} | {sh.get('healthy_30_70',0):.3f} |")
    A("")
    A("- Account-size discrepancy check: the brief cites `.audit/decisions.tsv` for ~1.55 USDT vs ~400 USDT "
      "OKX-DAYUAN-001. In this worktree snapshot `.audit/decisions.tsv` contains no such account-balance row; "
      "the documented figure is **~389 USDT** (`SMC_v4/v5/README.md:114`, "
      "`SMC_v4/v5/configs/okx_instrument_specs.json:61`). Live `OKX-DAYUAN-001_trades.csv` leg notionals range "
      f"{min_order['okx_live_trade_stats'].get('notional_min_usdt', float('nan')):.2f}–"
      f"{min_order['okx_live_trade_stats'].get('notional_max_usdt', float('nan')):.2f} USDT "
      f"(median {min_order['okx_live_trade_stats'].get('notional_median_usdt', float('nan')):.2f}). "
      "Both 1.55 and ~389/400 are quantified above.")
    A("- Required fix: versioned single-TP variant (`v6_single_tp_100pct`, own params_hash) + pre-entry two-leg "
      "feasibility check (qty >= 2×min_qty and each leg >= min_notional where applicable) with explicit skip/log, "
      "or explicit single-TP selection; never silently mutate 30/70 into 100% TP1 under the same version id.")
    A("")
    A("## 7. Secondary full 58-month reference (purged windows, frozen baseline gate params)")
    A("")
    A("| variant | IS trades | IS WR | IS net | OOS trades | OOS WR | OOS net | OOS EV LCB |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for vname in VARIANT_NAMES:
        s = summary["secondary_58m_reference"][vname]
        i, o = s["overall_is"], s["overall_oos"]
        A(f"| {vname} | {i['trades']} | {i['win_rate']:.4f} | {i['net_pnl']:,.0f} | "
          f"{o['trades']} | {o['win_rate']:.4f} | {o['net_pnl']:,.0f} | {o['net_expectancy_wilson_lb']:.2f} |")
    A("")
    A("Reference caveat: gate params are inherited from `baseline_monthly` (selected on non-purged IS); only the "
      "exit variant differs, so this is not a variant-specific re-selection. Variant A OOS should match "
      "`artifacts/baseline_monthly/summary.json` OOS (validated in `causality.json`).")
    A("")
    A("## 8. Causality and audit")
    A("")
    A(f"- feature causality pass: {caus['feature_causality']['pass']}")
    A(f"- incremental parity pass: {caus['incremental_parity']['pass']}")
    A(f"- trade causality (headline) pass: {caus['trade_causality_headline']['pass']} "
      f"({caus['trade_causality_headline']['n_rounds']} rounds, failures={caus['trade_causality_headline']['n_failures']})")
    A(f"- trade causality (all variants) pass: {caus['trade_causality_all_variants']['pass']}")
    A(f"- purge boundary check pass: {caus['purge_boundary']['pass']} "
      f"({caus['purge_boundary']['n_records']} records, failures={caus['purge_boundary']['n_failures']})")
    A(f"- shared-vs-rework simulator parity pass: {caus['simulator_parity']['pass']} "
      f"(variants {', '.join(caus['simulator_parity']['variants'].keys())})")
    A(f"- breakeven-after-TP1 future-mutation causality pass: {caus['be_exit_causality']['pass']}")
    A(f"- baseline OOS reproduction check pass: {caus['baseline_reproduction']['pass']}")
    A(f"- artifact audit (smc.causality.audit_artifact_dir) pass: {caus['artifact_audit']['pass']}")
    A(f"- **overall causality/audit pass: {caus['pass']}**")
    A("")
    A("## 9. Negative findings and limitations")
    A("- Neither v4 50%+BE nor v5 30/70 A clears net-EV acceptance if net EV LCB <= 0 (see table); the 12-month "
      "evidence tracks the known negative OOS edge and fee drag from the 58-month reference.")
    A("- Same-bar TP1+TP2 in variant d stays maker in shared simulator semantics (partial TP2->market conversion); "
      "variant d fee drag is a lower bound for full TP2 taker conversion.")
    A("- Slippage sensitivity holds params selected at 0 bps; selection under 2/5 bps may differ.")
    A("- Funding is absent; no historical L2/orderbook; no order rejection/partial-fill/missed-limit modeling; "
      "bar-level conservative intrabar (SL wins ties).")
    A("- Primary evidence uses 12 representative months for compute budget; full 58-month reference uses inherited "
      "gate params, not variant-specific re-selection.")
    A("- Account equity table uses historical relative stop distances from baseline_monthly and weight_x=1.0; "
      "batch weights can scale thresholds.")
    A("")
    return "\n".join(L)


def main():
    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rework_spec.SPEC_PATH, ART / "frozen_spec.json")

    blocks_all = rolling.generate_monthly_blocks(2022, 1, 2026, 10)
    assert len(blocks_all) == 58, len(blocks_all)
    rep_blocks, rep_idx = representative_blocks(blocks_all)
    labels = [b.to_dict()["label"] for b in rep_blocks]
    print(f"rework exits: {len(rep_blocks)} representative months {labels[0]}..{labels[-1]} "
          f"variants={VARIANT_NAMES}", flush=True)

    # --- 1) primary 12-month purged WF with variant-specific IS grid selection ---
    jobs = [(b, v) for b in rep_blocks for v in VARIANT_NAMES]
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker) as ex:
        raw_results = list(ex.map(_run_worker, jobs))
    print(f"primary grid+eval elapsed {time.time() - t1:.1f}s", flush=True)
    by_v_block = {(r["variant"], r["block"]["label"]): r for r in raw_results}

    # --- 2) aggregate per variant ---
    variant_groups = {}
    all_variant_trades = []
    for vname in VARIANT_NAMES:
        is_rounds, is_legs, oos_rounds, oos_legs = [], [], [], []
        per_block = []
        sel_by_block = {}
        for b in rep_blocks:
            label = b.to_dict()["label"]
            r = by_v_block[(vname, label)]
            attach_meta(r["is_rounds"], r["is_legs"], b, "IS", vname, tuple(r["is_window"]))
            attach_meta(r["oos_rounds"], r["oos_legs"], b, "OOS", vname, tuple(r["oos_window"]))
            is_rounds.extend(r["is_rounds"]); is_legs.extend(r["is_legs"])
            oos_rounds.extend(r["oos_rounds"]); oos_legs.extend(r["oos_legs"])
            sel_by_block[label] = r["selected_params"]
            per_block.append({
                "block": label,
                "selected_params_hash": r["selected_hash"],
                "u_max": r["selected_params"]["u_max"], "c_max": r["selected_params"]["c_max"],
                "min_score": r["selected_params"]["min_score"],
                "is_trades": r["is_metrics"]["trades"], "is_win_rate": r["is_metrics"]["win_rate"],
                "is_net_pnl": r["is_metrics"]["net_pnl"],
                "is_net_exp_lcb": r["is_metrics"]["net_expectancy_wilson_lb"],
                "oos_trades": r["oos_metrics"]["trades"], "oos_win_rate": r["oos_metrics"]["win_rate"],
                "oos_net_pnl": r["oos_metrics"]["net_pnl"],
                "oos_net_exp_lcb": r["oos_metrics"]["net_expectancy_wilson_lb"],
                "is_window": r["is_window"], "oos_window": r["oos_window"],
            })
            for rd in r["is_rounds"]:
                all_variant_trades.append(rd)
            for rd in r["oos_rounds"]:
                all_variant_trades.append(rd)
        m_is = metrics.round_metrics(is_rounds)
        m_oos = metrics.round_metrics(oos_rounds)
        variant_groups[vname] = {
            "is_rounds": is_rounds, "is_legs": is_legs,
            "oos_rounds": oos_rounds, "oos_legs": oos_legs,
            "is_metrics": m_is, "oos_metrics": m_oos,
            "fees": {
                "is": fee_breakdown(is_rounds, is_legs),
                "oos": fee_breakdown(oos_rounds, oos_legs),
                "all": fee_breakdown(is_rounds + oos_rounds, is_legs + oos_legs),
            },
            "selected_params_by_block": sel_by_block,
            "per_block": per_block,
        }

    # --- 3) load market once for slippage sensitivity, secondary 58m, parity, BE causality ---
    t2 = time.time()
    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    swing_main: dict = {}
    print(f"main market load {time.time() - t2:.1f}s", flush=True)

    # slippage sensitivity (2/5 bps; 0 bps from primary runs)
    t3 = time.time()
    for vname in VARIANT_NAMES:
        sens = {"0": {"is": variant_groups[vname]["is_metrics"],
                      "oos": variant_groups[vname]["oos_metrics"]}}
        for slip in (2, 5):
            is_r, oos_r = [], []
            for b in rep_blocks:
                label = b.to_dict()["label"]
                pdict = variant_groups[vname]["selected_params_by_block"][label]
                cfg = rework_spec.ReworkParams(**{**pdict, "taker_slippage_bps": float(slip)})
                bt = rework_sim.ReworkBacktester(market, cfg, swing_cache=swing_main)
                istart, iend = is_window(b)
                ostart, oend = oos_window(b)
                is_r.extend(bt.run(istart, iend, collect_signals=False)["rounds"])
                oos_r.extend(bt.run(ostart, oend, collect_signals=False)["rounds"])
            sens[str(slip)] = {"is": metrics.round_metrics(is_r), "oos": metrics.round_metrics(oos_r)}
        variant_groups[vname]["slippage_sensitivity"] = sens
    print(f"slippage sensitivity elapsed {time.time() - t3:.1f}s", flush=True)

    # secondary 58-month reference with frozen baseline gate params
    t4 = time.time()
    base_sel = json.loads(BASELINE_SEL.read_text(encoding="utf-8"))
    base_summary = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))
    secondary = {}
    for vname in VARIANT_NAMES:
        is_r, oos_r = [], []
        for b in blocks_all:
            label = b.to_dict()["label"]
            cfg = rework_spec.make_params(SPEC, base_sel[label], vname)
            bt = rework_sim.ReworkBacktester(market, cfg, swing_cache=swing_main)
            istart, iend = is_window(b)
            ostart, oend = oos_window(b)
            is_r.extend(bt.run(istart, iend, collect_signals=False)["rounds"])
            oos_r.extend(bt.run(ostart, oend, collect_signals=False)["rounds"])
        secondary[vname] = {
            "overall_is": metrics.round_metrics(is_r),
            "overall_oos": metrics.round_metrics(oos_r),
            "note": "58-month purged windows, gate params inherited from baseline_monthly (not variant-specific selection)",
        }
    print(f"secondary 58m elapsed {time.time() - t4:.1f}s", flush=True)

    # baseline reproduction check (variant A OOS must equal baseline_monthly OOS)
    sec_a_oos = secondary["a_v5A_limit_30_70_noBE"]["overall_oos"]
    base_oos = base_summary["overall_oos"]
    br_diffs = {k: abs(float(sec_a_oos[k]) - float(base_oos[k]))
                for k in ("trades", "win_rate", "net_pnl", "fees", "gross_pnl")}
    baseline_repro = {"pass": all(v < 1e-6 for v in br_diffs.values()), "diffs": br_diffs,
                      "note": "variant A OOS (58m, inherited baseline params) vs artifacts/baseline_monthly overall_oos"}

    # --- 4) ranking and acceptance ---
    for vname in VARIANT_NAMES:
        g = variant_groups[vname]
        g["acceptance"] = acceptance_verdict(g["is_metrics"], g["oos_metrics"])
        g["legacy_gate_wr60"] = metrics.gate_verdict(
            g["is_metrics"], g["oos_metrics"], min_is_trades=20, min_oos_trades=20,
            win_threshold=WIN_THRESHOLD_LEGACY, require_positive_net=False)
        g["blocks_gate_pass_wr60"] = int(sum(
            1 for row in g["per_block"]
            if row["is_win_rate"] > WIN_THRESHOLD_LEGACY and row["oos_win_rate"] > WIN_THRESHOLD_LEGACY
            and row["is_trades"] >= MIN_TRADES_SELECT and row["oos_trades"] >= MIN_TRADES_SELECT))
    rank_is = sorted(VARIANT_NAMES, key=lambda v: (
        variant_groups[v]["is_metrics"]["net_expectancy_wilson_lb"],
        variant_groups[v]["is_metrics"]["net_pnl"],
        variant_groups[v]["is_metrics"]["win_rate"]), reverse=True)
    rank_oos = sorted(VARIANT_NAMES, key=lambda v: (
        variant_groups[v]["oos_metrics"]["net_expectancy_wilson_lb"],
        variant_groups[v]["oos_metrics"]["net_pnl"],
        variant_groups[v]["oos_metrics"]["win_rate"]), reverse=True)
    for i, v in enumerate(rank_is):
        variant_groups[v]["rank_is_net_ev_lcb"] = i + 1
    for i, v in enumerate(rank_oos):
        variant_groups[v]["rank_oos_net_ev_lcb_descriptive"] = i + 1
    best_variant = rank_is[0]

    # --- 5) min-order analysis ---
    min_order = constraint_analysis.analyze()
    (ART / "min_order_analysis.json").write_text(json.dumps(min_order, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 6) write trade CSVs ---
    headline = variant_groups[best_variant]
    df_is = pd.DataFrame(headline["is_rounds"])
    df_oos = pd.DataFrame(headline["oos_rounds"])
    df_is.to_csv(ART / "is_trades.csv", index=False)
    df_oos.to_csv(ART / "oos_trades.csv", index=False)
    df_all = pd.concat([df_is, df_oos], ignore_index=True)
    df_all.to_csv(ART / "all_trades.csv", index=False)
    pd.DataFrame(headline["is_legs"] + headline["oos_legs"]).to_csv(ART / "legs.csv", index=False)
    pd.DataFrame(all_variant_trades).to_csv(ART / "variant_all_trades.csv", index=False)
    pd.DataFrame([{**row, "variant": vname} for vname in VARIANT_NAMES
                  for row in variant_groups[vname]["per_block"]]).to_csv(ART / "per_block_results.csv", index=False)
    (ART / "selected_params_by_block.json").write_text(json.dumps(
        {vname: variant_groups[vname]["selected_params_by_block"] for vname in VARIANT_NAMES},
        indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 7) variant_summary.json ---
    min_order_headline = {}
    for venue in ("bybit", "okx"):
        rows = min_order["equity_tables"][venue]["equity_table"]
        min_order_headline[venue] = {
            "thresholds": min_order["equity_tables"][venue]["symbol_thresholds"],
            "equity_snapshots": {str(e): next(r["shares"] for r in rows if abs(r["equity_usdt"] - e) < 1e-9)
                                 for e in (1.55, 10.0, 389.0, 400.0, 1000.0, 10000.0)},
        }
    variant_summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "spec_path": str(rework_spec.SPEC_PATH),
        "primary_evidence": {
            "blocks": len(rep_blocks), "labels": labels, "indices": rep_idx,
            "protocol": "purged monthly WF: IS=H1 [start, mid-4bars], OOS=H2 [mid,next_month_start]",
            "purge_bars": PURGE_BARS,
            "selection": "variant-specific 150-config grid on purged IS only, max net_expectancy_wilson_lb (>=20 IS trades); OOS frozen",
            "evidence_thresholds": {"min_is_trades": MIN_IS_EVIDENCE, "min_oos_trades": MIN_OOS_EVIDENCE},
            "acceptance": "net_expectancy_wilson_lb > 0 on both IS and OOS + evidence thresholds",
            "win_threshold_legacy": WIN_THRESHOLD_LEGACY,
            "initial_equity": 100000.0,
            "fees": {"maker_bps": SPEC["fees"]["maker_fee_rate_per_side"] * 1e4,
                     "taker_bps": SPEC["fees"]["taker_fee_rate_per_side"] * 1e4},
            "slippage_bps": [0, 2, 5],
            "slippage_method": SPEC["slippage"]["method"],
            "intrabar_mode": "conservative", "portfolio_mode": "batch",
            "funding": "ABSENT (OHLCV only); excluded from all metrics",
        },
        "variants": {
            vname: {
                "description": VARIANTS[vname]["description"],
                "config": VARIANTS[vname],
                "overall_is": variant_groups[vname]["is_metrics"],
                "overall_oos": variant_groups[vname]["oos_metrics"],
                "slippage_sensitivity": variant_groups[vname]["slippage_sensitivity"],
                "fees": variant_groups[vname]["fees"],
                "acceptance": variant_groups[vname]["acceptance"],
                "legacy_gate_wr60": variant_groups[vname]["legacy_gate_wr60"],
                "blocks_gate_pass_wr60": variant_groups[vname]["blocks_gate_pass_wr60"],
                "rank_is_net_ev_lcb": variant_groups[vname]["rank_is_net_ev_lcb"],
                "rank_oos_net_ev_lcb_descriptive": variant_groups[vname]["rank_oos_net_ev_lcb_descriptive"],
                "selected_params_by_block": variant_groups[vname]["selected_params_by_block"],
                "per_block": variant_groups[vname]["per_block"],
            }
            for vname in VARIANT_NAMES
        },
        "ranking_primary_is_net_ev_lcb": rank_is,
        "ranking_oos_net_ev_lcb_descriptive": rank_oos,
        "secondary_58m_reference": secondary,
        "min_order_headline": min_order_headline,
    }
    (ART / "variant_summary.json").write_text(json.dumps(variant_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 8) causality tests ---
    headline_records = df_all.to_dict("records")
    trade_caus_headline = causality.check_trade_causality(headline_records)
    trade_caus_all = causality.check_trade_causality(all_variant_trades)
    purge_check = purge_boundary_check(all_variant_trades, rep_blocks)
    parity = parity_check(rep_blocks[0], market, swing_main)
    be_caus = be_exit_causality(market, swing_main)
    feature_caus = causality.check_feature_causality("BTCUSDT", n_probe=2)
    inc_parity = causality.check_incremental_parity("BTCUSDT", start=50000, length=200)

    # --- 9) summary.json (audit-compatible: overall_is/oos + protocol.win_threshold=0.60) ---
    headline = variant_groups[best_variant]
    summary = {
        "branch": "rework_exits",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "venue": "BYBIT",
            "blocks": len(rep_blocks),
            "block_labels": labels,
            "representative_indices": rep_idx,
            "block_selection_rule": "12 evenly spaced months across the 58-month 2022-01..2026-10 span",
            "protocol": "strict purged monthly WF",
            "is_definition": "H1 (days 1-15) ending 4 bars before boundary",
            "oos_definition": "H2 (days 16-end)",
            "purge_bars": PURGE_BARS,
            "retrain": "every month on purged IS only",
            "selection_objective": "max net_expectancy_wilson_lb on purged IS with >=20 IS trades",
            "grid_size": 150,
            "evidence_thresholds": {"min_is_trades": MIN_IS_EVIDENCE, "min_oos_trades": MIN_OOS_EVIDENCE},
            "acceptance": "net_expectancy_wilson_lb > 0 on IS and OOS + evidence thresholds",
            "win_threshold": WIN_THRESHOLD_LEGACY,
            "win_threshold_note": "retained only for audit compatibility; acceptance uses net EV LCB, not WR>60%",
            "initial_equity": 100000.0,
            "fees": {"maker_bps": SPEC["fees"]["maker_fee_rate_per_side"] * 1e4,
                     "taker_bps": SPEC["fees"]["taker_fee_rate_per_side"] * 1e4},
            "slippage_sensitivity_bps": [0, 2, 5],
            "slippage_method": SPEC["slippage"]["method"],
            "intrabar_mode": "conservative",
            "portfolio_mode": "batch",
            "funding": "ABSENT (OHLCV only); excluded from all metrics",
        },
        "best_variant": best_variant,
        "best_variant_selection_note": "argmax overall IS net_expectancy_wilson_lb (IS-only; OOS not used to choose)",
        "overall_is": headline["is_metrics"],
        "overall_oos": headline["oos_metrics"],
        "acceptance": headline["acceptance"],
        "legacy_gate": headline["legacy_gate_wr60"],
        "blocks_gate_pass": headline["blocks_gate_pass_wr60"],
        "variant_ranking_is_net_ev_lcb": rank_is,
        "variant_ranking_oos_net_ev_lcb_descriptive": rank_oos,
        "variants_compact": {
            vname: {
                "overall_is": variant_groups[vname]["is_metrics"],
                "overall_oos": variant_groups[vname]["oos_metrics"],
                "acceptance": variant_groups[vname]["acceptance"],
                "slippage_sensitivity": variant_groups[vname]["slippage_sensitivity"],
                "fees_totals": {"is": variant_groups[vname]["fees"]["is"]["totals"],
                                "oos": variant_groups[vname]["fees"]["oos"]["totals"]},
                "selected_params_hash_by_block": {
                    row["block"]: row["selected_params_hash"] for row in variant_groups[vname]["per_block"]
                },
            } for vname in VARIANT_NAMES
        },
        "secondary_58m_reference": {
            vname: {
                "overall_is": secondary[vname]["overall_is"],
                "overall_oos": secondary[vname]["overall_oos"],
            } for vname in VARIANT_NAMES
        },
        "secondary_58m_note": "purged windows, gate params inherited from baseline_monthly (non-purged IS selection, not variant-specific)",
        "min_order_analysis": {
            "path": str(ART / "min_order_analysis.json"),
            "headline": min_order_headline,
            "required_fix": min_order["required_fix"],
        },
        "honesty_notes": [
            "v4/v5 exit geometry conflict resolved by testing both as hypotheses; neither treated as frozen truth.",
            "Primary evidence is 12 representative months (not all 58) so variant-specific grid selection is feasible; full 58m reference uses inherited baseline gate params and is clearly labeled.",
            "Slippage sensitivity holds params selected at 0 bps; slippage applies to all taker legs, not TP2-only.",
            "Variant d uses shared simulator tp2_fill_mode='market' semantics: only post-TP1 TP2 legs become TP2_MARKET; same-bar TP1+TP2 remains maker TP2, so fee drag is a lower bound.",
            "Funding data absent from governed lake; funding PnL excluded.",
            "Min-order analysis uses weight_x=1.0 and historical relative stop distances; per-leg min_notional not enforced by shared simulator.",
            "Account-size discrepancy noted: .audit/decisions.tsv in this snapshot contains no 1.55 USDT / OKX-DAYUAN-001 balance row; documented dayuan figure is ~389 USDT (SMC_v4/v5/README.md:114).",
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (ART / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 10) artifact audit + causality.json ---
    artifact_audit = causality.audit_artifact_dir(ART)
    caus = {
        "feature_causality": feature_caus,
        "incremental_parity": inc_parity,
        "trade_causality_headline": trade_caus_headline,
        "trade_causality_all_variants": trade_caus_all,
        "purge_boundary": purge_check,
        "simulator_parity": parity,
        "be_exit_causality": be_caus,
        "baseline_reproduction": baseline_repro,
        "artifact_audit": artifact_audit,
    }
    caus["pass"] = bool(
        feature_caus["pass"] and inc_parity["pass"]
        and trade_caus_headline["pass"] and trade_caus_all["pass"]
        and purge_check["pass"] and parity["pass"] and be_caus["pass"]
        and baseline_repro["pass"] and artifact_audit["pass"]
    )
    (ART / "causality.json").write_text(json.dumps(caus, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 11) REPORT.md ---
    report = render_report(summary, variant_summary, min_order, caus, rep_blocks)
    (ART / "REPORT.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "best_variant": best_variant,
        "ranking_is": rank_is,
        "ranking_oos_descriptive": rank_oos,
        "overall_is": {k: headline["is_metrics"][k] for k in
                       ("trades", "win_rate", "net_pnl", "net_expectancy", "net_expectancy_wilson_lb", "fees", "profit_factor", "max_drawdown")},
        "overall_oos": {k: headline["oos_metrics"][k] for k in
                        ("trades", "win_rate", "net_pnl", "net_expectancy", "net_expectancy_wilson_lb", "fees", "profit_factor", "max_drawdown")},
        "acceptance": headline["acceptance"],
        "causality_pass": caus["pass"],
        "artifact_audit_pass": artifact_audit["pass"],
        "elapsed_sec": summary["elapsed_sec"],
        "artifacts": str(ART),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
