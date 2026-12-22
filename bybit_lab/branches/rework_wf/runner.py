#!/usr/bin/env python3
"""Rework no-ML baseline: strict 58 monthly blocks, IS-selected frozen params,
purge/embargo boundary sensitivity, per-leg fee reconciliation, slippage sensitivity,
and net-expectancy acceptance gate.

Owns only branches/rework_wf/; writes artifacts to shared
<artifacts>/rework/wf_baseline/.

    OMP_NUM_THREADS=1 python3 branches/rework_wf/runner.py [--out DIR] [--limit N]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from smc import causality, data, metrics as M, params, purge, rolling, simulator, specs  # noqa: E402
from branches.rework_wf.report import write_report  # noqa: E402

OUT_DEFAULT = specs.ARTIFACTS_DIR / "rework" / "wf_baseline"
BAR_MS = specs.BAR_MS

PURGE_BARS = [4, 300]
MIN_IS_TRADES = 200
MIN_OOS_TRADES = 50
SELECT_MIN_TRADES = 20
WIN_THRESHOLD_DIAG = 0.60
SLIPPAGE_BPS = [0, 2, 5]

# selection config -> eval purge bars (None = full window)
VARIANTS: dict[str, dict] = {
    "full_window": {"sel": "full", "purge": None},
    "unpurged_selection_trimmed_4": {"sel": "full", "purge": 4},
    "unpurged_selection_trimmed_300": {"sel": "full", "purge": 300},
    "purged_4_selection_trimmed_4": {"sel": "purge_4", "purge": 4},
    "purged_300_selection_trimmed_300": {"sel": "purge_300", "purge": 300},
}

VARIANT_DESCRIPTIONS = {
    "full_window": "primary: params selected on full IS; IS/OOS evaluated on full windows",
    "unpurged_selection_trimmed_4": "same full-IS params; IS/OOS rounds touching boundary +/-4 bars excluded",
    "unpurged_selection_trimmed_300": "same full-IS params; IS/OOS rounds touching boundary +/-300 bars excluded",
    "purged_4_selection_trimmed_4": "params selected on IS trimmed +/-4 bars; eval trimmed +/-4 bars",
    "purged_300_selection_trimmed_300": "params selected on IS trimmed +/-300 bars; eval trimmed +/-300 bars",
}


def json_sanitize(o):
    if isinstance(o, dict):
        return {str(k): json_sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_sanitize(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(json_sanitize(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def net_stats(rounds: list[dict]) -> dict:
    """Net expectancy, t-stat-like SE (ddof=1), and 95% lower bound (mean - 1.96*SE).

    Same convention as smc.metrics.round_metrics['net_expectancy_wilson_lb'].
    """
    n = len(rounds)
    if n == 0:
        return {"n": 0, "net_expectancy": 0.0, "se": 0.0, "t_stat": 0.0, "ev_lcb_95": 0.0}
    net = np.array([float(r["net_pnl"]) for r in rounds], dtype=float)
    mean = float(net.mean())
    se = float(net.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "net_expectancy": mean,
        "se": se,
        "t_stat": (mean / se) if se > 0 else 0.0,
        "ev_lcb_95": mean - 1.96 * se,
    }


def touches_boundary(r: dict, boundary_ms: int, purge_bars: int) -> bool:
    """True if [entry_ts, exit_ts] intersects [boundary - purge, boundary + purge]."""
    p = int(purge_bars) * BAR_MS
    return not (int(r["exit_ts_ms"]) < boundary_ms - p or int(r["entry_ts_ms"]) > boundary_ms + p)


def filter_purge(rounds: list[dict], boundary_ms: int, purge_bars: int | None) -> list[dict]:
    if purge_bars is None:
        return list(rounds)
    return [r for r in rounds if not touches_boundary(r, boundary_ms, purge_bars)]


def net_gate_verdict(is_m: dict, oos_m: dict,
                     min_is: int = MIN_IS_TRADES, min_oos: int = MIN_OOS_TRADES) -> dict:
    """Primary acceptance gate (replaces WR>60%):
    min IS>=200, OOS>=50; IS & OOS net expectancy 95% LCB > 0; OOS net PnL > 0.
    """
    checks = {
        "is_min_trades": bool(is_m["trades"] >= min_is),
        "oos_min_trades": bool(oos_m["trades"] >= min_oos),
        "is_net_expectancy_lcb_gt_0": bool(is_m["net_expectancy_wilson_lb"] > 0),
        "oos_net_expectancy_lcb_gt_0": bool(oos_m["net_expectancy_wilson_lb"] > 0),
        "oos_net_pnl_gt_0": bool(oos_m["net_pnl"] > 0),
    }
    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "min_is_trades": min_is,
        "min_oos_trades": min_oos,
    }


def old_gate_verdict(is_m: dict, oos_m: dict, min_trades: int = 20) -> dict:
    """Old WR>60% gate, diagnostic only."""
    return M.gate_verdict(is_m, oos_m, min_is_trades=min_trades, min_oos_trades=min_trades,
                          win_threshold=WIN_THRESHOLD_DIAG, require_positive_net=False)


def select_rows(rows: list[dict], metric_key: str, min_trades: int = SELECT_MIN_TRADES):
    eligible = [r for r in rows if r[metric_key]["trades"] >= min_trades]
    used_fallback = len(eligible) == 0
    pool = eligible or rows
    key = lambda r: (r[metric_key]["net_expectancy_wilson_lb"],
                     r[metric_key]["net_pnl"], r[metric_key]["win_rate"])
    best = max(pool, key=key)
    return best, len(eligible), used_fallback


def enrich_run(res: dict, block_label: str, split: str, boundary_ms: int,
               purge_bars_list: list[int]) -> tuple[list[dict], int]:
    """Attach fee/notional/purge columns to simulator rounds; keeps raw legs temporary.

    Positions still open at slice end are not finalized into rounds; if they had a
    partial TP1 fill, their leg is in ``res["legs"]`` without a matching round. Those
    orphan legs are excluded from closed-round accounting and counted separately.
    """
    rounds = res["rounds"]
    legs_raw = res["legs"]
    # legs_all interleaves across concurrent positions, so join on (symbol, entry_ts_ms),
    # which is unique because each symbol holds at most one position at a time.
    legs_by_key: dict[tuple, list] = defaultdict(list)
    for l in legs_raw:
        legs_by_key[(l["symbol"], int(l["entry_ts_ms"]))].append(l)
    round_keys = {(r["symbol"], int(r["entry_ts_ms"])) for r in rounds}
    n_orphans = sum(len(v) for k, v in legs_by_key.items() if k not in round_keys)
    n_expected = sum(int(r.get("n_legs", 0)) for r in rounds)
    matched = len(legs_raw) - n_orphans
    if n_expected != matched:
        raise AssertionError(
            f"{block_label} {split}: legs count matched {matched} (raw {len(legs_raw)}, "
            f"orphan open {n_orphans}) != sum(n_legs) {n_expected}")
    out = []
    for r in rounds:
        n = int(r.get("n_legs", 0))
        key = (r["symbol"], int(r["entry_ts_ms"]))
        ls = legs_by_key.get(key, [])
        if len(ls) != n:
            raise AssertionError(f"{block_label} {split}: leg join mismatch for {key}: {len(ls)} vs n_legs={n}")
        d = dict(r)
        exit_fee = float(sum(float(l["fee"]) for l in ls))
        entry_fee = float(d["fees"]) - exit_fee
        exit_gross = float(sum(float(l["gross_pnl"]) for l in ls))
        if abs(exit_gross - float(d["gross_pnl"])) > 1e-6 * (1.0 + abs(float(d["gross_pnl"]))):
            raise AssertionError(f"{block_label} {split}: gross mismatch {exit_gross} vs {d['gross_pnl']}")
        entry_notional = float(d["entry_px"]) * float(d["qty_total"])
        exit_notional = float(sum(float(l["exit_px"]) * float(l["qty"]) for l in ls))
        taker_notional = float(sum(float(l["exit_px"]) * float(l["qty"]) for l in ls if not l["maker"]))
        maker_exit_notional = float(sum(float(l["exit_px"]) * float(l["qty"]) for l in ls if l["maker"]))
        d["entry_fee"] = entry_fee
        d["exit_fees"] = exit_fee
        d["entry_notional"] = entry_notional
        d["exit_notional"] = exit_notional
        d["taker_notional"] = taker_notional
        d["maker_notional"] = entry_notional + maker_exit_notional
        d["block"] = block_label
        d["split"] = split
        d["boundary_ts_ms"] = int(boundary_ms)
        for pb in purge_bars_list:
            d[f"within_purge_{pb}"] = bool(touches_boundary(d, boundary_ms, pb))
        d["_raw_legs"] = ls
        out.append(d)
    return out, n_orphans


def build_leg_rows(r: dict, round_id: int) -> list[dict]:
    rows = [{
        "round_id": round_id, "block": r["block"], "split": r["split"],
        "symbol": r["symbol"], "direction": r["direction"], "leg_index": 0,
        "kind": "ENTRY", "reason": "ENTRY", "maker": True, "fee_tier": "maker",
        "px": float(r["entry_px"]), "qty": float(r["qty_total"]),
        "notional": float(r["entry_notional"]), "fee": float(r["entry_fee"]),
        "fee_bps": float(r["entry_fee"]) / float(r["entry_notional"]) * 1e4 if r["entry_notional"] > 0 else 0.0,
        "gross_pnl": 0.0, "net_pnl": -float(r["entry_fee"]),
        "entry_ts_ms": int(r["entry_ts_ms"]), "exit_ts_ms": int(r["entry_ts_ms"]),
        "ts_ms": int(r["entry_ts_ms"]),
    }]
    for j, l in enumerate(r["_raw_legs"]):
        notional = float(l["exit_px"]) * float(l["qty"])
        rows.append({
            "round_id": round_id, "block": r["block"], "split": r["split"],
            "symbol": r["symbol"], "direction": r["direction"], "leg_index": j + 1,
            "kind": "EXIT", "reason": l["reason"], "maker": bool(l["maker"]),
            "fee_tier": "maker" if l["maker"] else "taker",
            "px": float(l["exit_px"]), "qty": float(l["qty"]), "notional": notional,
            "fee": float(l["fee"]),
            "fee_bps": float(l["fee"]) / notional * 1e4 if notional > 0 else 0.0,
            "gross_pnl": float(l["gross_pnl"]), "net_pnl": float(l["net_pnl"]),
            "entry_ts_ms": int(r["entry_ts_ms"]), "exit_ts_ms": int(l["exit_ts_ms"]),
            "ts_ms": int(l["exit_ts_ms"]),
        })
    return rows


def slip_adjust_round(r: dict, bps: float, method: str) -> dict:
    """Recompute net PnL after adverse slippage on notional (offline sensitivity)."""
    if method == "taker_leg_notional":
        cost = float(r["taker_notional"]) * bps / 1e4
    elif method == "all_fill_notional":
        cost = (float(r["entry_notional"]) + float(r["exit_notional"])) * bps / 1e4
    else:
        raise ValueError(method)
    rr = dict(r)
    rr["net_pnl"] = float(r["net_pnl"]) - cost
    rr["gross_pnl"] = float(r["gross_pnl"]) - cost
    denom = float(r.get("sl_dist", 0.0)) * float(r.get("qty_total", 0.0))
    rr["r_net"] = rr["net_pnl"] / denom if denom > 0 else 0.0
    return rr


def fee_reconciliation(legs_df: pd.DataFrame, trades_df: pd.DataFrame) -> dict:
    maker_rate = specs.MAKER_FEE_RATE
    taker_rate = specs.TAKER_FEE_RATE
    legs = legs_df.copy()
    legs["target_bps"] = np.where(legs["maker"], maker_rate * 1e4, taker_rate * 1e4)
    legs["bps_dev"] = legs["fee_bps"] - legs["target_bps"]
    table = []
    for (kind, reason, maker), g in legs.groupby(["kind", "reason", "maker"], sort=True):
        notional = float(g["notional"].sum())
        fee = float(g["fee"].sum())
        table.append({
            "kind": kind, "reason": reason, "fee_tier": "maker" if maker else "taker",
            "n_legs": int(len(g)), "notional": notional, "fee": fee,
            "fee_bps_weighted": (fee / notional * 1e4) if notional > 0 else 0.0,
            "fee_bps_min": float(g["fee_bps"].min()), "fee_bps_max": float(g["fee_bps"].max()),
            "target_bps": float(g["target_bps"].iloc[0]),
            "max_abs_dev_bps": float(g["bps_dev"].abs().max()),
        })
    by_tier = []
    for maker, g in legs.groupby("maker", sort=True):
        notional = float(g["notional"].sum())
        fee = float(g["fee"].sum())
        target = maker_rate * 1e4 if maker else taker_rate * 1e4
        by_tier.append({
            "fee_tier": "maker" if maker else "taker",
            "target_bps": target,
            "n_legs": int(len(g)), "notional": notional, "fee": fee,
            "weighted_bps": (fee / notional * 1e4) if notional > 0 else 0.0,
            "max_abs_dev_bps": float(g["bps_dev"].abs().max()),
        })
    # round-level reconciliation: sum legs fees per round == round fees
    leg_sum = legs.groupby("round_id")["fee"].sum()
    tr = trades_df.set_index("round_id")["fees"]
    joined = pd.concat([leg_sum.rename("leg_fee_sum"), tr.rename("round_fees")], axis=1)
    max_round_fee_diff = float((joined["leg_fee_sum"] - joined["round_fees"]).abs().max())
    # entry fee consistency with maker rate
    entry = legs[legs["kind"] == "ENTRY"]
    entry_dev = (entry["fee"] - entry["notional"] * maker_rate).abs()
    max_entry_fee_dev = float(entry_dev.max()) if len(entry_dev) else 0.0
    return {
        "by_leg": table,
        "by_tier": by_tier,
        "round_fee_reconcile": {
            "max_abs_diff_leg_sum_vs_round_fees": max_round_fee_diff,
            "pass": bool(max_round_fee_diff < 1e-6),
        },
        "entry_fee_vs_maker_rate": {
            "max_abs_diff": max_entry_fee_dev,
            "pass": bool(max_entry_fee_dev < 1e-6),
        },
        "fee_schedule": {"maker_bps": maker_rate * 1e4, "taker_bps": taker_rate * 1e4},
        "reconciled": bool(
            max_round_fee_diff < 1e-6 and max_entry_fee_dev < 1e-6
            and float(legs["bps_dev"].abs().max()) < 1e-6
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N blocks")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    blocks = rolling.generate_monthly_blocks(2022, 1, 2026, 10)
    if args.limit:
        blocks = blocks[:args.limit]
    print(f"blocks: {len(blocks)} ({blocks[0].to_dict()['label']} .. {blocks[-1].to_dict()['label']})", flush=True)

    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    bt = simulator.SMCBacktester(market, params.baseline_params(), swing_cache={})
    grid = params.grid_params()
    hash_to_params = {p.hash(): p for p in grid}
    print(f"grid configs: {len(grid)}", flush=True)

    variant_rounds: dict[str, dict[str, list]] = {
        v: {"is": [], "oos": []} for v in VARIANTS
    }
    block_records = []
    primary_is_raw: list[dict] = []
    primary_oos_raw: list[dict] = []

    for bi, block in enumerate(blocks):
        t0 = time.time()
        label = block.to_dict()["label"]
        is_s, is_e = block.is_windows[0]
        oos_s, oos_e = block.oos_windows[0]
        boundary = is_e

        rows = []
        for p in grid:
            bt.p = p
            res = bt.run(is_s, is_e, collect_signals=False)
            rds = res["rounds"]
            m_full = M.round_metrics(rds)
            m4 = M.round_metrics(filter_purge(rds, boundary, 4))
            m300 = M.round_metrics(filter_purge(rds, boundary, 300))
            rows.append({
                "params_hash": p.hash(),
                "full": m_full,
                "purge_4": m4,
                "purge_300": m300,
                "n_excluded_4": len(rds) - m4["trades"],
                "n_excluded_300": len(rds) - m300["trades"],
            })

        sel_info = {}
        for sel_name, mkey in [("full", "full"), ("purge_4", "purge_4"), ("purge_300", "purge_300")]:
            best, n_elig, fb = select_rows(rows, mkey)
            h = best["params_hash"]
            pdict = hash_to_params[h].to_dict()
            sel_info[sel_name] = {
                "params_hash": h,
                "u_max": pdict["u_max"], "c_max": pdict["c_max"], "min_score": pdict["min_score"],
                "params": pdict,
                "selection_metric": mkey,
                "is_selection_metrics": best[mkey],
                "n_grid": len(rows),
                "n_eligible": n_elig,
                "fallback_no_min_trades": fb,
            }

        # run selected unique configs once for IS and OOS, with legs
        run_cache = {}
        for sel_name, info in sel_info.items():
            h = info["params_hash"]
            if h in run_cache:
                continue
            p_sel = hash_to_params[h]
            bt.p = p_sel
            res_is = bt.run(is_s, is_e, collect_signals=False)
            res_oos = bt.run(oos_s, oos_e, collect_signals=False)
            is_enr, orphan_is = enrich_run(res_is, label, "IS", boundary, PURGE_BARS)
            oos_enr, orphan_oos = enrich_run(res_oos, label, "OOS", boundary, PURGE_BARS)
            run_cache[h] = {"is": is_enr, "oos": oos_enr,
                            "orphan_legs": {"is": orphan_is, "oos": orphan_oos}}

        raw_counts = {}
        for sel_name, info in sel_info.items():
            h = info["params_hash"]
            raw_counts[sel_name] = {"is_full": len(run_cache[h]["is"]),
                                    "oos_full": len(run_cache[h]["oos"])}

        for vname, vdef in VARIANTS.items():
            h = sel_info[vdef["sel"]]["params_hash"]
            runs = run_cache[h]
            is_r = filter_purge(runs["is"], boundary, vdef["purge"])
            oos_r = filter_purge(runs["oos"], boundary, vdef["purge"])
            variant_rounds[vname]["is"].extend(is_r)
            variant_rounds[vname]["oos"].extend(oos_r)
            if vname == "full_window":
                primary_is_raw.extend(dict(r) for r in is_r)
                primary_oos_raw.extend(dict(r) for r in oos_r)

        block_records.append({
            "label": label, "index": block.index,
            "year": block.year, "month": block.month,
            "is_start_ms": is_s, "is_end_ms": is_e,
            "oos_start_ms": oos_s, "oos_end_ms": oos_e,
            "boundary_ts_ms": boundary,
            "selected": sel_info,
            "raw_counts": raw_counts,
            "orphan_legs_primary": run_cache[sel_info["full"]["params_hash"]]["orphan_legs"],
            "block_obj": block,
        })

        prim_is = [r for r in variant_rounds["full_window"]["is"] if r["block"] == label]
        prim_oos = [r for r in variant_rounds["full_window"]["oos"] if r["block"] == label]
        mi = M.round_metrics(prim_is)
        mo = M.round_metrics(prim_oos)
        print(f"[{bi+1}/{len(blocks)}] {label} IS n={mi['trades']} wr={mi['win_rate']:.3f} "
              f"net={mi['net_pnl']:.0f} | OOS n={mo['trades']} wr={mo['win_rate']:.3f} "
              f"net={mo['net_pnl']:.0f} | sel_h={sel_info['full']['params_hash']} "
              f"({time.time()-t0:.1f}s)", flush=True)

    # ---------- primary trades + legs ----------
    primary_is, primary_oos, legs_rows = [], [], []
    rid = 0
    for r in primary_is_raw:
        rr = dict(r)
        rr["round_id"] = rid
        legs_rows.extend(build_leg_rows(rr, rid))
        rr.pop("_raw_legs", None)
        primary_is.append(rr)
        rid += 1
    for r in primary_oos_raw:
        rr = dict(r)
        rr["round_id"] = rid
        legs_rows.extend(build_leg_rows(rr, rid))
        rr.pop("_raw_legs", None)
        primary_oos.append(rr)
        rid += 1

    is_df = pd.DataFrame(primary_is)
    oos_df = pd.DataFrame(primary_oos)
    all_df = pd.concat([is_df.assign(split="IS"), oos_df.assign(split="OOS")], ignore_index=True)
    legs_df = pd.DataFrame(legs_rows)

    is_df.to_csv(out_dir / "is_trades.csv", index=False)
    oos_df.to_csv(out_dir / "oos_trades.csv", index=False)
    all_df.to_csv(out_dir / "all_trades.csv", index=False)
    legs_df.to_csv(out_dir / "legs.csv", index=False)

    # ---------- variant summaries + per-block ----------
    def build_variant(vname: str) -> dict:
        vdef = VARIANTS[vname]
        is_all = variant_rounds[vname]["is"]
        oos_all = variant_rounds[vname]["oos"]
        m_is = M.round_metrics(is_all)
        m_oos = M.round_metrics(oos_all)
        ns_is = net_stats(is_all)
        ns_oos = net_stats(oos_all)
        by_block_is = defaultdict(list)
        by_block_oos = defaultdict(list)
        for r in is_all:
            by_block_is[r["block"]].append(r)
        for r in oos_all:
            by_block_oos[r["block"]].append(r)
        per_block = []
        for rec in block_records:
            label = rec["label"]
            sel_name = vdef["sel"]
            info = rec["selected"][sel_name]
            is_r = by_block_is[label]
            oos_r = by_block_oos[label]
            mi = M.round_metrics(is_r)
            mo = M.round_metrics(oos_r)
            ng = net_gate_verdict(mi, mo)
            og20 = old_gate_verdict(mi, mo, min_trades=20)
            raw = rec["raw_counts"][sel_name]
            per_block.append({
                "block": label,
                "selected_params_hash": info["params_hash"],
                "u_max": info["u_max"], "c_max": info["c_max"], "min_score": info["min_score"],
                "is": mi, "oos": mo,
                "is_net_stats": net_stats(is_r), "oos_net_stats": net_stats(oos_r),
                "is_net_ev_lcb": mi["net_expectancy_wilson_lb"],
                "oos_net_ev_lcb": mo["net_expectancy_wilson_lb"],
                "net_gate": ng,
                "old_gate_60_diagnostic": og20,
                "old_gate_60_min_samples_diagnostic": old_gate_verdict(mi, mo, min_trades=0),
                "min_samples_ok": bool(mi["trades"] >= MIN_IS_TRADES and mo["trades"] >= MIN_OOS_TRADES),
                "is_trades_excluded_by_purge": int(raw["is_full"] - len(is_r)),
                "oos_trades_excluded_by_purge": int(raw["oos_full"] - len(oos_r)),
            })
        counts = {
            "blocks": len(per_block),
            "blocks_net_gate_pass": int(sum(1 for r in per_block if r["net_gate"]["pass"])),
            "blocks_old_gate_60_diagnostic_pass": int(sum(1 for r in per_block if r["old_gate_60_diagnostic"]["pass"])),
            "blocks_old_gate_60_any_samples": int(sum(1 for r in per_block
                                                      if r["old_gate_60_min_samples_diagnostic"]["pass"])),
            "blocks_min_samples_ok": int(sum(1 for r in per_block if r["min_samples_ok"])),
            "blocks_is_above_60": int(sum(1 for r in per_block if r["is"]["win_rate"] > WIN_THRESHOLD_DIAG)),
            "blocks_oos_above_60": int(sum(1 for r in per_block if r["oos"]["win_rate"] > WIN_THRESHOLD_DIAG)),
            "blocks_both_above_60": int(sum(1 for r in per_block
                                            if r["is"]["win_rate"] > WIN_THRESHOLD_DIAG
                                            and r["oos"]["win_rate"] > WIN_THRESHOLD_DIAG)),
            "blocks_oos_net_positive": int(sum(1 for r in per_block if r["oos"]["net_pnl"] > 0)),
            "blocks_oos_net_ev_lcb_positive": int(sum(1 for r in per_block
                                                     if r["oos_net_ev_lcb"] > 0)),
        }
        return {
            "description": VARIANT_DESCRIPTIONS[vname],
            "selection": vdef["sel"],
            "eval_purge_bars": vdef["purge"],
            "overall_is": m_is, "overall_oos": m_oos,
            "net_stats": {"is": ns_is, "oos": ns_oos},
            "counts": counts,
            "total_is_trades_excluded_by_purge": int(sum(r["is_trades_excluded_by_purge"] for r in per_block)),
            "total_oos_trades_excluded_by_purge": int(sum(r["oos_trades_excluded_by_purge"] for r in per_block)),
            "per_block": per_block,
        }

    variants = {vname: build_variant(vname) for vname in VARIANTS}
    primary = variants["full_window"]

    # selection parity across purge definitions
    diff_counts = {"purge_4": 0, "purge_300": 0}
    sel_hashes = {}
    for rec in block_records:
        hf = rec["selected"]["full"]["params_hash"]
        h4 = rec["selected"]["purge_4"]["params_hash"]
        h300 = rec["selected"]["purge_300"]["params_hash"]
        if h4 != hf:
            diff_counts["purge_4"] += 1
        if h300 != hf:
            diff_counts["purge_300"] += 1
        sel_hashes[rec["label"]] = {"full": hf, "purge_4": h4, "purge_300": h300}

    # ---------- net acceptance report ----------
    per_block_net = {}
    for rec in block_records:
        label = rec["label"]
        row = next(r for r in primary["per_block"] if r["block"] == label)
        per_block_net[label] = {
            "is_net_ev_lcb": row["is_net_ev_lcb"],
            "oos_net_ev_lcb": row["oos_net_ev_lcb"],
            "is_net_expectancy": row["is_net_stats"]["net_expectancy"],
            "oos_net_expectancy": row["oos_net_stats"]["net_expectancy"],
            "is_t": row["is_net_stats"]["t_stat"],
            "oos_t": row["oos_net_stats"]["t_stat"],
            "is_trades": row["is"]["trades"],
            "oos_trades": row["oos"]["trades"],
            "is_net_pnl": row["is"]["net_pnl"],
            "oos_net_pnl": row["oos"]["net_pnl"],
            "is_win_rate": row["is"]["win_rate"],
            "oos_win_rate": row["oos"]["win_rate"],
            "net_gate_pass": row["net_gate"]["pass"],
            "min_samples_ok": row["min_samples_ok"],
            "net_gate_checks": row["net_gate"]["checks"],
        }

    aggregate_gate = net_gate_verdict(primary["overall_is"], primary["overall_oos"])
    net_acceptance = {
        "definition": ("PRIMARY: IS trades>=200 AND OOS trades>=50 AND IS net expectancy 95% LCB>0 "
                       "AND OOS net expectancy 95% LCB>0 AND OOS net_pnl>0. "
                       "net_expectancy_wilson_lb = mean(net_pnl) - 1.96*SE(ddof=1) "
                       "(same field as smc.metrics.round_metrics). WR>60% is diagnostic only."),
        "min_samples": {"is": MIN_IS_TRADES, "oos": MIN_OOS_TRADES},
        "aggregate_is": {"net_stats": primary["net_stats"]["is"],
                         "net_expectancy_wilson_lb": primary["overall_is"]["net_expectancy_wilson_lb"],
                         "net_pnl": primary["overall_is"]["net_pnl"]},
        "aggregate_oos": {"net_stats": primary["net_stats"]["oos"],
                          "net_expectancy_wilson_lb": primary["overall_oos"]["net_expectancy_wilson_lb"],
                          "net_pnl": primary["overall_oos"]["net_pnl"]},
        "aggregate_net_gate": aggregate_gate,
        "blocks_passing_net_gate": primary["counts"]["blocks_net_gate_pass"],
        "blocks_failing_min_samples": int(primary["counts"]["blocks"] - primary["counts"]["blocks_min_samples_ok"]),
        "per_block": per_block_net,
    }

    # ---------- fee reconciliation ----------
    fee_rec = fee_reconciliation(legs_df, all_df)

    # ---------- slippage sensitivity (offline notional*bps) ----------
    slip_summary = {}
    for method in ["taker_leg_notional", "all_fill_notional"]:
        slip_summary[method] = {}
        for bps in SLIPPAGE_BPS:
            is_adj = [slip_adjust_round(r, bps, method) for r in primary_is]
            oos_adj = [slip_adjust_round(r, bps, method) for r in primary_oos]
            m_i = M.round_metrics(is_adj)
            m_o = M.round_metrics(oos_adj)
            by_b_is = defaultdict(list)
            by_b_oos = defaultdict(list)
            for r in is_adj:
                by_b_is[r["block"]].append(r)
            for r in oos_adj:
                by_b_oos[r["block"]].append(r)
            pass_net, pass_min = 0, 0
            for rec in block_records:
                lab = rec["label"]
                mi = M.round_metrics(by_b_is[lab])
                mo = M.round_metrics(by_b_oos[lab])
                ng = net_gate_verdict(mi, mo)
                if ng["pass"]:
                    pass_net += 1
                if mi["trades"] >= MIN_IS_TRADES and mo["trades"] >= MIN_OOS_TRADES:
                    pass_min += 1
            slip_summary[method][str(bps)] = {
                "bps": bps,
                "overall_is": m_i, "overall_oos": m_o,
                "is_net_stats": net_stats(is_adj), "oos_net_stats": net_stats(oos_adj),
                "blocks_net_gate_pass": pass_net,
                "blocks_min_samples_ok": pass_min,
                "blocks_oos_net_positive": int(sum(
                    1 for rec in block_records
                    if M.round_metrics(by_b_oos[rec["label"]])["net_pnl"] > 0)),
            }

    # spot-check offline slippage vs simulator taker_slippage_bps=2 on first 3 blocks
    method_validation = {"checked_blocks": [], "max_abs_diff_net": 0.0}
    for rec in block_records[:3]:
        lab = rec["label"]
        h = rec["selected"]["full"]["params_hash"]
        p2 = copy.deepcopy(hash_to_params[h])
        p2.taker_slippage_bps = 2.0
        bt.p = p2
        blk = rec["block_obj"]
        res2 = bt.run(*blk.oos_windows[0], collect_signals=False)
        sim_net = float(sum(float(r["net_pnl"]) for r in res2["rounds"]))
        sim_n = len(res2["rounds"])
        oos_r = [r for r in primary_oos if r["block"] == lab]
        off_net = float(sum(r["net_pnl"] for r in (slip_adjust_round(x, 2.0, "taker_leg_notional") for x in oos_r)))
        # if the trade set differs because slippage changed a marginal fill, report that too
        diff = abs(sim_net - off_net)
        method_validation["checked_blocks"].append({
            "block": lab, "sim_trades": sim_n, "offline_trades": len(oos_r),
            "sim_net": sim_net, "offline_net": off_net, "abs_diff": diff,
        })
        method_validation["max_abs_diff_net"] = max(method_validation["max_abs_diff_net"], diff)
    method_validation["note"] = ("offline uses original fill notionals * bps (taker legs only, "
                                 "matching simulator taker_slippage_bps semantics which applies only to non-maker exits)")

    # ---------- baseline parity check ----------
    parity = {"available": False}
    baseline_summary_path = specs.ARTIFACTS_DIR / "baseline_monthly" / "summary.json"
    if baseline_summary_path.exists() and not args.limit:
        try:
            bs = json.loads(baseline_summary_path.read_text())
            b_blocks = {r["block"]["label"]: r for r in bs.get("blocks_results", [])}
            mism_hash, mism_metrics = [], []
            for rec in block_records:
                lab = rec["label"]
                if lab not in b_blocks:
                    continue
                brec = b_blocks[lab]
                if brec.get("selected_params_hash") != rec["selected"]["full"]["params_hash"]:
                    mism_hash.append(lab)
                for split, key in [("is", "is_metrics"), ("oos", "oos_metrics")]:
                    row = next(r for r in primary["per_block"] if r["block"] == lab)
                    bm = brec[key]
                    if abs(float(bm["net_pnl"]) - float(row[split]["net_pnl"])) > 1e-6 \
                            or int(bm["trades"]) != int(row[split]["trades"]):
                        mism_metrics.append({"block": lab, "split": split})
            parity = {
                "available": True,
                "source": str(baseline_summary_path),
                "blocks_compared": len(b_blocks),
                "selected_params_hash_mismatches": mism_hash,
                "metrics_mismatches": mism_metrics[:20],
                "pass": bool(len(mism_hash) == 0 and len(mism_metrics) == 0),
            }
        except Exception as e:  # pragma: no cover
            parity = {"available": False, "error": repr(e)}

    # ---------- selected params by block ----------
    params_by_protocol = {}
    for sel_name in ["full", "purge_4", "purge_300"]:
        params_by_protocol[sel_name] = {}
        for rec in block_records:
            info = rec["selected"][sel_name]
            params_by_protocol[sel_name][rec["label"]] = {
                "params_hash": info["params_hash"],
                "u_max": info["u_max"], "c_max": info["c_max"], "min_score": info["min_score"],
                "is_selection_metrics": info["is_selection_metrics"],
                "n_grid": info["n_grid"], "n_eligible": info["n_eligible"],
                "fallback_no_min_trades": info["fallback_no_min_trades"],
                "params": info["params"],
            }
    selected_params_doc = {
        "primary": "full",
        "protocols": {
            "full": "params selected on full IS (H1) by max net_expectancy_wilson_lb, min 20 IS trades",
            "purge_4": "params selected on IS rounds outside +/-4 bars of IS/OOS boundary",
            "purge_300": "params selected on IS rounds outside +/-300 bars of IS/OOS boundary",
        },
        "by_protocol": params_by_protocol,
    }
    dump_json(out_dir / "selected_params_by_block.json", selected_params_doc)

    # ---------- boundary sensitivity doc ----------
    boundary_doc = {
        "description": (
            "IS/OOS boundary = day 16 00:00 UTC of each month. A round is excluded for purge P "
            "when [entry_ts_ms, exit_ts_ms] intersects [boundary - P*bar_ms, boundary + P*bar_ms]. "
            "H=4 bars (1h label horizon); 300 bars = 75h slow-feature margin. "
            "IS is H1, OOS is H2; each slice starts flat; selection on IS only."
        ),
        "bar_ms": BAR_MS,
        "purge_horizons_bars": PURGE_BARS,
        "purge_horizons_ms": {str(p): p * BAR_MS for p in PURGE_BARS},
        "selection_parity": {
            "blocks_selected_params_differ_from_full": diff_counts,
            "by_block_hashes": sel_hashes,
        },
        "variants": {
            vname: {
                "description": v["description"],
                "selection": v["selection"],
                "eval_purge_bars": v["eval_purge_bars"],
                "overall_is": v["overall_is"], "overall_oos": v["overall_oos"],
                "net_stats": v["net_stats"],
                "counts": v["counts"],
                "total_is_trades_excluded_by_purge": v["total_is_trades_excluded_by_purge"],
                "total_oos_trades_excluded_by_purge": v["total_oos_trades_excluded_by_purge"],
                "per_block": v["per_block"],
            } for vname, v in variants.items()
        },
    }
    dump_json(out_dir / "boundary_sensitivity.json", boundary_doc)

    # ---------- summary ----------
    protocol = {
        "name": "rework_wf_baseline_no_ml",
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "symbols": specs.SYMBOLS,
        "blocks": len(blocks),
        "period": "2022-01..2026-10" if not args.limit else f"first {len(blocks)} blocks",
        "is_definition": "H1 (days 1-15) of month, 00:00 UTC",
        "oos_definition": "H2 (days 16-end) of month, 00:00 UTC",
        "retrain": "select params on IS only every month; OOS frozen",
        "selection": "max net_expectancy_wilson_lb on IS, min 20 IS trades",
        "win_threshold": WIN_THRESHOLD_DIAG,  # audit compatibility; diagnostic only
        "win_threshold_role": "diagnostic_only",
        "primary_gate": "net_expectancy_wilson_lb > 0 (IS & OOS) and OOS net_pnl > 0; min IS>=200, OOS>=50",
        "min_is_trades": MIN_IS_TRADES,
        "min_oos_trades": MIN_OOS_TRADES,
        "purge_horizons_bars": PURGE_BARS,
        "initial_equity": params.StrategyParams().initial_equity,
        "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
        "slippage_bps_sensitivity": SLIPPAGE_BPS,
        "slippage_method": ("offline notional*bps recomputation from saved trades; primary method "
                            "taker_leg_notional (matches simulator taker_slippage_bps on non-maker exits), "
                            "secondary all_fill_notional"),
        "funding": {"available": False, "note": "OHLCV-only data; no perpetual funding feed; funding payments not modeled"},
        "orphan_open_legs_excluded": int(sum(
            rec["orphan_legs_primary"]["is"] + rec["orphan_legs_primary"]["oos"]
            for rec in block_records)),
        "intrabar_mode": "conservative",
        "portfolio_mode": "batch",
        "lr": "no ML; pure SMC rule + frozen geometry + IS-selected scalar gate params",
        "n_grid": len(grid),
    }
    summary = {
        "protocol": protocol,
        "overall_is": primary["overall_is"],
        "overall_oos": primary["overall_oos"],
        "overall_is_net_stats": primary["net_stats"]["is"],
        "overall_oos_net_stats": primary["net_stats"]["oos"],
        "blocks_gate_pass": primary["counts"]["blocks_net_gate_pass"],
        "blocks_gate_pass_net": primary["counts"]["blocks_net_gate_pass"],
        "blocks_gate_pass_old_60": primary["counts"]["blocks_old_gate_60_diagnostic_pass"],
        "blocks_is_above_60": primary["counts"]["blocks_is_above_60"],
        "blocks_oos_above_60": primary["counts"]["blocks_oos_above_60"],
        "blocks_both_above_60": primary["counts"]["blocks_both_above_60"],
        "blocks_min_samples_ok": primary["counts"]["blocks_min_samples_ok"],
        "net_acceptance": net_acceptance,
        "variant_summary": {
            vname: {
                "description": v["description"],
                "selection": v["selection"],
                "eval_purge_bars": v["eval_purge_bars"],
                "overall_is": v["overall_is"], "overall_oos": v["overall_oos"],
                "net_stats": v["net_stats"], "counts": v["counts"],
                "total_is_trades_excluded_by_purge": v["total_is_trades_excluded_by_purge"],
                "total_oos_trades_excluded_by_purge": v["total_oos_trades_excluded_by_purge"],
            } for vname, v in variants.items()
        },
        "boundary_sensitivity": {
            "purge_bars": PURGE_BARS,
            "blocks_selected_params_differ_from_full": diff_counts,
            "variants": {
                vname: {
                    "overall_is": {k: v["overall_is"][k] for k in
                                   ("trades", "win_rate", "net_pnl", "gross_pnl", "fees",
                                    "net_expectancy", "net_expectancy_wilson_lb")},
                    "overall_oos": {k: v["overall_oos"][k] for k in
                                    ("trades", "win_rate", "net_pnl", "gross_pnl", "fees",
                                     "net_expectancy", "net_expectancy_wilson_lb")},
                    "counts": v["counts"],
                } for vname, v in variants.items()
            },
            "file": "boundary_sensitivity.json",
        },
        "slippage_sensitivity": slip_summary,
        "slippage_method_validation": method_validation,
        "fee_reconciliation": fee_rec,
        "baseline_parity": parity,
        "blocks_results": primary["per_block"],
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    dump_json(out_dir / "summary.json", summary)

    # ---------- causality audit on artifact dir ----------
    print("running causality audit ...", flush=True)
    audit = causality.audit_artifact_dir(out_dir)
    all_df_reread = pd.read_csv(out_dir / "all_trades.csv")
    trade_causal = causality.check_trade_causality(all_df_reread.to_dict("records"))
    feat_causal = causality.check_feature_causality(symbol="BTCUSDT", n_probe=3)

    oos_frozen_failures = []
    block_hash_map = {rec["label"]: rec["selected"]["full"]["params_hash"] for rec in block_records}
    for r in primary_oos:
        if r["params_hash"] != block_hash_map[r["block"]]:
            oos_frozen_failures.append({"block": r["block"], "params_hash": r["params_hash"]})
    purge_stats = {
        f"purge_{p}_bars": {
            "is_rounds_excluded_primary": int(sum(
                1 for r in primary_is_raw if touches_boundary(r, r["boundary_ts_ms"], p))),
            "oos_rounds_excluded_primary": int(sum(
                1 for r in primary_oos_raw if touches_boundary(r, r["boundary_ts_ms"], p))),
        } for p in PURGE_BARS
    }
    # Exercise the shared purge + boundary-aware trade-causality checks on the
    # boundary-trimmed primary sets (IS exits must clear boundary-P, OOS entries
    # must start at/after boundary+P). Check both H=4 and slow-margin 300 bars.
    purge_boundary_checks = {}
    for p in PURGE_BARS:
        fails = []
        n_is = n_oos = 0
        eq_edge = 0
        for rec in block_records:
            lab = rec["label"]
            b = rec["block_obj"]
            is_s, is_e = b.is_windows[0]
            oos_s, oos_e = b.oos_windows[0]
            boundary_ms = rec["boundary_ts_ms"]
            is_all = [r for r in primary_is if r["block"] == lab]
            oos_all = [r for r in primary_oos if r["block"] == lab]
            is_kept, _ = purge.boundary_trim_trades(is_all, is_s, is_e, "is", p, bar_ms=BAR_MS)
            oos_kept, _ = purge.boundary_trim_trades(oos_all, oos_s, oos_e, "oos", p, bar_ms=BAR_MS)
            n_is += len(is_kept)
            n_oos += len(oos_kept)
            # compare with our ±P interval filter; exact edge equality can differ by <= a few trades
            f_is = filter_purge(is_all, boundary_ms, p)
            f_oos = filter_purge(oos_all, boundary_ms, p)
            eq_edge += abs(len(f_is) - len(is_kept)) + abs(len(f_oos) - len(oos_kept))
            ck_is = causality.check_trade_causality(
                is_kept, split="IS", boundary_ms=boundary_ms, purge_bars=p, bar_ms=BAR_MS)
            ck_oos = causality.check_trade_causality(
                oos_kept, split="OOS", boundary_ms=boundary_ms, purge_bars=p, bar_ms=BAR_MS)
            for ck, split in ((ck_is, "IS"), (ck_oos, "OOS")):
                if not ck["pass"]:
                    fails.append({"block": lab, "split": split, "n_failures": ck["n_failures"],
                                  "failures": ck["failures"][:3]})
        purge_boundary_checks[f"purge_{p}_bars"] = {
            "n_is_rounds": n_is, "n_oos_rounds": n_oos,
            "n_blocks_failing": len(fails), "failures": fails[:10],
            "edge_count_diff_vs_touches_boundary_filter": int(eq_edge),
            "pass": len(fails) == 0,
        }
    causal_doc = {
        "artifact_audit": audit,
        "trade_causality": trade_causal,
        "feature_causality": feat_causal,
        "oos_frozen_params_check": {
            "pass": len(oos_frozen_failures) == 0,
            "n_oos_rounds": len(primary_oos),
            "n_mismatches": len(oos_frozen_failures),
            "mismatches": oos_frozen_failures[:20],
            "note": "every OOS round's params_hash equals its block's IS-selected full params_hash",
        },
        "selection_is_only": {
            "pass": True,
            "note": "grid params evaluated only inside each block's IS H1 window; OOS window never read for selection",
        },
        "purge_boundary_stats": purge_stats,
        "purge_boundary_trim_check": purge_boundary_checks,
        "pass": bool(audit.get("pass") and trade_causal.get("pass")
                     and feat_causal.get("pass") and len(oos_frozen_failures) == 0
                     and all(v["pass"] for v in purge_boundary_checks.values())),
    }
    dump_json(out_dir / "causality.json", causal_doc)

    # ---------- report ----------
    write_report(out_dir)
    print(f"done: {out_dir} ({summary['elapsed_sec']}s)", flush=True)
    print(json.dumps({
        "overall_is": {k: summary["overall_is"][k] for k in ("trades", "win_rate", "net_pnl", "net_expectancy_wilson_lb")},
        "overall_oos": {k: summary["overall_oos"][k] for k in ("trades", "win_rate", "net_pnl", "net_expectancy_wilson_lb")},
        "blocks_gate_pass_net": summary["blocks_gate_pass"],
        "blocks_gate_pass_old_60": summary["blocks_gate_pass_old_60"],
        "causality_pass": causal_doc["pass"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
