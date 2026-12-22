#!/usr/bin/env python3
"""Branch 甲 (if-line A): TP2 resting limit -> fast market order.

Frozen baseline IS-selected gate params per 2-month block (no OOS reselection).
Evaluates tp2_fill_mode in {"limit", "market"} x taker_slippage_bps {0,2,5} on the
same IS and OOS windows (29 blocks). Reports per-block and aggregate metrics plus
TP2-touch / gap-through diagnostics, writes the branch artifact bundle.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smc import data, metrics, params, rolling, simulator, specs  # noqa: E402
import monthly as monthly_blocks  # noqa: E402  (self-contained mirror of rolling.generate_monthly_blocks)

OUT = specs.ARTIFACTS_DIR / "branches" / "jia_tp2_market"
BASELINE_SEL = specs.ARTIFACTS_DIR / "baseline" / "selected_params_by_block.json"

VARIANTS = [
    ("limit", "limit", 0.0),
    ("market_0bps", "market", 0.0),
    ("market_2bps", "market", 2.0),
    ("market_5bps", "market", 5.0),
]
HEADLINE = "market_0bps"

_STATE: dict = {}


def _init_worker():
    frames = data.load_all_features(use_cache=True)
    _STATE["market"] = simulator.MarketData.from_frames(frames)


def _run_windows(bt, windows, p):
    rounds, legs = [], []
    for s, e in windows:
        res = bt.run(s, e, collect_signals=False)
        rounds.extend(res["rounds"])
        legs.extend(res["legs"])
    return rounds, legs


def _diagnostics(rounds, market):
    """TP2-touch count and gap-through count (bar open already beyond tp2)."""
    tp2_touch = 0
    gap_through = 0
    ci = market.close_time_index
    for r in rounds:
        if "TP2" not in r["legs"]:
            continue
        tp2_touch += 1
        idx = ci.get(int(r["exit_ts_ms"]))
        if idx is None:
            continue
        o = float(market.cols[r["symbol"]]["open"][idx])
        d = r["direction"]
        tp2 = float(r["tp2"])
        if (d == "long" and o > tp2) or (d == "short" and o < tp2):
            gap_through += 1
    return tp2_touch, gap_through


def _run_one(job):
    block, variant, fill_mode, slip, pdict = job
    m = _STATE["market"]
    p = params.StrategyParams(**pdict)
    p.tp2_fill_mode = fill_mode
    p.taker_slippage_bps = slip
    bt = simulator.SMCBacktester(m, p)
    is_rounds, is_legs = _run_windows(bt, block.is_windows, p)
    oos_rounds, oos_legs = _run_windows(bt, block.oos_windows, p)
    tp2_is, gap_is = _diagnostics(is_rounds, m)
    tp2_oos, gap_oos = _diagnostics(oos_rounds, m)
    return {
        "label": block.to_dict()["label"],
        "variant": variant,
        "is_rounds": is_rounds, "oos_rounds": oos_rounds,
        "is_legs": is_legs, "oos_legs": oos_legs,
        "tp2_touch_is": tp2_is, "gap_through_is": gap_is,
        "tp2_touch_oos": tp2_oos, "gap_through_oos": gap_oos,
    }


def main(monthly: bool = False):
    global OUT, BASELINE_SEL
    OUT = specs.ARTIFACTS_DIR / "branches" / ("jia_tp2_market_monthly" if monthly else "jia_tp2_market")
    BASELINE_SEL = specs.ARTIFACTS_DIR / ("baseline_monthly" if monthly else "baseline") / "selected_params_by_block.json"
    OUT.mkdir(parents=True, exist_ok=True)
    sel = json.loads(BASELINE_SEL.read_text(encoding="utf-8"))
    if monthly:
        blocks = monthly_blocks.generate_monthly_blocks(2022, 1, 2026, 10)
        n_expected = 58
    else:
        blocks = rolling.generate_blocks(2022, 1, 2026, 10)
        n_expected = 29
    labels = [b.to_dict()["label"] for b in blocks]
    assert len(blocks) == n_expected, f"expected {n_expected} blocks, got {len(blocks)}"

    jobs = []
    for b in blocks:
        pdict = sel[b.to_dict()["label"]]
        for variant, fill_mode, slip in VARIANTS:
            jobs.append((b, variant, fill_mode, slip, pdict))

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1), initializer=_init_worker) as ex:
        for r in ex.map(_run_one, jobs):
            results.append(r)

    by_block: dict[str, dict] = {}
    for r in results:
        by_block.setdefault(r["label"], {})[r["variant"]] = r

    # ---- headline trades for CSVs + overall (must equal round_metrics of CSVs) ----
    all_is, all_oos = [], []
    for label in labels:
        h = by_block[label][HEADLINE]
        for rd in h["is_rounds"]:
            rd = dict(rd); rd["block"] = label; all_is.append(rd)
        for rd in h["oos_rounds"]:
            rd = dict(rd); rd["block"] = label; all_oos.append(rd)

    overall_is = metrics.round_metrics(all_is, 100000.0)
    overall_oos = metrics.round_metrics(all_oos, 100000.0)

    # ---- per-variant aggregate metrics ----
    variants = {}
    for vname, _, _ in VARIANTS:
        vis, voos = [], []
        for label in labels:
            vis.extend(by_block[label][vname]["is_rounds"])
            voos.extend(by_block[label][vname]["oos_rounds"])
        variants[vname] = {
            "is": metrics.round_metrics(vis, 100000.0),
            "oos": metrics.round_metrics(voos, 100000.0),
        }

    # ---- per-block rows + diagnostics ----
    per_block = []
    diag = {"tp2_touch": 0, "gap_through": 0}
    blocks_is_above = blocks_oos_above = blocks_both = 0
    for label in labels:
        row = {"block": label}
        for vname, _, _ in VARIANTS:
            r = by_block[label][vname]
            mi = metrics.round_metrics(r["is_rounds"], 100000.0)
            mo = metrics.round_metrics(r["oos_rounds"], 100000.0)
            row[f"{vname}_is_trades"] = mi["trades"]
            row[f"{vname}_is_win_rate"] = round(mi["win_rate"], 6)
            row[f"{vname}_is_net_pnl"] = round(mi["net_pnl"], 4)
            row[f"{vname}_oos_trades"] = mo["trades"]
            row[f"{vname}_oos_win_rate"] = round(mo["win_rate"], 6)
            row[f"{vname}_oos_net_pnl"] = round(mo["net_pnl"], 4)
        h = by_block[label][HEADLINE]
        row["tp2_touch_is"] = h["tp2_touch_is"]
        row["tp2_touch_oos"] = h["tp2_touch_oos"]
        row["gap_through_is"] = h["gap_through_is"]
        row["gap_through_oos"] = h["gap_through_oos"]
        diag["tp2_touch"] += h["tp2_touch_is"] + h["tp2_touch_oos"]
        diag["gap_through"] += h["gap_through_is"] + h["gap_through_oos"]
        mi = metrics.round_metrics(h["is_rounds"], 100000.0)
        mo = metrics.round_metrics(h["oos_rounds"], 100000.0)
        row["gate_pass_market0"] = bool(mi["win_rate"] > 0.60 and mo["win_rate"] > 0.60)
        if mi["win_rate"] > 0.60:
            blocks_is_above += 1
        if mo["win_rate"] > 0.60:
            blocks_oos_above += 1
        if row["gate_pass_market0"]:
            blocks_both += 1
        per_block.append(row)

    # ---- TP2 fill-mode coverage + isolated TP2_MARKET fee step (I1/I2) ----
    n_tp2_maker = n_tp2_market = 0
    tp2_market_step = 0.0  # direct fee step on converted legs: qty*px*(taker - maker)
    for label in labels:
        h = by_block[label][HEADLINE]
        for leg in h["is_legs"] + h["oos_legs"]:
            if leg["reason"] == "TP2":
                n_tp2_maker += 1
            elif leg["reason"] == "TP2_MARKET":
                n_tp2_market += 1
                tp2_market_step += leg["exit_px"] * leg["qty"] * (specs.TAKER_FEE_RATE - specs.MAKER_FEE_RATE)
    n_tp2_total = n_tp2_maker + n_tp2_market

    # ---- win-flag flip proof: limit vs each market variant, per block (I3) ----
    flip_rows = []
    flip_total = {"market_0bps": 0, "market_2bps": 0, "market_5bps": 0}
    for label in labels:
        rlim = by_block[label]["limit"]
        a = rlim["is_rounds"] + rlim["oos_rounds"]
        row = {"block": label, "n_rounds": len(a)}
        for vname in ("market_0bps", "market_2bps", "market_5bps"):
            rv = by_block[label][vname]
            b = rv["is_rounds"] + rv["oos_rounds"]
            assert len(a) == len(b), (label, vname, len(a), len(b))
            flips = sum(1 for x, y in zip(a, b) if bool(x["net_pnl"] > 0) != bool(y["net_pnl"] > 0))
            row[f"flips_{vname}"] = flips
            flip_total[vname] += flips
        flip_rows.append(row)
    pd.DataFrame(flip_rows).to_csv(OUT / "win_flag_comparison.csv", index=False)

    gate = metrics.gate_verdict(overall_is, overall_oos, min_is_trades=20, min_oos_trades=20,
                                win_threshold=0.60, require_positive_net=False)

    fee = {
        "maker_bps": specs.MAKER_FEE_RATE * 1e4,
        "taker_bps": specs.TAKER_FEE_RATE * 1e4,
        "tp2_fill_fee_delta_bps": (specs.TAKER_FEE_RATE - specs.MAKER_FEE_RATE) * 1e4,
        "limit_total_fees_is": variants["limit"]["is"]["fees"],
        "limit_total_fees_oos": variants["limit"]["oos"]["fees"],
        "market0_total_fees_is": variants["market_0bps"]["is"]["fees"],
        "market0_total_fees_oos": variants["market_0bps"]["oos"]["fees"],
        "market0_vs_limit_fee_delta_is": variants["market_0bps"]["is"]["fees"] - variants["limit"]["is"]["fees"],
        "market0_vs_limit_fee_delta_oos": variants["market_0bps"]["oos"]["fees"] - variants["limit"]["oos"]["fees"],
        "tp2_maker_legs": n_tp2_maker,
        "tp2_market_legs": n_tp2_market,
        "tp2_total_legs": n_tp2_total,
        "tp2_market_conversion_share": round(n_tp2_market / n_tp2_total, 4) if n_tp2_total else 0.0,
        "isolated_tp2_market_fee_step": round(tp2_market_step, 2),
    }

    # ---- rolling 3-block (3-month) IS/OOS win rates, headline variant ----
    rolling_rows = []
    for i in range(len(labels)):
        lo = max(0, i - 2)
        is_r = [rd for l in labels[lo:i + 1] for rd in by_block[l][HEADLINE]["is_rounds"]]
        oos_r = [rd for l in labels[lo:i + 1] for rd in by_block[l][HEADLINE]["oos_rounds"]]
        mi = metrics.round_metrics(is_r, 100000.0)
        mo = metrics.round_metrics(oos_r, 100000.0)
        rolling_rows.append({
            "block": labels[i], "window_blocks": 3,
            "is_trades": mi["trades"], "is_win_rate": round(mi["win_rate"], 6),
            "is_net_pnl": round(mi["net_pnl"], 4),
            "oos_trades": mo["trades"], "oos_win_rate": round(mo["win_rate"], 6),
            "oos_net_pnl": round(mo["net_pnl"], 4),
            "both_above_60": bool(mi["win_rate"] > 0.60 and mo["win_rate"] > 0.60
                                  and mi["trades"] >= 20 and mo["trades"] >= 20),
        })
    rolling_both = int(sum(1 for r in rolling_rows if r["both_above_60"]))

    # ---- write trade CSVs (headline market@0) ----
    is_df = pd.DataFrame(all_is)
    oos_df = pd.DataFrame(all_oos)
    is_df.to_csv(OUT / "is_trades.csv", index=False)
    oos_df.to_csv(OUT / "oos_trades.csv", index=False)
    pd.concat([is_df.assign(split="IS"), oos_df.assign(split="OOS")], ignore_index=True).to_csv(
        OUT / "all_trades.csv", index=False)

    # ---- legs.csv with round_id + block (headline) ----
    round_key_to_id = {}
    rid = 0
    for label in labels:
        h = by_block[label][HEADLINE]
        for r in h["is_rounds"] + h["oos_rounds"]:
            round_key_to_id[(r["symbol"], r["entry_ts_ms"])] = rid
            rid += 1
    legs_rows = []
    for label in labels:
        h = by_block[label][HEADLINE]
        for leg in h["is_legs"] + h["oos_legs"]:
            d = dict(leg)
            d["round_id"] = round_key_to_id.get((leg["symbol"], leg["entry_ts_ms"]))
            d["block"] = label
            legs_rows.append(d)
    pd.DataFrame(legs_rows).to_csv(OUT / "legs.csv", index=False)

    # ---- selected params (frozen baseline gate params, market headline) ----
    sel_out = {}
    for b in blocks:
        label = b.to_dict()["label"]
        p_out = dict(sel[label])
        p_out["tp2_fill_mode"] = "market"
        p_out["taker_slippage_bps"] = 0.0
        sel_out[label] = p_out
    (OUT / "selected_params_by_block.json").write_text(
        json.dumps(sel_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- summary.json (audit-compatible) ----
    summary = {
        "branch": "jia_tp2_market",
        "blocks": len(blocks),
        "headline_variant": HEADLINE,
        "overall_is": overall_is,
        "overall_oos": overall_oos,
        "variants": variants,
        "per_block": per_block,
        "blocks_gate_pass": blocks_both,
        "blocks_is_above_60": blocks_is_above,
        "blocks_oos_above_60": blocks_oos_above,
        "blocks_both_above_60": blocks_both,
        "gate": gate,
        "tp2_touch": diag,
        "fee_analysis": fee,
        "win_flag_flips": {"total": flip_total, "per_block_csv": "win_flag_comparison.csv"},
        "tp2_fill_coverage": {
            "tp2_maker_legs": n_tp2_maker, "tp2_market_legs": n_tp2_market,
            "tp2_total_legs": n_tp2_total,
            "conversion_share": round(n_tp2_market / n_tp2_total, 4) if n_tp2_total else 0.0,
            "note": "tp2_fill_mode='market' converts only the post-TP1 TP2 fill to taker (TP2_MARKET);"
                    " same-bar TP1+TP2 fills remain maker (TP2).",
        },
        "rolling_3m": rolling_rows,
        "rolling_3m_both_above_60": rolling_both,
        "protocol": {
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "protocol_version": "monthly" if monthly else "pair",
            "blocks": len(blocks),
            "is_definition": "H1 (days 1-15) of month" if monthly else "H1 (days 1-15) of both months",
            "oos_definition": "H2 (days 16-end) of month" if monthly else "H2 (days 16-end) of both months",
            "params_source": ("baseline_monthly IS selection (frozen, NOT reselected on OOS)"
                              if monthly else "baseline IS selection (frozen, NOT reselected on OOS)"),
            "win_threshold": 0.60,
            "initial_equity": 100000.0,
            "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
            "intrabar_mode": "conservative",
            "portfolio_mode": "batch",
            "variants": [{"tp2_fill_mode": fm, "taker_slippage_bps": slip} for _, fm, slip in VARIANTS],
        },
        "honesty_notes": [
            "Simulator fills TP2 at trigger price in BOTH modes; the only modeled differences are"
            " fee (maker 2bps vs taker 5.5bps on TP2 qty) and taker slippage. Limit missed-fill and"
            " market guaranteed-fill are NOT modeled.",
            "PARTIAL CONVERSION: tp2_fill_mode='market' converts only the post-TP1 TP2 fill to taker"
            " (reason TP2_MARKET); same-bar TP1+TP2 fills stay maker (reason TP2). Only a fraction of"
            " TP2 legs become market, so the measured fee drag is a LOWER BOUND on a full TP2->market"
            " conversion (see fee_analysis.tp2_market_conversion_share).",
            "taker_slippage_bps is global: 2/5bps variants also shift STOP_LOSS and TP1_FALLBACK"
            " taker fills, not just TP2.",
            "TP2-touch and gap-through counts are mode-independent (identical trigger set across variants).",
            "market0_vs_limit fee deltas are NET total fee differences (already net of the second-order"
            " position-sizing offset); the isolated TP2_MARKET step is fee_analysis.isolated_tp2_market_fee_step.",
            "PROTOCOL: the earlier 2-month PAIR protocol leaked future month2 H1 data into month1 OOS;"
            " it is withdrawn. This run uses the strict-causal MONTHLY protocol (IS=H1 of month,"
            " OOS=H2 of month, retrain every month)."
            if monthly else
            "PROTOCOL: this run uses the 2-month PAIR protocol, since WITHDRAWN for lookahead"
            " (future month2 H1 leaked into month1 OOS). Superseded by the *_monthly run.",
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- causality.json ----
    from smc import causality  # noqa: E402
    all_loaded = pd.read_csv(OUT / "all_trades.csv").to_dict("records")
    trade_caus = causality.check_trade_causality(all_loaded)
    feat_caus = causality.check_feature_causality(n_probe=4)
    # branch-specific: headline TP2 legs must be market (taker) fill
    tp2_legs = [l for l in legs_rows if l["reason"] == "TP2_MARKET"]
    tp2_market_ok = all(not l["maker"] for l in tp2_legs)
    caus = {
        "trade_causality": trade_caus,
        "feature_causality": feat_caus,
        "tp2_market_fill_consistency": {
            "n_tp2_market_legs": len(tp2_legs),
            "all_taker": bool(tp2_market_ok),
            "pass": bool(trade_caus["pass"] and feat_caus["pass"] and tp2_market_ok),
        },
    }
    (OUT / "causality.json").write_text(json.dumps(caus, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- compact console table ----
    print(f"blocks={len(blocks)} elapsed={summary['elapsed_sec']}s")
    print(f"{'variant':<14}{'IS wr':>8}{'IS net':>14}{'OOS wr':>8}{'OOS net':>14}")
    for vname, _, _ in VARIANTS:
        v = variants[vname]
        print(f"{vname:<14}{v['is']['win_rate']:>8.4f}{v['is']['net_pnl']:>14.1f}"
              f"{v['oos']['win_rate']:>8.4f}{v['oos']['net_pnl']:>14.1f}")
    print(f"tp2_touch={diag['tp2_touch']} gap_through={diag['gap_through']}")
    print(f"tp2 legs: maker={n_tp2_maker} market={n_tp2_market} total={n_tp2_total}"
          f" conversion_share={n_tp2_market/n_tp2_total:.3f}")
    print(f"isolated_tp2_market_fee_step={tp2_market_step:.2f}")
    print(f"win_flag_flips (limit->market): {flip_total}")
    print(f"blocks_both_above_60={blocks_both} gate_pass={gate['pass']}")
    print(f"market0_vs_limit_fee_delta: IS={fee['market0_vs_limit_fee_delta_is']:.2f}"
          f" OOS={fee['market0_vs_limit_fee_delta_oos']:.2f}")


if __name__ == "__main__":
    main(monthly="--monthly" in sys.argv)
