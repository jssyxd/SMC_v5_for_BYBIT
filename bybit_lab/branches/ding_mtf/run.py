#!/usr/bin/env python3
"""Branch 丁 runner — 1h/4h EMA MTF veto over Bybit SMC v5, strict-causal MONTHLY IS/OOS.

Protocol (monthly, replaces the withdrawn 2-month pair protocol):
  - 58 monthly blocks 2022-01..2026-10. IS = H1 (days 1-15) of month M, OOS = H2
    (days 16-end) of month M; retrain every month.
  - Gate params (u_max, c_max, min_score) are FROZEN per month from
    artifacts/baseline_monthly/selected_params_by_block.json (IS-selected; never
    reselected on OOS).
  - Per month, select the MTF variant (V1..V5) on IS by net_expectancy_wilson_lb
    (min 20 IS trades), then evaluate OOS once with the chosen variant.
  - V0 (no filter) is run uniformly as the reference for trade-count reduction.
  - A separate uniform comparison evaluates every variant on all months (IS and OOS)
    for transparency; variant *selection* is strictly IS-only.

The earlier 2-month pair protocol (artifacts/branches/ding_mtf/) leaked future month2 H1
data into month1's OOS and is WITHDRAWN; this monthly run supersedes it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smc import causality as CAU  # noqa: E402
from smc import data, metrics as M, params, rolling, simulator, specs  # noqa: E402
from mtf import (SELECTABLE, VARIANTS, VARIANT_DESC, build_filters,  # noqa: E402
                 generate_monthly_blocks, make_signal_fn, merge_hf_to_15m,
                 mtf_causality_test)

OUT = specs.ARTIFACTS_DIR / "branches" / "ding_mtf_monthly"
FROZEN = specs.ARTIFACTS_DIR / "baseline_monthly" / "selected_params_by_block.json"


def run_variant(bt, variant, windows, params, block_label, signal_fns):
    rounds, legs = [], []
    for s0, e0 in windows:
        bt.p = params
        if variant == "V0":
            res = bt.run(s0, e0, collect_signals=False)
        else:
            res = bt.run(s0, e0, collect_signals=False, signal_fn=signal_fns[variant])
        for rd in res["rounds"]:
            rd = dict(rd); rd["block"] = block_label; rd["variant"] = variant
            rounds.append(rd)
        for lg in res["legs"]:
            lg = dict(lg); lg["block"] = block_label; lg["variant"] = variant
            legs.append(lg)
    return rounds, legs


def select_variant(is_metrics_by_variant: dict[str, dict]) -> str:
    eligible = [(v, is_metrics_by_variant[v]) for v in SELECTABLE
                if is_metrics_by_variant[v]["trades"] >= 20]
    if not eligible:
        eligible = [(v, is_metrics_by_variant[v]) for v in SELECTABLE]
    chosen, _ = max(eligible, key=lambda x: (
        x[1]["net_expectancy_wilson_lb"], x[1]["net_pnl"], x[1]["win_rate"]))
    return chosen


def rolling_aggregate(block_results: list[dict], window_months: int = 3) -> list[dict]:
    out = []
    for i in range(len(block_results)):
        lo = max(0, i - window_months + 1)
        is_r = [rd for r in block_results[lo:i + 1] for rd in r["is_rounds"]]
        oos_r = [rd for r in block_results[lo:i + 1] for rd in r["oos_rounds"]]
        m_is = rolling.aggregate_metrics(is_r)
        m_oos = rolling.aggregate_metrics(oos_r)
        out.append({
            "block": block_results[i]["block"], "window_months": window_months,
            "is_trades": m_is["trades"], "is_win_rate": m_is["win_rate"], "is_net_pnl": m_is["net_pnl"],
            "oos_trades": m_oos["trades"], "oos_win_rate": m_oos["win_rate"], "oos_net_pnl": m_oos["net_pnl"],
            "both_above_60": bool(m_is["win_rate"] > 0.60 and m_oos["win_rate"] > 0.60
                                  and m_is["trades"] >= 20 and m_oos["trades"] >= 20),
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    hf1 = data.load_higher_tf("1h")
    hf4 = data.load_higher_tf("4h")
    merged = merge_hf_to_15m(frames, hf1, hf4)
    filters = build_filters(merged)
    signal_fns = {}
    for v in VARIANTS:
        long_ok = {s: filters[v][s][0] for s in specs.SYMBOLS}
        short_ok = {s: filters[v][s][1] for s in specs.SYMBOLS}
        signal_fns[v] = make_signal_fn(long_ok, short_ok)

    frozen = json.load(open(FROZEN, encoding="utf-8"))
    blocks = generate_monthly_blocks(2022, 1, 2026, 10)
    assert len(blocks) == 58, f"expected 58 monthly blocks, got {len(blocks)}"
    assert set(b.to_dict()["label"] for b in blocks) == set(frozen.keys()), \
        "monthly block labels do not match baseline_monthly selected_params keys"

    bt = simulator.SMCBacktester(market, params.baseline_params())

    block_results = []
    uni_rounds = {v: {"is": [], "oos": []} for v in VARIANTS}

    for block in blocks:
        label = block.to_dict()["label"]
        gate = frozen[label]
        is_metrics_by_variant = {}
        oos_metrics_by_variant = {}
        is_rounds_by_variant = {}
        oos_rounds_by_variant = {}
        for v in VARIANTS:
            p_v = params.baseline_params(
                u_max=gate["u_max"], c_max=gate["c_max"], min_score=gate["min_score"],
                extra_filter="mtf_ema", extra_filter_conf={"variant": v},
            )
            r_is, _ = run_variant(bt, v, block.is_windows, p_v, label, signal_fns)
            r_oos, _ = run_variant(bt, v, block.oos_windows, p_v, label, signal_fns)
            is_metrics_by_variant[v] = rolling.aggregate_metrics(r_is)
            oos_metrics_by_variant[v] = rolling.aggregate_metrics(r_oos)
            is_rounds_by_variant[v] = r_is
            oos_rounds_by_variant[v] = r_oos
            uni_rounds[v]["is"].extend(r_is)
            uni_rounds[v]["oos"].extend(r_oos)

        chosen = select_variant(is_metrics_by_variant)
        m_is = is_metrics_by_variant[chosen]
        m_oos = oos_metrics_by_variant[chosen]
        gate_verdict = M.gate_verdict(m_is, m_oos, min_is_trades=20, min_oos_trades=20,
                                      win_threshold=0.60, require_positive_net=False)
        block_results.append({
            "block": label, "index": block.index,
            "selected_variant": chosen,
            "is_metrics": m_is, "oos_metrics": m_oos, "gate": gate_verdict,
            "is_metrics_by_variant": {v: is_metrics_by_variant[v] for v in VARIANTS},
            "oos_metrics_by_variant": {v: oos_metrics_by_variant[v] for v in VARIANTS},
            "selected_params": params.baseline_params(
                u_max=gate["u_max"], c_max=gate["c_max"], min_score=gate["min_score"],
                extra_filter="mtf_ema", extra_filter_conf={"variant": chosen}).to_dict(),
            "is_rounds": is_rounds_by_variant[chosen],
            "oos_rounds": oos_rounds_by_variant[chosen],
        })
        print(f"{label} chosen={chosen} IS wr={m_is['win_rate']:.3f} n={m_is['trades']} "
              f"OOS wr={m_oos['win_rate']:.3f} n={m_oos['trades']} pass={gate_verdict['pass']}",
              flush=True)

    all_is = [rd for r in block_results for rd in r["is_rounds"]]
    all_oos = [rd for r in block_results for rd in r["oos_rounds"]]
    overall_is = rolling.aggregate_metrics(all_is)
    overall_oos = rolling.aggregate_metrics(all_oos)
    overall_is_v0 = rolling.aggregate_metrics(uni_rounds["V0"]["is"])
    overall_oos_v0 = rolling.aggregate_metrics(uni_rounds["V0"]["oos"])

    variants = {}
    for v in VARIANTS:
        variants[v] = {
            "description": VARIANT_DESC[v],
            "is": rolling.aggregate_metrics(uni_rounds[v]["is"]),
            "oos": rolling.aggregate_metrics(uni_rounds[v]["oos"]),
            "n_selected": int(sum(1 for r in block_results if r["selected_variant"] == v)),
        }

    rolling_agg = rolling_aggregate(block_results, window_months=3)

    summary = {
        "branch": "ding_mtf_monthly",
        "protocol": {
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "blocks": len(blocks),
            "protocol": "monthly (strict causal)",
            "is_definition": "H1 (days 1-15) of month M",
            "oos_definition": "H2 (days 16-end) of month M",
            "retrain": "every month",
            "gate_params": "frozen from artifacts/baseline_monthly/selected_params_by_block.json (IS-selected; not reselected on OOS)",
            "variant_selection": "max net_expectancy_wilson_lb on IS, min 20 IS trades, among V1..V5",
            "win_threshold": 0.60,
            "initial_equity": 100000.0,
            "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
            "intrabar_mode": "conservative", "portfolio_mode": "batch",
            "variants": VARIANT_DESC,
        },
        "note_pair_protocol_withdrawn": (
            "The earlier 2-month pair protocol (IS = H1(m1)+H1(m2), OOS1 = H2(m1)) leaked "
            "future month2 H1 data into month1's OOS. It is withdrawn; artifacts/branches/"
            "ding_mtf/ is superseded by this monthly run."
        ),
        "overall_is": overall_is,
        "overall_oos": overall_oos,
        "overall_is_v0": overall_is_v0,
        "overall_oos_v0": overall_oos_v0,
        "trade_count_reduction": {
            "is_v0_trades": overall_is_v0["trades"], "is_chosen_trades": overall_is["trades"],
            "is_reduction_pct": round(100 * (1 - overall_is["trades"] / max(overall_is_v0["trades"], 1)), 4),
            "oos_v0_trades": overall_oos_v0["trades"], "oos_chosen_trades": overall_oos["trades"],
            "oos_reduction_pct": round(100 * (1 - overall_oos["trades"] / max(overall_oos_v0["trades"], 1)), 4),
        },
        "variants": variants,
        "blocks": len(blocks),
        "blocks_gate_pass": int(sum(1 for r in block_results if r["gate"]["pass"])),
        "blocks_both_above_60": int(sum(1 for r in block_results
                                        if r["is_metrics"]["win_rate"] > 0.60 and r["oos_metrics"]["win_rate"] > 0.60)),
        "blocks_is_above_60": int(sum(1 for r in block_results if r["is_metrics"]["win_rate"] > 0.60)),
        "blocks_oos_above_60": int(sum(1 for r in block_results if r["oos_metrics"]["win_rate"] > 0.60)),
        "rolling_window_months": 3,
        "rolling_aggregate": rolling_agg,
        "latest_rolling_both_above_60": bool(rolling_agg[-1]["both_above_60"]) if rolling_agg else False,
        "blocks_results": [{
            "block": r["block"], "index": r["index"], "selected_variant": r["selected_variant"],
            "selected_params": r["selected_params"],
            "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"], "gate": r["gate"],
            "is_metrics_by_variant": r["is_metrics_by_variant"],
        } for r in block_results],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "selected_params_by_block.json").write_text(json.dumps({
        r["block"]: {"selected_variant": r["selected_variant"], "params": r["selected_params"]}
        for r in block_results
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    is_trades = pd.DataFrame(all_is)
    oos_trades = pd.DataFrame(all_oos)
    is_trades.to_csv(OUT / "is_trades.csv", index=False)
    oos_trades.to_csv(OUT / "oos_trades.csv", index=False)
    pd.concat([is_trades.assign(split="IS"), oos_trades.assign(split="OOS")],
              ignore_index=True).to_csv(OUT / "all_trades.csv", index=False)

    # legs.csv: one row per fill leg for the chosen-variant runs; joins to rounds via
    # (symbol, entry_ts_ms).
    legs_rows = []
    for r in block_results:
        block = blocks[r["index"]]
        p_v = params.baseline_params(u_max=r["selected_params"]["u_max"],
                                     c_max=r["selected_params"]["c_max"],
                                     min_score=r["selected_params"]["min_score"],
                                     extra_filter="mtf_ema",
                                     extra_filter_conf={"variant": r["selected_variant"]})
        _, lg_is = run_variant(bt, r["selected_variant"], block.is_windows, p_v, r["block"], signal_fns)
        _, lg_oos = run_variant(bt, r["selected_variant"], block.oos_windows, p_v, r["block"], signal_fns)
        for lg in lg_is:
            lg["split"] = "IS"; legs_rows.append(lg)
        for lg in lg_oos:
            lg["split"] = "OOS"; legs_rows.append(lg)
    pd.DataFrame(legs_rows).to_csv(OUT / "legs.csv", index=False)

    comp_rows = []
    for v in VARIANTS:
        is_m, oos_m = variants[v]["is"], variants[v]["oos"]
        comp_rows.append({
            "variant": v, "description": VARIANT_DESC[v], "n_selected": variants[v]["n_selected"],
            "is_trades": is_m["trades"], "is_win_rate": round(is_m["win_rate"], 4),
            "is_net_pnl": round(is_m["net_pnl"], 2), "is_expectancy": round(is_m["net_expectancy"], 4),
            "is_max_dd": round(is_m["max_drawdown"], 2), "is_right_tail_share": round(is_m["right_tail_share"], 4),
            "oos_trades": oos_m["trades"], "oos_win_rate": round(oos_m["win_rate"], 4),
            "oos_net_pnl": round(oos_m["net_pnl"], 2), "oos_expectancy": round(oos_m["net_expectancy"], 4),
            "oos_max_dd": round(oos_m["max_drawdown"], 2), "oos_right_tail_share": round(oos_m["right_tail_share"], 4),
        })
    pd.DataFrame(comp_rows).to_csv(OUT / "variant_comparison.csv", index=False)

    pd.DataFrame([{
        "block": r["block"], "selected_variant": r["selected_variant"],
        "is_trades": r["is_metrics"]["trades"], "is_win_rate": round(r["is_metrics"]["win_rate"], 4),
        "is_net_pnl": round(r["is_metrics"]["net_pnl"], 2),
        "oos_trades": r["oos_metrics"]["trades"], "oos_win_rate": round(r["oos_metrics"]["win_rate"], 4),
        "oos_net_pnl": round(r["oos_metrics"]["net_pnl"], 2), "gate_pass": r["gate"]["pass"],
        "v0_is_trades": r["is_metrics_by_variant"]["V0"]["trades"],
        "v0_oos_trades": r["oos_metrics_by_variant"]["V0"]["trades"],
    } for r in block_results]).to_csv(OUT / "block_rows.csv", index=False)
    pd.DataFrame(rolling_agg).to_csv(OUT / "rolling_aggregate.csv", index=False)

    causality = {
        "feature_causality_15m": CAU.check_feature_causality("BTCUSDT", n_probe=6),
        "trade_causality": CAU.check_trade_causality(all_is + all_oos),
        "mtf_alignment_causality": mtf_causality_test(frames, hf1, hf4),
    }
    (OUT / "causality.json").write_text(json.dumps(causality, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "blocks": len(blocks),
        "blocks_gate_pass": summary["blocks_gate_pass"],
        "blocks_both_above_60": summary["blocks_both_above_60"],
        "overall_is": {k: overall_is[k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "overall_oos": {k: overall_oos[k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "trade_count_reduction": summary["trade_count_reduction"],
        "latest_rolling": rolling_agg[-1],
        "causality": {k: v.get("pass") for k, v in causality.items()},
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
