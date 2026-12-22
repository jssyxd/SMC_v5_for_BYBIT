#!/usr/bin/env python3
"""Baseline Bybit SMC v5 strict monthly rolling IS/OOS run (IS=H1, OOS=H2 of each month)."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc import data, params, rolling, simulator, specs  # noqa: E402

OUT = specs.ARTIFACTS_DIR / "baseline_monthly"

_STATE: dict = {}


def _init_worker():
    frames = data.load_all_features(use_cache=True)
    m = simulator.MarketData.from_frames(frames)
    _STATE["market"] = m
    _STATE["swing"] = {}


def _run_worker(block):
    m = _STATE["market"]
    p = params.baseline_params()
    bt = simulator.SMCBacktester(m, p, swing_cache=_STATE["swing"])
    def run_fn(s, e, cfg):
        bt.p = cfg
        return bt.run(s, e, collect_signals=False)
    grid = params.grid_params()
    res = rolling.evaluate_block(block, grid, run_fn, selection="net_lcb", min_trades=20)
    # strip heavy grid rounds for serialization
    res["grid_summary"] = [{
        "params_hash": g["params_hash"], "u_max": g["params_dict"]["u_max"],
        "c_max": g["params_dict"]["c_max"],
        "min_score": str(g["params_dict"]["min_score"]),
        **g["metrics"],
    } for g in res.pop("grid_rows")]
    return res


def serialize_result(r: dict) -> dict:
    b = r["block"]
    return {
        "block": b.to_dict(), "block_obj": b,
        "selected_params": r["selected_params"], "selected_params_hash": r["selected_params_hash"],
        "is_rounds": r["is_rounds"], "oos_rounds": r["oos_rounds"],
        "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"],
        "gate": r["gate"], "best_by_is_winrate": r["best_by_is_winrate"],
        "grid_summary": r["grid_summary"], "n_grid": r["n_grid"], "n_eligible": r["n_eligible"],
        "selection": r["selection"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = rolling.generate_monthly_blocks(2022, 1, 2026, 10)
    print(f"blocks: {len(blocks)} ({blocks[0].to_dict()['label']} .. {blocks[-1].to_dict()['label']})", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1), initializer=_init_worker) as ex:
        for r in ex.map(_run_worker, blocks):
            results.append(serialize_result(r))
            b = r["block"].to_dict()["label"]
            print(f"{b} IS wr={r['is_metrics']['win_rate']:.3f} n={r['is_metrics']['trades']} "
                  f"OOS wr={r['oos_metrics']['win_rate']:.3f} n={r['oos_metrics']['trades']} "
                  f"pass={r['gate']['pass']} u={r['selected_params']['u_max']} c={r['selected_params']['c_max']} "
                  f"ms={list(r['selected_params']['min_score'].values())[0]}", flush=True)
    summary = rolling.summarize_blocks(results, window_blocks=3)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["protocol"] = {
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "blocks": len(blocks), "is_definition": "H1 (days 1-15) of month",
        "oos_definition": "H2 (days 16-end) of month", "retrain": "every month on IS only (at least every 2 months)",
        "selection": "max net_expectancy_wilson_lb on IS, min 20 IS trades",
        "win_threshold": 0.60, "initial_equity": 100000.0,
        "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
        "intrabar_mode": "conservative", "portfolio_mode": "batch",
    }
    summary["blocks_results"] = [{
        "block": r["block"], "selected_params": r["selected_params"],
        "selected_params_hash": r["selected_params_hash"],
        "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"], "gate": r["gate"],
        "best_by_is_winrate": r["best_by_is_winrate"],
    } for r in results]

    # write artifacts
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "selected_params_by_block.json").write_text(json.dumps({
        r["block"]["label"]: r["selected_params"] for r in results
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    is_trades = pd.DataFrame([x for r in results for x in r["is_rounds"]])
    oos_trades = pd.DataFrame([x for r in results for x in r["oos_rounds"]])
    is_trades.to_csv(OUT / "is_trades.csv", index=False)
    oos_trades.to_csv(OUT / "oos_trades.csv", index=False)
    pd.concat([is_trades.assign(split="IS"), oos_trades.assign(split="OOS")], ignore_index=True).to_csv(
        OUT / "all_trades.csv", index=False)
    pd.DataFrame(summary["rolling_aggregate"]).to_csv(OUT / "rolling_aggregate.csv", index=False)
    pd.DataFrame(summary["rolling_rows"]).to_csv(OUT / "block_rows.csv", index=False)
    grid_rows = []
    for r in results:
        for g in r["grid_summary"]:
            grid_rows.append({"block": r["block"]["label"], **g})
    pd.DataFrame(grid_rows).to_csv(OUT / "grid_is_results.csv", index=False)
    print(json.dumps({
        "blocks_gate_pass": summary["blocks_gate_pass"],
        "blocks_both_above_60": summary["blocks_both_above_60"],
        "overall_is": {k: summary["overall_is"][k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "overall_oos": {k: summary["overall_oos"][k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "latest_rolling": summary["rolling_aggregate"][-1],
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
