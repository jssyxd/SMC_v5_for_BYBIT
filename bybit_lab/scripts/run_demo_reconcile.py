#!/usr/bin/env python3
"""Reconcile the live BYBIT-DEMO-001 CSV with Bybit 15m bars and the SMC v5 backtest.

No parameter fitting here: frozen v5 Bybit params are run over 2026-11-01 .. 2026-12-21
and trades overlapping the demo CSV window (2026-12-17 .. 2026-12-20) are compared.
Fee bps and round grouping from the CSV are also recomputed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc import data, params, simulator, specs  # noqa: E402

OUT = specs.ARTIFACTS_DIR / "demo_reconcile"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    demo = pd.read_csv(specs.DEMO_TRADES_CSV)
    demo["fee_bps_total"] = demo["fee"].abs() / (demo["notional_open_usdt"] + demo["notional_close_usdt"]) * 1e4
    demo["ret_sign"] = demo["pnl"] > 0
    demo_fee = {
        "rows": int(len(demo)),
        "maker_round_bps_values": sorted(demo["fee_bps_total"].round(2).unique().tolist()),
        "win_rate_by_pnl": float((demo["pnl"] > 0).mean()),
        "win_rate_by_realized": float((demo["realizedPnl"] > 0).mean()),
        "total_pnl": float(demo["pnl"].sum()),
        "total_fee": float(demo["fee"].sum()),
        "total_realized": float(demo["realizedPnl"].sum()),
    }

    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    # frozen v5 Bybit params (same geometry/gate as OKX v5; SOL min_score 58, others 60)
    p = params.baseline_params()
    bt = simulator.SMCBacktester(market, p, swing_cache={})
    start_ms = int(pd.Timestamp("2026-11-01", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2026-12-21 19:15", tz="UTC").timestamp() * 1000)
    res = bt.run(start_ms, end_ms)
    rounds = pd.DataFrame(res["rounds"])
    rounds.to_csv(OUT / "v5_frozen_nov_dec_trades.csv", index=False)

    # Demo window (ms boundaries)
    w0 = int(pd.Timestamp("2026-12-17 00:00", tz="UTC").timestamp() * 1000)
    w1 = int(pd.Timestamp("2026-12-21 00:00", tz="UTC").timestamp() * 1000)
    sim_win = rounds[(rounds["entry_ts_ms"] >= w0) & (rounds["entry_ts_ms"] < w1)].copy() if len(rounds) else rounds
    demo["entry_ms"] = demo["open_time_ms"].astype("int64")
    demo["exit_ms"] = demo["close_time_ms"].astype("int64")

    # group CSV rows into candidate rounds by (instId, direction, openAvgPx, open_time rounded)
    # note: CSV has split TP1/TP2 rows with near-identical open times; keep raw rows too.
    sim_rows = []
    for _, r in sim_win.iterrows():
        sim_rows.append({
            "symbol": r["symbol"], "direction": r["direction"],
            "entry_ts_utc": pd.Timestamp(r["entry_ts_ms"], unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
            "entry_px": round(float(r["entry_px"]), 4), "exit_px": round(float(r["legs"]), 4) if False else None,
            "net_pnl": round(float(r["net_pnl"]), 4), "win": bool(r["win"]),
            "outcome": r["outcome"], "legs": r["legs"],
        })
    # match by symbol + direction + nearest entry price within 0.5%
    matches = []
    for _, row in demo.iterrows():
        sym = str(row["instId"]).replace("-LINEAR", "")
        d = str(row["direction"]).lower()
        cand = sim_win[(sim_win["symbol"] == sym) & (sim_win["direction"] == d)] if len(sim_win) else sim_win
        if len(cand):
            cand = cand.assign(px_diff=(cand["entry_px"] - row["openAvgPx"]).abs()).sort_values("px_diff")
            best = cand.iloc[0]
            matches.append({
                "csv_open_utc": row["trade_open_utc"], "symbol": sym, "direction": d,
                "csv_entry_px": float(row["openAvgPx"]), "csv_exit_px": float(row["closeAvgPx"]),
                "csv_net": float(row["realizedPnl"]),
                "sim_entry_utc": pd.Timestamp(int(best["entry_ts_ms"]), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
                "sim_entry_px": float(best["entry_px"]), "sim_net": float(best["net_pnl"]),
                "sim_outcome": best["outcome"],
                "px_diff_pct": float(best["px_diff"] / row["openAvgPx"] * 100.0),
            })
    summ = {
        "csv_summary": demo_fee,
        "sim_window": {"start_utc": "2026-11-01", "end_utc": "2026-12-21 19:15", "trades": int(len(rounds))},
        "sim_demo_window_trades": int(len(sim_win)),
        "sim_demo_window_metrics": {
            "trades": int(len(sim_win)),
            "win_rate": float(sim_win["win"].mean()) if len(sim_win) else 0.0,
            "net_pnl": float(sim_win["net_pnl"].sum()) if len(sim_win) else 0.0,
            "gross_pnl": float(sim_win["gross_pnl"].sum()) if len(sim_win) else 0.0,
            "fees": float(sim_win["fees"].sum()) if len(sim_win) else 0.0,
        },
        "matches": matches,
        "notes": [
            "CSV rows are execution fills, some TP1/TP2 legs share a position; sim trades are closed rounds.",
            "CSV timestamps for several legs show open==close due to exchange trade-record granularity; not usable for holding time.",
            "Frozen v5 params, no fitting to demo window.",
        ],
    }
    (OUT / "reconcile_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(matches).to_csv(OUT / "reconcile_matches.csv", index=False)
    print(json.dumps(summ, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
