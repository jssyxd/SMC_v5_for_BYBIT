"""Reconcile the BYBIT-DEMO-001 fill CSV against the research backtest rounds.

The demo CSV records *fills* (split TP1/TP2 legs) with fill timestamps and prices but
no exchange order/clOrdId. Exact order-ID reconciliation is therefore impossible; this
script matches fills to backtest rounds by the identifiers that do exist: symbol,
direction, entry time (within one 15m bar) and entry price (within 0.5%).

Run from the repo root:

    python autoresearch/reconcile_demo.py

Outputs ``autoresearch/stage_artifacts/demo_reconcile_summary.json`` plus a per-fill
match table, and prints the summary. Only reports what the data can support.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE / "stage_artifacts"
DEMO_CSV = Path("W:/SMC_Bybit/BYBIT-DEMO-001_trades.csv")
ROUNDS_CSV = ART / "all_trades.csv"
BAR_MS = 15 * 60 * 1000
PX_TOL = 0.005  # 0.5% entry price tolerance


def main() -> int:
    if not DEMO_CSV.exists():
        print(f"MISSING DEMO CSV: {DEMO_CSV}", file=sys.stderr)
        return 1
    demo = pd.read_csv(DEMO_CSV)
    demo["symbol"] = demo["instId"].str.replace("-LINEAR", "", regex=False).str.upper()
    rounds = pd.read_csv(ROUNDS_CSV)
    rounds["symbol"] = rounds["symbol"].str.upper()
    entry_ms = rounds["entry_ts_ms"].astype("int64")
    entry_px = rounds["entry_px"].astype(float)

    matches = []
    for _, d in demo.iterrows():
        sym = d["symbol"]
        open_ms = int(d["open_time_ms"])
        open_px = float(d["openAvgPx"])
        dt = (entry_ms - open_ms).abs()
        frac = (entry_px - open_px).abs() / open_px
        mask = (
            (rounds["symbol"] == sym)
            & (rounds["direction"] == str(d["direction"]))
            & (dt <= BAR_MS)
            & (frac <= PX_TOL)
        )
        cand = rounds[mask]
        best = None
        if len(cand):
            order = (entry_ms[mask] - open_ms).abs().argsort()
            r = cand.iloc[order.iloc[0]]
            best = {
                "round_symbol": str(r["symbol"]),
                "round_direction": str(r["direction"]),
                "round_entry_ts_ms": int(r["entry_ts_ms"]),
                "round_entry_px": float(r["entry_px"]),
                "round_net_pnl_adj": float(r["net_pnl_adj"]),
                "round_outcome": str(r["outcome"]),
            }
        matches.append({
            "demo_open_utc": str(d["trade_open_utc"]),
            "demo_symbol": sym,
            "demo_direction": str(d["direction"]),
            "demo_entry_px": open_px,
            "demo_pnl": float(d["pnl"]),
            "demo_realized": float(d["realizedPnl"]),
            "matched": best is not None,
            **({"backtest": best} if best else {}),
        })

    summary = {
        "demo_csv": str(DEMO_CSV),
        "rounds_csv": str(ROUNDS_CSV),
        "demo_fill_rows": len(demo),
        "matched_fills": sum(1 for m in matches if m["matched"]),
        "match_rate": sum(1 for m in matches if m["matched"]) / len(demo) if len(demo) else 0.0,
        "order_ids_available": False,
        "missing_for_exact_reconcile": (
            "The demo CSV has no exchange order/clOrdId, so fills cannot be keyed to "
            "backtest round IDs exactly. Matching is by symbol + direction + entry bar "
            "+ entry price (0.5%)."
        ),
        "matches": matches,
    }
    out = ART / "demo_reconcile_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "matches"}, indent=2))
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
