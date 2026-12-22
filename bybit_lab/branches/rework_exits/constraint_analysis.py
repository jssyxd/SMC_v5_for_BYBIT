#!/usr/bin/env python3
"""Quantify small-account geometry: when TP1 30% leg falls below min order size
and when split_exit_qty silently degrades to 100% TP1.

Uses historical relative stop distance d = sl_dist/entry_px per symbol from
artifacts/baseline_monthly/all_trades.csv and applies the exact Bybit sizing gate
(smc/simulator.py) and OKX lot-aware sizing gate (SMC_v4/v5 README + frozen specs)
at each account equity level.

Writes artifacts/rework/exits/min_order_analysis.json when run standalone.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smc import specs  # noqa: E402
from smc.simulator import split_exit_qty  # noqa: E402
import spec as rework_spec  # noqa: E402

OUT_DIR = specs.ARTIFACTS_DIR / "rework" / "exits"
BASELINE_TRADES = specs.ARTIFACTS_DIR / "baseline_monthly" / "all_trades.csv"
OKX_LIVE_TRADES = rework_spec.SMC4_ROOT / "data" / "live_trades" / "OKX-DAYUAN-001_trades.csv"
DECISIONS_TSV = rework_spec.MAIN_LAB_ROOT.parent / ".audit" / "decisions.tsv"
EQUITIES = [1.55, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0, 200.0, 389.0, 400.0, 1000.0, 5000.0, 10000.0, 50000.0, 100000.0]


def okx_split_exit_qty(qty: float, lot_sz: float, min_sz: float, tp1_frac: float = 0.30) -> tuple[float, float]:
    """Exact mirror of SMC_v4/v5/strategy/smc_live_trader_logparams.py:435-455."""
    qty = specs.floor_to_step(qty, lot_sz)
    if qty <= 0:
        return 0.0, 0.0
    if qty <= min_sz + 1e-12:
        return qty, 0.0
    tp1 = specs.floor_to_step(qty * tp1_frac, lot_sz)
    if tp1 < min_sz - 1e-12:
        tp1 = min_sz
    tp2 = round((qty - tp1) / lot_sz) * lot_sz
    if tp2 < min_sz - 1e-12:
        if qty - min_sz >= min_sz - 1e-12:
            tp1 = round((qty - min_sz) / lot_sz) * lot_sz
            tp2 = round((qty - tp1) / lot_sz) * lot_sz
        else:
            tp1, tp2 = qty, 0.0
    tp1 = min(tp1, qty)
    tp2 = max(0.0, min(tp2, qty - tp1))
    return round(tp1, 10), round(tp2, 10)


def classify_bybit(equity: float, price: float, d: float, m: dict, weight_x: float = 1.0) -> str:
    spec = {"size_increment": m["size_increment"], "min_qty": m["min_qty"],
            "price_increment": m["price_increment"]}
    sl_dist = max(d * price, 1e-9)
    risk_budget = equity * 0.01 * weight_x
    alloc_margin = equity * 0.90  # single-candidate/equal-weight batch proxy
    risk_qty = risk_budget / sl_dist
    margin_qty = alloc_margin * 3.0 / price
    raw_qty = min(risk_qty, margin_qty, m.get("max_qty", 1e12))
    qty = specs.floor_to_step(raw_qty, m["size_increment"])
    if qty < m["min_qty"] - 1e-12:
        return "skip_entry_min_qty"
    if qty * price < m["min_notional"] - 1e-9:
        return "skip_entry_min_notional"
    tp1, tp2 = split_exit_qty(qty, spec, 0.30)
    if tp2 <= 1e-12 or abs(tp1 - qty) <= 1e-12:
        return "collapse_to_100pct_tp1"
    tp1_notional, tp2_notional = tp1 * price, tp2 * price
    if tp1_notional < m["min_notional"] - 1e-9 or tp2_notional < m["min_notional"] - 1e-9:
        return "leg_below_min_notional"
    frac = tp1 / qty
    if abs(frac - 0.30) > 0.05:
        return "fraction_distorted_lot_rounding"
    return "healthy_30_70"


def classify_okx(equity: float, price: float, d: float, m: dict, weight_x: float = 1.0) -> str:
    sl_dist = max(d * price, 1e-9)
    ct_val, min_sz, lot_sz = m["ctVal"], m["minSz"], m["lotSz"]
    risk_budget = equity * 0.01 * weight_x
    alloc_margin = equity * 0.90
    margin_per_ct = price * ct_val / 3.0
    max_by_margin = specs.floor_to_step(alloc_margin / margin_per_ct, lot_sz) if margin_per_ct > 0 else 0.0
    risk_per_ct = sl_dist * ct_val
    raw_risk = risk_budget / risk_per_ct if risk_per_ct > 0 else 0.0
    target = specs.floor_to_step(raw_risk, lot_sz)
    contracts = specs.floor_to_step(min(target, max_by_margin, 500.0), lot_sz)
    if contracts <= 0 or contracts < min_sz - 1e-12:
        return "skip_entry_min_sz_or_margin"
    tp1, tp2 = okx_split_exit_qty(contracts, lot_sz, min_sz, 0.30)
    if tp2 <= 1e-12 or abs(tp1 - contracts) <= 1e-12:
        return "collapse_to_100pct_tp1"
    frac = tp1 / contracts
    if abs(frac - 0.30) > 0.05:
        return "fraction_distorted_lot_rounding"
    return "healthy_30_70"


def _share(counts: dict, n: int) -> dict:
    if n == 0:
        return {}
    return {k: round(v / n, 6) for k, v in sorted(counts.items())}


def analyze(spec_path: Path | None = None) -> dict:
    sp = rework_spec.load_spec(spec_path)
    bybit_specs = sp["min_order_constraints"]["bybit"]["per_symbol"]
    okx_specs = sp["min_order_constraints"]["okx_reference"]["per_symbol"]
    okx_symbol_map = {"BTCUSDT": "BTC-USDT-SWAP", "ETHUSDT": "ETH-USDT-SWAP",
                      "SOLUSDT": "SOL-USDT-SWAP", "BNBUSDT": "BNB-USDT-SWAP"}
    okx_prices = {}
    for sym, m in okx_specs.items():
        okx_prices[sym] = m["approx_min_order_usdt"] / m["min_order_base"]

    # Historical relative stop distance d = sl_dist / entry_px per Bybit symbol.
    df = pd.read_csv(BASELINE_TRADES, usecols=["symbol", "entry_px", "sl_dist"])
    d_samples, price_samples, d_stats = {}, {}, {}
    for sym in specs.SYMBOLS:
        sub = df[df["symbol"] == sym]
        d = (sub["sl_dist"] / sub["entry_px"]).to_numpy(dtype=float)
        px = sub["entry_px"].to_numpy(dtype=float)
        stride = max(1, len(d) // 300)
        d_samples[sym] = d[::stride][:300]
        price_samples[sym] = px[::stride][:300]
        d_stats[sym] = {
            "n_trades": int(len(d)),
            "p10": float(np.percentile(d, 10)),
            "median": float(np.median(d)),
            "p90": float(np.percentile(d, 90)),
            "median_entry_px": float(np.median(px)),
        }

    # ---- main equity table ----
    tables = {}
    fine_grid = np.geomspace(0.5, 20000.0, 140)
    for venue in ("bybit", "okx"):
        rows = []
        symbol_thresholds = {}
        for sym in specs.SYMBOLS:
            if venue == "bybit":
                m = bybit_specs[sym]
                prices = price_samples[sym]
                dvals = d_samples[sym]
                cls_fn = classify_bybit
            else:
                m = okx_specs[okx_symbol_map[sym]]
                price = okx_prices[okx_symbol_map[sym]]
                prices = np.full(len(d_samples[sym]), price)
                dvals = d_samples[sym]
                cls_fn = classify_okx
            # empirical threshold scan (uses median price for OKX, actual historical sample for Bybit)
            counts_by_e = []
            for e in fine_grid:
                c = {}
                for i in range(len(dvals)):
                    st = cls_fn(float(e), float(prices[i]), float(dvals[i]), m)
                    c[st] = c.get(st, 0) + 1
                counts_by_e.append((float(e), c, len(dvals)))
            smallest_healthy_90 = None
            smallest_credit_90 = None  # healthy + distorted but no collapse
            collapse_band = []
            for e, c, n in counts_by_e:
                h = c.get("healthy_30_70", 0) / n
                col = c.get("collapse_to_100pct_tp1", 0) / n
                if h >= 0.90 and smallest_healthy_90 is None:
                    smallest_healthy_90 = e
                if (1 - c.get("skip_entry_min_qty", 0) / n - c.get("skip_entry_min_notional", 0) / n
                        - c.get("skip_entry_min_sz_or_margin", 0) / n - col) >= 0.90 and smallest_credit_90 is None:
                    smallest_credit_90 = e
                if col >= 0.05:
                    collapse_band.append(e)
            dmed = d_stats[sym]["median"]
            px = okx_prices[okx_symbol_map[sym]] if venue == "okx" else d_stats[sym]["median_entry_px"]
            if venue == "bybit":
                e_entry_notional = 100.0 * m["min_notional"] * dmed
                e_entry_min_qty = 100.0 * m["min_qty"] * px * dmed
                e_healthy = 100.0 * 2.0 * m["min_qty"] * px * dmed
                e_tp1_notional = 333.333 * m["min_notional"] * dmed
            else:
                min_order_usdt = m["approx_min_order_usdt"]
                e_entry_notional = 100.0 * min_order_usdt * dmed
                e_entry_margin = min_order_usdt / 2.7
                e_entry_min_qty = max(e_entry_notional, e_entry_margin)
                e_healthy = max(100.0 * 2.0 * min_order_usdt * dmed, 2.0 * min_order_usdt / 2.7)
                e_tp1_notional = None
            symbol_thresholds[sym] = {
                "median_d": dmed,
                "reference_price": px,
                "approx_equity_for_entry_gate": round(max(e_entry_notional, e_entry_min_qty), 4),
                "approx_equity_for_two_min_legs": round(e_healthy, 4),
                "approx_equity_for_tp1_leg_min_notional": (round(e_tp1_notional, 4) if e_tp1_notional else None),
                "empirical_smallest_equity_90pct_healthy": round(smallest_healthy_90, 4) if smallest_healthy_90 else None,
                "empirical_smallest_equity_90pct_no_collapse": round(smallest_credit_90, 4) if smallest_credit_90 else None,
                "collapse_band_equity_min": round(min(collapse_band), 4) if collapse_band else None,
                "collapse_band_equity_max": round(max(collapse_band), 4) if collapse_band else None,
            }

        for e in EQUITIES:
            overall_counts = {}
            per_sym = {}
            n_total = 0
            for sym in specs.SYMBOLS:
                if venue == "bybit":
                    m = bybit_specs[sym]
                    prices = price_samples[sym]
                    dvals = d_samples[sym]
                    cls_fn = classify_bybit
                else:
                    m = okx_specs[okx_symbol_map[sym]]
                    price = okx_prices[okx_symbol_map[sym]]
                    prices = np.full(len(d_samples[sym]), price)
                    dvals = d_samples[sym]
                    cls_fn = classify_okx
                c = {}
                for i in range(len(dvals)):
                    st = cls_fn(float(e), float(prices[i]), float(dvals[i]), m)
                    c[st] = c.get(st, 0) + 1
                    overall_counts[st] = overall_counts.get(st, 0) + 1
                n = sum(c.values())
                n_total += n
                per_sym[sym] = {"n": n, **{f"share_{k}": round(v / n, 6) for k, v in sorted(c.items())}}
            rows.append({"equity_usdt": e, "n_samples": n_total,
                         "shares": _share(overall_counts, n_total), "per_symbol": per_sym})
        tables[venue] = {"equity_table": rows, "symbol_thresholds": symbol_thresholds}

    # ---- evidence on the 1.55 vs ~389/400 USDT discrepancy ----
    live_stats = {}
    if OKX_LIVE_TRADES.exists():
        lt = pd.read_csv(OKX_LIVE_TRADES)
        notional = lt["notional_usdt"].astype(float)
        live_stats = {
            "path": str(OKX_LIVE_TRADES),
            "rows": int(len(lt)),
            "accounts": sorted(lt["account"].astype(str).unique().tolist()) if "account" in lt else [],
            "notional_min_usdt": float(notional.min()),
            "notional_median_usdt": float(notional.median()),
            "notional_p90_usdt": float(notional.quantile(0.9)),
            "notional_max_usdt": float(notional.max()),
        }
    decisions_note = {
        "path": str(DECISIONS_TSV),
        "exists": DECISIONS_TSV.exists(),
        "mentions_1_55": False,
        "mentions_dayuan_account_balance": False,
        "note": "Searched this worktree snapshot: .audit/decisions.tsv does not contain a 1.55 USDT account or OKX-DAYUAN-001 balance discrepancy entry. The only repository-documented account figure is ~389 USDT in SMC_v4/v5/README.md:114 and SMC_v4/v5/configs/okx_instrument_specs.json:61; live OKX-DAYUAN-001 fills show leg notionals min/median/max as recorded above."
    }
    if DECISIONS_TSV.exists():
        txt = DECISIONS_TSV.read_text(encoding="utf-8", errors="ignore")
        decisions_note["mentions_1_55"] = "1.55" in txt
        decisions_note["mentions_dayuan_account_balance"] = "DAYUAN" in txt

    return {
        "generated_from": {
            "baseline_trades": str(BASELINE_TRADES),
            "spec": str(spec_path or rework_spec.SPEC_PATH),
            "okx_live_trades": str(OKX_LIVE_TRADES),
            "decisions_tsv": str(DECISIONS_TSV),
        },
        "assumptions": {
            "risk_pct": 0.01,
            "leverage": 3.0,
            "weight_x": 1.0,
            "alloc_margin_fraction": 0.90,
            "note": "Single-candidate / equal-weight batch proxy. weight_x=score/sum_scores*x can vary ~0.5-1.5; scaling account equity by weight_x shifts thresholds proportionally.",
            "bybit": "entry qty=floor_to_step(min(risk_qty, margin_qty, max_qty)); entry gate qty>=min_qty and qty*price>=5 USDT; split_exit_qty from smc/simulator.py",
            "okx": "contracts=floor_to_lot(min(risk_contracts, max_margin_contracts, 500), lotSz); skip if contracts<minSz; split_exit_qty mirror of live v5 (TP1 30%, fallback to minSz/TP1-only)",
        },
        "stop_distance_stats": d_stats,
        "okx_reference_prices": okx_prices,
        "equity_tables": tables,
        "required_fix": [
            "Version the degradation instead of mutating fraction silently: add an explicit single-TP variant (e.g. v6_single_tp_100pct) with its own versioned id/params_hash; never let split_exit_qty turn 30/70 into 100% TP1 under the same version.",
            "Enforce two-leg feasibility before entry: require qty >= min_qty_tp1 + min_qty_tp2 (and, where venue enforces it, TP1/TP2 leg notional >= min_notional) OR skip the entry with a logged reason; alternatively raise minimum risk/account equity per symbol or allow single-TP mode only when explicitly configured.",
            "Enforce Bybit min_notional per exit leg in the simulator/live pre-trade check (currently only entry notional is checked at smc/simulator.py:566); live OKX already skips a leg below minSz at smc_live_trader_logparams.py:1471-1477 but leaves the remainder with no TP1 leg, which is a different silent failure.",
        ],
        "okx_live_trade_stats": live_stats,
        "decisions_tsv_check": decisions_note,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = analyze()
    out = OUT_DIR / "min_order_analysis.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    # compact console view
    for venue in ("bybit", "okx"):
        print(f"=== {venue} ===")
        for e in (1.55, 10.0, 389.0, 400.0, 10000.0):
            row = next(r for r in res["equity_tables"][venue]["equity_table"] if abs(r["equity_usdt"] - e) < 1e-9)
            print(e, row["shares"])
        print("thresholds:", json.dumps(res["equity_tables"][venue]["symbol_thresholds"], indent=2)[:1200])
    print("wrote", out)


if __name__ == "__main__":
    main()
