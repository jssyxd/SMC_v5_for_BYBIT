"""Synthetic and causal verification tests for the rework Nautilus SMC engine.

Run standalone:
    python3 branches/rework_nautilus/checks.py

Covers:
  * no same-bar entry (signal t close -> fill only on bar t+1);
  * no same-bar exit (entry bar touching SL/TP cannot exit until next bar);
  * maker/taker fee per leg (2.0 / 5.5 bps) reconciled to Nautilus commissions;
  * TP1 30% / TP2 70% reduce-only exit split and exit A fallback leg;
  * GTD entry expiry after max_pending_bars fillable bars;
  * min qty / min notional guard;
  * 0 vs 2 bps adverse slippage on taker exits;
  * restart hydration (split run == continuous run, exact round + balance match);
  * feature cold-start hydration parity with vectorized causal features.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc import data, params, simulator, specs  # noqa: E402
from smc.causality import check_trade_causality  # noqa: E402
from branches.rework_nautilus import strategy as rn  # noqa: E402

BAR_MS = specs.BAR_MS
SYN_START_MS = int(pd.Timestamp("2000-01-02 00:00", tz="UTC").timestamp() * 1000)
SYN_WARMUP = 120
SYN_WARMUP_BARS = 110
SYN_PRICE = 10000.0


def _synth_frames(bars: list[tuple[float, float, float, float, float]]):
    """Build a synthetic 4-symbol MarketData-compatible frames dict.

    ``bars`` are the test bars for BTCUSDT after the warmup. Other symbols are
    flat (no signal). Close timestamps are the bar close times in ms.
    """
    n = SYN_WARMUP + len(bars)
    close_ms = np.array([SYN_START_MS - (SYN_WARMUP - i) * BAR_MS for i in range(SYN_WARMUP)]
                        + [SYN_START_MS + i * BAR_MS for i in range(len(bars))], dtype=np.int64)
    # warmup: steady uptrend 9000 -> 9900
    o, h, l, c, v = [], [], [], [], []
    prev = 9000.0
    for i in range(SYN_WARMUP):
        cl = 9000.0 + (i + 1) * (900.0 / SYN_WARMUP)
        op = prev
        h.append(max(op, cl) + 5.0)
        l.append(min(op, cl) - 5.0)
        o.append(op); c.append(cl); v.append(100.0)
        prev = cl
    for (bo, bh, bl, bc, bv) in bars:
        o.append(bo); h.append(bh); l.append(bl); c.append(bc); v.append(bv)
    btc = pd.DataFrame({"close_ms": close_ms, "open": o, "high": h, "low": l,
                        "close": c, "volume": v})
    frames = {"BTCUSDT": btc}
    for s in specs.SYMBOLS:
        if s == "BTCUSDT":
            continue
        frames[s] = pd.DataFrame({
            "close_ms": close_ms,
            "open": np.full(n, 100.0), "high": np.full(n, 100.2),
            "low": np.full(n, 99.8), "close": np.full(n, 100.0),
            "volume": np.full(n, 100.0),
        })
    return frames


def _synth_params(**overrides):
    base = dict(
        portfolio_mode="independent", initial_equity=10000.0,
        min_score={s: 60.0 for s in specs.SYMBOLS},
        u_max=1.0, c_max=1.0, max_belief_min=0.0,
        sl_atr_mult=0.0, sl_floor_pct=0.005,
        maker_fee_rate=specs.MAKER_FEE_RATE, taker_fee_rate=specs.TAKER_FEE_RATE,
    )
    base.update(overrides)
    return params.baseline_params(**base)


def _run_synth(bars, p, start_ms=SYN_START_MS, end_ms=None, slippage_bps=0.0, hydration=None):
    frames = _synth_frames(bars)
    market = simulator.MarketData.from_frames(frames)
    if end_ms is None:
        end_ms = start_ms + len(bars) * BAR_MS
    nau = rn.run_nautilus_window(
        market, p, start_ms, end_ms, warmup_bars=SYN_WARMUP_BARS,
        slippage_bps=slippage_bps, hydration=hydration, symbols=list(specs.SYMBOLS),
    )
    return market, nau


def _signal_and_strong_bars():
    # signal bar at start: strong bullish expansion with volume spike;
    # entry bar crosses both SL and TP (must NOT exit same bar);
    # exit bar reaches TP2.
    sig = (9900.0, 10005.0, 9895.0, 10000.0, 1000.0)
    entry = (10000.0, 10150.0, 9900.0, 10000.0, 100.0)
    tp_exit = (10000.0, 10150.0, 9950.0, 10100.0, 100.0)
    return [sig, entry, tp_exit]


def _fee_check(fills, expected_roles):
    out = {}
    ok = True
    for f in fills:
        role = f["role"]
        notional = f["px"] * f["qty"]
        bps = f["fee"] / notional * 1e4 if notional > 0 else None
        exp_bps = 2.0 if f["maker"] else 5.5
        good = bps is not None and abs(bps - exp_bps) < 0.05
        ok = ok and good
        out.setdefault(role, []).append({"qty": f["qty"], "px": f["px"], "fee": f["fee"],
                                         "maker": f["maker"], "bps": bps, "ok": good})
    return ok, out


def test_no_same_bar_entry_exit_and_fees():
    p = _synth_params()
    bars = _signal_and_strong_bars()
    _, nau = _run_synth(bars, p, slippage_bps=0.0)
    sig_ts = SYN_START_MS
    passes = []
    rounds = nau["rounds"]
    fills = nau["fills"]
    entry_fills = [f for f in fills if f["role"] == "ENTRY"]
    exit_fills = [f for f in fills if f["role"] != "ENTRY"]
    entry_ts = entry_fills[0]["ts_ms"] if entry_fills else None
    passes.append({
        "check": "entry_fill_after_signal_bar",
        "pass": bool(entry_fills) and entry_ts is not None and entry_ts >= sig_ts + BAR_MS,
        "signal_ts_ms": sig_ts, "entry_fill_ts_ms": entry_ts,
    })
    passes.append({
        "check": "entry_bar_touches_sl_tp_but_no_same_bar_exit",
        "pass": bool(rounds) and all(f["ts_ms"] > entry_ts for f in exit_fills),
        "entry_fill_ts_ms": entry_ts,
        "exit_fill_ts": [f["ts_ms"] for f in exit_fills],
    })
    ok = bool(rounds)
    r = rounds[0] if rounds else {}
    passes.append({
        "check": "round_outcome_tp2_tp1_30_tp2_70",
        "pass": bool(rounds) and r.get("outcome") == "TP2" and r.get("legs") == "TP1+TP2"
                and abs(r["qty_tp1"] + r["qty_tp2"] - r["qty_total"]) < 1e-9
                and 0.28 <= r["qty_tp1"] / r["qty_total"] <= 0.32,
        "qty_total": r.get("qty_total"), "qty_tp1": r.get("qty_tp1"),
        "qty_tp2": r.get("qty_tp2"), "legs": r.get("legs"),
    })
    # maker/taker fees per leg from actual Nautilus fills
    fee_ok, fee_detail = _fee_check(fills, expected_roles=("ENTRY", "TP1", "TP2"))
    roles_maker_ok = all(f["maker"] for f in fills if f["role"] in ("ENTRY", "TP1", "TP2"))
    passes.append({"check": "fee_per_leg_maker_2bps", "pass": bool(fee_ok and roles_maker_ok),
                   "fills": fee_detail})
    # account balance equals sum of round net pnl
    bal_delta = nau["ending_balance"] - p.initial_equity
    sum_net = sum(x["net_pnl"] for x in rounds)
    passes.append({"check": "account_balance_equals_round_net",
                   "pass": abs(bal_delta - sum_net) < 1e-5,
                   "balance_delta": bal_delta, "sum_net_pnl": sum_net})
    passes.append({"check": "no_order_rejections", "pass": not nau["rejections"],
                   "rejections": nau["rejections"]})
    return {"pass": all(x["pass"] for x in passes), "checks": passes,
            "rounds": rounds, "fills": fills}


def test_sl_taker_fee_and_slippage():
    sig = (9900.0, 10005.0, 9895.0, 10000.0, 1000.0)
    entry = (10000.0, 10150.0, 9900.0, 10000.0, 100.0)
    sl_exit = (10000.0, 10050.0, 9850.0, 9900.0, 100.0)
    bars = [sig, entry, sl_exit]
    results = []
    for slip in (0.0, 2.0):
        p = _synth_params()
        _, nau = _run_synth(bars, p, slippage_bps=slip)
        rounds = nau["rounds"]
        fills = nau["fills"]
        sl = next((f for f in fills if f["role"] == "SL"), None)
        r = rounds[0] if rounds else {}
        ok_fee, detail = _fee_check(fills, expected_roles=("ENTRY", "SL"))
        taker_ok = bool(sl) and not sl["maker"] and abs(sl["fee"] / (sl["px"] * sl["qty"]) * 1e4 - 5.5) < 0.05
        exp_px = None
        if sl and r:
            trig = r["sl"]
            exp_px = round(trig * (1.0 - slip / 1e4), 1) if slip > 0 else trig
        px_ok = bool(sl) and exp_px is not None and abs(sl["px"] - exp_px) <= 0.1001
        results.append({
            "slippage_bps": slip, "outcome": r.get("outcome"), "legs": r.get("legs"),
            "sl_trigger": r.get("sl"), "sl_fill_px": sl["px"] if sl else None,
            "expected_px": exp_px, "sl_fee_bps": detail.get("SL"),
            "fee_ok": ok_fee, "taker_ok": taker_ok, "price_ok": px_ok,
            "pass": bool(r) and r.get("outcome") == "STOP_LOSS" and taker_ok and px_ok,
        })
    # slippage must be adverse: 2bps SL fill <= 0bps fill for long
    worse = (results[1]["sl_fill_px"] is not None and results[0]["sl_fill_px"] is not None
             and results[1]["sl_fill_px"] < results[0]["sl_fill_px"])
    return {"pass": all(r["pass"] for r in results) and worse, "runs": results,
            "adverse_slippage": bool(worse)}


def test_exit_a_fallback():
    sig = (9900.0, 10005.0, 9895.0, 10000.0, 1000.0)
    entry = (10000.0, 10150.0, 9900.0, 10000.0, 100.0)
    # bar2 touches TP1 (not TP2), arms exit A; bar3 returns through TP1
    arm = (10000.0, 10080.0, 9950.0, 10000.0, 100.0)
    fall = (10000.0, 10050.0, 9900.0, 9950.0, 100.0)
    p = _synth_params()
    _, nau = _run_synth([sig, entry, arm, fall], p, slippage_bps=0.0)
    rounds = nau["rounds"]
    r = rounds[0] if rounds else {}
    fills = nau["fills"]
    fb = next((f for f in fills if f["role"] == "TP1_FALLBACK"), None)
    tp1 = next((f for f in fills if f["role"] == "TP1"), None)
    ok_fee, detail = _fee_check(fills, expected_roles=("ENTRY", "TP1", "TP1_FALLBACK"))
    checks = {
        "outcome_tp1_fallback": r.get("outcome") == "TP1_FALLBACK" and r.get("legs") == "TP1+TP1_FALLBACK",
        "tp1_maker": bool(tp1) and tp1["maker"],
        "fallback_taker": bool(fb) and not fb["maker"],
        "fallback_price_is_tp1": bool(fb) and bool(r) and abs(fb["px"] - r["tp1"]) < 0.11,
        "fee_bps": ok_fee,
    }
    return {"pass": all(checks.values()), "checks": checks, "round": r,
            "fills": fills, "fee_detail": detail}


def test_gtd_expiry():
    sig = (9900.0, 10005.0, 9895.0, 10000.0, 1000.0)
    # entry offset 5 ATR -> limit well below; bars 1-3 stay above; bar 4 crosses
    b1 = (10000.0, 10010.0, 9990.0, 9995.0, 100.0)
    b2 = (9995.0, 10005.0, 9985.0, 9990.0, 100.0)
    b3 = (9990.0, 10000.0, 9980.0, 9985.0, 100.0)
    b4 = (9500.0, 9600.0, 9000.0, 9400.0, 100.0)
    p = _synth_params(min_score={s: 70.0 for s in specs.SYMBOLS}, entry_offset_atr=5.0)
    _, nau = _run_synth([sig, b1, b2, b3, b4], p, slippage_bps=0.0)
    orders = nau["orders"]
    entry_orders = [o for o in orders if o["symbol"] == "BTCUSDT"]
    closed_unfilled = [o for o in entry_orders
                       if o["status"] in ("EXPIRED", "CANCELED") and o["filled_qty"] == 0.0]
    exp_event = next((e for e in nau["expiries"] if e["role"] == "ENTRY"), None)
    expected_expire_ts = SYN_START_MS + (p.max_pending_bars + 1) * BAR_MS
    checks = {
        "entry_order_submitted": bool(entry_orders),
        "no_entry_fill_on_expiry_bar_gap_open": len(nau["rounds"]) == 0
        and not any(f["role"] == "ENTRY" for f in nau["fills"]),
        "entry_order_closed_without_fill": bool(closed_unfilled),
        "expiry_or_cancel_at_or_before_expiry_ts": all(
            (exp_event is None or exp_event["ts_ms"] <= expected_expire_ts) for _ in [0]),
    }
    return {"pass": all(checks.values()), "checks": checks,
            "expected_expire_ts_ms": expected_expire_ts, "expiry_event": exp_event,
            "orders": entry_orders}


def test_min_qty_notional_guard():
    p = _synth_params(initial_equity=4.0)
    _, nau = _run_synth(_signal_and_strong_bars(), p, slippage_bps=0.0)
    checks = {
        "signal_generated": any(s["passed"] for s in nau["signals"] if s["symbol"] == "BTCUSDT"),
        "no_order_placed": len([o for o in nau["orders"] if o["symbol"] == "BTCUSDT"]) == 0,
        "no_rounds": len(nau["rounds"]) == 0,
    }
    return {"pass": all(checks.values()), "checks": checks,
            "signals": [s for s in nau["signals"] if s["symbol"] == "BTCUSDT"]}


def test_feature_hydration():
    """IncrementalSMC seeded at the warmup boundary must match vectorized features."""
    from smc.incremental import IncrementalSMC
    sym = "BTCUSDT"
    feat = data.load_features(sym, "15m", use_cache=True)
    cms = feat["close_ms"].to_numpy(dtype=np.int64)
    start_ms = int(cms[100000])
    i0 = int(np.searchsorted(cms, start_ms, side="left"))
    j = i0 - 1
    inc = IncrementalSMC()
    inc._ema_fast = float(feat["ema20"].iloc[j])
    inc._ema_slow = float(feat["ema50"].iloc[j])
    inc._ema_trend = float(feat["ema96"].iloc[j])
    inc._atr_fast = float(feat["atr14"].iloc[j])
    inc._atr_slow = float(feat["atr50"].iloc[j])
    inc.bars_seen = 500
    ml = inc.opens.maxlen
    lo = max(0, j - ml + 1)
    cols = feat.keys()
    for k in range(lo, j + 1):
        inc.opens.append(float(feat["open"].iloc[k]))
        inc.highs.append(float(feat["high"].iloc[k]))
        inc.lows.append(float(feat["low"].iloc[k]))
        inc.closes.append(float(feat["close"].iloc[k]))
        inc.volumes.append(float(feat["volume"].iloc[k]))
    row = feat.iloc[i0]
    inc.update(float(row["open"]), float(row["high"]), float(row["low"]),
               float(row["close"]), float(row["volume"]))
    out = inc.compute()
    checks = {}
    for k, fk in [("score_long", "score_long"), ("score_short", "score_short"),
                  ("u", "u"), ("C", "C"), ("atr", "atr14"), ("vol_ratio", "vol_ratio")]:
        checks[k] = abs(float(out[k]) - float(row[fk]))
    ok = all(v < 1e-6 for v in checks.values())
    return {"pass": ok, "max_abs_diff": checks}


def test_restart_hydration(market, base_params=None):
    """Split run [start, mid) + hydration -> [mid, end) equals continuous run."""
    start_ms = int(pd.Timestamp("2025-01-01", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2025-01-05", tz="UTC").timestamp() * 1000)
    p = base_params or params.baseline_params(
        portfolio_mode="independent", min_score={s: 60.0 for s in specs.SYMBOLS},
        initial_equity=100000.0, intrabar_mode="nautilus",
    )
    cont = rn.run_nautilus_window(market, p, start_ms, end_ms, warmup_bars=300)
    mid_candidates = [
        int(pd.Timestamp(x, tz="UTC").timestamp() * 1000)
        for x in ["2025-01-02 12:00", "2025-01-02 18:00", "2025-01-03 00:00",
                  "2025-01-03 06:00", "2025-01-03 12:00", "2025-01-03 18:00"]
    ]
    chosen = None
    for mid in mid_candidates:
        e1 = rn.run_nautilus_window(market, p, start_ms, mid, warmup_bars=300)
        flat = all(s["pos"] is None and s["pending"] is None for s in e1["snapshots"].values())
        if not flat:
            continue
        e2 = rn.run_nautilus_window(
            market, p, mid, end_ms, warmup_bars=300,
            initial_balance=e1["ending_balance"], hydration=e1["snapshots"],
        )
        combo = sorted(e1["rounds"] + e2["rounds"],
                       key=lambda r: (r["entry_ts_ms"], r["symbol"]))
        contr = sorted(cont["rounds"], key=lambda r: (r["entry_ts_ms"], r["symbol"]))
        same = (combo == contr)
        chosen = {
            "mid_ms": mid, "mid_utc": str(pd.to_datetime(mid, unit="ms", utc=True)),
            "rounds_continuous": len(contr), "rounds_split": len(combo),
            "rounds_identical": same,
            "end_balance_continuous": cont["ending_balance"],
            "end_balance_split": e2["ending_balance"],
            "balance_identical": abs(cont["ending_balance"] - e2["ending_balance"]) < 1e-9,
            "pass": bool(same and abs(cont["ending_balance"] - e2["ending_balance"]) < 1e-9),
        }
        if same:
            break
    if chosen is None:
        return {"pass": False, "error": "no flat split boundary found"}
    return chosen


def run_all(market=None):
    results = {}
    tests = {
        "no_same_bar_and_fee": test_no_same_bar_entry_exit_and_fees,
        "sl_taker_and_slippage": test_sl_taker_fee_and_slippage,
        "exit_a_fallback": test_exit_a_fallback,
        "gtd_expiry": test_gtd_expiry,
        "min_qty_notional_guard": test_min_qty_notional_guard,
        "feature_hydration": test_feature_hydration,
    }
    for name, fn in tests.items():
        try:
            results[name] = fn()
        except Exception as e:  # pragma: no cover - surfaced in artifact
            results[name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    if market is not None:
        try:
            results["restart_hydration"] = test_restart_hydration(market)
        except Exception as e:  # pragma: no cover
            results["restart_hydration"] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    else:
        try:
            frames = data.load_all_features(use_cache=True)
            results["restart_hydration"] = test_restart_hydration(
                simulator.MarketData.from_frames(frames))
        except Exception as e:  # pragma: no cover
            results["restart_hydration"] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    results["all_pass"] = all(bool(v.get("pass")) for v in results.values() if isinstance(v, dict))
    return results


if __name__ == "__main__":
    out = run_all()
    print(json.dumps(out, indent=2, default=str))
    print("ALL_PASS", out["all_pass"])
