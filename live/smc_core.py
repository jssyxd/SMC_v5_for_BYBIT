"""Pure helpers shared by the SMC v5 Bybit live service and its tests.

No NautilusTrader imports here so the sizing/level/causality logic can be
verified without constructing a trading node.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

SIZING_MODE = "usdt_notional_to_base_qty_v1"
TP2_EXECUTION_MODE = "MARKET_REDUCE_ONLY"
BAR_MS = 15 * 60 * 1000


def floor_to_step(qty: float, step: float) -> float:
    if step <= 0:
        return float(qty)
    return math.floor(float(qty) / float(step) + 1e-12) * float(step)


def round_price(px: float, spec: dict) -> float:
    inc = float(spec["price_increment"])
    prec = int(spec["price_precision"])
    if inc <= 0:
        return round(float(px), prec)
    return round(round(float(px) / inc) * inc, prec)


def split_exit_qty(qty: float, spec: dict, tp1_fraction: float) -> tuple[float, float]:
    """Split a step-aligned base quantity into TP1/TP2 legs.

    Mirrors ``smc.simulator.split_exit_qty``: TP1 gets floor(30% * qty), TP2 the
    remainder, both aligned to the Bybit qtyStep and never below minQty unless
    the whole position is too small to split.
    """
    step = float(spec["size_increment"])
    min_q = float(spec["min_qty"])
    q = floor_to_step(qty, step)
    if q < min_q - 1e-12:
        return 0.0, 0.0
    if q <= min_q + 1e-12:
        return round(q, 10), 0.0
    tp1 = floor_to_step(q * float(tp1_fraction), step)
    if tp1 < min_q - 1e-12:
        tp1 = min_q
    tp2 = round((q - tp1) / step) * step if step > 0 else q - tp1
    if tp2 < min_q - 1e-12:
        if q - min_q >= min_q - 1e-12:
            tp1 = round((q - min_q) / step) * step if step > 0 else q - min_q
            tp2 = round((q - tp1) / step) * step if step > 0 else q - tp1
        else:
            tp1, tp2 = q, 0.0
    tp1 = min(tp1, q)
    tp2 = max(0.0, min(tp2, q - tp1))
    return round(tp1, 10), round(tp2, 10)


def calc_sizing(free_usdt: float, close: float, atr: float, p, spec: dict,
                instrument=None) -> dict:
    """USDT risk-budget -> base-asset quantity (Bybit linear perpetual).

    risk_budget = free_usdt * risk_pct
    qty_risk    = risk_budget / sl_distance
    qty_margin  = free_usdt * 0.90 * leverage / close
    qty         = floor_to_step(min(qty_risk, qty_margin, max_qty), qtyStep)

    Never falls back to an integer contract count. Skips when the floored
    quantity is below minQty or minNotionalValue.
    """
    step = float(spec["size_increment"])
    min_qty = float(spec["min_qty"])
    min_notional = float(spec["min_notional"])
    max_qty = float(spec["max_qty"])
    sp = int(spec["size_precision"])
    if instrument is not None:
        try:
            step = float(instrument.size_increment.as_double())
            min_qty = float(instrument.min_quantity.as_double())
            sp = int(instrument.size_precision)
        except Exception:
            pass
    leverage = float(p.leverage)
    out = {
        "sizing_mode": SIZING_MODE,
        "ok": False,
        "reason": None,
        "free_usdt": float(free_usdt),
        "close": float(close),
        "atr": float(atr),
        "leverage": leverage,
        "risk_pct": float(p.risk_pct),
        "risk_budget": 0.0,
        "sl_dist": 0.0,
        "risk_qty": 0.0,
        "margin_qty": 0.0,
        "raw_qty": 0.0,
        "qty": 0.0,
        "qty_tp1": 0.0,
        "qty_tp2": 0.0,
        "qty_step": step,
        "min_qty": min_qty,
        "min_notional": min_notional,
    }
    if free_usdt is None or free_usdt <= 0:
        out["reason"] = "insufficient_free_equity"
        return out
    if close <= 0 or not math.isfinite(close):
        out["reason"] = "invalid_price"
        return out
    sl_dist = max(float(atr) * float(p.sl_atr_mult), float(close) * float(p.sl_floor_pct))
    out["sl_dist"] = sl_dist
    if sl_dist <= 0 or not math.isfinite(sl_dist):
        out["reason"] = "invalid_sl_distance"
        return out
    risk_budget = float(free_usdt) * float(p.risk_pct)
    risk_qty = risk_budget / sl_dist
    margin_qty = float(free_usdt) * 0.90 * leverage / float(close)
    raw = min(risk_qty, margin_qty, max_qty)
    out.update(risk_budget=risk_budget, risk_qty=risk_qty, margin_qty=margin_qty, raw_qty=raw)
    qty_floor = round(floor_to_step(raw, step), sp)
    if qty_floor < min_qty - 1e-12:
        out["reason"] = "below_min_qty"
        return out
    if qty_floor * float(close) < min_notional - 1e-9:
        out["reason"] = "below_min_notional"
        return out
    q1, q2 = split_exit_qty(qty_floor, spec, float(p.tp1_fraction))
    qty = round(q1 + q2, sp)
    if qty < min_qty - 1e-12 or qty * float(close) < min_notional - 1e-9 or qty <= 0:
        out["reason"] = "below_venue_minimum_after_split"
        return out
    out.update(
        ok=True,
        qty=qty,
        qty_tp1=q1,
        qty_tp2=q2,
    )
    return out


def calc_entry_price(close: float, direction: int, atr: float, p, spec: dict) -> float:
    px = round_price(close - direction * float(p.entry_offset_atr) * float(atr), spec)
    inc = float(spec["price_increment"])
    if direction == 1 and px >= close:
        px = round_price(close - inc, spec)
    elif direction == -1 and px <= close:
        px = round_price(close + inc, spec)
    return px


def calc_levels(entry_px: float, direction: int, sl_dist: float, p, spec: dict) -> tuple[float, float, float]:
    sl = round_price(entry_px - direction * sl_dist, spec)
    tp1 = round_price(entry_px + direction * float(p.tp1_r) * sl_dist, spec)
    tp2 = round_price(entry_px + direction * float(p.tp2_r) * sl_dist, spec)
    return sl, tp1, tp2


def decide_signal(feat: dict, p, symbol: str) -> dict:
    sl_s = float(feat["score_long"])
    ss_s = float(feat["score_short"])
    if hasattr(p, "min_score_for"):
        min_sc = float(p.min_score_for(symbol))
    elif isinstance(getattr(p, "min_score", None), dict):
        min_sc = float(p.min_score.get(symbol, 60.0))
    else:
        min_sc = float(getattr(p, "min_score", 60.0))
    direction = 0
    score = 0.0
    if sl_s >= min_sc and sl_s > ss_s:
        direction, score = 1, sl_s
    elif ss_s >= min_sc and ss_s > sl_s:
        direction, score = -1, ss_s
    passed = (
        direction != 0
        and float(feat["u"]) <= float(p.u_max)
        and float(feat["C"]) < float(p.c_max)
        and max(float(feat["b_bull"]), float(feat["b_bear"])) >= float(p.max_belief_min)
    )
    return {
        "direction": direction,
        "score": score,
        "min_score": min_sc,
        "passed": bool(passed),
        "u": float(feat["u"]),
        "C": float(feat["C"]),
        "b_bull": float(feat["b_bull"]),
        "b_bear": float(feat["b_bear"]),
        "close": float(feat["close"]),
        "atr": float(feat["atr"]),
    }


def is_new_closed_bar(last_bar_ts_ms, bar_ts_ms: int) -> bool:
    """Strict monotonic bar close timestamps; rejects duplicate/unclosed bars."""
    if last_bar_ts_ms is None:
        return True
    return int(bar_ts_ms) > int(last_bar_ts_ms)


def advance_pending_bars(pending: dict | None, bar_ts_ms: int, max_pending_bars: int):
    """Advance pending-entry lifetime on a *subsequent* closed bar only.

    Returns ``(pending, expired)``. A bar at or before the signal bar timestamp
    is ignored, so a pending entry can never be evaluated/filled on its signal
    bar and its lifetime counts bars strictly after the signal bar.
    """
    if pending is None:
        return None, False
    sig_ts = int(pending.get("signal_ts_ms", 0))
    if int(bar_ts_ms) <= sig_ts:
        return pending, False
    bars = int(pending.get("bars", 0)) + 1
    pending["bars"] = bars
    return pending, bars >= int(max_pending_bars)


def tp2_reached(direction: int, price: float, tp2: float) -> bool:
    return price >= tp2 if direction == 1 else price <= tp2


def tp1_beyond(direction: int, price: float, tp1: float) -> bool:
    return price > tp1 if direction == 1 else price < tp1


def tp2_close_qty(pos: dict) -> float:
    """Quantity the TP2 market leg should close (70% leg, bounded by remaining)."""
    remaining = float(pos.get("qty_remaining", 0.0))
    q2 = float(pos.get("qty_tp2", 0.0))
    if q2 <= 1e-12:
        return 0.0
    return max(0.0, min(q2, remaining))


def atomic_write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2, default=str, sort_keys=True)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str, sort_keys=True) + "\n")
