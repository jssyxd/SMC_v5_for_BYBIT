"""Fast bar-level SMC v5 simulator for Bybit linear perpetuals.

Mirrors the NautilusTrader backtest semantics used by smc/nautilus_engine.py.
All decisions happen at 15m bar close t using only bars with close_ms <= t.
Orders submitted at t can only fill on bars t+1..t+max_pending_bars.

Intrabar model (explicit, because 15m OHLC cannot order wicks):
  conservative : if stop-loss and a take-profit are both touched in the same bar,
                 stop-loss wins (pessimistic).
  nautilus     : take-profit limit wins first, then stop-loss on remaining qty
                 (matches NautilusTrader bar_execution=True behaviour).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import specs
from .params import StrategyParams


@dataclass
class MarketData:
    """Feature frames aligned on a common 15m close-time grid."""
    close_ms: np.ndarray
    cols: dict[str, dict[str, np.ndarray]]
    close_time_index: dict[int, int]

    @classmethod
    def from_frames(cls, frames: dict[str, pd.DataFrame]) -> "MarketData":
        syms = list(frames)
        base = frames[syms[0]]["close_ms"].to_numpy(dtype=np.int64)
        for s in syms:
            c = frames[s]["close_ms"].to_numpy(dtype=np.int64)
            if len(c) != len(base) or not np.array_equal(c, base):
                raise ValueError(f"{s}: 15m close-time grid mismatch")
        cols = {s: {k: v.to_numpy(dtype=(np.int64 if k in ("timestamp", "close_ms") else float if k not in ("ready",) else bool))
                     for k, v in frames[s].items()} for s in syms}
        return cls(base, cols, {int(t): i for i, t in enumerate(base)})

    def window(self, start_ms: int, end_ms: int) -> tuple[int, int]:
        lo = int(np.searchsorted(self.close_ms, start_ms, side="left"))
        hi = int(np.searchsorted(self.close_ms, end_ms, side="left"))
        return lo, hi


def compute_swing_levels(df: pd.DataFrame, lookback: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Causal last-confirmed swing low/high usable during bar i.

    A pivot at p with `lookback` bars on each side is confirmed at close p+lookback.
    During bar i we may only use pivots with p+lookback <= i-1.
    """
    n = len(df)
    low = df["low"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    lb = lookback
    piv_low = np.zeros(n, dtype=bool)
    piv_high = np.zeros(n, dtype=bool)
    for p in range(lb, n - lb):
        seg_lo = low[p - lb:p + lb + 1]
        seg_hi = high[p - lb:p + lb + 1]
        piv_low[p] = low[p] <= seg_lo.min()
        piv_high[p] = high[p] >= seg_hi.max()
    last_lo = np.full(n, np.nan)
    last_hi = np.full(n, np.nan)
    cur_lo = np.nan
    cur_hi = np.nan
    for i in range(n):
        # pivot confirmed at close of bar i-1 -> pivot p = i-1-lb
        p = i - 1 - lb
        if p >= 0:
            if piv_low[p]:
                cur_lo = low[p]
            if piv_high[p]:
                cur_hi = high[p]
        last_lo[i] = cur_lo
        last_hi[i] = cur_hi
    return last_lo, last_hi


@dataclass
class PendingOrder:
    symbol: str
    direction: int
    price: float
    qty: float
    sl_dist: float
    atr: float
    close_signal: float
    score: float
    u: float
    c: float
    signal_i: int
    signal_ts_ms: int
    expires_i: int


@dataclass
class Position:
    symbol: str
    direction: int
    entry_i: int
    entry_ts_ms: int
    entry_px: float
    qty_total: float
    qty_remaining: float
    qty_tp1: float
    qty_tp2: float
    sl: float
    tp1: float
    tp2: float
    r_dist: float
    atr_signal: float
    atr_entry_bar: float
    score: float
    u: float
    c: float
    signal_i: int
    signal_ts_ms: int
    exit_policy: str
    stage: str = "pre_tp1"
    tp1_filled: bool = False
    armed: bool = False
    legs: list = field(default_factory=list)
    entry_fee: float = 0.0
    fees_total: float = 0.0
    gross_total: float = 0.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    post_tp1_mfe_r: float = 0.0
    post_tp1_mae_r: float = 0.0
    peak: float = 0.0
    trough: float = 0.0
    trail_stop: Optional[float] = None
    struct_stop: Optional[float] = None
    tp1_fill_i: Optional[int] = None
    tp1_fill_ts: Optional[int] = None


def split_exit_qty(qty: float, spec: dict, tp1_frac: float) -> tuple[float, float]:
    step = spec["size_increment"]
    min_q = spec["min_qty"]
    q = specs.floor_to_step(qty, step)
    if q < min_q - 1e-12:
        return 0.0, 0.0
    if q <= min_q + 1e-12:
        return q, 0.0
    tp1 = specs.floor_to_step(q * tp1_frac, step)
    if tp1 < min_q - 1e-12:
        tp1 = min_q
    tp2 = round((q - tp1) / step) * step
    if tp2 < min_q - 1e-12:
        if q - min_q >= min_q - 1e-12:
            tp1 = round((q - min_q) / step) * step
            tp2 = round((q - tp1) / step) * step
        else:
            tp1, tp2 = q, 0.0
    tp1 = min(tp1, q)
    tp2 = max(0.0, min(tp2, q - tp1))
    return round(tp1, 10), round(tp2, 10)


def round_price(px: float, spec: dict) -> float:
    inc = spec["price_increment"]
    prec = spec["price_precision"]
    return round(round(px / inc) * inc, prec)


class SMCBacktester:
    def __init__(self, market: MarketData, params: StrategyParams,
                 swing_cache: Optional[dict] = None):
        self.m = market
        self.p = params
        self.c = market.cols
        self.swing = swing_cache

    def _swing_for(self, symbol: str) -> tuple[np.ndarray, np.ndarray]:
        key = (symbol, self.p.structure_lookback)
        if self.swing is not None and key in self.swing:
            return self.swing[key]
        df = pd.DataFrame({"open": self.c[symbol]["open"], "high": self.c[symbol]["high"],
                           "low": self.c[symbol]["low"], "close": self.c[symbol]["close"]})
        res = compute_swing_levels(df, self.p.structure_lookback)
        if self.swing is not None:
            self.swing[key] = res
        return res

    def run(self, start_ms: int, end_ms: int,
            extra_gate: Optional[dict[str, np.ndarray]] = None,
            signal_fn: Optional[Callable] = None,
            collect_signals: bool = True,
            force_close_boundary: bool = False) -> dict:
        p = self.p
        lo, hi = self.m.window(start_ms, end_ms)
        syms = specs.SYMBOLS
        cols = self.c
        close_ms = self.m.close_ms

        # per-symbol precomputed volatile arrays
        O = {s: cols[s]["open"] for s in syms}
        H = {s: cols[s]["high"] for s in syms}
        L = {s: cols[s]["low"] for s in syms}
        Cc = {s: cols[s]["close"] for s in syms}
        V = {s: cols[s]["volume"] for s in syms}
        AT = {s: cols[s]["atr14"] for s in syms}
        SLONG = {s: cols[s]["score_long"] for s in syms}
        SSHORT = {s: cols[s]["score_short"] for s in syms}
        U = {s: cols[s]["u"] for s in syms}
        CV = {s: cols[s]["C"] for s in syms}
        BB = {s: cols[s]["b_bull"] for s in syms}
        BE = {s: cols[s]["b_bear"] for s in syms}
        READY = {s: cols[s]["ready"] for s in syms}
        if p.exit_policy == "D":
            sw_lo, sw_hi = {}, {}
            for s in syms:
                sw_lo[s], sw_hi[s] = self._swing_for(s)

        positions: dict[str, Position] = {}
        pending: dict[str, PendingOrder] = {}
        cooldown: dict[str, int] = {s: 0 for s in syms}
        consec_losses: dict[str, int] = {s: 0 for s in syms}
        balance = float(p.initial_equity)
        peak_equity = balance
        max_dd = 0.0
        equity_curve = []
        rounds: list[dict] = []
        legs_all: list[dict] = []
        signals: list[dict] = []

        def fee(side_px: float, qty: float, maker: bool) -> float:
            rate = p.maker_fee_rate if maker else p.taker_fee_rate
            return side_px * qty * rate

        def close_leg(pos: Position, qty: float, px_trigger: float, bar_i: int, ts_ms: int,
                      reason: str, maker: bool, gap_open: Optional[float] = None) -> None:
            nonlocal balance
            qty = min(qty, pos.qty_remaining)
            if qty <= 1e-12:
                return
            fill_px = px_trigger
            if not maker:
                # adverse slippage on taker/market exits
                fill_px = px_trigger * (1.0 - pos.direction * p.taker_slippage_bps / 1e4)
                if gap_open is not None:
                    # conservative gap: fill at open if open is worse than trigger
                    if pos.direction == 1 and gap_open < px_trigger:
                        fill_px = gap_open * (1.0 - p.taker_slippage_bps / 1e4)
                    elif pos.direction == -1 and gap_open > px_trigger:
                        fill_px = gap_open * (1.0 + p.taker_slippage_bps / 1e4)
            gross = (fill_px - pos.entry_px) * qty * pos.direction
            f = fee(fill_px, qty, maker)
            balance += gross - f
            pos.gross_total += gross
            pos.fees_total += f
            pos.qty_remaining = round(pos.qty_remaining - qty, 10)
            leg = {
                "round_id": None, "symbol": pos.symbol, "direction": "long" if pos.direction == 1 else "short",
                "entry_ts_ms": pos.entry_ts_ms, "exit_ts_ms": ts_ms, "bar_i": bar_i,
                "exit_px": fill_px, "qty": qty, "reason": reason, "maker": maker,
                "gross_pnl": gross, "fee": f, "net_pnl": gross - f,
            }
            pos.legs.append(leg)
            legs_all.append(leg)

        def finalize(pos: Position, bar_i: int, ts_ms: int) -> None:
            nonlocal balance, peak_equity, max_dd
            gross = pos.gross_total
            fees = pos.entry_fee + pos.fees_total
            net = gross - fees
            # entry fee was already debited from balance at entry
            r_net = net / (pos.r_dist * pos.qty_total) if pos.qty_total > 0 and pos.r_dist > 0 else 0.0
            outcome = pos.legs[-1]["reason"] if pos.legs else "UNKNOWN"
            reasons = [l["reason"] for l in pos.legs]
            rounds.append({
                "symbol": pos.symbol,
                "direction": "long" if pos.direction == 1 else "short",
                "signal_ts_ms": pos.signal_ts_ms, "entry_ts_ms": pos.entry_ts_ms,
                "exit_ts_ms": ts_ms, "entry_px": pos.entry_px,
                "qty_total": pos.qty_total, "qty_tp1": pos.qty_tp1, "qty_tp2": pos.qty_tp2,
                "sl": pos.sl, "tp1": pos.tp1, "tp2": pos.tp2, "sl_dist": pos.r_dist,
                "atr_signal": pos.atr_signal, "score": pos.score, "u": pos.u, "c": pos.c,
                "exit_policy": pos.exit_policy, "tp2_fill_mode": p.tp2_fill_mode,
                "gross_pnl": gross, "fees": fees, "net_pnl": net, "r_net": r_net,
                "win": bool(net > 0),
                "outcome": reasons[-1], "legs": "+".join(reasons),
                "n_legs": len(pos.legs),
                "holding_bars": bar_i - pos.entry_i,
                "mfe_r": pos.mfe_r, "mae_r": pos.mae_r,
                "post_tp1_mfe_r": pos.post_tp1_mfe_r, "post_tp1_mae_r": pos.post_tp1_mae_r,
                "tp1_fill_ts_ms": pos.tp1_fill_ts,
                "params_hash": p.hash(),
                "u_max": p.u_max, "c_max": p.c_max,
                "min_score": p.min_score_for(pos.symbol),
            })
            balance_now = balance
            peak_equity = max(peak_equity, balance_now)
            max_dd = max(max_dd, peak_equity - balance_now)
            # loss streak / cooldown state per symbol (net round PnL)
            if net > 0:
                consec_losses[pos.symbol] = 0
            else:
                consec_losses[pos.symbol] += 1
                if consec_losses[pos.symbol] >= p.max_loss_streak:
                    cooldown[pos.symbol] = p.cooldown_bars
                    consec_losses[pos.symbol] = 0

        def process_exits(s: str, i: int, ts_ms: int) -> None:
            pos = positions.get(s)
            if pos is None:
                return
            o, h, l, c = O[s][i], H[s][i], L[s][i], Cc[s][i]
            atr_now = AT[s][i] if not np.isnan(AT[s][i]) else pos.atr_signal
            d = pos.direction
            # MFE / MAE update for the open round
            if d == 1:
                pos.mfe_r = max(pos.mfe_r, (h - pos.entry_px) / pos.r_dist)
                pos.mae_r = max(pos.mae_r, (pos.entry_px - l) / pos.r_dist)
            else:
                pos.mfe_r = max(pos.mfe_r, (pos.entry_px - l) / pos.r_dist)
                pos.mae_r = max(pos.mae_r, (h - pos.entry_px) / pos.r_dist)

            def hit_sl(level: float) -> bool:
                return l <= level if d == 1 else h >= level

            def hit_tp(level: float) -> bool:
                return h >= level if d == 1 else l <= level

            naut = p.intrabar_mode == "nautilus"

            if pos.stage == "pre_tp1":
                sl_hit = hit_sl(pos.sl)
                tp1_hit = hit_tp(pos.tp1)
                tp2_hit = hit_tp(pos.tp2)
                if sl_hit and (tp1_hit or tp2_hit) and not naut:
                    close_leg(pos, pos.qty_remaining, pos.sl, i, ts_ms, "STOP_LOSS", maker=False, gap_open=o)
                    finalize(pos, i, ts_ms)
                    positions.pop(s)
                    return
                if tp1_hit:
                    q1 = pos.qty_tp1 if pos.qty_tp1 > 0 else pos.qty_remaining
                    close_leg(pos, q1, pos.tp1, i, ts_ms, "TP1", maker=True)
                    pos.tp1_filled = True
                    pos.tp1_fill_i = i
                    pos.tp1_fill_ts = ts_ms
                    pos.stage = "post_tp1"
                    pos.peak = h
                    pos.trough = l
                    if p.exit_policy == "C":
                        pos.trail_stop = max(pos.sl, h - p.trail_atr_mult * atr_now) if d == 1 else min(pos.sl, l + p.trail_atr_mult * atr_now)
                    if pos.qty_remaining <= 1e-12:
                        finalize(pos, i, ts_ms)
                        positions.pop(s)
                        return
                    if tp2_hit:
                        close_leg(pos, pos.qty_remaining, pos.tp2, i, ts_ms, "TP2", maker=True)
                        finalize(pos, i, ts_ms)
                        positions.pop(s)
                        return
                    if p.exit_policy == "A":
                        if (h > pos.tp1) if d == 1 else (l < pos.tp1):
                            pos.armed = True
                    if sl_hit and naut:
                        close_leg(pos, pos.qty_remaining, pos.sl, i, ts_ms, "STOP_LOSS", maker=False, gap_open=o)
                        finalize(pos, i, ts_ms)
                        positions.pop(s)
                        return
                    return
                if sl_hit:
                    close_leg(pos, pos.qty_remaining, pos.sl, i, ts_ms, "STOP_LOSS", maker=False, gap_open=o)
                    finalize(pos, i, ts_ms)
                    positions.pop(s)
                    return
                return

            # ---------- post TP1 ----------
            if pos.tp1_fill_i is not None:
                if d == 1:
                    pos.post_tp1_mfe_r = max(pos.post_tp1_mfe_r, (h - pos.entry_px) / pos.r_dist)
                    pos.post_tp1_mae_r = max(pos.post_tp1_mae_r, (pos.entry_px - l) / pos.r_dist)
                else:
                    pos.post_tp1_mfe_r = max(pos.post_tp1_mfe_r, (pos.entry_px - l) / pos.r_dist)
                    pos.post_tp1_mae_r = max(pos.post_tp1_mae_r, (h - pos.entry_px) / pos.r_dist)

            # effective protective stop at bar open (pre-update for causal trailing/structure)
            eff_stop = pos.sl
            if p.exit_policy == "C" and pos.trail_stop is not None:
                eff_stop = max(pos.sl, pos.trail_stop) if d == 1 else min(pos.sl, pos.trail_stop)
            elif p.exit_policy == "D":
                # last confirmed swing extreme known before this bar (usable during bar i)
                if d == 1:
                    sw = sw_lo[s][i]
                    if not np.isnan(sw) and sw < pos.sl:
                        sw = pos.sl
                    if not np.isnan(sw):
                        eff_stop = max(pos.sl, sw) if sw < o else pos.sl
                else:
                    sw = sw_hi[s][i]
                    if not np.isnan(sw) and sw > pos.sl:
                        sw = pos.sl
                    if not np.isnan(sw):
                        eff_stop = min(pos.sl, sw) if sw > o else pos.sl
            pos.struct_stop = eff_stop

            sl_hit = hit_sl(eff_stop)
            tp2_hit = hit_tp(pos.tp2)
            fb_hit = False
            if p.exit_policy == "A" and pos.armed:
                fb_hit = (l <= pos.tp1) if d == 1 else (h >= pos.tp1)

            if sl_hit and (tp2_hit or fb_hit) and not naut:
                close_leg(pos, pos.qty_remaining, eff_stop, i, ts_ms, "TRAIL_STOP" if p.exit_policy == "C" else ("STRUCT_STOP" if p.exit_policy == "D" else "STOP_LOSS"), maker=False, gap_open=o)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return
            if tp2_hit:
                if p.tp2_fill_mode == "market":
                    close_leg(pos, pos.qty_remaining, pos.tp2, i, ts_ms, "TP2_MARKET", maker=False)
                else:
                    close_leg(pos, pos.qty_remaining, pos.tp2, i, ts_ms, "TP2", maker=True)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return
            if fb_hit:
                close_leg(pos, pos.qty_remaining, pos.tp1, i, ts_ms, "TP1_FALLBACK", maker=False)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return
            if sl_hit:
                reason = "TRAIL_STOP" if p.exit_policy == "C" else ("STRUCT_STOP" if p.exit_policy == "D" else "STOP_LOSS")
                close_leg(pos, pos.qty_remaining, eff_stop, i, ts_ms, reason, maker=False, gap_open=o)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return

            # no exit: update trailing / arm state at bar close (for next bar)
            if p.exit_policy == "C":
                if d == 1:
                    pos.peak = max(pos.peak, h)
                    new_trail = pos.peak - p.trail_atr_mult * atr_now
                    pos.trail_stop = max(pos.trail_stop or pos.sl, new_trail)
                else:
                    pos.trough = min(pos.trough, l)
                    new_trail = pos.trough + p.trail_atr_mult * atr_now
                    pos.trail_stop = min(pos.trail_stop or pos.sl, new_trail)
            elif p.exit_policy == "A" and not pos.armed:
                if (d == 1 and h > pos.tp1) or (d == -1 and l < pos.tp1):
                    pos.armed = True

        def try_fill_pending(s: str, i: int, ts_ms: int) -> None:
            po = pending.get(s)
            if po is None:
                return
            o, h, l = O[s][i], H[s][i], L[s][i]
            filled = (l <= po.price) if po.direction == 1 else (h >= po.price)
            if filled:
                spec = specs.INSTRUMENT_SPECS[s]
                qty_total = po.qty
                tp1_qty, tp2_qty = split_exit_qty(qty_total, spec, p.tp1_fraction)
                qty_total = round(tp1_qty + tp2_qty, 10)
                if qty_total <= 0:
                    pending.pop(s, None)
                    return
                entry_px = po.price
                d = po.direction
                sl = round_price(entry_px - d * po.sl_dist, spec)
                tp1 = round_price(entry_px + d * p.tp1_r * po.sl_dist, spec)
                tp2 = round_price(entry_px + d * p.tp2_r * po.sl_dist, spec)
                efee = fee(entry_px, qty_total, maker=True)
                nonlocal balance
                balance -= efee
                pos = Position(
                    symbol=s, direction=d, entry_i=i, entry_ts_ms=ts_ms, entry_px=entry_px,
                    qty_total=qty_total, qty_remaining=qty_total, qty_tp1=tp1_qty, qty_tp2=tp2_qty,
                    sl=sl, tp1=tp1, tp2=tp2, r_dist=po.sl_dist, atr_signal=po.atr,
                    atr_entry_bar=AT[s][i] if not np.isnan(AT[s][i]) else po.atr,
                    score=po.score, u=po.u, c=po.c, signal_i=po.signal_i,
                    signal_ts_ms=po.signal_ts_ms, exit_policy=p.exit_policy,
                    entry_fee=efee, fees_total=0.0, peak=entry_px, trough=entry_px,
                )
                positions[s] = pos
                pending.pop(s, None)
                return
            if i >= po.expires_i:
                pending.pop(s, None)

        for i in range(lo, hi):
            ts_ms = int(close_ms[i])
            # 0) cooldown countdown for bars elapsed since cooldown was set
            for s in syms:
                if cooldown[s] > 0:
                    cooldown[s] -= 1
            # 1) process resting orders/exits with this bar's OHLC (Nautilus order)
            for s in syms:
                if s in pending:
                    try_fill_pending(s, i, ts_ms)
                elif s in positions:
                    process_exits(s, i, ts_ms)

            # 2) new signals at bar close
            candidates = []
            for s in syms:
                if s in positions or s in pending or cooldown[s] > 0:
                    continue
                if not READY[s][i]:
                    continue
                if extra_gate is not None and s in extra_gate and not bool(extra_gate[s][i]):
                    continue
                direction, score, sl_dist, atr_sig = None, None, None, None
                if signal_fn is not None:
                    sig = signal_fn(s, i, ts_ms, self)
                    if sig is None:
                        continue
                    direction, score, sl_dist, atr_sig = sig
                    u_val = float(U[s][i]); c_val = float(CV[s][i])
                else:
                    sl_s, ss_s = float(SLONG[s][i]), float(SSHORT[s][i])
                    min_sc = p.min_score_for(s)
                    if sl_s >= min_sc and sl_s > ss_s:
                        direction, score = 1, sl_s
                    elif ss_s >= min_sc and ss_s > sl_s:
                        direction, score = -1, ss_s
                    else:
                        continue
                    u_val, c_val = float(U[s][i]), float(CV[s][i])
                    if not (u_val <= p.u_max and c_val < p.c_max and max(float(BB[s][i]), float(BE[s][i])) >= p.max_belief_min):
                        if collect_signals:
                            signals.append({"ts_ms": ts_ms, "symbol": s, "direction": "long" if direction == 1 else "short",
                                            "score": score, "u": u_val, "c": c_val, "passed": False, "i": i})
                        continue
                    atr_sig = float(AT[s][i])
                    c_close = float(Cc[s][i])
                    sl_dist = max(atr_sig * p.sl_atr_mult, c_close * p.sl_floor_pct)
                if collect_signals:
                    signals.append({"ts_ms": ts_ms, "symbol": s, "direction": "long" if direction == 1 else "short",
                                    "score": score, "u": u_val, "c": c_val, "passed": True, "i": i})
                candidates.append({
                    "symbol": s, "direction": direction, "score": score,
                    "close": float(Cc[s][i]), "atr": atr_sig, "sl_dist": sl_dist, "u": u_val, "c": c_val, "i": i,
                })

            if candidates:
                margin_used = sum(pos.qty_remaining * pos.entry_px / p.leverage for pos in positions.values())
                free = max(balance - margin_used, 0.0)
                x = len(candidates)
                total_score = sum(cd["score"] for cd in candidates) or 1.0
                for cd in candidates:
                    s = cd["symbol"]
                    if len(positions) >= p.max_concurrent_positions and s not in positions:
                        continue
                    w = cd["score"] / total_score if total_score > 1e-9 else 1.0 / x
                    spec = specs.INSTRUMENT_SPECS[s]
                    if p.portfolio_mode == "independent":
                        risk_budget = free * p.risk_pct
                        alloc_margin = free * 0.90
                    else:
                        risk_budget = free * p.risk_pct * (w * x)
                        alloc_margin = free * 0.90 * w
                    sl_dist = max(cd["sl_dist"], 1e-9)
                    risk_qty = risk_budget / sl_dist
                    margin_qty = alloc_margin * p.leverage / cd["close"]
                    raw_qty = min(risk_qty, margin_qty, spec["max_qty"])
                    qty = specs.floor_to_step(raw_qty, spec["size_increment"])
                    if qty < spec["min_qty"] - 1e-12 or qty * cd["close"] < spec["min_notional"] - 1e-9:
                        continue
                    direction = cd["direction"]
                    off = p.entry_offset_atr * cd["atr"]
                    px = round_price(cd["close"] - direction * off, spec)
                    pending[s] = PendingOrder(
                        symbol=s, direction=direction, price=px, qty=qty,
                        sl_dist=sl_dist, atr=cd["atr"], close_signal=cd["close"],
                        score=cd["score"], u=cd["u"], c=cd["c"],
                        signal_i=i, signal_ts_ms=ts_ms, expires_i=i + p.max_pending_bars,
                    )

            # record equity curve at bar close (realized balance; open margin excluded)
            equity_curve.append((ts_ms, balance))
        if force_close_boundary and positions:
            boundary_i = hi - 1
            boundary_ts = int(close_ms[boundary_i])
            for s in list(positions):
                pos = positions[s]
                close_leg(pos, pos.qty_remaining, float(Cc[s][boundary_i]),
                          boundary_i, boundary_ts, "BOUNDARY_MTM", maker=False)
                finalize(pos, boundary_i, boundary_ts)
                positions.pop(s)
            equity_curve.append((boundary_ts, balance))

        return {
            "rounds": rounds, "legs": legs_all, "signals": signals,
            "equity_curve": equity_curve, "start_ms": start_ms, "end_ms": end_ms,
            "params": p.to_dict(),
        }
