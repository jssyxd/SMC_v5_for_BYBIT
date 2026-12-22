"""Branch-local simulator extension for rework_exits.

Same state machine as smc.simulator.SMCBacktester (identical entry/fill/exit
ordering, conservative intrabar SL priority, batch portfolio sizing). The ONLY
delta is optional ``breakeven_after_tp1``: after a TP1 partial fill, move the
protective stop to the entry price (v4 IF-1b hypothesis). For variants without
breakeven (a, c, d) parity against the shared simulator is asserted in
run_exits.py.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from smc import specs
from smc.params import StrategyParams
from smc import specs as _specs
from smc.simulator import (
    MarketData,
    PendingOrder,
    Position,
    compute_swing_levels,
    round_price,
    split_exit_qty as _shared_split_exit_qty,
)


def split_exit_qty_rework(qty: float, spec: dict, tp1_frac: float) -> tuple[float, float]:
    """Branch-local split: honor tp1_fraction == 1.0 as a true single-TP.

    Shared smc.simulator.split_exit_qty re-splits a 100% request into
    (qty - min_qty, min_qty) because its min-leg repair runs even when tp1_frac
    asks for a single target. Exit variant c must be a genuine 100% TP1, so
    handle >=1.0 here and delegate all other fractions unchanged (parity for
    variants a/d is still asserted against the shared simulator).
    """
    if tp1_frac >= 1.0 - 1e-12:
        step = spec["size_increment"]
        min_q = spec["min_qty"]
        q = _specs.floor_to_step(qty, step)
        if q < min_q - 1e-12:
            return 0.0, 0.0
        return round(q, 10), 0.0
    return _shared_split_exit_qty(qty, spec, tp1_frac)


class ReworkBacktester:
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
            collect_signals: bool = True) -> dict:
        p = self.p
        be = bool(getattr(p, "breakeven_after_tp1", False))
        variant = str(getattr(p, "variant", ""))
        lo, hi = self.m.window(start_ms, end_ms)
        syms = specs.SYMBOLS
        cols = self.c
        close_ms = self.m.close_ms

        O = {s: cols[s]["open"] for s in syms}
        H = {s: cols[s]["high"] for s in syms}
        L = {s: cols[s]["low"] for s in syms}
        Cc = {s: cols[s]["close"] for s in syms}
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
                fill_px = px_trigger * (1.0 - pos.direction * p.taker_slippage_bps / 1e4)
                if gap_open is not None:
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
            feex = pos.fees_total
            fees = pos.entry_fee + feex
            net = gross - fees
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
                "variant": variant, "breakeven_after_tp1": be, "tp1_fraction": p.tp1_fraction,
                "entry_fee": pos.entry_fee, "exit_fees": feex,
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
                    # ---- branch delta: v4-style breakeven after TP1 ----
                    if be:
                        pos.sl = pos.entry_px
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

            eff_stop = pos.sl
            if p.exit_policy == "C" and pos.trail_stop is not None:
                eff_stop = max(pos.sl, pos.trail_stop) if d == 1 else min(pos.sl, pos.trail_stop)
            elif p.exit_policy == "D":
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

            at_breakeven = bool(be and pos.tp1_filled and abs(pos.sl - pos.entry_px) <= 1e-9)
            sl_reason = ("BREAKEVEN" if at_breakeven else
                         ("TRAIL_STOP" if p.exit_policy == "C" else
                          ("STRUCT_STOP" if p.exit_policy == "D" else "STOP_LOSS")))

            sl_hit = hit_sl(eff_stop)
            tp2_hit = hit_tp(pos.tp2)
            fb_hit = False
            if p.exit_policy == "A" and pos.armed:
                fb_hit = (l <= pos.tp1) if d == 1 else (h >= pos.tp1)

            if sl_hit and (tp2_hit or fb_hit) and not naut:
                close_leg(pos, pos.qty_remaining, eff_stop, i, ts_ms, sl_reason, maker=False, gap_open=o)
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
                close_leg(pos, pos.qty_remaining, eff_stop, i, ts_ms, sl_reason, maker=False, gap_open=o)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return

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
                tp1_qty, tp2_qty = split_exit_qty_rework(qty_total, spec, p.tp1_fraction)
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
            for s in syms:
                if cooldown[s] > 0:
                    cooldown[s] -= 1
            for s in syms:
                if s in pending:
                    try_fill_pending(s, i, ts_ms)
                elif s in positions:
                    process_exits(s, i, ts_ms)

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

            equity_curve.append((ts_ms, balance))

        return {
            "rounds": rounds, "legs": legs_all, "signals": signals,
            "equity_curve": equity_curve, "start_ms": start_ms, "end_ms": end_ms,
            "params": p.to_dict(),
        }
