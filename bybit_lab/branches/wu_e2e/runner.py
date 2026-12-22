"""Branch-local portfolio backtester for the 戊 E2E ML model.

Faithful port of `smc.simulator.SMCBacktester.run` (frozen SMC v5 exit geometry:
SL = max(1.5*ATR14, 0.5%*close), TP1 = 1.5R @30%, TP2 = 2.0R @70%, exit policy A,
conservative intrabar, batch sizing) with two differences:

  1. entries are driven by precomputed model probabilities P(up) + a confidence
     threshold (tau) instead of the SMC score/gate;
  2. an offline gate halts new entries when the rolling window of closed rounds
     shows a win-rate / net-PnL collapse.

Rounds/legs carry the same fields as the simulator so `smc.metrics.round_metrics`
and `smc.causality.check_trade_causality` work unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from smc import specs
from smc.params import StrategyParams
from smc.simulator import MarketData, Position, PendingOrder, round_price, split_exit_qty


@dataclass
class OfflineGate:
    """Rolling-window auto-offline rule.

    window closed rounds; halt new entries when rolling win rate < wr_thresh OR
    rolling net PnL < pnl_cliff, for cooldown_bars bars.  Thresholds are predefined
    on IS (see run_e2e).  When still below threshold after cooldown, it re-triggers.
    """
    window: int = 20
    wr_thresh: float = 0.50
    pnl_cliff: float = -1000.0
    cooldown_bars: int = 48

    def __post_init__(self):
        self.outcomes: list[tuple[bool, float]] = []
        self.halted_until: int = -1
        self.events: list[dict] = []
        self.halted_bars: int = 0
        self.suppressed: int = 0

    def observe(self, win: bool, net_pnl: float) -> None:
        self.outcomes.append((bool(win), float(net_pnl)))

    def evaluate(self, i: int, ts_ms: int) -> bool:
        """Update halt state at bar i (after this bar's exits).  Returns halted flag."""
        if i <= self.halted_until:
            self.halted_bars += 1
            return True
        if len(self.outcomes) >= self.window:
            wins = [w for w, _ in self.outcomes[-self.window:]]
            pnls = [pnl for _, pnl in self.outcomes[-self.window:]]
            wr = sum(wins) / self.window
            net = sum(pnls)
            if wr < self.wr_thresh or net < self.pnl_cliff:
                self.halted_until = i + self.cooldown_bars
                self.events.append({
                    "trigger_bar_i": int(i), "trigger_ts_ms": int(ts_ms),
                    "rolling_wr": round(float(wr), 6), "rolling_pnl": round(float(net), 4),
                    "cooldown_bars": int(self.cooldown_bars), "reason":
                    "wr" if wr < self.wr_thresh else "pnl",
                })
                self.halted_bars += 1
                return True
        return False

    def stats(self) -> dict:
        return {
            "window": self.window, "wr_thresh": self.wr_thresh, "pnl_cliff": self.pnl_cliff,
            "cooldown_bars": self.cooldown_bars, "n_events": len(self.events),
            "halted_bars": self.halted_bars, "suppressed_signals": self.suppressed,
        }


class MLBacktester:
    def __init__(self, market: MarketData, params: StrategyParams,
                 pred_up: dict[str, np.ndarray], conf: dict[str, np.ndarray], tau: float):
        self.m = market
        self.p = params
        self.c = market.cols
        self.pred_up = pred_up
        self.conf = conf
        self.tau = tau

    def run(self, start_ms: int, end_ms: int, offline: Optional[OfflineGate] = None) -> dict:
        p = self.p
        lo, hi = self.m.window(start_ms, end_ms)
        syms = specs.SYMBOLS
        cols = self.c
        close_ms = self.m.close_ms

        O = {s: cols[s]["open"] for s in syms}
        H = {s: cols[s]["high"] for s in syms}
        L = {s: cols[s]["low"] for s in syms}
        Cc = {s: cols[s]["close"] for s in syms}
        AT = {s: cols[s]["atr14"] for s in syms}
        READY = {s: cols[s]["ready"] for s in syms}

        positions: dict[str, Position] = {}
        pending: dict[str, PendingOrder] = {}
        cooldown: dict[str, int] = {s: 0 for s in syms}
        consec_losses: dict[str, int] = {s: 0 for s in syms}
        balance = float(p.initial_equity)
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
            pos.legs.append({
                "symbol": pos.symbol, "direction": "long" if pos.direction == 1 else "short",
                "entry_ts_ms": pos.entry_ts_ms, "exit_ts_ms": ts_ms, "bar_i": bar_i,
                "exit_px": fill_px, "qty": qty, "reason": reason, "maker": maker,
                "gross_pnl": gross, "fee": f, "net_pnl": gross - f,
            })

        def finalize(pos: Position, bar_i: int, ts_ms: int) -> None:
            nonlocal balance
            gross = pos.gross_total
            fees = pos.entry_fee + pos.fees_total
            net = gross - fees
            r_net = net / (pos.r_dist * pos.qty_total) if pos.qty_total > 0 and pos.r_dist > 0 else 0.0
            reasons = [l["reason"] for l in pos.legs]
            rid = len(rounds)
            for lg in pos.legs:
                lg["round_id"] = rid
                legs_all.append(lg)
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
                "outcome": reasons[-1] if reasons else "UNKNOWN", "legs": "+".join(reasons),
                "n_legs": len(pos.legs),
                "holding_bars": bar_i - pos.entry_i,
                "mfe_r": pos.mfe_r, "mae_r": pos.mae_r,
                "post_tp1_mfe_r": pos.post_tp1_mfe_r, "post_tp1_mae_r": pos.post_tp1_mae_r,
                "tp1_fill_ts_ms": pos.tp1_fill_ts,
                "params_hash": p.hash(),
                "u_max": p.u_max, "c_max": p.c_max, "min_score": p.min_score_for(pos.symbol),
            })
            if net > 0:
                consec_losses[pos.symbol] = 0
            else:
                consec_losses[pos.symbol] += 1
                if consec_losses[pos.symbol] >= p.max_loss_streak:
                    cooldown[pos.symbol] = p.cooldown_bars
                    consec_losses[pos.symbol] = 0
            if offline is not None:
                offline.observe(bool(net > 0), net)

        def process_exits(s: str, i: int, ts_ms: int) -> None:
            pos = positions.get(s)
            if pos is None:
                return
            o, h, l, c = O[s][i], H[s][i], L[s][i], Cc[s][i]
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

            # policy A + conservative intrabar (frozen)
            if pos.stage == "pre_tp1":
                sl_hit = hit_sl(pos.sl)
                tp1_hit = hit_tp(pos.tp1)
                tp2_hit = hit_tp(pos.tp2)
                if sl_hit and (tp1_hit or tp2_hit):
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
                    if pos.qty_remaining <= 1e-12:
                        finalize(pos, i, ts_ms)
                        positions.pop(s)
                        return
                    if tp2_hit:
                        close_leg(pos, pos.qty_remaining, pos.tp2, i, ts_ms, "TP2", maker=True)
                        finalize(pos, i, ts_ms)
                        positions.pop(s)
                        return
                    if (h > pos.tp1) if d == 1 else (l < pos.tp1):
                        pos.armed = True
                    return
                if sl_hit:
                    close_leg(pos, pos.qty_remaining, pos.sl, i, ts_ms, "STOP_LOSS", maker=False, gap_open=o)
                    finalize(pos, i, ts_ms)
                    positions.pop(s)
                    return
                return

            # post TP1
            if pos.tp1_fill_i is not None:
                if d == 1:
                    pos.post_tp1_mfe_r = max(pos.post_tp1_mfe_r, (h - pos.entry_px) / pos.r_dist)
                    pos.post_tp1_mae_r = max(pos.post_tp1_mae_r, (pos.entry_px - l) / pos.r_dist)
                else:
                    pos.post_tp1_mfe_r = max(pos.post_tp1_mfe_r, (pos.entry_px - l) / pos.r_dist)
                    pos.post_tp1_mae_r = max(pos.post_tp1_mae_r, (h - pos.entry_px) / pos.r_dist)

            sl_hit = hit_sl(pos.sl)
            tp2_hit = hit_tp(pos.tp2)
            fb_hit = (l <= pos.tp1) if d == 1 else (h >= pos.tp1)
            if pos.armed and (sl_hit and (tp2_hit or fb_hit)):
                close_leg(pos, pos.qty_remaining, pos.sl, i, ts_ms, "STOP_LOSS", maker=False, gap_open=o)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return
            if tp2_hit:
                close_leg(pos, pos.qty_remaining, pos.tp2, i, ts_ms, "TP2", maker=True)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return
            if fb_hit and pos.armed:
                close_leg(pos, pos.qty_remaining, pos.tp1, i, ts_ms, "TP1_FALLBACK", maker=False)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return
            if sl_hit:
                close_leg(pos, pos.qty_remaining, pos.sl, i, ts_ms, "STOP_LOSS", maker=False, gap_open=o)
                finalize(pos, i, ts_ms)
                positions.pop(s)
                return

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
            for s in syms:
                if cooldown[s] > 0:
                    cooldown[s] -= 1
            for s in syms:
                if s in pending:
                    try_fill_pending(s, i, ts_ms)
                elif s in positions:
                    process_exits(s, i, ts_ms)

            halted = offline.evaluate(i, ts_ms) if offline is not None else False

            candidates = []
            for s in syms:
                if s in positions or s in pending or cooldown[s] > 0:
                    continue
                if not READY[s][i]:
                    continue
                p_up = float(self.pred_up[s][i])
                if not np.isfinite(p_up):
                    continue
                c_val = float(self.conf[s][i])
                if c_val < self.tau:
                    continue
                direction = 1 if p_up > 0.5 else (-1 if p_up < 0.5 else 0)
                if direction == 0:
                    continue
                score = 0.5 + c_val
                atr_sig = float(AT[s][i])
                c_close = float(Cc[s][i])
                sl_dist = max(atr_sig * p.sl_atr_mult, c_close * p.sl_floor_pct)
                if halted:
                    if offline is not None:
                        offline.suppressed += 1
                    signals.append({"ts_ms": ts_ms, "symbol": s, "direction": direction,
                                    "p_up": p_up, "conf": c_val, "passed": False, "i": i})
                    continue
                signals.append({"ts_ms": ts_ms, "symbol": s, "direction": direction,
                                "p_up": p_up, "conf": c_val, "passed": True, "i": i})
                candidates.append({"symbol": s, "direction": direction, "score": score,
                                   "close": c_close, "atr": atr_sig, "sl_dist": sl_dist,
                                   "u": float(cols[s]["u"][i]), "c": float(cols[s]["C"][i]), "i": i})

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

        return {"rounds": rounds, "legs": legs_all, "signals": signals,
                "start_ms": start_ms, "end_ms": end_ms, "params": p.to_dict()}
