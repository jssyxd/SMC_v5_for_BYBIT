"""NautilusTrader backtest engine for Bybit linear perpetual SMC strategy.

The strategy mirrors smc/simulator.py at bar close, using a native Nautilus
limit order for the *entry* on venue BYBIT. Sizing uses an internal realized-cash
ledger identical to the simulator's `portfolio_mode="independent"` so
trade-by-trade parity can be checked on the same parameters.

Lookahead-free order model
--------------------------
NautilusTrader backtest event order for a bar B is:
  1. `exchange.process_bar(B)` walks open->high/low->close, matching resting
     orders at each price point. `on_order_filled` fires *synchronously* during
     this walk (before `on_bar(B)`).
  2. `on_bar(B)` runs after the walk.

The entry limit is submitted inside `on_bar(t)` (decision at close t), so it can
only be matched against bars t+1..t+max_pending_bars — never bar t. It carries a
GTD expiry so the matching engine removes it after the last valid fill bar
(manual `cancel_order` leaves orders in PENDING_CANCEL which can still fill).

Exits are decided *at bar close* in `on_bar`, replicating the simulator's
`process_exits` exactly (nautilus = TP first, conservative = SL first). Because
Nautilus native matching uses a fixed high-first walk, it cannot reproduce the
simulator's TP-first convention for shorts; replicating the exit decision from
the bar's OHLC in `on_bar` is the only way to be trade-for-trade consistent.
"""
from __future__ import annotations

import bisect  # noqa: F401
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.models import MakerTakerFeeModel
from nautilus_trader.common.config import LoggingConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import (
    AccountType, AggregationSource, BarAggregation, OmsType, OrderSide, PriceType,
    TimeInForce, TriggerType,
)
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from . import data, specs
from .incremental import IncrementalSMC
from .params import StrategyParams
from .simulator import compute_swing_levels, round_price, split_exit_qty


class SMCStrategyConfig(StrategyConfig):
    symbol: str
    bar_type: BarType
    params_json: str
    start_ms: int
    end_ms: int
    extra_gate_path: str = ""
    warmup_bars: int = 300


class BybitSMCStrategy(Strategy):
    def __init__(self, config: SMCStrategyConfig):
        super().__init__(config)
        self.sym = config.symbol
        self.p = StrategyParams(**json.loads(config.params_json))
        self.start_ms = config.start_ms
        self.end_ms = config.end_ms
        self.spec = specs.INSTRUMENT_SPECS[self.sym]
        self.feats = IncrementalSMC(pullback_mult=self.p.pullback_mult)
        self.bar_count = 0
        self.in_window = False
        # Shared realized-cash ledger across all symbols (matches the simulator's
        # single global `balance` / `margin_used` for portfolio sizing).
        self.shared: Optional[dict] = None
        self.cooldown = 0
        self.consec_losses = 0
        self.pending: Optional[dict] = None
        self.pos: Optional[dict] = None
        self.order_roles: dict[str, str] = {}
        self.rounds: list[dict] = []
        self.legs: list[dict] = []
        self.signals: list[dict] = []
        self.extra_allowed: Optional[np.ndarray] = None
        self.extra_close_ms: Optional[np.ndarray] = None
        self._last_close: Optional[float] = None
        self.rejections: list = []
        # Entry partial-fill accumulator (Nautilus may split a limit fill).
        self._entry_acc_qty: float = 0.0
        self._entry_done: bool = False
        self._seeded: bool = False
        if config.extra_gate_path:
            z = np.load(config.extra_gate_path, allow_pickle=True)
            self.extra_close_ms = z["close_ms"].astype(np.int64)
            self.extra_allowed = z["allowed"].astype(bool)

    # ---------------- lifecycle ----------------
    def on_start(self):
        self.subscribe_bars(self.config.bar_type)
        self._seed_features()
        if self.p.exit_policy == "D":
            df = data.load_bars(self.sym, "15m")
            lo, hi = compute_swing_levels(df, self.p.structure_lookback)
            self._swing_close_ms = df["close_ms"].to_numpy(dtype=np.int64)
            self._swing_lo = lo
            self._swing_hi = hi
        else:
            self._swing_close_ms = None

    def _seed_features(self):
        """Seed IncrementalSMC EMA/ATR/deques from the precomputed causal feature
        arrays at the warmup boundary (the bar just before `start_ms`), so the
        incremental state matches the vectorized (dataset-bar-0 recursed) features
        exactly. Without this, EMA96/ATR50 retain a small seed residual over a
        short warmup and qty/sl_dist diverge from the simulator."""
        feat = data.load_features(self.sym, "15m", use_cache=True)
        cms = feat["close_ms"].to_numpy(dtype=np.int64)
        i0 = int(np.searchsorted(cms, self.start_ms, side="left"))
        j = i0 - 1  # last bar strictly before the window
        if j < 55 or j >= len(feat):
            return  # not enough history to seed; fall back to incremental warmup
        f = self.feats
        f._ema_fast = float(feat["ema20"].iloc[j])
        f._ema_slow = float(feat["ema50"].iloc[j])
        f._ema_trend = float(feat["ema96"].iloc[j])
        f._atr_fast = float(feat["atr14"].iloc[j])
        f._atr_slow = float(feat["atr50"].iloc[j])
        f.bars_seen = self.config.warmup_bars
        ml = f.opens.maxlen
        lo = max(0, j - ml + 1)
        o = feat["open"].to_numpy(); h = feat["high"].to_numpy()
        l = feat["low"].to_numpy(); c = feat["close"].to_numpy(); v = feat["volume"].to_numpy()
        for k in range(lo, j + 1):
            f.opens.append(float(o[k])); f.highs.append(float(h[k]))
            f.lows.append(float(l[k])); f.closes.append(float(c[k])); f.volumes.append(float(v[k]))
        self._seeded = True

    def _extra_ok(self, ts_ms: int) -> bool:
        if self.extra_allowed is None:
            return True
        i = int(np.searchsorted(self.extra_close_ms, ts_ms, side="left"))
        if i >= len(self.extra_close_ms) or self.extra_close_ms[i] != ts_ms:
            return False
        return bool(self.extra_allowed[i])

    def _swing_at(self, ts_ms: int):
        i = int(np.searchsorted(self._swing_close_ms, ts_ms, side="left"))
        if i >= len(self._swing_close_ms) or self._swing_close_ms[i] != ts_ms:
            return np.nan, np.nan
        return self._swing_lo[i], self._swing_hi[i]

    def _order_qty(self, qty: float) -> Quantity:
        return Quantity.from_str(f"{qty:.{self.spec['size_precision']}f}")

    def _order_px(self, px: float) -> Price:
        return Price.from_str(f"{px:.{self.spec['price_precision']}f}")

    def _submit(self, order, role: str):
        self.order_roles[str(order.client_order_id)] = role
        self.submit_order(order)

    # ---------------- bar pipeline ----------------
    def on_bar(self, bar: Bar):
        ts_ms = int(bar.ts_event // 1_000_000)
        self.bar_count += 1
        self._last_close = float(bar.close)
        if ts_ms < self.start_ms:
            if not self._seeded:
                self.feats.update(float(bar.open), float(bar.high), float(bar.low), float(bar.close), float(bar.volume))
            return
        if ts_ms >= self.end_ms or ts_ms < self.start_ms:
            return
        self.feats.update(float(bar.open), float(bar.high), float(bar.low), float(bar.close), float(bar.volume))
        f = self.feats.compute()

        if self.cooldown > 0:
            self.cooldown -= 1

        # pending entry timeout (the entry order itself is GTD and auto-expires;
        # here we only clear the pending gate so new signals may fire)
        if self.pending is not None and self.pos is None:
            self.pending["bars"] += 1
            if self.pending["bars"] >= self.p.max_pending_bars:
                if self._entry_acc_qty > 0 and not self._entry_done:
                    self._finalize_entry(ts_ms)
                self.pending = None
                self._entry_done = False
                self._entry_acc_qty = 0.0

        # process exits with this bar's OHLC (entry bar excluded: exits start the
        # bar after entry, exactly like the simulator's `elif s in positions`)
        if self.pos is not None and self.bar_count > self.pos["entry_bar"]:
            self._process_exits(float(bar.open), float(bar.high), float(bar.low), f["atr"], ts_ms)

        # flat -> signal at bar close
        if self.pos is not None or self.pending is not None or self.cooldown > 0:
            return
        if not self.feats.ready:
            return
        if not self._extra_ok(ts_ms):
            return
        sl_s, ss_s = f["score_long"], f["score_short"]
        min_sc = self.p.min_score_for(self.sym)
        direction, score = 0, 0.0
        if sl_s >= min_sc and sl_s > ss_s:
            direction, score = 1, sl_s
        elif ss_s >= min_sc and ss_s > sl_s:
            direction, score = -1, ss_s
        if direction == 0:
            return
        passed = (f["u"] <= self.p.u_max and f["C"] < self.p.c_max
                  and max(f["b_bull"], f["b_bear"]) >= self.p.max_belief_min)
        self.signals.append({"ts_ms": ts_ms, "symbol": self.sym, "direction": "long" if direction == 1 else "short",
                             "score": score, "u": f["u"], "c": f["C"], "passed": bool(passed)})
        if not passed:
            return
        close = f["close"]; atr = f["atr"]
        sl_dist = max(atr * self.p.sl_atr_mult, close * self.p.sl_floor_pct)
        free = max(self.shared["balance"] - self.shared["margin_used"], 0.0)
        if free <= 0:
            return
        spec = self.spec
        risk_budget = free * self.p.risk_pct
        alloc_margin = free * 0.90
        risk_qty = risk_budget / max(sl_dist, 1e-9)
        margin_qty = alloc_margin * self.p.leverage / close
        raw = min(risk_qty, margin_qty, spec["max_qty"])
        qty = specs.floor_to_step(raw, spec["size_increment"])
        if qty < spec["min_qty"] - 1e-12 or qty * close < spec["min_notional"] - 1e-9:
            return
        px = round_price(close - direction * self.p.entry_offset_atr * atr, spec)
        iid = self.config.bar_type.instrument_id
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        # GTD expiry so the matching engine removes the resting entry after the
        # last valid fill bar (signal bar + max_pending_bars + 1).
        expire_ms = ts_ms + (self.p.max_pending_bars + 1) * specs.BAR_MS
        expire_dt = datetime.fromtimestamp(expire_ms / 1000.0, tz=timezone.utc)
        order = self.order_factory.limit(
            instrument_id=iid, order_side=side, quantity=self._order_qty(qty),
            price=self._order_px(px), time_in_force=TimeInForce.GTD,
            expire_time=expire_dt,
        )
        self._submit(order, "ENTRY")
        self.pending = {
            "order_id": order.client_order_id, "direction": direction, "price": px,
            "qty": qty, "sl_dist": sl_dist, "atr": atr, "score": score,
            "u": f["u"], "c": f["C"], "signal_ts_ms": ts_ms, "bars": 0,
            "expires_i": self.bar_count + self.p.max_pending_bars,
        }
        self._entry_acc_qty = 0.0
        self._entry_done = False

    # ---------------- fills (entry only) ----------------
    def on_order_filled(self, event):
        role = self.order_roles.get(str(event.client_order_id), "UNKNOWN")
        if role != "ENTRY":
            return
        qty = float(event.last_qty)
        self._entry_acc_qty += qty
        if self._entry_done:
            return
        po = self.pending
        if po is None:
            return
        target = float(po.get("qty", qty))
        if self._entry_acc_qty >= target - 1e-12:
            self._entry_done = True
            self._finalize_entry(int(event.ts_event // 1_000_000))

    def on_order_rejected(self, event):
        self.rejections.append({"client_order_id": str(event.client_order_id), "reason": str(event.reason)})

    def _finalize_entry(self, ts_ms: int):
        po = self.pending
        if po is None:
            return
        d = po["direction"]
        sl_dist = po["sl_dist"]
        entry = po["price"]
        qtotal = round(float(po["qty"]), 10)
        q1, q2 = split_exit_qty(qtotal, self.spec, self.p.tp1_fraction)
        qtotal = round(q1 + q2, 10)
        if qtotal <= 0:
            self.pending = None
            self._entry_done = False
            self._entry_acc_qty = 0.0
            return
        sl = round_price(entry - d * sl_dist, self.spec)
        tp1 = round_price(entry + d * self.p.tp1_r * sl_dist, self.spec)
        tp2 = round_price(entry + d * self.p.tp2_r * sl_dist, self.spec)
        entry_fee = entry * qtotal * self.p.maker_fee_rate
        self.shared["balance"] -= entry_fee
        self.pos = {
            "direction": d, "entry_px": entry, "entry_ts_ms": ts_ms, "qty_total": qtotal,
            "qty_remaining": qtotal, "qty_tp1": q1, "qty_tp2": q2, "sl": sl, "tp1": tp1,
            "tp2": tp2, "r_dist": sl_dist, "atr_signal": po.get("atr", 0.0),
            "score": po.get("score", 0.0), "u": po.get("u", 0.0), "c": po.get("c", 0.0),
            "signal_ts_ms": po.get("signal_ts_ms", ts_ms), "entry_fee": entry_fee,
            "fees": 0.0, "gross": 0.0, "legs": [], "tp1_filled": False, "armed": False,
            "mfe_r": 0.0, "mae_r": 0.0, "post_tp1_mfe_r": 0.0, "post_tp1_mae_r": 0.0,
            "tp1_fill_ts_ms": None, "tp1_fill_i": None, "peak": entry, "trough": entry,
            "stop_level": sl, "entry_bar": self.bar_count + 1, "bars_held": 0,
        }
        self.pending = None
        self._entry_acc_qty = 0.0
        self.shared["margin_used"] += qtotal * entry / self.p.leverage

    # ---------------- exits (replicates simulator.process_exits) ----------------
    def _close_leg(self, pos: dict, qty: float, px_trigger: float, ts_ms: int,
                   reason: str, maker: bool, gap_open: Optional[float] = None):
        qty = min(qty, pos["qty_remaining"])
        if qty <= 1e-12:
            return
        d = pos["direction"]
        fill_px = px_trigger
        if not maker:
            slip = self.p.taker_slippage_bps / 1e4
            fill_px = px_trigger * (1.0 - d * slip)
            if gap_open is not None:
                if d == 1 and gap_open < px_trigger:
                    fill_px = gap_open * (1.0 - slip)
                elif d == -1 and gap_open > px_trigger:
                    fill_px = gap_open * (1.0 + slip)
        gross = (fill_px - pos["entry_px"]) * qty * d
        f = fill_px * qty * (self.p.maker_fee_rate if maker else self.p.taker_fee_rate)
        self.shared["balance"] += gross - f
        pos["gross"] += gross
        pos["fees"] += f
        pos["qty_remaining"] = round(pos["qty_remaining"] - qty, 10)
        self.shared["margin_used"] -= qty * pos["entry_px"] / self.p.leverage
        leg = {
            "symbol": self.sym, "direction": "long" if d == 1 else "short",
            "entry_ts_ms": pos["entry_ts_ms"], "exit_ts_ms": ts_ms,
            "exit_px": fill_px, "qty": qty, "reason": reason, "gross_pnl": gross,
            "fee": f, "net_pnl": gross - f,
        }
        pos["legs"].append(leg)
        self.legs.append(leg)

    def _process_exits(self, o: float, h: float, l: float, atr_now: float, ts_ms: int):
        pos = self.pos
        if pos is None:
            return
        d = pos["direction"]
        p = self.p
        if d == 1:
            pos["mfe_r"] = max(pos["mfe_r"], (h - pos["entry_px"]) / pos["r_dist"])
            pos["mae_r"] = max(pos["mae_r"], (pos["entry_px"] - l) / pos["r_dist"])
        else:
            pos["mfe_r"] = max(pos["mfe_r"], (pos["entry_px"] - l) / pos["r_dist"])
            pos["mae_r"] = max(pos["mae_r"], (h - pos["entry_px"]) / pos["r_dist"])

        def hit_sl(level: float) -> bool:
            return l <= level if d == 1 else h >= level

        def hit_tp(level: float) -> bool:
            return h >= level if d == 1 else l <= level

        naut = p.intrabar_mode == "nautilus"

        if not pos["tp1_filled"]:
            sl_hit = hit_sl(pos["sl"])
            tp1_hit = hit_tp(pos["tp1"])
            tp2_hit = hit_tp(pos["tp2"])
            if sl_hit and (tp1_hit or tp2_hit) and not naut:
                self._close_leg(pos, pos["qty_remaining"], pos["sl"], ts_ms, "STOP_LOSS", False, o)
                self._finalize(ts_ms); self.pos = None
                return
            if tp1_hit:
                q1 = pos["qty_tp1"] if pos["qty_tp1"] > 0 else pos["qty_remaining"]
                self._close_leg(pos, q1, pos["tp1"], ts_ms, "TP1", True)
                pos["tp1_filled"] = True
                pos["tp1_fill_ts_ms"] = ts_ms
                pos["peak"] = h; pos["trough"] = l
                if p.exit_policy == "C":
                    pos["trail_stop"] = (max(pos["sl"], h - p.trail_atr_mult * atr_now) if d == 1
                                         else min(pos["sl"], l + p.trail_atr_mult * atr_now))
                if pos["qty_remaining"] <= 1e-12:
                    self._finalize(ts_ms); self.pos = None
                    return
                if tp2_hit:
                    self._close_leg(pos, pos["qty_remaining"], pos["tp2"], ts_ms, "TP2", True)
                    self._finalize(ts_ms); self.pos = None
                    return
                if p.exit_policy == "A":
                    if (h > pos["tp1"]) if d == 1 else (l < pos["tp1"]):
                        pos["armed"] = True
                if sl_hit and naut:
                    self._close_leg(pos, pos["qty_remaining"], pos["sl"], ts_ms, "STOP_LOSS", False, o)
                    self._finalize(ts_ms); self.pos = None
                    return
                return
            if sl_hit:
                self._close_leg(pos, pos["qty_remaining"], pos["sl"], ts_ms, "STOP_LOSS", False, o)
                self._finalize(ts_ms); self.pos = None
                return
            return

        # ---------- post TP1 ----------
        if d == 1:
            pos["post_tp1_mfe_r"] = max(pos["post_tp1_mfe_r"], (h - pos["entry_px"]) / pos["r_dist"])
            pos["post_tp1_mae_r"] = max(pos["post_tp1_mae_r"], (pos["entry_px"] - l) / pos["r_dist"])
        else:
            pos["post_tp1_mfe_r"] = max(pos["post_tp1_mfe_r"], (pos["entry_px"] - l) / pos["r_dist"])
            pos["post_tp1_mae_r"] = max(pos["post_tp1_mae_r"], (h - pos["entry_px"]) / pos["r_dist"])

        eff_stop = pos["sl"]
        if p.exit_policy == "C" and pos.get("trail_stop") is not None:
            eff_stop = max(pos["sl"], pos["trail_stop"]) if d == 1 else min(pos["sl"], pos["trail_stop"])
        elif p.exit_policy == "D":
            sw_lo, sw_hi = self._swing_at(ts_ms)
            if d == 1:
                sw = sw_lo
                if not np.isnan(sw) and sw < pos["sl"]:
                    sw = pos["sl"]
                if not np.isnan(sw):
                    eff_stop = max(pos["sl"], sw) if sw < o else pos["sl"]
            else:
                sw = sw_hi
                if not np.isnan(sw) and sw > pos["sl"]:
                    sw = pos["sl"]
                if not np.isnan(sw):
                    eff_stop = min(pos["sl"], sw) if sw > o else pos["sl"]
        pos["struct_stop"] = eff_stop

        sl_hit = hit_sl(eff_stop)
        tp2_hit = hit_tp(pos["tp2"])
        fb_hit = False
        if p.exit_policy == "A" and pos["armed"]:
            fb_hit = (l <= pos["tp1"]) if d == 1 else (h >= pos["tp1"])

        if sl_hit and (tp2_hit or fb_hit) and not naut:
            reason = "TRAIL_STOP" if p.exit_policy == "C" else ("STRUCT_STOP" if p.exit_policy == "D" else "STOP_LOSS")
            self._close_leg(pos, pos["qty_remaining"], eff_stop, ts_ms, reason, False, o)
            self._finalize(ts_ms); self.pos = None
            return
        if tp2_hit:
            if p.tp2_fill_mode == "market":
                self._close_leg(pos, pos["qty_remaining"], pos["tp2"], ts_ms, "TP2_MARKET", False)
            else:
                self._close_leg(pos, pos["qty_remaining"], pos["tp2"], ts_ms, "TP2", True)
            self._finalize(ts_ms); self.pos = None
            return
        if fb_hit:
            self._close_leg(pos, pos["qty_remaining"], pos["tp1"], ts_ms, "TP1_FALLBACK", False)
            self._finalize(ts_ms); self.pos = None
            return
        if sl_hit:
            reason = "TRAIL_STOP" if p.exit_policy == "C" else ("STRUCT_STOP" if p.exit_policy == "D" else "STOP_LOSS")
            self._close_leg(pos, pos["qty_remaining"], eff_stop, ts_ms, reason, False, o)
            self._finalize(ts_ms); self.pos = None
            return

        # no exit: update trailing / arm at bar close
        if p.exit_policy == "C":
            if d == 1:
                pos["peak"] = max(pos["peak"], h)
                pos["trail_stop"] = max(pos.get("trail_stop", pos["sl"]), pos["peak"] - p.trail_atr_mult * atr_now)
            else:
                pos["trough"] = min(pos["trough"], l)
                pos["trail_stop"] = min(pos.get("trail_stop", pos["sl"]), pos["trough"] + p.trail_atr_mult * atr_now)
        elif p.exit_policy == "A" and not pos["armed"]:
            if (d == 1 and h > pos["tp1"]) or (d == -1 and l < pos["tp1"]):
                pos["armed"] = True

    def _finalize(self, ts_ms: int):
        pos = self.pos
        net = pos["gross"] - (pos["entry_fee"] + pos["fees"])
        self.rounds.append({
            "symbol": self.sym, "direction": "long" if pos["direction"] == 1 else "short",
            "signal_ts_ms": pos["signal_ts_ms"], "entry_ts_ms": pos["entry_ts_ms"],
            "exit_ts_ms": ts_ms, "entry_px": pos["entry_px"],
            "qty_total": pos["qty_total"], "qty_tp1": pos["qty_tp1"], "qty_tp2": pos["qty_tp2"],
            "sl": pos["sl"], "tp1": pos["tp1"], "tp2": pos["tp2"], "sl_dist": pos["r_dist"],
            "atr_signal": pos["atr_signal"], "score": pos["score"], "u": pos["u"], "c": pos["c"],
            "exit_policy": self.p.exit_policy, "tp2_fill_mode": self.p.tp2_fill_mode,
            "gross_pnl": pos["gross"], "fees": pos["entry_fee"] + pos["fees"], "net_pnl": net,
            "r_net": net / (pos["r_dist"] * pos["qty_total"]) if pos["qty_total"] > 0 else 0.0,
            "win": bool(net > 0), "outcome": pos["legs"][-1]["reason"] if pos["legs"] else "UNKNOWN",
            "legs": "+".join(l["reason"] for l in pos["legs"]), "n_legs": len(pos["legs"]),
            "holding_bars": max(0, self.bar_count - pos["entry_bar"]),
            "mfe_r": pos["mfe_r"], "mae_r": pos["mae_r"],
            "post_tp1_mfe_r": pos["post_tp1_mfe_r"], "post_tp1_mae_r": pos["post_tp1_mae_r"],
            "tp1_fill_ts_ms": pos["tp1_fill_ts_ms"],
            "params_hash": self.p.hash(), "u_max": self.p.u_max, "c_max": self.p.c_max,
            "min_score": self.p.min_score_for(self.sym),
        })
        if net > 0:
            self.consec_losses = 0
        else:
            self.consec_losses += 1
            if self.consec_losses >= self.p.max_loss_streak:
                self.cooldown = self.p.cooldown_bars
                self.consec_losses = 0


def make_instrument(symbol: str) -> CryptoPerpetual:
    sp = specs.INSTRUMENT_SPECS[symbol]
    iid = InstrumentId.from_str(f"{symbol}.{specs.VENUE}")
    return CryptoPerpetual(
        instrument_id=iid, raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(sp["base"]), quote_currency=Currency.from_str(sp["quote"]),
        settlement_currency=Currency.from_str("USDT"), is_inverse=False,
        price_precision=sp["price_precision"], size_precision=sp["size_precision"],
        price_increment=Price.from_str(str(sp["price_increment"])),
        size_increment=Quantity.from_str(str(sp["size_increment"])),
        multiplier=Quantity.from_str("1"),
        margin_init=Decimal("0.3333333333"), margin_maint=Decimal("0.1666666666"),
        maker_fee=Decimal(str(specs.MAKER_FEE_RATE)), taker_fee=Decimal(str(specs.TAKER_FEE_RATE)),
        ts_event=0, ts_init=0,
    )


def run_nautilus_window(market, params: StrategyParams, start_ms: int, end_ms: int,
                        extra_gate: Optional[dict[str, np.ndarray]] = None,
                        warmup_bars: int = 300, initial_balance: float = 1000000.0) -> dict:
    """Run 4 independent Bybit SMC strategies over [start_ms, end_ms) with warmup."""
    engine = BacktestEngine(BacktestEngineConfig(
        logging=LoggingConfig(log_level="ERROR", bypass_logging=True),
    ))
    engine.add_venue(
        venue=Venue(specs.VENUE), oms_type=OmsType.NETTING, account_type=AccountType.MARGIN,
        starting_balances=[Money.from_str(f"{initial_balance:.2f} USDT")],
        base_currency=Currency.from_str("USDT"), default_leverage=Decimal(str(params.leverage)),
        fee_model=MakerTakerFeeModel(), bar_execution=True,
    )
    lo, hi = market.window(start_ms, end_ms)
    lo_w = max(0, lo - warmup_bars)
    extra_paths = {}
    if extra_gate:
        import tempfile
        for s in specs.SYMBOLS:
            if s in extra_gate:
                pth = Path(tempfile.gettempdir()) / f"smc_extra_gate_{s}_{start_ms}_{os.getpid()}.npz"
                np.savez(pth, close_ms=market.close_ms, allowed=extra_gate[s])
                extra_paths[s] = str(pth)
    strats = []
    all_bars = []
    shared = {"balance": float(params.initial_equity), "margin_used": 0.0}
    for idx_sym, s in enumerate(specs.SYMBOLS):
        iid = InstrumentId.from_str(f"{s}.{specs.VENUE}")
        engine.add_instrument(make_instrument(s))
        spec = BarSpecification(15, BarAggregation.MINUTE, PriceType.LAST)
        btype = BarType(iid, spec, AggregationSource.EXTERNAL)
        cfg = SMCStrategyConfig(
            strategy_id=f"SMC-{s}-{idx_sym+1:03d}", order_id_tag=f"{idx_sym+1:03d}", symbol=s,
            bar_type=btype, params_json=params.to_json(), start_ms=start_ms, end_ms=end_ms,
            extra_gate_path=extra_paths.get(s, ""), warmup_bars=warmup_bars,
        )
        st = BybitSMCStrategy(cfg)
        st.shared = shared
        engine.add_strategy(st)
        strats.append(st)
        c = market.cols[s]
        for i in range(lo_w, hi):
            ts_ns = int(market.close_ms[i]) * 1_000_000
            all_bars.append(Bar(
                bar_type=btype,
                open=Price(float(c["open"][i]), specs.INSTRUMENT_SPECS[s]["price_precision"]),
                high=Price(float(c["high"][i]), specs.INSTRUMENT_SPECS[s]["price_precision"]),
                low=Price(float(c["low"][i]), specs.INSTRUMENT_SPECS[s]["price_precision"]),
                close=Price(float(c["close"][i]), specs.INSTRUMENT_SPECS[s]["price_precision"]),
                volume=Quantity.from_str(f"{float(c['volume'][i]):.{specs.INSTRUMENT_SPECS[s]['size_precision']}f}"),
                ts_event=ts_ns, ts_init=ts_ns,
            ))
    all_bars.sort(key=lambda b: b.ts_event)
    engine.add_data(all_bars)
    engine.run()
    rounds, legs, signals = [], [], []
    for st in strats:
        rounds.extend(st.rounds); legs.extend(st.legs); signals.extend(st.signals)
    rounds.sort(key=lambda r: r["entry_ts_ms"])
    fills = []
    for o in engine.cache.orders():
        if float(o.filled_qty.as_double()) > 0:
            fills.append({
                "client_order_id": str(o.client_order_id), "symbol": str(o.instrument_id).split(".")[0],
                "side": o.side.name, "qty": float(o.filled_qty.as_double()),
                "avg_px": float(o.avg_px) if o.avg_px else None,
                "ts_last_ms": int(o.ts_last // 1_000_000) if o.ts_last else None,
                "status": o.status.name,
            })
    rejections = [x for st in strats for x in getattr(st, "rejections", [])]
    return {"rounds": rounds, "legs": legs, "signals": signals, "fills": fills,
            "rejections": rejections, "start_ms": start_ms, "end_ms": end_ms,
            "params": params.to_dict()}


import os  # noqa: E402  (used in run_nautilus_window)
