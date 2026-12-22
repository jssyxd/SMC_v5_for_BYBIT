"""Native NautilusTrader SMC v5 strategy for Bybit USDT-margined perpetuals.

Rework of ``smc/nautilus_engine.py`` so that every execution leg is a real
Nautilus order routed through the simulation matching engine:

* entry: GTD LIMIT submitted from ``on_bar(t)`` (decision at bar t close),
  valid on bars t+1..t+max_pending_bars, never bar t;
* exits placed on entry fill as native reduce-only orders:
    - STOP_MARKET for the stop loss (taker),
    - LIMIT for TP1 (30%, maker),
    - LIMIT (or MARKET_IF_TOUCHED when ``tp2_fill_mode == "market"``) for TP2 (70%),
    - exit policy A fallback: once TP1 filled and price traded strictly beyond
      TP1, a reduce-only STOP_MARKET at TP1 closes the runner (taker);
* fees come from Nautilus ``MakerTakerFeeModel`` using instrument maker/taker
  rates (2.0 / 5.5 bps per side);
* sizing reads realized cash from the Nautilus margin account and open-position
  margin from the Nautilus position cache (global across symbols), so
  compounding and the 4-symbol shared margin ledger are the engine's own state;
* optional ``BpsSlippageFillModel`` applies adverse bps slippage to taker legs
  only (maker limits keep their price);
* ``snapshot_state`` / ``restore_state`` plus cache hydration support restarts.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import numpy as np
from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
from nautilus_trader.common.config import LoggingConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model import BookOrder, OrderBook
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import (
    AccountType, AggregationSource, BarAggregation, BookType, LiquiditySide,
    OmsType, OrderSide, OrderType, PriceType, TimeInForce,
)
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from smc import data, specs
from smc.incremental import IncrementalSMC
from smc.params import StrategyParams
from smc.simulator import round_price, split_exit_qty

EXIT_ROLES = ("SL", "TP1", "TP2", "TP2_MARKET", "TP1_FALLBACK")


class BpsSlippageFillModel(FillModel):
    """Adverse bps slippage for aggressive fills on L1 bar execution.

    Nautilus' built-in fill model only supports probabilistic one-tick slippage.
    This model replaces the synthetic fill book for MARKET / STOP_MARKET /
    MARKET_IF_TOUCHED orders, shifting the base fill price by ``slippage_bps``
    against the order side. Resting maker LIMIT orders return ``None`` and use
    the standard matching path at their limit price.
    """

    def __init__(self, slippage_bps: float = 0.0):
        super().__init__()
        self.slippage_bps = float(slippage_bps)
        self.slipped_fills = 0

    def get_orderbook_for_fill_simulation(self, instrument, order, best_bid, best_ask):
        # Marketable reduce-only LIMIT (a TP level already crossed by the entry
        # bar close): the simulator's no-same-bar convention fills at the limit
        # price on the next bar. Fill the synthetic book at the order's limit so
        # the TP leg keeps its limit price (not the stale better market price).
        if order.order_type == OrderType.LIMIT and order.liquidity_side == LiquiditySide.TAKER:
            px_p = order.price
            sp = instrument.size_precision
            size_p = Quantity.from_str(f"{max(1e9, float(order.quantity) * 1000.0):.{sp}f}")
            pp = instrument.price_precision
            far = Price.from_str(f"{float(px_p) * 2.0 + 100.0:.{pp}f}") if order.side == OrderSide.SELL else Price.from_str(
                f"{max(float(px_p) * 0.5, 0.1):.{pp}f}")
            book = OrderBook(instrument_id=instrument.id, book_type=BookType.L2_MBP)
            if order.side == OrderSide.SELL:
                book.add(BookOrder(OrderSide.BUY, px_p, size_p, 1), 0, 0)
                book.add(BookOrder(OrderSide.SELL, far, size_p, 2), 0, 0)
            else:
                book.add(BookOrder(OrderSide.BUY, far, size_p, 1), 0, 0)
                book.add(BookOrder(OrderSide.SELL, px_p, size_p, 2), 0, 0)
            self.slipped_fills += 1
            return book
        if order.order_type not in (OrderType.MARKET, OrderType.STOP_MARKET,
                                    OrderType.MARKET_IF_TOUCHED,
                                    OrderType.TRAILING_STOP_MARKET):
            return None
        if order.liquidity_side == LiquiditySide.MAKER:
            return None
        if self.slippage_bps <= 0.0 and order.order_type == OrderType.MARKET:
            return None
        slip = max(self.slippage_bps, 0.0) / 10000.0
        # For triggered market-style orders the installed engine (1.221.0)
        # fills at the trigger price (L1 bar rule); use the same base and shift it.
        if order.order_type in (OrderType.STOP_MARKET, OrderType.MARKET_IF_TOUCHED,
                                OrderType.TRAILING_STOP_MARKET):
            ref = float(order.trigger_price) if order.trigger_price is not None else None
            if ref is None:
                ref = float(best_bid) if (order.side == OrderSide.SELL and best_bid is not None) else (
                    float(best_ask) if best_ask is not None else None)
        else:
            if order.side == OrderSide.SELL:
                ref = float(best_bid) if best_bid is not None else None
            else:
                ref = float(best_ask) if best_ask is not None else None
        if ref is None or not math.isfinite(ref) or ref <= 0:
            return None
        px = ref * (1.0 - slip) if order.side == OrderSide.SELL else ref * (1.0 + slip)
        if px <= 0:
            return None
        pp = instrument.price_precision
        sp = instrument.size_precision
        px_p = Price.from_str(f"{px:.{pp}f}")
        size_p = Quantity.from_str(f"{max(1e9, float(order.quantity) * 1000.0):.{sp}f}")
        far = Price.from_str(f"{ref * 2.0 + 100.0:.{pp}f}") if order.side == OrderSide.SELL else Price.from_str(
            f"{max(ref * 0.5, 0.1):.{pp}f}")
        book = OrderBook(instrument_id=instrument.id, book_type=BookType.L2_MBP)
        if order.side == OrderSide.SELL:
            book.add(BookOrder(OrderSide.BUY, px_p, size_p, 1), 0, 0)
            book.add(BookOrder(OrderSide.SELL, far, size_p, 2), 0, 0)
        else:
            book.add(BookOrder(OrderSide.BUY, far, size_p, 1), 0, 0)
            book.add(BookOrder(OrderSide.SELL, px_p, size_p, 2), 0, 0)
        self.slipped_fills += 1
        return book


class SMCFeeModel(MakerTakerFeeModel):
    """Per-leg fee schedule matching the SMC v5 contract:

    * LIMIT orders (entry, TP1/TP2) are charged the maker rate (2.0 bps);
    * STOP_MARKET / MARKET_IF_TOUCHED / MARKET exits (SL, TP1 fallback, TP2
      market) are charged the taker rate (5.5 bps).

    Uses the instrument's configured maker_fee / taker_fee (Bybit rates).
    """

    def get_commission(self, order, fill_qty, fill_px, instrument):
        rate = (float(instrument.maker_fee) if order.order_type == OrderType.LIMIT
                else float(instrument.taker_fee))
        notional = float(fill_px.as_double()) * float(fill_qty.as_double())
        return Money(notional * rate, instrument.quote_currency)


class SMCStrategyConfig(StrategyConfig):
    symbol: str
    bar_type: BarType
    params_json: str
    start_ms: int
    end_ms: int
    warmup_bars: int = 300
    hydration_json: str = ""


class ReworkSMCStrategy(Strategy):
    def __init__(self, config: SMCStrategyConfig):
        super().__init__(config)
        self.sym = config.symbol
        self.p = StrategyParams(**json.loads(config.params_json))
        if self.p.exit_policy != "A":
            raise ValueError(f"rework_nautilus implements frozen exit policy A, got {self.p.exit_policy}")
        self.start_ms = int(config.start_ms)
        self.end_ms = int(config.end_ms)
        self.spec = specs.INSTRUMENT_SPECS[self.sym]
        self.instrument_id = config.bar_type.instrument_id
        self.venue = Venue(specs.VENUE)
        self.quote_ccy = Currency.from_str("USDT")
        self.feats = IncrementalSMC(pullback_mult=self.p.pullback_mult)
        self.bar_count = 0
        self._seeded = False
        self.cooldown = 0
        self.consec_losses = 0
        self._cooldown_set_ts: Optional[int] = None
        self.pending: Optional[dict] = None
        self.pos: Optional[dict] = None
        self.order_roles: dict[str, str] = {}
        self.rounds: list[dict] = []
        self.legs: list[dict] = []
        self.signals: list[dict] = []
        self.fills_log: list[dict] = []
        self.rejections: list[dict] = []
        self.expiries: list[dict] = []
        self._timer_seq = 0
        self._signal_ctx: Optional[dict] = None
        self._entry_acc_qty = 0.0
        self._entry_acc_px = 0.0
        self._entry_acc_fee = 0.0

    # ---------------- lifecycle ----------------
    def on_start(self):
        self.subscribe_bars(self.config.bar_type)
        if self.config.hydration_json:
            self.restore_state(json.loads(self.config.hydration_json))
        else:
            self._seed_features()
        self._hydrate_from_cache()

    def _seed_features(self):
        """Seed IncrementalSMC EMA/ATR/deques from causal precomputed feature
        arrays at the bar strictly before ``start_ms`` (cold-start hydration)."""
        feat = data.load_features(self.sym, "15m", use_cache=True)
        cms = feat["close_ms"].to_numpy(dtype=np.int64)
        i0 = int(np.searchsorted(cms, self.start_ms, side="left"))
        j = i0 - 1
        self.feats.bars_seen = max(0, j + 1)
        if j < 55 or j >= len(feat):
            return  # synthetic / short-history run: build features from warmup bars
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

    def _hydrate_from_cache(self):
        """Adopt any restored open position/orders from the Nautilus cache.

        Used when a live/restarted engine already holds a position for this
        instrument (the backtest engine creates a fresh cache). Rebuilds the
        metadata and role map; if the metadata is absent, levels are recovered
        from the open reduce-only child orders.
        """
        if self.pos is not None:
            # Re-link order ids and roles from cache if available.
            orders = self.cache.orders_open(venue=self.venue, instrument_id=self.instrument_id)
            for o in orders:
                role = None
                tags = getattr(o, "tags", None) or []
                for t in tags:
                    if t in ("ENTRY",) + EXIT_ROLES:
                        role = t
                        break
                if role:
                    self.order_roles[str(o.client_order_id)] = role
                if self.pos.get("tp1_order_id") and str(o.client_order_id) == str(self.pos["tp1_order_id"]):
                    self.pos["tp1_order_id"] = o.client_order_id
            return
        positions = self.cache.positions_open(venue=self.venue, instrument_id=self.instrument_id,
                                              strategy_id=self.id)
        if not positions:
            return
        position = positions[0]
        d = 1 if position.is_long else -1
        entry_px = float(position.avg_px_open)
        qty_total = float(position.quantity.as_double())
        sl = tp1 = tp2 = None
        sl_id = tp1_id = tp2_id = None
        for o in self.cache.orders_open(venue=self.venue, instrument_id=self.instrument_id):
            if not o.is_reduce_only:
                continue
            if o.order_type == OrderType.STOP_MARKET:
                sl = float(o.trigger_price)
                sl_id = o.client_order_id
                self.order_roles[str(o.client_order_id)] = "SL"
            elif o.order_type == OrderType.LIMIT:
                px = float(o.price)
                if tp1 is None or (d == 1 and px < tp1) or (d == -1 and px > tp1):
                    tp2, tp2_id = tp1, tp1_id
                    tp1, tp1_id = px, o.client_order_id
                else:
                    tp2, tp2_id = px, o.client_order_id
                self.order_roles[str(o.client_order_id)] = "TP1" if o.client_order_id == tp1_id else "TP2"
        if sl is None:
            return  # cannot recover geometry safely
        r_dist = abs(entry_px - sl)
        if tp1 is None:
            tp1 = entry_px + d * self.p.tp1_r * r_dist
        if tp2 is None:
            tp2 = entry_px + d * self.p.tp2_r * r_dist
        q1, q2 = split_exit_qty(qty_total, self.spec, self.p.tp1_fraction)
        self.pos = {
            "symbol": self.sym, "direction": d, "entry_px": entry_px,
            "entry_ts_ms": self._last_bar_ts if hasattr(self, "_last_bar_ts") else self.start_ms,
            "entry_bar_ts": self.start_ms, "signal_ts_ms": self.start_ms,
            "qty_total": qty_total, "qty_remaining": qty_total,
            "qty_tp1": q1, "qty_tp2": q2, "sl": sl, "tp1": tp1, "tp2": tp2,
            "r_dist": r_dist, "atr_signal": r_dist / max(self.p.sl_atr_mult, 1e-9),
            "score": 0.0, "u": 0.0, "c": 0.0,
            "entry_fee": float(position.commissions().as_double()) if hasattr(position, "commissions") else 0.0,
            "fees": 0.0, "gross": 0.0, "legs": [], "tp1_filled": q2 <= 1e-12,
            "armed": False, "mfe_r": 0.0, "mae_r": 0.0,
            "post_tp1_mfe_r": 0.0, "post_tp1_mae_r": 0.0,
            "tp1_fill_ts_ms": None, "tp1_fill_bar": None,
            "sl_order_id": sl_id, "tp1_order_id": tp1_id, "tp2_order_id": tp2_id,
            "fallback_order_id": None, "hydrated": True,
        }
        self.pos["fees"] = self.pos["entry_fee"]

    def snapshot_state(self) -> dict:
        """JSON-serializable strategy state for restart hydration."""
        f = self.feats
        return {
            "version": 1,
            "symbol": self.sym,
            "bar_count": self.bar_count,
            "cooldown": self.cooldown,
            "consec_losses": self.consec_losses,
            "cooldown_set_ts": self._cooldown_set_ts,
            "features": {
                "ema_fast": f._ema_fast, "ema_slow": f._ema_slow, "ema_trend": f._ema_trend,
                "atr_fast": f._atr_fast, "atr_slow": f._atr_slow, "bars_seen": f.bars_seen,
                "opens": list(f.opens), "highs": list(f.highs), "lows": list(f.lows),
                "closes": list(f.closes), "volumes": list(f.volumes),
            },
            "pending": None if self.pending is None else {
                k: (str(v) if k == "order_id" else v) for k, v in self.pending.items()
            },
            "pos": None if self.pos is None else {
                k: (str(v) if k.endswith("order_id") else v)
                for k, v in self.pos.items() if k != "legs"
            } | {"legs": []},
            "signal_ctx": self._signal_ctx,
            "rounds_count": len(self.rounds),
        }

    def restore_state(self, state: dict):
        f = self.feats
        fs = state["features"]
        f._ema_fast = fs["ema_fast"]; f._ema_slow = fs["ema_slow"]; f._ema_trend = fs["ema_trend"]
        f._atr_fast = fs["atr_fast"]; f._atr_slow = fs["atr_slow"]; f.bars_seen = fs["bars_seen"]
        for name in ("opens", "highs", "lows", "closes", "volumes"):
            dq = getattr(f, name)
            dq.clear()
            dq.extend(fs[name])
        self.bar_count = int(state.get("bar_count", 0))
        self.cooldown = int(state.get("cooldown", 0))
        self.consec_losses = int(state.get("consec_losses", 0))
        self._cooldown_set_ts = state.get("cooldown_set_ts")
        self._seeded = True
        # Fresh engine: keep pending/pos metadata only if cache hydration links it.
        self.pending = None
        self.pos = None
        if state.get("pos"):
            self._restored_pos_meta = state["pos"]
        if state.get("pending"):
            self._restored_pending_meta = state["pending"]
        # Re-arm a deferred signal that was queued on the last bar before the
        # snapshot boundary (its same-timestamp alert fires when the next bar
        # arrives, exactly as in an uninterrupted run).
        self._signal_ctx = state.get("signal_ctx")
        if self._signal_ctx:
            self._timer_seq += 1
            ctx_ts = int(self._signal_ctx["ts_ms"])
            self.clock.set_time_alert_ns(
                f"SMC-{self.sym}-signal-restore-{ctx_ts}-{self._timer_seq}",
                ctx_ts * 1_000_000,
                callback=self._on_signal_alert,
            )

    # ---------------- helpers ----------------
    def _order_qty(self, qty: float) -> Quantity:
        return Quantity.from_str(f"{qty:.{self.spec['size_precision']}f}")

    def _order_px(self, px: float) -> Price:
        return Price.from_str(f"{px:.{self.spec['price_precision']}f}")

    def _submit(self, order, role: str):
        self.order_roles[str(order.client_order_id)] = role
        self.submit_order(order)

    def _closing_side(self, direction: int) -> OrderSide:
        return OrderSide.SELL if direction == 1 else OrderSide.BUY

    def _free_margin_equity(self) -> float:
        """Realized cash from the Nautilus account minus margin used by open
        positions across all symbols (matches simulator's global ledger:
        balance - sum(qty_remaining * entry_px / leverage))."""
        account = self.portfolio.account(self.venue)
        if account is None:
            return 0.0
        bal = account.balance_total(self.quote_ccy)
        balance = float(bal.as_double()) if bal is not None else 0.0
        margin = 0.0
        for pos in self.cache.positions_open(venue=self.venue):
            qty = float(pos.quantity.as_double())
            entry = float(pos.avg_px_open)
            margin += qty * entry / self.p.leverage
        return max(balance - margin, 0.0)

    def _cancel_protective_orders(self):
        """Explicitly cancel every open reduce-only child order.

        Nautilus' simulated exchange only auto-cancels passive reduce-only orders
        when a position goes flat; a reduce-only STOP_MARKET (SL / exit-A fallback)
        can stay ACCEPTED and later fill against a subsequent position. Cancelling
        all children on round close prevents that cross-round leakage.
        """
        for o in self.cache.orders_open(venue=self.venue, instrument_id=self.instrument_id,
                                        strategy_id=self.id):
            if o.is_reduce_only:
                self.cancel_order(o)

    # ---------------- bar pipeline ----------------
    def on_bar(self, bar: Bar):
        ts_ms = int(bar.ts_event // 1_000_000)
        self._last_bar_ts = ts_ms
        self._last_close = float(bar.close)
        self.bar_count += 1
        if ts_ms < self.start_ms:
            if not self._seeded:
                self.feats.update(float(bar.open), float(bar.high), float(bar.low),
                                  float(bar.close), float(bar.volume))
            return
        if ts_ms >= self.end_ms:
            return
        self.feats.update(float(bar.open), float(bar.high), float(bar.low),
                          float(bar.close), float(bar.volume))
        f = self.feats.compute()

        # cooldown: counts bars elapsed after the bar on which it was set
        if self.cooldown > 0:
            if self._cooldown_set_ts == ts_ms:
                self._cooldown_set_ts = None
            else:
                self.cooldown -= 1

        # pending entry timeout: order is valid on signal bar + 1..max_pending_bars
        if self.pending is not None and self.pos is None:
            self.pending["bars"] += 1
            if self.pending["bars"] >= self.p.max_pending_bars:
                po = self.pending
                # Nautilus checks GTD expiry *after* matching the first tick at the
                # expiry timestamp, so a resting entry could still fill on bar i+4.
                # Cancel it explicitly at the end of its last valid bar (i+3) so
                # it can never fill on bar i+4, matching the simulator pop timing.
                order_obj = self.cache.order(po["order_id"])
                if order_obj is not None and order_obj.is_open:
                    self.cancel_order(order_obj)
                if self._entry_acc_qty > 0:
                    avg_px = self._entry_acc_px / max(self._entry_acc_qty, 1e-12)
                    self._finalize_entry(ts_ms, self._entry_acc_qty, avg_px, self._entry_acc_fee)
                else:
                    self.pending = None
                    self._entry_acc_qty = 0.0
                    self._entry_acc_px = 0.0
                    self._entry_acc_fee = 0.0

        # open position: stats + exit policy A arming. Protective/fallback orders
        # are submitted by a one-shot clock alert scheduled for 1 ns before the
        # next bar's timestamp: the engine processes that alert (and our order
        # commands) before it runs the next bar's OHLC walk, so exits can first
        # fill on the bar after entry / arming, never on the current bar.
        if self.pos is not None and not self.pos.get("closed"):
            self._on_bar_position(float(bar.high), float(bar.low), ts_ms)

        # flat -> defer signal sizing to a time alert at this bar's timestamp.
        # The alert fires after every symbol's bar/exits at ts have been processed
        # and before the next bar, so sizing sees the same post-exit realized
        # balance / open margin as the simulator's batch candidate loop.
        if self.pos is not None or self.pending is not None or self.cooldown > 0:
            return
        if not self.feats.ready:
            return
        self._signal_ctx = {
            "ts_ms": ts_ms,
            "score_long": float(f["score_long"]), "score_short": float(f["score_short"]),
            "u": float(f["u"]), "C": float(f["C"]),
            "b_bull": float(f["b_bull"]), "b_bear": float(f["b_bear"]),
            "close": float(f["close"]), "atr": float(f["atr"]),
        }
        self._timer_seq += 1
        self.clock.set_time_alert_ns(
            f"SMC-{self.sym}-signal-{ts_ms}-{self._timer_seq}",
            int(ts_ms) * 1_000_000,
            callback=self._on_signal_alert,
        )

    def _on_signal_alert(self, event):
        ctx = self._signal_ctx
        self._signal_ctx = None
        if ctx is None:
            return
        ts_ms = int(ctx["ts_ms"])
        if self.pos is not None or self.pending is not None or self.cooldown > 0:
            return
        sl_s, ss_s = ctx["score_long"], ctx["score_short"]
        min_sc = self.p.min_score_for(self.sym)
        direction, score = 0, 0.0
        if sl_s >= min_sc and sl_s > ss_s:
            direction, score = 1, sl_s
        elif ss_s >= min_sc and ss_s > sl_s:
            direction, score = -1, ss_s
        if direction == 0:
            return
        passed = (ctx["u"] <= self.p.u_max and ctx["C"] < self.p.c_max
                  and max(ctx["b_bull"], ctx["b_bear"]) >= self.p.max_belief_min)
        self.signals.append({
            "ts_ms": ts_ms, "symbol": self.sym,
            "direction": "long" if direction == 1 else "short",
            "score": score, "u": ctx["u"], "c": ctx["C"], "passed": bool(passed),
        })
        if not passed:
            return
        close = ctx["close"]; atr = ctx["atr"]
        sl_dist = max(atr * self.p.sl_atr_mult, close * self.p.sl_floor_pct)
        free = self._free_margin_equity()
        if free <= 0:
            return
        spec = self.spec
        risk_budget = free * self.p.risk_pct
        alloc_margin = free * 0.90
        risk_qty = risk_budget / max(sl_dist, 1e-9)
        margin_qty = alloc_margin * self.p.leverage / close
        raw = min(risk_qty, margin_qty, spec["max_qty"])
        qty_floor = specs.floor_to_step(raw, spec["size_increment"])
        if qty_floor < spec["min_qty"] - 1e-12 or qty_floor * close < spec["min_notional"] - 1e-9:
            return
        # Mirror simulator.try_fill_pending: it re-splits the pending qty and
        # records qty_total = q1 + q2. Pre-normalising the entry order to that
        # exact sum keeps the Nautilus position equal to the simulator round qty
        # (otherwise a one-step float floor residual can stay unserialised).
        q1, q2 = split_exit_qty(qty_floor, spec, self.p.tp1_fraction)
        qty = round(q1 + q2, 10)
        if qty <= 0 or qty < spec["min_qty"] - 1e-12 or qty * close < spec["min_notional"] - 1e-9:
            return
        px = round_price(close - direction * self.p.entry_offset_atr * atr, spec)
        # keep the entry strictly passive vs bar close even if rounding collapses
        # the offset, so it can never fill on the signal bar close
        inc = spec["price_increment"]
        if direction == 1 and px >= close:
            px = round_price(close - inc, spec)
        elif direction == -1 and px <= close:
            px = round_price(close + inc, spec)
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        expire_ms = ts_ms + (self.p.max_pending_bars + 1) * specs.BAR_MS
        expire_dt = datetime.fromtimestamp(expire_ms / 1000.0, tz=timezone.utc)
        order = self.order_factory.limit(
            instrument_id=self.instrument_id, order_side=side,
            quantity=self._order_qty(qty), price=self._order_px(px),
            time_in_force=TimeInForce.GTD, expire_time=expire_dt,
        )
        self._submit(order, "ENTRY")
        self.pending = {
            "order_id": order.client_order_id, "direction": direction, "price": px,
            "qty": qty, "qty_tp1": q1, "qty_tp2": q2,
            "sl_dist": sl_dist, "atr": atr, "score": score,
            "u": ctx["u"], "c": ctx["C"], "signal_ts_ms": ts_ms, "bars": 0,
        }
        self._entry_acc_qty = 0.0
        self._entry_acc_px = 0.0
        self._entry_acc_fee = 0.0

    def _on_bar_position(self, high: float, low: float, ts_ms: int):
        pos = self.pos
        d = pos["direction"]
        entry_ts = pos["entry_ts_ms"]
        if ts_ms <= entry_ts:
            return  # simulator starts exit/MFE processing on the bar after entry
        if not pos["tp1_filled"]:
            if d == 1:
                pos["mfe_r"] = max(pos["mfe_r"], (high - pos["entry_px"]) / pos["r_dist"])
                pos["mae_r"] = max(pos["mae_r"], (pos["entry_px"] - low) / pos["r_dist"])
            else:
                pos["mfe_r"] = max(pos["mfe_r"], (pos["entry_px"] - low) / pos["r_dist"])
                pos["mae_r"] = max(pos["mae_r"], (high - pos["entry_px"]) / pos["r_dist"])
        else:
            if d == 1:
                pos["post_tp1_mfe_r"] = max(pos["post_tp1_mfe_r"], (high - pos["entry_px"]) / pos["r_dist"])
                pos["post_tp1_mae_r"] = max(pos["post_tp1_mae_r"], (pos["entry_px"] - low) / pos["r_dist"])
            else:
                pos["post_tp1_mfe_r"] = max(pos["post_tp1_mfe_r"], (pos["entry_px"] - low) / pos["r_dist"])
                pos["post_tp1_mae_r"] = max(pos["post_tp1_mae_r"], (high - pos["entry_px"]) / pos["r_dist"])
        # exit policy A: arm after TP1 filled and a bar strictly trades beyond TP1
        if self.p.exit_policy == "A" and pos["tp1_filled"] and not pos["armed"]:
            armed_now = (high > pos["tp1"]) if d == 1 else (low < pos["tp1"])
            if armed_now:
                pos["armed"] = True
                if pos.get("fallback_order_id") is None and not pos.get("fallback_pending") and pos["qty_remaining"] > 1e-12:
                    pos["fallback_pending"] = True
                    self._schedule_next_bar_alert(ts_ms)

    # ---------------- fills ----------------
    def on_order_filled(self, event):
        cid = str(event.client_order_id)
        role = self.order_roles.get(cid, "UNKNOWN")
        ts_ms = int(event.ts_event // 1_000_000)
        px = float(event.last_px)
        qty = float(event.last_qty)
        fee = float(event.commission.as_double())
        liq = event.liquidity_side
        # Fee model: LIMIT legs are maker, stop/market legs are taker. A
        # marketable reduce-only limit (TP already crossed at submission) still
        # carries the maker schedule in SMCFeeModel.
        maker = (role in ("ENTRY", "TP1", "TP2")) or (liq == LiquiditySide.MAKER)
        self.fills_log.append({
            "symbol": self.sym, "role": role, "client_order_id": cid,
            "ts_ms": ts_ms, "px": px, "qty": qty, "fee": fee,
            "liquidity_side": liq.name if hasattr(liq, "name") else str(liq),
            "maker": bool(maker),
            "order_type": event.order_type.name if hasattr(event.order_type, "name") else str(event.order_type),
        })
        if role == "ENTRY":
            self._on_entry_fill(event, px, qty, fee, ts_ms)
            return
        if role in EXIT_ROLES:
            self._on_exit_fill(event, role, px, qty, fee, ts_ms, maker)
            return

    def _on_entry_fill(self, event, px: float, qty: float, fee: float, ts_ms: int):
        po = self.pending
        if po is None or str(po["order_id"]) != str(event.client_order_id):
            return  # stale fill from an older order (should not happen)
        self._entry_acc_qty += qty
        self._entry_acc_px += px * qty
        self._entry_acc_fee += fee
        target = float(po["qty"])
        order = self.cache.order(ClientOrderId(str(event.client_order_id)))
        leaves = float(order.leaves_qty.as_double()) if order is not None else 0.0
        if self._entry_acc_qty >= target - 1e-12 or leaves <= 1e-12:
            avg_px = self._entry_acc_px / max(self._entry_acc_qty, 1e-12)
            self._finalize_entry(ts_ms, self._entry_acc_qty, avg_px, self._entry_acc_fee)
        # else: partial fill, wait for the remainder (full entry expected on L1 bar fill)

    def _finalize_entry(self, ts_ms: int, qty: float, entry_px: float, entry_fee: float):
        po = self.pending
        if po is None:
            return
        d = po["direction"]
        sl_dist = po["sl_dist"]
        qtotal_in = round(qty, 10)
        planned = round(float(po.get("qty", qtotal_in)), 10)
        if abs(qtotal_in - planned) <= 1e-9 and po.get("qty_tp1") is not None:
            q1 = float(po["qty_tp1"]); q2 = float(po["qty_tp2"])
            qtotal = planned
        else:
            q1, q2 = split_exit_qty(qtotal_in, self.spec, self.p.tp1_fraction)
            qtotal = round(q1 + q2, 10)
        if qtotal <= 0:
            self.pending = None
            self._entry_acc_qty = 0.0; self._entry_acc_px = 0.0; self._entry_acc_fee = 0.0
            return
        # pro-rate the entry fee to the exit-split quantity if a partial fill occurred
        entry_fee_eff = entry_fee * (qtotal / max(qtotal_in, 1e-12))
        sl = round_price(entry_px - d * sl_dist, self.spec)
        tp1 = round_price(entry_px + d * self.p.tp1_r * sl_dist, self.spec)
        tp2 = round_price(entry_px + d * self.p.tp2_r * sl_dist, self.spec)
        close_side = self._closing_side(d)
        self.pos = {
            "symbol": self.sym, "direction": d, "entry_px": entry_px,
            "entry_ts_ms": ts_ms, "entry_bar_ts": ts_ms,
            "signal_ts_ms": po.get("signal_ts_ms", ts_ms),
            "qty_total": qtotal, "qty_remaining": qtotal, "qty_tp1": q1, "qty_tp2": q2,
            "sl": sl, "tp1": tp1, "tp2": tp2, "r_dist": sl_dist,
            "atr_signal": po.get("atr", 0.0), "score": po.get("score", 0.0),
            "u": po.get("u", 0.0), "c": po.get("c", 0.0),
            "entry_fee": entry_fee_eff, "fees": entry_fee_eff, "gross": 0.0,
            "legs": [], "tp1_filled": False, "armed": False,
            "mfe_r": 0.0, "mae_r": 0.0, "post_tp1_mfe_r": 0.0, "post_tp1_mae_r": 0.0,
            "tp1_fill_ts_ms": None, "tp1_fill_bar": None,
            "sl_order_id": None, "tp1_order_id": None, "tp2_order_id": None,
            "fallback_order_id": None, "closed": False,
            "exits_pending": True, "fallback_pending": False,
        }
        self.pending = None
        self._entry_acc_qty = 0.0; self._entry_acc_px = 0.0; self._entry_acc_fee = 0.0
        # Protective orders are submitted by a one-shot alert 1 ns before the
        # next bar timestamp (processed before that bar's OHLC walk), so exits
        # can first fill on the bar after entry -> no same-bar exit.
        self._schedule_next_bar_alert(ts_ms)

    def _schedule_next_bar_alert(self, ts_ms: int):
        self._timer_seq += 1
        name = f"SMC-{self.sym}-nextbar-{ts_ms}-{self._timer_seq}"
        alert_ns = (int(ts_ms) + int(specs.BAR_MS)) * 1_000_000 - 1
        self.clock.set_time_alert_ns(name, alert_ns, callback=self._on_next_bar_alert)

    def _on_next_bar_alert(self, event):
        if self.pos is None or self.pos.get("closed"):
            return
        if self.pos.get("exits_pending"):
            self._submit_protective_orders()
        if self.pos is not None and self.pos.get("fallback_pending"):
            pos = self.pos
            pos["fallback_pending"] = False
            if pos.get("fallback_order_id") is None and pos["qty_remaining"] > 1e-12:
                order = self.order_factory.stop_market(
                    instrument_id=self.instrument_id,
                    order_side=self._closing_side(pos["direction"]),
                    quantity=self._order_qty(pos["qty_remaining"]),
                    trigger_price=self._order_px(pos["tp1"]),
                    reduce_only=True,
                )
                self._submit(order, "TP1_FALLBACK")
                pos["fallback_order_id"] = order.client_order_id

    def _submit_protective_orders(self):
        pos = self.pos
        if pos is None or not pos.get("exits_pending"):
            return
        pos["exits_pending"] = False
        d = pos["direction"]
        qtotal = pos["qty_total"]
        q1, q2 = pos["qty_tp1"], pos["qty_tp2"]
        close_side = self._closing_side(d)
        sl_order = self.order_factory.stop_market(
            instrument_id=self.instrument_id, order_side=close_side,
            quantity=self._order_qty(qtotal), trigger_price=self._order_px(pos["sl"]),
            reduce_only=True,
        )
        self._submit(sl_order, "SL")
        pos["sl_order_id"] = sl_order.client_order_id

        # If the entry bar close is already through the stop, the SL stop is
        # in-market at next-bar open; submitting TP limits too would only make
        # them reduce-only REJECTED after the immediate SL closes the position.
        last_close = getattr(self, "_last_close", None)
        if last_close is not None and (
            (d == 1 and last_close <= pos["sl"]) or (d == -1 and last_close >= pos["sl"])
        ):
            return

        tp1_order = self.order_factory.limit(
            instrument_id=self.instrument_id, order_side=close_side,
            quantity=self._order_qty(q1), price=self._order_px(pos["tp1"]),
            reduce_only=True,
        )
        self._submit(tp1_order, "TP1")
        pos["tp1_order_id"] = tp1_order.client_order_id

        if q2 > 1e-12:
            if self.p.tp2_fill_mode == "market":
                tp2_order = self.order_factory.market_if_touched(
                    instrument_id=self.instrument_id, order_side=close_side,
                    quantity=self._order_qty(q2), trigger_price=self._order_px(pos["tp2"]),
                    reduce_only=True,
                )
                self._submit(tp2_order, "TP2_MARKET")
            else:
                tp2_order = self.order_factory.limit(
                    instrument_id=self.instrument_id, order_side=close_side,
                    quantity=self._order_qty(q2), price=self._order_px(pos["tp2"]),
                    reduce_only=True,
                )
                self._submit(tp2_order, "TP2")
            pos["tp2_order_id"] = tp2_order.client_order_id

    def _on_exit_fill(self, event, role: str, px: float, qty: float, fee: float,
                      ts_ms: int, maker: bool):
        pos = self.pos
        if pos is None or pos.get("closed"):
            return
        d = pos["direction"]
        reason = {"SL": "STOP_LOSS", "TP1": "TP1", "TP2": "TP2",
                  "TP2_MARKET": "TP2_MARKET", "TP1_FALLBACK": "TP1_FALLBACK"}[role]
        gross = (px - pos["entry_px"]) * qty * d
        cid = str(event.client_order_id)
        leg = next((lg for lg in pos["legs"] if lg["client_order_id"] == cid), None)
        if leg is None:
            leg = {
                "symbol": self.sym, "direction": "long" if d == 1 else "short",
                "entry_ts_ms": pos["entry_ts_ms"], "exit_ts_ms": ts_ms,
                "exit_px": px, "qty": qty, "reason": reason, "maker": bool(maker),
                "gross_pnl": gross, "fee": fee, "net_pnl": gross - fee,
                "role": role, "client_order_id": cid,
            }
            pos["legs"].append(leg)
            self.legs.append(leg)
        else:
            old_qty = leg["qty"]
            new_qty = old_qty + qty
            leg["exit_px"] = (leg["exit_px"] * old_qty + px * qty) / new_qty
            leg["qty"] = new_qty
            leg["exit_ts_ms"] = ts_ms
            leg["gross_pnl"] += gross
            leg["fee"] += fee
            leg["net_pnl"] = leg["gross_pnl"] - leg["fee"]
            leg["maker"] = bool(leg["maker"] and maker)
        pos["gross"] += gross
        pos["fees"] += fee
        pos["qty_remaining"] = round(pos["qty_remaining"] - qty, 10)
        if role == "TP1" and not pos["tp1_filled"]:
            pos["tp1_filled"] = True
            pos["tp1_fill_ts_ms"] = ts_ms
            pos["tp1_fill_bar"] = self.bar_count
        if pos["qty_remaining"] <= 1e-9:
            self._finalize_round(ts_ms)

    def _finalize_round(self, ts_ms: int):
        pos = self.pos
        if pos is None:
            return
        pos["closed"] = True
        net = pos["gross"] - pos["fees"]
        outcome = pos["legs"][-1]["reason"] if pos["legs"] else "UNKNOWN"
        reasons = [l["reason"] for l in pos["legs"]]
        holding_bars = max(0, int(round((ts_ms - pos["entry_ts_ms"]) / specs.BAR_MS)))
        r_net = net / (pos["r_dist"] * pos["qty_total"]) if pos["qty_total"] > 0 and pos["r_dist"] > 0 else 0.0
        self.rounds.append({
            "symbol": self.sym, "direction": "long" if pos["direction"] == 1 else "short",
            "signal_ts_ms": pos["signal_ts_ms"], "entry_ts_ms": pos["entry_ts_ms"],
            "exit_ts_ms": ts_ms, "entry_px": pos["entry_px"],
            "qty_total": pos["qty_total"], "qty_tp1": pos["qty_tp1"], "qty_tp2": pos["qty_tp2"],
            "sl": pos["sl"], "tp1": pos["tp1"], "tp2": pos["tp2"], "sl_dist": pos["r_dist"],
            "atr_signal": pos["atr_signal"], "score": pos["score"], "u": pos["u"], "c": pos["c"],
            "exit_policy": self.p.exit_policy, "tp2_fill_mode": self.p.tp2_fill_mode,
            "gross_pnl": pos["gross"], "fees": pos["fees"], "net_pnl": net,
            "r_net": r_net, "win": bool(net > 0), "outcome": outcome,
            "legs": "+".join(reasons), "n_legs": len(pos["legs"]),
            "holding_bars": holding_bars,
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
                self._cooldown_set_ts = ts_ms
        self._cancel_protective_orders()
        self.pos = None

    def on_order_expired(self, event):
        cid = str(event.client_order_id)
        role = self.order_roles.get(cid)
        ts_ms = int(event.ts_event // 1_000_000)
        self.expiries.append({"client_order_id": cid, "role": role, "ts_ms": ts_ms})
        if role == "ENTRY" and self.pending is not None and str(self.pending["order_id"]) == cid:
            if self._entry_acc_qty > 0:
                avg_px = self._entry_acc_px / max(self._entry_acc_qty, 1e-12)
                self._finalize_entry(ts_ms, self._entry_acc_qty, avg_px, self._entry_acc_fee)
            else:
                self.pending = None
                self._entry_acc_qty = 0.0; self._entry_acc_px = 0.0; self._entry_acc_fee = 0.0

    def on_order_canceled(self, event):
        cid = str(event.client_order_id)
        if self.order_roles.get(cid) == "ENTRY" and self.pending is not None and str(self.pending["order_id"]) == cid:
            self.pending = None

    def on_order_rejected(self, event):
        self.rejections.append({
            "client_order_id": str(event.client_order_id),
            "role": self.order_roles.get(str(event.client_order_id), "UNKNOWN"),
            "reason": str(event.reason),
        })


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
                        warmup_bars: int = 300,
                        initial_balance: Optional[float] = None,
                        slippage_bps: Optional[float] = None,
                        hydration: Optional[dict] = None,
                        symbols: Optional[list[str]] = None,
                        adaptive_ordering: bool = False) -> dict:
    """Run one ReworkSMCStrategy per symbol through a real Nautilus backtest.

    ``hydration`` maps symbol -> snapshot dict, used to resume a split run.
    Returns rounds/legs/signals/fills/rejections plus engine ending balance and
    per-symbol end snapshots.
    """
    if slippage_bps is None:
        slippage_bps = float(params.taker_slippage_bps)
    if initial_balance is None:
        initial_balance = float(params.initial_equity)
    symbols = list(symbols or specs.SYMBOLS)
    engine = BacktestEngine(BacktestEngineConfig(
        logging=LoggingConfig(log_level="ERROR", bypass_logging=True),
    ))
    fill_model = BpsSlippageFillModel(slippage_bps)
    engine.add_venue(
        venue=Venue(specs.VENUE), oms_type=OmsType.NETTING, account_type=AccountType.MARGIN,
        starting_balances=[Money.from_str(f"{initial_balance:.8f} USDT")],
        base_currency=Currency.from_str("USDT"), default_leverage=Decimal(str(params.leverage)),
        fee_model=SMCFeeModel(), fill_model=fill_model, bar_execution=True,
        bar_adaptive_high_low_ordering=bool(adaptive_ordering), support_gtd_orders=True,
        use_reduce_only=True, reject_stop_orders=False,
    )
    lo, hi = market.window(start_ms, end_ms)
    lo_w = max(0, lo - warmup_bars)
    strategies = []
    all_bars = []
    for idx_sym, s in enumerate(symbols):
        iid = InstrumentId.from_str(f"{s}.{specs.VENUE}")
        engine.add_instrument(make_instrument(s))
        spec = BarSpecification(15, BarAggregation.MINUTE, PriceType.LAST)
        btype = BarType(iid, spec, AggregationSource.EXTERNAL)
        hydrate_json = ""
        if hydration and s in hydration and hydration[s] is not None:
            hydrate_json = json.dumps(hydration[s])
        cfg = SMCStrategyConfig(
            strategy_id=f"SMC-{s}-{idx_sym+1:03d}", order_id_tag=f"{idx_sym+1:03d}",
            symbol=s, bar_type=btype, params_json=params.to_json(),
            start_ms=start_ms, end_ms=end_ms, warmup_bars=warmup_bars,
            hydration_json=hydrate_json,
        )
        st = ReworkSMCStrategy(cfg)
        engine.add_strategy(st)
        strategies.append(st)
        c = market.cols[s]
        pp = specs.INSTRUMENT_SPECS[s]["price_precision"]
        sp = specs.INSTRUMENT_SPECS[s]["size_precision"]
        for i in range(lo_w, hi):
            ts_ns = int(market.close_ms[i]) * 1_000_000
            all_bars.append(Bar(
                bar_type=btype,
                open=Price(float(c["open"][i]), pp),
                high=Price(float(c["high"][i]), pp),
                low=Price(float(c["low"][i]), pp),
                close=Price(float(c["close"][i]), pp),
                volume=Quantity.from_str(f"{float(c['volume'][i]):.{sp}f}"),
                ts_event=ts_ns, ts_init=ts_ns,
            ))
    all_bars.sort(key=lambda b: b.ts_event)
    engine.add_data(all_bars)
    engine.run()
    rounds, legs, signals, fills, rejections, expiries, snapshots = [], [], [], [], [], [], {}
    for st in strategies:
        rounds.extend(st.rounds); legs.extend(st.legs); signals.extend(st.signals)
        fills.extend(st.fills_log); rejections.extend(st.rejections); expiries.extend(st.expiries)
        snapshots[st.sym] = st.snapshot_state()
    rounds.sort(key=lambda r: (r["entry_ts_ms"], r["symbol"]))
    legs.sort(key=lambda r: (r["exit_ts_ms"], r["symbol"]))
    fills.sort(key=lambda r: (r["ts_ms"], r["symbol"]))
    account = engine.portfolio.account(Venue(specs.VENUE))
    ending_balance = float(account.balance_total(Currency.from_str("USDT")).as_double()) if account else initial_balance
    orders = []
    for o in engine.cache.orders():
        orders.append({
            "client_order_id": str(o.client_order_id),
            "symbol": str(o.instrument_id).split(".")[0],
            "order_type": o.order_type.name if hasattr(o.order_type, "name") else str(o.order_type),
            "side": o.side.name if hasattr(o.side, "name") else str(o.side),
            "qty": float(o.quantity.as_double()), "filled_qty": float(o.filled_qty.as_double()),
            "avg_px": float(o.avg_px) if o.avg_px else None,
            "status": o.status.name if hasattr(o.status, "name") else str(o.status),
            "reduce_only": bool(o.is_reduce_only),
            "liquidity_side": o.liquidity_side.name if hasattr(o.liquidity_side, "name") else str(o.liquidity_side),
        })
    engine.dispose()
    return {
        "rounds": rounds, "legs": legs, "signals": signals, "fills": fills,
        "rejections": rejections, "expiries": expiries, "orders": orders,
        "snapshots": snapshots, "ending_balance": ending_balance,
        "start_ms": start_ms, "end_ms": end_ms,         "slippage_bps": slippage_bps,
        "adaptive_ordering": bool(adaptive_ordering),
        "slipped_fills": int(fill_model.slipped_fills),
        "params": params.to_dict(),
        "account_method": "nautilus_margin_account",
    }
