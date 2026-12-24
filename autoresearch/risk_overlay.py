"""Risk and execution overlay for the SMC v5 Bybit research pipeline.

This module sits between the backtest round output (``autoresearch/stage_artifacts/*_trades.csv``)
and any live/paper promotion. It replays the round list chronologically and applies four
independent gates plus position sizing, so the overlay result is the *risk-adjusted* trade
series rather than the raw backtest.

Gates, in the order they are evaluated for each candidate entry:

1. ``daily_loss_limit``  day realized PnL / day-start equity <= -``daily_loss_limit_pct``
   latches the rest of that UTC day shut (blocked even if intraday PnL later recovers).
2. ``circuit_breaker_dd`` equity drawdown from the running equity peak >=
   ``max_drawdown_circuit_pct`` blocks new entries and starts a cooldown.
3. ``cooldown``           a post-breach re-entry cooldown of ``cooldown_bars`` 15m bars.
4. ``max_positions``      at most ``max_positions`` concurrently open kept rounds.
5. ``aggregate_open_risk`` the sum of stop-distance risk across open positions (sized
   notional x stop fraction) may not exceed ``max_aggregate_open_risk_pct`` of equity.

Sizing is the minimum of three bounds:

* vol target:  ``equity * target_vol / unit_annualized_vol`` where the unit vol is
  ``(atr / price) * sqrt(BARS_PER_YEAR)``.
* risk-per-trade: ``equity * risk_per_trade_pct / (sl_dist / price)`` (a full stop-out
  loses at most ``risk_per_trade_pct`` of equity).
* leverage: ``equity * max_leverage``.

Drawdown and day PnL use *realized* equity: rounds carry only ``net_pnl_adj`` at exit, so
open positions are not marked to market. This is the honest limit of the bar-level data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

BAR_MS = 15 * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000
BARS_PER_YEAR = 365 * 24 * 4  # 15m bars per year


@dataclass
class RiskConfig:
    """Risk/execution overlay parameters.

    Defaults mirror the pack risk policy (three instruments, 1% risk, 3x leverage,
    3 concurrent, 3% aggregate open risk, 48-bar cooldown) plus the P1 additions
    (vol target, DD circuit breaker, daily loss limit).
    """

    vol_target: float = 0.10                     # annualized portfolio vol target
    max_leverage: float = 3.0                    # max notional / equity per position
    risk_per_trade_pct: float = 1.0              # max equity loss on a full stop-out
    max_aggregate_open_risk_pct: float = 3.0     # max open stop-risk as % of equity
    max_positions: int = 3                       # max concurrently open positions
    max_drawdown_circuit_pct: float = 20.0       # equity drawdown that trips the breaker
    daily_loss_limit_pct: float = 3.0            # day realized loss that locks the day
    cooldown_bars: int = 48                      # post-breach re-entry cooldown (15m bars)


@dataclass
class OverlayResult:
    """Output of :func:`apply_overlay`."""

    kept: list[dict] = field(default_factory=list)
    blocked_count: int = 0
    events: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def vol_target_size(equity: float, atr: float, price: float, target_vol: float,
                    sl_dist: float) -> float:
    """Notional (USDT) that targets ``target_vol`` annualized portfolio volatility.

    Unit annualized volatility of one USDT of this asset is ``(atr / price) *
    sqrt(BARS_PER_YEAR)``, so the notional that makes the position's volatility equal to
    ``equity * target_vol`` is ``equity * target_vol / unit_vol``. ``sl_dist`` acts as a
    wide-stop guard: the notional is also capped so that a full stop-out (``sl_dist /
    price``) loses at most ``target_vol`` of equity in a single bar. Returns 0.0 when the
    inputs do not support sizing.
    """
    if equity <= 0.0 or price <= 0.0 or atr <= 0.0 or target_vol <= 0.0:
        return 0.0
    unit_vol = (atr / price) * math.sqrt(BARS_PER_YEAR)
    if not math.isfinite(unit_vol) or unit_vol <= 0.0:
        return 0.0
    notional = equity * target_vol / unit_vol
    stop_frac = sl_dist / price if sl_dist > 0.0 else 0.0
    if stop_frac > 0.0:
        stop_cap = equity * target_vol / stop_frac
        notional = min(notional, stop_cap)
    return max(0.0, notional)


def _utc_day(ts_ms: int) -> int:
    return int(ts_ms // DAY_MS)


def _pnl_of(round_: dict) -> float:
    return float(round_.get("net_pnl_adj", round_.get("net_pnl", 0.0)) or 0.0)


def _notional_of(round_: dict) -> float:
    if round_.get("entry_notional_usdt") is not None:
        return float(round_["entry_notional_usdt"])
    qty = float(round_.get("qty_total", 0.0) or 0.0)
    px = float(round_.get("entry_px", 0.0) or 0.0)
    return qty * px


def _size_position(equity: float, round_: dict, cfg: RiskConfig) -> float:
    """Sized notional for one round, the min of vol / risk / leverage bounds."""
    price = float(round_.get("entry_px", 0.0) or 0.0)
    atr = float(round_.get("atr_signal", 0.0) or 0.0)
    sl_dist = float(round_.get("sl_dist", 0.0) or 0.0)
    notional = vol_target_size(equity, atr, price, cfg.vol_target, sl_dist)
    if notional <= 0.0:
        return 0.0
    stop_frac = sl_dist / price if price > 0.0 else 0.0
    if cfg.risk_per_trade_pct > 0.0 and stop_frac > 0.0:
        risk_notional = equity * (cfg.risk_per_trade_pct / 100.0) / stop_frac
        notional = min(notional, risk_notional)
    if cfg.max_leverage > 0.0:
        notional = min(notional, equity * cfg.max_leverage)
    return max(0.0, notional)


def apply_overlay(rounds: Iterable[dict], initial_equity: float, cfg: RiskConfig) -> OverlayResult:
    """Replay ``rounds`` chronologically and return the risk-gated result.

    Each round dict needs ``entry_ts_ms`` and ``exit_ts_ms`` and, for sizing, ``entry_px``,
    ``atr_signal`` and ``sl_dist``. PnL is taken from ``net_pnl_adj`` (falling back to
    ``net_pnl``). Kept rounds are copies augmented with ``sized_notional_usdt``,
    ``size_scale`` and ``pnl_scaled``; ``pnl_scaled`` is what the overlay book earns.
    """
    if initial_equity <= 0.0:
        raise ValueError("initial_equity must be positive")

    rows = sorted(
        rounds,
        key=lambda r: (int(r.get("entry_ts_ms", 0) or 0), int(r.get("exit_ts_ms", 0) or 0)),
    )

    equity = float(initial_equity)
    peak = float(initial_equity)
    open_positions: list[dict] = []       # {exit_ts_ms, pnl_scaled, risk_usdt}
    day_pnl: dict[int, float] = {}
    day_start_equity: dict[int, float] = {}
    cooldown_until = -1
    daily_blocked_day: int | None = None
    tripped = False

    kept: list[dict] = []
    events: list[dict] = []
    blocked = 0

    def emit(ts_ms: int, symbol: str, reason: str, kind: str) -> None:
        dd = (peak - equity) / peak * 100.0 if peak > 0.0 else 0.0
        events.append({
            "ts_ms": int(ts_ms), "symbol": symbol, "kind": kind, "reason": reason,
            "equity": round(equity, 4), "peak": round(peak, 4),
            "drawdown_pct": round(dd, 6), "day": _utc_day(int(ts_ms)),
        })

    for r in rows:
        ts = int(r.get("entry_ts_ms", 0) or 0)
        exit_ts = int(r.get("exit_ts_ms", ts) or ts)
        symbol = str(r.get("symbol", ""))

        # Settle closed positions first, attributing realized PnL to the exit day.
        still_open: list[dict] = []
        for pos in open_positions:
            if pos["exit_ts_ms"] <= ts:
                ed = pos["exit_day"]
                day_pnl[ed] = day_pnl.get(ed, 0.0) + pos["pnl_scaled"]
                equity += pos["pnl_scaled"]
                peak = max(peak, equity)
            else:
                still_open.append(pos)
        open_positions = still_open

        day = _utc_day(ts)
        day_start_equity.setdefault(day, equity)

        reason: str | None = None
        if daily_blocked_day is not None and day == daily_blocked_day:
            reason = "daily_loss_limit"
        else:
            dd_pct = (peak - equity) / peak * 100.0 if peak > 0.0 else 0.0
            if cfg.max_drawdown_circuit_pct > 0.0 and dd_pct >= cfg.max_drawdown_circuit_pct:
                reason = "circuit_breaker_dd"
                if not tripped:
                    tripped = True
                    if cfg.cooldown_bars > 0:
                        cooldown_until = ts + cfg.cooldown_bars * BAR_MS
                    emit(ts, symbol, "circuit_breaker_trip", "trip")
            elif cooldown_until >= 0 and ts < cooldown_until:
                reason = "cooldown"

        if reason is not None:
            blocked += 1
            emit(ts, symbol, reason, "block")
            continue

        day_pnl_val = day_pnl.get(day, 0.0)
        day_start = day_start_equity.get(day, equity)
        if cfg.daily_loss_limit_pct > 0.0 and day_start > 0.0 \
                and day_pnl_val / day_start * 100.0 <= -cfg.daily_loss_limit_pct:
            daily_blocked_day = day
            blocked += 1
            emit(ts, symbol, "daily_loss_limit_trip", "trip")
            continue

        notional = _size_position(equity, r, cfg)
        if notional <= 0.0:
            blocked += 1
            emit(ts, symbol, "no_size", "block")
            continue
        if cfg.max_positions > 0 and len(open_positions) >= cfg.max_positions:
            blocked += 1
            emit(ts, symbol, "max_positions", "block")
            continue

        price = float(r.get("entry_px", 0.0) or 0.0)
        sl_dist = float(r.get("sl_dist", 0.0) or 0.0)
        stop_frac = sl_dist / price if price > 0.0 else 0.0
        risk_usdt = notional * stop_frac
        agg_risk = sum(p["risk_usdt"] for p in open_positions)
        cap = cfg.max_aggregate_open_risk_pct / 100.0 * equity
        if cfg.max_aggregate_open_risk_pct > 0.0 and agg_risk + risk_usdt > cap:
            blocked += 1
            emit(ts, symbol, "aggregate_open_risk", "block")
            continue

        round_notional = _notional_of(r)
        size_scale = (notional / round_notional) if round_notional > 0.0 else 0.0
        pnl_scaled = _pnl_of(r) * size_scale
        kept_round = dict(r)
        kept_round["sized_notional_usdt"] = round(notional, 6)
        kept_round["size_scale"] = round(size_scale, 9)
        kept_round["pnl_scaled"] = round(pnl_scaled, 6)
        kept.append(kept_round)
        open_positions.append({
            "exit_ts_ms": exit_ts, "exit_day": _utc_day(exit_ts),
            "pnl_scaled": pnl_scaled, "risk_usdt": risk_usdt,
        })

    for pos in open_positions:
        ed = pos["exit_day"]
        day_pnl[ed] = day_pnl.get(ed, 0.0) + pos["pnl_scaled"]
        equity += pos["pnl_scaled"]
        peak = max(peak, equity)

    by_reason: dict[str, int] = {}
    for e in events:
        if e["kind"] == "block":
            by_reason[e["reason"]] = by_reason.get(e["reason"], 0) + 1

    total_pnl = sum(float(k["pnl_scaled"]) for k in kept)
    final_equity = initial_equity + total_pnl
    # Realized-equity drawdown over the overlay book (peak at each settle step).
    peak_curve = initial_equity
    running = initial_equity
    max_dd_pct = 0.0
    for k in kept:
        running += float(k["pnl_scaled"])
        peak_curve = max(peak_curve, running)
        dd = (peak_curve - running) / peak_curve * 100.0 if peak_curve > 0.0 else 0.0
        max_dd_pct = max(max_dd_pct, dd)

    summary = {
        "initial_equity": float(initial_equity),
        "final_equity": round(final_equity, 4),
        "total_pnl_scaled": round(total_pnl, 4),
        "n_input_rounds": len(rows),
        "n_kept": len(kept),
        "n_blocked": blocked,
        "blocked_by_reason": by_reason,
        "max_drawdown_pct": round(max_dd_pct, 6),
        "return_pct": round(total_pnl / initial_equity * 100.0, 6),
    }
    return OverlayResult(kept=kept, blocked_count=blocked, events=events, summary=summary)
