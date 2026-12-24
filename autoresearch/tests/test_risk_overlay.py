"""Focused behavior tests for autoresearch/risk_overlay.py."""
import pytest

from autoresearch.risk_overlay import (
    BAR_MS,
    DAY_MS,
    RiskConfig,
    apply_overlay,
    vol_target_size,
)


def mk_round(entry_ts_ms, exit_ts_ms, net_pnl_adj=0.0, symbol="BTCUSDT",
             entry_px=100.0, atr_signal=1.0, sl_dist=1.5, entry_notional_usdt=1000.0):
    return {
        "symbol": symbol,
        "direction": "long",
        "entry_ts_ms": entry_ts_ms,
        "exit_ts_ms": exit_ts_ms,
        "entry_px": entry_px,
        "atr_signal": atr_signal,
        "sl_dist": sl_dist,
        "entry_notional_usdt": entry_notional_usdt,
        "net_pnl_adj": net_pnl_adj,
    }


def cfg(**overrides):
    # Force a 1:1 size scale (sized notional == round notional) via the leverage
    # cap, so pnl_scaled equals net_pnl_adj exactly in the gate tests.
    base = dict(
        vol_target=0.5,
        max_leverage=0.01,
        risk_per_trade_pct=1.0,
        max_aggregate_open_risk_pct=4.0,
        max_positions=4,
        max_drawdown_circuit_pct=20.0,
        daily_loss_limit_pct=3.0,
        cooldown_bars=48,
    )
    base.update(overrides)
    return RiskConfig(**base)


def block_reasons(result):
    return [e["reason"] for e in result.events if e["kind"] == "block"]


def test_circuit_breaker_blocks_new_entries_at_20pct_dd():
    rounds = [
        mk_round(0, BAR_MS, net_pnl_adj=-30000.0),
        mk_round(2 * BAR_MS, 3 * BAR_MS, net_pnl_adj=-30000.0),
    ]
    res = apply_overlay(rounds, 100_000.0, cfg(daily_loss_limit_pct=0.0))
    assert res.summary["n_kept"] == 1
    assert res.summary["n_blocked"] == 1
    assert res.summary["max_drawdown_pct"] >= 20.0
    assert "circuit_breaker_dd" in block_reasons(res)
    trips = [e for e in res.events if e["kind"] == "trip"]
    assert any(e["reason"] == "circuit_breaker_trip" for e in trips)


def test_daily_loss_limit_blocks_rest_of_day_then_resets():
    # Round 1 loses 4% on day 0; round 2 (same day) is blocked as the trip; round 3
    # (same day) is blocked by the latch; round 4 (day 1) passes.
    rounds = [
        mk_round(0, BAR_MS, net_pnl_adj=-4000.0),
        mk_round(2 * BAR_MS, 3 * BAR_MS, net_pnl_adj=-1000.0),
        mk_round(4 * BAR_MS, 5 * BAR_MS, net_pnl_adj=-1000.0),
        mk_round(DAY_MS + 0, DAY_MS + BAR_MS, net_pnl_adj=0.0),
    ]
    res = apply_overlay(rounds, 100_000.0, cfg())
    assert res.summary["n_kept"] == 2
    assert res.summary["n_blocked"] == 2
    reasons = block_reasons(res)
    assert "daily_loss_limit" in reasons  # the latch branch for the third round
    trips = [e for e in res.events if e["kind"] == "trip"]
    assert any(e["reason"] == "daily_loss_limit_trip" for e in trips)
    kept_days = [k["entry_ts_ms"] // DAY_MS for k in res.kept]
    assert kept_days == [0, 1]


def test_vol_target_size_scales_with_equity_target_vol_and_atr():
    base = vol_target_size(100_000.0, atr=1.0, price=100.0, target_vol=0.10, sl_dist=1.5)
    assert base > 0.0
    assert vol_target_size(200_000.0, 1.0, 100.0, 0.10, 1.5) == pytest.approx(2 * base)
    assert vol_target_size(100_000.0, 1.0, 100.0, 0.20, 1.5) == pytest.approx(2 * base)
    assert vol_target_size(100_000.0, 2.0, 100.0, 0.10, 1.5) == pytest.approx(base / 2)


def test_vol_target_size_wide_stop_cap_and_zero_inputs():
    # A very wide stop caps notional to equity * target_vol / stop_frac.
    equity, target_vol, price = 100_000.0, 0.10, 100.0
    capped = vol_target_size(equity, atr=0.01, price=price, target_vol=target_vol, sl_dist=50.0)
    assert capped == pytest.approx(equity * target_vol / (50.0 / price))
    assert vol_target_size(0.0, 1.0, 100.0, 0.10, 1.5) == 0.0
    assert vol_target_size(100_000.0, 0.0, 100.0, 0.10, 1.5) == 0.0
    assert vol_target_size(100_000.0, 1.0, 100.0, 0.0, 1.5) == 0.0


def test_max_positions_cap_blocks_overlapping_entry():
    rounds = [
        mk_round(0, 10 * BAR_MS, net_pnl_adj=100.0),
        mk_round(1 * BAR_MS, 11 * BAR_MS, net_pnl_adj=100.0),
    ]
    res = apply_overlay(rounds, 100_000.0, cfg(max_positions=1))
    assert res.summary["n_kept"] == 1
    assert res.summary["n_blocked"] == 1
    assert "max_positions" in block_reasons(res)


def test_aggregate_open_risk_cap_blocks_second_position():
    # risk per position = 1000 * 0.015 = 15 USDT; cap = 0.02% of 100k = 20 USDT.
    rounds = [
        mk_round(0, 10 * BAR_MS, net_pnl_adj=100.0),
        mk_round(1 * BAR_MS, 11 * BAR_MS, net_pnl_adj=100.0),
    ]
    res = apply_overlay(
        rounds, 100_000.0,
        cfg(max_positions=10, max_aggregate_open_risk_pct=0.02),
    )
    assert res.summary["n_kept"] == 1
    assert res.summary["n_blocked"] == 1
    assert "aggregate_open_risk" in block_reasons(res)
