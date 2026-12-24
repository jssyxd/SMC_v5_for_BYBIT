"""Focused unit tests for cryptohftdata aggregation functions.

These exercise the pure per-file aggregators on synthetic frames, so they run without
network access or the API key. No project-wide suites or formatters here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.data_lake import cryptohft_ingest as ci  # noqa: E402


def ob_snap(ts_ms, side, price, qty, lu=100):
    return {"received_time": 1, "event_time": ts_ms, "symbol": "BTCUSDT",
            "event_type": "snapshot", "side": side, "price": str(price),
            "quantity": str(qty), "last_update_id": lu}


def ob_upd(ts_ms, side, price, qty, lu):
    return {"received_time": 1, "event_time": ts_ms, "symbol": "BTCUSDT",
            "event_type": "update", "side": side, "price": str(price),
            "quantity": str(qty), "last_update_id": lu}


def test_orderbook_reconstructs_mid_spread_and_banded_depth():
    rows = [
        ob_snap(60_000, "bid", "99.90", "1.0"),
        ob_snap(60_000, "bid", "99.50", "2.0"),
        ob_snap(60_000, "ask", "100.10", "1.0"),
        ob_snap(60_000, "ask", "100.50", "2.0"),
        ob_upd(60_000, "bid", "99.90", "1.0", 101),   # no-op touch so minute 0 is active
        ob_upd(120_000, "ask", "100.50", "2.0", 102),  # trigger records minute 0
    ]
    out = ci.aggregate_orderbook(pd.DataFrame(rows))
    m0 = out[out["ts_ms"] == 60_000].iloc[0]
    assert np.isclose(m0["mid"], 100.0)
    assert np.isclose(m0["spread_bps"], 20.0)  # (100.1 - 99.9)/100 * 1e4
    assert np.isclose(m0["bid_depth_usd_01"], 99.9)    # only the 99.90 level
    assert np.isclose(m0["bid_depth_usd_05"], 298.9)   # 99.90*1 + 99.50*2
    assert np.isclose(m0["ask_depth_usd_01"], 100.1)   # only the 100.10 level
    assert np.isclose(m0["ask_depth_usd_05"], 301.1)   # 100.10*1 + 100.50*2
    assert m0["n_updates"] == 1


def test_orderbook_applies_delete_and_add_updates():
    rows = [
        ob_snap(60_000, "bid", "99.0", "1.0"),
        ob_snap(60_000, "ask", "101.0", "1.0"),
        ob_upd(60_000, "bid", "99.0", "0", 101),     # delete level
        ob_upd(60_000, "bid", "98.5", "3.0", 102),   # add level
        ob_upd(120_000, "ask", "101.0", "1.0", 103),  # trigger records minute 0
    ]
    out = ci.aggregate_orderbook(pd.DataFrame(rows))
    m0 = out[out["ts_ms"] == 60_000].iloc[0]
    assert np.isclose(m0["best_bid"], 98.5)
    assert np.isclose(m0["best_ask"], 101.0)
    assert np.isclose(m0["mid"], 99.75)
    assert m0["n_updates"] == 2


def test_orderbook_skips_crossed_book():
    rows = [
        ob_snap(60_000, "bid", "101.0", "1.0"),   # bid above ask -> crossed
        ob_snap(60_000, "ask", "100.0", "1.0"),
        ob_upd(120_000, "bid", "99.0", "1.0", 101),
    ]
    out = ci.aggregate_orderbook(pd.DataFrame(rows))
    assert len(out) == 0


def test_orderbook_empty_returns_typed_frame():
    out = ci.aggregate_orderbook(pd.DataFrame())
    assert list(out.columns) == ci.ORDERBOOK_COLS
    assert len(out) == 0


def test_trades_buy_sell_split_vwap_notional():
    rows = [
        {"event_time": 60_000, "trade_id": 1, "price": "100", "quantity": "2", "is_buyer_maker": False},
        {"event_time": 60_000, "trade_id": 2, "price": "101", "quantity": "1", "is_buyer_maker": True},
        {"event_time": 120_000, "trade_id": 3, "price": "102", "quantity": "3", "is_buyer_maker": False},
    ]
    out = ci.aggregate_trades(pd.DataFrame(rows))
    assert len(out) == 2
    m0 = out[out["ts_ms"] == 60_000].iloc[0]
    assert np.isclose(m0["buy_volume"], 2.0)   # taker buy = maker False
    assert np.isclose(m0["sell_volume"], 1.0)
    assert m0["trade_count"] == 2
    assert np.isclose(m0["notional"], 301.0)   # 100*2 + 101*1
    assert np.isclose(m0["vwap"], 301.0 / 3.0)
    m1 = out[out["ts_ms"] == 120_000].iloc[0]
    assert np.isclose(m1["buy_volume"], 3.0)
    assert np.isclose(m1["sell_volume"], 0.0)
    assert np.isclose(m1["vwap"], 102.0)


def test_mark_price_last_per_minute_and_funding_passthrough():
    rows = [
        {"event_time": 60_000, "mark_price": "100.0", "index_price": "100.1", "funding_rate": "0.0001"},
        {"event_time": 60_500, "mark_price": "101.0", "index_price": "101.1", "funding_rate": "0.0001"},
        {"event_time": 120_000, "mark_price": "102.0", "index_price": "102.2", "funding_rate": "0.0002"},
    ]
    out = ci.aggregate_mark_price(pd.DataFrame(rows))
    assert len(out) == 2
    assert np.isclose(out.iloc[0]["mark_price"], 101.0)  # last of the minute
    assert np.isclose(out.iloc[0]["funding_rate"], 0.0001)
    assert np.isclose(out.iloc[1]["mark_price"], 102.0)


def test_open_interest_hourly_mean_and_last():
    rows = [
        {"timestamp": 3_600_000, "sum_open_interest": "10.0", "sum_open_interest_value": "1000.0"},
        {"timestamp": 3_600_500, "sum_open_interest": "20.0", "sum_open_interest_value": "2000.0"},
        {"timestamp": 7_200_000, "sum_open_interest": "30.0", "sum_open_interest_value": "3000.0"},
    ]
    out = ci.aggregate_open_interest(pd.DataFrame(rows))
    assert len(out) == 2
    h0 = out[out["ts_ms"] == 3_600_000].iloc[0]
    assert np.isclose(h0["oi_btc_mean"], 15.0)
    assert np.isclose(h0["oi_btc_last"], 20.0)
    assert np.isclose(h0["oi_usd_mean"], 1500.0)
    h1 = out[out["ts_ms"] == 7_200_000].iloc[0]
    assert np.isclose(h1["oi_btc_last"], 30.0)


def test_liquidations_hourly_side_split_and_notional():
    rows = [
        {"event_time": 3_600_000, "side": "SELL", "price": "100.0", "filled_quantity": "1.0", "quantity": "1.0"},
        {"event_time": 3_600_500, "side": "BUY", "price": "101.0", "filled_quantity": "2.0", "quantity": "2.0"},
        {"event_time": 7_200_000, "side": "SELL", "price": "102.0", "filled_quantity": "3.0", "quantity": "3.0"},
    ]
    out = ci.aggregate_liquidations(pd.DataFrame(rows))
    assert len(out) == 2
    h0 = out[out["ts_ms"] == 3_600_000].iloc[0]
    assert h0["n_liq"] == 2
    assert np.isclose(h0["sell_qty"], 1.0)  # SELL = long liquidation
    assert np.isclose(h0["buy_qty"], 2.0)
    assert np.isclose(h0["notional"], 302.0)  # 100*1 + 101*2
    h1 = out[out["ts_ms"] == 7_200_000].iloc[0]
    assert h1["n_liq"] == 1
    assert np.isclose(h1["sell_qty"], 3.0)


def test_liquidations_uses_filled_quantity_fallback_to_quantity():
    rows = [
        {"event_time": 3_600_000, "side": "BUY", "price": "100.0", "quantity": "4.0"},
    ]
    df = pd.DataFrame(rows)
    out = ci.aggregate_liquidations(df)
    assert np.isclose(out.iloc[0]["buy_qty"], 4.0)
