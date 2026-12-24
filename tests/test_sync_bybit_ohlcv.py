"""Unit tests for the deterministic Bybit sync (no network).

Covers the integrity gates that decide whether data may be published:
duplicate timestamps, 15m grid alignment, OHLC envelope, bar gaps, and the
8h funding settlement grid.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bybit_lab" / "automation"))

import sync_bybit_ohlcv as sync  # noqa: E402

BAR_MS = sync.INTERVAL_MS
FUNDING_MS = sync.FUNDING_INTERVAL_MS


def make_bars(ts: list[int], **bad) -> pd.DataFrame:
    n = len(ts)
    df = pd.DataFrame({
        "timestamp": ts,
        "datetime": pd.to_datetime(ts, unit="ms"),
        "open": [100.0] * n,
        "high": [101.0] * n,
        "low": [99.0] * n,
        "close": [100.5] * n,
        "volume": [10.0] * n,
        "quote_volume": [1000.0] * n,
    })
    for col, value in bad.items():
        df[col] = value
    return df


def test_duplicate_timestamps_rejected():
    df = make_bars([0, BAR_MS, BAR_MS])
    with pytest.raises(ValueError, match="duplicate"):
        sync.validate_bars(df, "BTCUSDT", "kline")


def test_unaligned_timestamp_rejected():
    df = make_bars([0, BAR_MS + 1])
    with pytest.raises(ValueError, match="aligned"):
        sync.validate_bars(df, "BTCUSDT", "kline")


def test_ohlc_envelope_rejected():
    df = make_bars([0, BAR_MS], high=98.0)
    with pytest.raises(ValueError, match="high price envelope"):
        sync.validate_bars(df, "BTCUSDT", "kline")


def test_missing_bar_detected():
    df = make_bars([0, BAR_MS, 3 * BAR_MS])
    report = sync.validate_bars(df, "BTCUSDT", "kline")
    assert report["missing_15m_bars"] == 1
    assert report["pass"] is False


def test_clean_frame_passes():
    df = make_bars([0, BAR_MS, 2 * BAR_MS])
    report = sync.validate_bars(df, "BTCUSDT", "kline")
    assert report["pass"] is True
    assert report["rows"] == 3


def make_funding(ts: list[int]) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame({
        "ts_event": ts,
        "funding_interval_hours": [8] * n,
        "funding_rate": [0.0001] * n,
    })


def test_funding_gap_rejected():
    df = make_funding([0, FUNDING_MS, 3 * FUNDING_MS])
    with pytest.raises(ValueError, match="8h grid"):
        sync.validate_funding(df, "BTCUSDT")


def test_funding_clean_frame_passes():
    df = make_funding([0, FUNDING_MS, 2 * FUNDING_MS])
    report = sync.validate_funding(df, "BTCUSDT")
    assert report["pass"] is True
    assert report["rows"] == 3


def test_merge_series_dedupes_and_sorts():
    old = make_bars([0, BAR_MS])
    fresh = make_bars([BAR_MS, 2 * BAR_MS])
    merged = sync.merge_series(old, fresh, sync.KLINE_COLUMNS)
    assert list(merged["timestamp"]) == [0, BAR_MS, 2 * BAR_MS]


def test_merge_series_dedupes_funding_on_ts_event():
    old = make_funding([0, FUNDING_MS])
    fresh = make_funding([FUNDING_MS, 2 * FUNDING_MS])
    merged = sync.merge_series(old, fresh, sync.FUNDING_COLUMNS)
    assert list(merged["ts_event"]) == [0, FUNDING_MS, 2 * FUNDING_MS]
