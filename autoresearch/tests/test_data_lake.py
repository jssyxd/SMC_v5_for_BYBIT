"""Unit tests for the Bybit governed data lake (no network).

Synthetic frames exercise duplicate rejection, gap detection, OHLC envelope
rejection, grid alignment and funding continuity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_lake import governance  # noqa: E402
from data_lake import ingest_klines  # noqa: E402

BAR_MS = 15 * 60 * 1000
COLS = ["timestamp", "datetime", "open", "high", "low", "close",
        "volume", "quote_volume"]


def make_ohlc(ts: list[int], *, bad_high: int | None = None,
              bad_low: int | None = None) -> pd.DataFrame:
    rows = []
    for t in ts:
        o, c = 100.0, 101.0
        h = 102.0 if bad_high != t else 99.0
        l = 99.0 if bad_low != t else 103.0
        rows.append({"timestamp": t,
                     "datetime": pd.Timestamp(t, unit="ms", tz="UTC").tz_localize(None),
                     "open": o, "high": h, "low": l, "close": c,
                     "volume": 10.0, "quote_volume": 1000.0})
    return pd.DataFrame(rows, columns=COLS)


def test_duplicate_rejection():
    existing = make_ohlc([0, BAR_MS, 2 * BAR_MS])
    fresh = make_ohlc([2 * BAR_MS, 3 * BAR_MS])  # overlaps on 2*BAR_MS
    merged = ingest_klines.merge_frames(existing, fresh, 3 * BAR_MS, COLS)
    assert list(merged["timestamp"]) == [0, BAR_MS, 2 * BAR_MS, 3 * BAR_MS]
    assert len(merged) == 4
    assert governance.validate_ohlc(merged, bar_ms=BAR_MS)["duplicate_count"] == 0


def test_ceiling_filters_unclosed_bars():
    existing = make_ohlc([0, BAR_MS])
    fresh = make_ohlc([2 * BAR_MS, 3 * BAR_MS, 4 * BAR_MS])
    merged = ingest_klines.merge_frames(existing, fresh, 3 * BAR_MS, COLS)
    assert list(merged["timestamp"]) == [0, BAR_MS, 2 * BAR_MS, 3 * BAR_MS]
    assert 4 * BAR_MS not in set(merged["timestamp"])


def test_gap_detection():
    ts = np.array([0, BAR_MS, 3 * BAR_MS], dtype=np.int64)  # missing 2*BAR_MS
    total, gaps = governance.compute_gaps(ts, BAR_MS)
    assert total == 1
    assert len(gaps) == 1
    assert gaps[0]["missing_bars"] == 1


def test_ohlc_envelope_rejection():
    df = make_ohlc([0, BAR_MS], bad_high=0)  # high < close
    v = governance.validate_ohlc(df, bar_ms=BAR_MS)
    assert v["status"] == "fail"
    assert any("OHLC envelope" in f for f in v["failures"])


def test_grid_alignment_rejection():
    df = make_ohlc([0, BAR_MS + 1])
    v = governance.validate_ohlc(df, bar_ms=BAR_MS)
    assert v["status"] == "fail"
    assert any("aligned" in f for f in v["failures"])


def test_positive_price_rejection():
    df = make_ohlc([0, BAR_MS])
    df.loc[0, "close"] = -5.0
    v = governance.validate_ohlc(df, bar_ms=BAR_MS)
    assert v["status"] == "fail"
    assert any("non-positive" in f for f in v["failures"])


def test_premium_allows_negative_prices():
    idx_cols = ["timestamp", "datetime", "open", "high", "low", "close"]
    df = pd.DataFrame([
        {"timestamp": 0, "datetime": pd.Timestamp(0, unit="ms"),
         "open": -0.00010, "high": -0.00005, "low": -0.00020, "close": -0.00015},
        {"timestamp": BAR_MS, "datetime": pd.Timestamp(BAR_MS, unit="ms"),
         "open": -0.00015, "high": -0.00005, "low": -0.00020, "close": -0.00010},
    ], columns=idx_cols)
    v = governance.validate_ohlc(df, bar_ms=BAR_MS,
                                 require_positive=False, has_volume=False)
    assert v["status"] == "pass"

def test_funding_continuity():
    eight_h = 8 * 60 * 60 * 1000
    df = pd.DataFrame({
        "ts_event": [0, eight_h, 2 * eight_h, 4 * eight_h],  # missing 3*eight_h
        "funding_interval_hours": [8, 8, 8, 8],
        "funding_rate": [0.0001, 0.0002, 0.0003, 0.0004],
    })
    v = governance.validate_funding(df)
    assert v["status"] == "fail"
    assert v["missing_bars"] == 1
    assert any("missing funding" in f for f in v["failures"])


def test_funding_duplicate_rejection():
    eight_h = 8 * 60 * 60 * 1000
    df = pd.DataFrame({
        "ts_event": [0, eight_h, eight_h],
        "funding_interval_hours": [8, 8, 8],
        "funding_rate": [0.0001, 0.0002, 0.0002],
    })
    v = governance.validate_funding(df)
    assert v["status"] == "fail"
    assert v["duplicate_count"] == 1
