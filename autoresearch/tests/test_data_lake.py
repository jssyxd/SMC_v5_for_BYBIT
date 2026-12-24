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


def test_prune_rolling_keeps_only_last_days():
    day_ms = 24 * 60 * 60 * 1000
    bar_ms = 60 * 1000
    n = 3 * 24 * 60  # 3 days of 1m bars
    ts = [i * bar_ms for i in range(n)]
    df = make_ohlc(ts)
    out = ingest_klines.prune_rolling(df, bar_ms, 2)
    last = ts[-1]
    cutoff = last - 2 * day_ms
    assert int(out["timestamp"].min()) == cutoff
    assert int(out["timestamp"].max()) == last
    assert len(out) == 2 * 24 * 60 + 1
    assert int(out["timestamp"].min()) >= cutoff
    assert out["timestamp"].is_monotonic_increasing
    # keep_days <= 0 disables pruning
    assert len(ingest_klines.prune_rolling(df, bar_ms, 0)) == n


def _fake_kline_rows(floor: int, ceiling: int, bar_ms: int = 60 * 1000) -> list[dict]:
    ts = list(range(floor, ceiling + 1, bar_ms))
    df = make_ohlc(ts)
    return df.to_dict("records")


def test_fresh_1m_starts_from_retention_window_not_history(tmp_path, monkeypatch):
    day_ms = 24 * 60 * 60 * 1000
    bar_ms = 60 * 1000
    now_ms = 1_800_000_000_000
    monkeypatch.setattr(ingest_klines.time, "time", lambda: now_ms / 1000.0)
    seen = {}

    def fake_iter(symbol, interval, start_ms, end_ms, *, base_url, sleep_s):
        seen["start"] = start_ms
        seen["end"] = end_ms
        return _fake_kline_rows(start_ms, end_ms, bar_ms)

    monkeypatch.setattr(ingest_klines.bybit_api, "iter_kline", fake_iter)
    stats = ingest_klines.ingest_kline(
        "BTCUSDT", "1m", tmp_path, base_url="http://x", sleep_s=0,
        keep_1m_days=2, log=lambda *a, **k: None)
    expected_floor = ((now_ms - 2 * day_ms) // bar_ms) * bar_ms
    assert seen["start"] == expected_floor
    assert seen["start"] > 1_756_684_800_000  # not the 2025-09-01 coverage floor
    out = pd.read_parquet(tmp_path / "BTCUSDT" / "1m" / "BTCUSDT_1m.parquet")
    last = int(out["timestamp"].max())
    assert int(out["timestamp"].min()) >= last - 2 * day_ms
    assert len(out) <= 2 * 24 * 60 + 1
    assert stats["rows"] == len(out)
    assert stats["last_utc"] == str(pd.Timestamp(last, unit="ms", tz="UTC"))
    assert governance.validate_ohlc(out, bar_ms=bar_ms)["status"] == "pass"


def test_existing_1m_file_is_pruned_after_merge(tmp_path, monkeypatch):
    day_ms = 24 * 60 * 60 * 1000
    bar_ms = 60 * 1000
    now_ms = 1_800_000_000_000
    monkeypatch.setattr(ingest_klines.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(ingest_klines.bybit_api, "iter_kline",
                        lambda *a, **k: [])
    path = tmp_path / "BTCUSDT" / "1m" / "BTCUSDT_1m.parquet"
    path.parent.mkdir(parents=True)
    # existing file holds the 3 days up to one day before now
    end = ((now_ms // bar_ms) * bar_ms) - 2 * day_ms
    ts = [end - i * bar_ms for i in range(3 * 24 * 60)][::-1]
    make_ohlc(ts).to_parquet(path, index=False)
    stats = ingest_klines.ingest_kline(
        "BTCUSDT", "1m", tmp_path, base_url="http://x", sleep_s=0,
        keep_1m_days=2, log=lambda *a, **k: None)
    out = pd.read_parquet(path)
    assert int(out["timestamp"].min()) == int(out["timestamp"].max()) - 2 * day_ms
    assert stats["trimmed_rows"] == len(ts) - len(out)
    assert stats["rows"] == len(out)
    assert governance.validate_ohlc(out, bar_ms=bar_ms)["status"] == "pass"


def test_15m_keeps_full_history(tmp_path, monkeypatch):
    bar_ms = 15 * 60 * 1000
    day_ms = 24 * 60 * 60 * 1000
    now_ms = 1_800_000_000_000
    monkeypatch.setattr(ingest_klines.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(ingest_klines.bybit_api, "iter_kline",
                        lambda *a, **k: [])
    path = tmp_path / "BTCUSDT" / "15m" / "BTCUSDT_15m.parquet"
    path.parent.mkdir(parents=True)
    end = ((now_ms // bar_ms) * bar_ms) - bar_ms
    ts = [end - i * bar_ms for i in range(10 * 24 * 4)][::-1]  # 10 days of 15m
    make_ohlc(ts).to_parquet(path, index=False)
    stats = ingest_klines.ingest_kline(
        "BTCUSDT", "15m", tmp_path, base_url="http://x", sleep_s=0,
        keep_1m_days=2, log=lambda *a, **k: None)
    out = pd.read_parquet(path)
    assert len(out) == len(ts)
    assert stats["trimmed_rows"] == 0
    assert int(out["timestamp"].min()) < end - 2 * day_ms


def test_premium_open_reference_outside_range_still_passes():
    idx_cols = ["timestamp", "datetime", "open", "high", "low", "close"]
    df = pd.DataFrame([
        {"timestamp": 0, "datetime": pd.Timestamp(0, unit="ms"),
         "open": -0.000449, "high": -0.000363, "low": -0.000382, "close": -0.000363},
    ], columns=idx_cols)
    v = governance.validate_ohlc(df, bar_ms=BAR_MS,
                                 require_positive=False, has_volume=False)
    assert v["status"] == "pass"
    df.loc[0, "close"] = -0.000100  # close above high -> still a violation
    v2 = governance.validate_ohlc(df, bar_ms=BAR_MS,
                                  require_positive=False, has_volume=False)
    assert v2["status"] == "fail"
    assert any("OHLC envelope" in f for f in v2["failures"])
