"""Tests for the rolling OHLCV / incremental feature streaming module."""
from __future__ import annotations

import numpy as np
import pytest

from smc import data as smc_data
from smc import specs

from branches.rework_e2e.data_stream import (
    BAR_MS,
    BarStore,
    FeatureStream,
    InvalidBarError,
    UnclosedBarError,
    UnmaturedLabelError,
    find_missing_bars,
    validate_closed_bar,
)

BASE_MS = 1_700_000_000_000 - (1_700_000_000_000 % BAR_MS)


def _bar(i: int, base: float = 100.0) -> dict:
    ot = BASE_MS + i * BAR_MS
    return {
        "open_time": ot, "open": base + i, "high": base + i + 1.0,
        "low": base + i - 1.0, "close": base + i + 0.5,
        "volume": 10.0 + i, "quote_volume": (10.0 + i) * (base + i),
    }


def test_upsert_idempotent(tmp_path):
    store = BarStore(tmp_path, "BTCUSDT")
    bars = [_bar(i) for i in range(5)]
    now = BASE_MS + 10 * BAR_MS
    first = store.upsert(bars, now_ms=now)
    assert first["inserted"] == 5 and first["stored_total"] == 5
    df1 = store.read()

    second = store.upsert(bars, now_ms=now)
    assert second["inserted"] == 0 and second["updated"] == 0
    assert second["unchanged"] == 5 and second["stored_total"] == 5
    df2 = store.read()
    assert df1.equals(df2)
    assert df2["open_time"].is_monotonic_increasing

    # upsert changed value for one existing key: no duplicate, last write wins
    mod = _bar(2, base=101.0)
    third = store.upsert([mod], now_ms=now)
    assert third["updated"] == 1 and third["inserted"] == 0
    df3 = store.read()
    assert len(df3) == 5
    row = df3.loc[df3["open_time"] == mod["open_time"]].iloc[0]
    assert float(row["open"]) == pytest.approx(103.0)


def test_unclosed_bar_rejected(tmp_path):
    store = BarStore(tmp_path, "BTCUSDT")
    b = _bar(0)
    # now_ms before bar close => reject and store unchanged
    with pytest.raises(UnclosedBarError):
        store.upsert([b], now_ms=b["open_time"] + BAR_MS - 1)
    assert store.read().empty
    # explicit closed flag overrides nothing if now says unclosed
    with pytest.raises(UnclosedBarError):
        store.upsert([dict(b, closed=False)], now_ms=b["open_time"] + BAR_MS)
    # exact close boundary is accepted
    ok = store.upsert([dict(b, closed=True)], now_ms=b["open_time"] + BAR_MS)
    assert ok["inserted"] == 1
    # now_ms omitted without closed=True is unverifiable -> reject
    with pytest.raises(UnclosedBarError):
        validate_closed_bar(_bar(1), now_ms=None)
    with pytest.raises(InvalidBarError):
        validate_closed_bar(dict(_bar(1), open_time=b["open_time"] + 1000),
                            now_ms=now_ms_000(b))


def now_ms_000(b):
    return b["open_time"] + BAR_MS


def test_gap_detection_and_log(tmp_path):
    store = BarStore(tmp_path, "ETHUSDT")
    bars = [_bar(0), _bar(1), _bar(3), _bar(4), _bar(7)]
    now = BASE_MS + 20 * BAR_MS
    stats = store.upsert(bars, now_ms=now)
    assert stats["gaps_logged"] == 2
    gaps = store.read_gap_log()
    assert len(gaps) == 2
    assert [(g["gap_start_ms"], g["gap_end_ms"], g["missing_bars"]) for g in gaps] == [
        (BASE_MS + 2 * BAR_MS, BASE_MS + 2 * BAR_MS, 1),
        (BASE_MS + 5 * BAR_MS, BASE_MS + 6 * BAR_MS, 2),
    ]
    # idempotent reinsert does not duplicate the gap log
    store.upsert(bars, now_ms=now)
    assert len(store.read_gap_log()) == 2
    # grid helper also detects expected range gaps
    found = find_missing_bars([BASE_MS, BASE_MS + 2 * BAR_MS])
    assert found == [{"gap_start_ms": BASE_MS + BAR_MS, "gap_end_ms": BASE_MS + BAR_MS,
                      "missing_bars": 1}]


def test_incremental_feature_parity_small_slice(tmp_path):
    df = smc_data.load_bars("BTCUSDT", "15m").iloc[:260].reset_index(drop=True)
    reference = smc_data.compute_raw_features(df)
    store = BarStore(tmp_path, "BTCUSDT")
    stream = FeatureStream("BTCUSDT", label_h=4)
    bars = []
    for r in df.itertuples(index=False):
        ot = int(r.timestamp)
        ot = ot - (ot % BAR_MS)
        bars.append({
            "open_time": ot, "open": float(r.open), "high": float(r.high),
            "low": float(r.low), "close": float(r.close),
            "volume": float(r.volume), "quote_volume": float(r.quote_volume),
        })
    store.upsert(bars, now_ms=int(bars[-1]["open_time"]) + BAR_MS)
    stored = store.read()
    assert len(stored) == len(bars)

    mapping = {
        "score_long": "score_long", "score_short": "score_short", "u": "u", "C": "C",
        "atr14": "atr14", "atr50": "atr50", "atr_ratio": "atr_ratio",
        "ema20": "ema20", "ema50": "ema50", "ema96": "ema96",
        "vol_ratio": "vol_ratio", "clv": "clv", "b_bull": "b_bull", "b_bear": "b_bear",
    }
    checked = 0
    for i, row in stored.iterrows():
        b = row.to_dict()
        out = stream.ingest_bar(b, now_ms=int(b["open_time"]) + BAR_MS)
        if i >= 60:
            assert out is not None
            ref = reference.iloc[i]
            for got, col in mapping.items():
                assert np.isfinite(float(ref[col]))
                assert np.allclose(float(out[got]), float(ref[col]), rtol=1e-10, atol=1e-9), (
                    i, got, out[got], ref[col])
            checked += 1
    assert checked == 200
    assert stream.ready
    # duplicate reinsert is ignored by FeatureStream
    assert stream.ingest_bar(stored.iloc[-1].to_dict(),
                             now_ms=int(stored.iloc[-1]["open_time"]) + BAR_MS) is None


def test_feature_stream_rejects_unclosed_bar():
    stream = FeatureStream("BTCUSDT")
    b = _bar(0)
    with pytest.raises(UnclosedBarError):
        stream.ingest_bar(b, now_ms=b["open_time"] + BAR_MS - 1)
    assert stream.latest is None


def test_label_maturity_contract():
    stream = FeatureStream("BTCUSDT", label_h=4)
    b = _bar(0)
    ot = b["open_time"]
    sample = stream.schedule_label(ot, target=1)
    # close_ms[j+4] = close_ms[j] + 4*BAR_MS
    assert sample["label_close_ms"] == ot + BAR_MS + 4 * BAR_MS
    # attempt to ingest before outcome bar closes -> rejected, buffer stays empty
    with pytest.raises(UnmaturedLabelError):
        stream.ingest_label(sample, now_ms=sample["label_close_ms"] - 1)
    assert stream.label_buffer == []
    # pending drain before maturity yields nothing and keeps the label pending
    assert stream.drain_matured_labels(now_ms=sample["label_close_ms"] - 1) == []
    assert len(stream.pending_labels) == 1
    # at exact maturity (<=) the label enters the buffer
    matured = stream.drain_matured_labels(now_ms=sample["label_close_ms"])
    assert len(matured) == 1
    assert len(stream.label_buffer) == 1
    assert stream.label_buffer[0]["label_close_ms"] <= sample["label_close_ms"]
    # direct ingest at/after maturity also works
    sample2 = stream.schedule_label(ot + BAR_MS, target=-1)
    stream.ingest_label(sample2, now_ms=sample2["label_close_ms"] + 10 * BAR_MS)
    assert len(stream.label_buffer) == 2
