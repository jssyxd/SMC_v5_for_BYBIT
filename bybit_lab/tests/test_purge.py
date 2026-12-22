"""Tests for causality-gate purge utilities and label maturity probes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc import causality, data  # noqa: E402
from smc.purge import (  # noqa: E402
    boundary_trim_trades,
    eligible_indices,
    purge_bars,
    purge_mask,
)

BAR = 900_000


def _bruteforce_eligible(close_ms, t_ms, horizon):
    n = len(close_ms)
    H = int(horizon)
    if H < 0 or n <= H:
        return []
    return [j for j in range(0, n - H) if close_ms[j + H] <= t_ms]


def test_eligible_indices_exactness_and_boundaries():
    close_ms = np.array([10, 20, 30, 50, 70, 100], dtype=np.int64) * BAR
    n = len(close_ms)
    ts = [0, close_ms[0] - 1, close_ms[0], close_ms[1], close_ms[3] - 1,
          close_ms[3], close_ms[3] + 1, close_ms[-1], close_ms[-1] + BAR]
    for H in (0, 1, 2, 4, n, n + 2):
        for t in ts:
            got = eligible_indices(close_ms, int(t), H).tolist()
            want = _bruteforce_eligible(close_ms, int(t), H)
            assert got == want, (H, t, got, want)
    # boundary equality: close_ms[j+H] == t is eligible; one ms earlier is not
    for H in (1, 2, 3):
        for j in range(0, n - H):
            t = int(close_ms[j + H])
            elig = eligible_indices(close_ms, t, H)
            prev = eligible_indices(close_ms, t - 1, H)
            assert int(elig[-1]) == j
            assert len(prev) == len(elig) - 1
            assert (j + H) <= n - 1
            assert j <= n - H - 1


def test_purge_bars_max_of_horizon_and_slow_memory():
    assert purge_bars(48, slow_memory_bars=0) == 48
    assert purge_bars(10, slow_memory_bars=30) == 30
    assert purge_bars(0, slow_memory_bars=0) == 0


def test_purge_mask_matured_margin_and_valid_split():
    n = 100
    close_ms = (np.arange(n, dtype=np.int64) + 1) * BAR
    H = 10
    train_end = int(close_ms[50])            # 51 * BAR
    test_start = train_end + 10 * BAR        # exact required embargo
    r = purge_mask(close_ms, train_end, test_start, H, bar_ms=BAR)
    assert r["ok"] and r["violations"] == []
    assert r["purge_bars"] == 10
    assert r["boundary_ms"] == train_end
    mask = r["mask"]
    assert mask.dtype == bool and len(mask) == n - H
    j = np.arange(n - H)
    expected = (close_ms[j + H] <= train_end) & (close_ms[j + H] <= test_start - 10 * BAR)
    assert np.array_equal(mask, expected)
    assert mask.sum() == 41  # j = 0..40 => close_ms[j+10] <= close_ms[50]
    # first excluded sample is j=41 whose outcome closes at close_ms[51] > train_end
    assert mask[40] and not mask[41]


def test_purge_mask_rejects_overlap_and_short_embargo():
    n = 100
    close_ms = (np.arange(n, dtype=np.int64) + 1) * BAR
    H = 10
    train_end = int(close_ms[50])

    overlap = purge_mask(close_ms, train_end, train_end - BAR, H, bar_ms=BAR)
    assert not overlap["ok"]
    assert any("overlap" in v for v in overlap["violations"])
    assert any("insufficient_embargo" in v for v in overlap["violations"])

    short = purge_mask(close_ms, train_end, train_end + 5 * BAR, H, bar_ms=BAR)
    assert not short["ok"]
    assert any("insufficient_embargo" in v for v in short["violations"])
    # even when invalid, mask never admits a label within the purge margin
    margin_end = (train_end + 5 * BAR) - 10 * BAR
    j = np.arange(n - H)
    assert np.array_equal(short["mask"], close_ms[j + H] <= margin_end)
    assert short["mask"].sum() == 36  # close_ms[j+10] <= 46*BAR => (j+11) <= 46 => j <= 35
    assert np.array_equal(short["mask"], (close_ms[j + H] <= margin_end) & (close_ms[j + H] <= train_end))


def test_purge_mask_slow_memory_longer_than_horizon():
    n = 120
    close_ms = (np.arange(n, dtype=np.int64) + 1) * BAR
    train_end = int(close_ms[60])
    # slow memory 25 > horizon 10: need 25 bars of embargo, 24 is insufficient
    bad = purge_mask(close_ms, train_end, train_end + 24 * BAR, 10,
                     bar_ms=BAR, slow_memory_bars=25)
    assert not bad["ok"] and bad["purge_bars"] == 25
    good = purge_mask(close_ms, train_end, train_end + 25 * BAR, 10,
                      bar_ms=BAR, slow_memory_bars=25)
    assert good["ok"] and good["purge_bars"] == 25


def test_label_maturity_probe_clean_leaked_and_objects():
    clean = [
        {"decision_ts_ms": 1000, "outcome_close_ms": 1000, "bar_ms": BAR},
        {"decision_ts_ms": 2000, "outcome_close_ms": 1500, "bar_ms": BAR},
    ]
    r = causality.label_maturity_probe(clean)
    assert r["pass"] and r["n"] == 2 and r["failures"] == []
    assert r["max_lead_ms"] == 0.0 and r["max_lead_bars"] == 0.0

    leaked = clean + [{"decision_ts_ms": 1000, "outcome_close_ms": 1000 + BAR, "bar_ms": BAR}]
    r2 = causality.label_maturity_probe(leaked)
    assert not r2["pass"] and r2["n_failures"] == 1
    assert r2["max_lead_ms"] == BAR and r2["max_lead_bars"] == 1.0

    objs = [SimpleNamespace(decision_ts_ms=5000, outcome_close_ms=5000 + 2 * BAR, bar_ms=BAR)]
    r3 = causality.label_maturity_probe(objs)
    assert not r3["pass"] and r3["max_lead_bars"] == 2.0
    assert causality.label_maturity_probe([])["pass"]


def test_known_off_by_h_leaky_ingester_is_caught():
    bar_ms = BAR
    horizon = 48
    n = 200
    close_ms = (np.arange(1, n + 1, dtype=np.int64) * bar_ms)
    probe_idx = 120
    t = int(close_ms[probe_idx])
    # Known off-by-H formula: inclusive upper bound at searchsorted(...,'right') - H
    k = int(np.searchsorted(close_ms, t, side="right"))
    leaky_hi = k - horizon
    leaky_records = [
        {"decision_ts_ms": t, "outcome_close_ms": int(close_ms[j + horizon]),
         "bar_ms": bar_ms}
        for j in range(0, leaky_hi + 1)
    ]
    leaky = causality.label_maturity_probe(leaky_records)
    assert not leaky["pass"]
    assert leaky["n_failures"] == 1
    assert leaky["max_lead_bars"] == 1.0
    assert leaky["max_lead_ms"] == bar_ms

    correct_records = [
        {"decision_ts_ms": t, "outcome_close_ms": int(close_ms[int(j) + horizon]),
         "bar_ms": bar_ms}
        for j in eligible_indices(close_ms, t, horizon)
    ]
    correct = causality.label_maturity_probe(correct_records)
    assert correct["pass"] and correct["n_failures"] == 0
    assert correct["max_lead_ms"] <= 0 and correct["max_lead_bars"] <= 0


def test_maturity_mutation_selftest():
    r = causality.maturity_mutation_selftest()
    assert r["pass"], r
    assert r["leaky_detected"] and r["correct_passes"]
    assert r["leaky"]["n_failures"] > 0 and r["leaky"]["max_lead_ms"] > 0
    assert r["correct"]["n_failures"] == 0 and r["correct"]["max_lead_bars"] <= 0


def test_feature_future_mutilation_on_compute_raw_features():
    df = data.load_bars("BTCUSDT", "15m").iloc[:400].copy()
    r = causality.feature_future_mutilation_test(
        data.compute_raw_features, df, probes=[100, 250],
        feature_cols=["score_long", "score_short", "u", "C", "ema20", "ema50",
                      "ema96", "atr14", "atr50", "vol_ratio", "clv"],
    )
    assert r["pass"], r["failures"][:5]


def test_future_mutilation_catches_leaky_feature():
    df = pd.DataFrame({
        "open": np.arange(50.0), "high": np.arange(50.0) + 1,
        "low": np.arange(50.0) - 1, "close": np.arange(50.0) + 0.5,
        "volume": np.ones(50),
    })

    def leaky_feature(d):
        # Uses next bar's close -> must be flagged by mutation after probe.
        return pd.DataFrame({"leak": d["close"].shift(-1).bfill()})

    r = causality.feature_future_mutilation_test(leaky_feature, df, probes=[10, 20])
    assert not r["pass"]
    assert any(f["col"] == "leak" for f in r["failures"])


def test_boundary_trim_trades_is_and_oos():
    trades = [
        {"id": 0, "entry_ts_ms": 100, "exit_ts_ms": 500},
        {"id": 1, "entry_ts_ms": 300, "exit_ts_ms": 950},   # IS purge tail (> end - purge)
        {"id": 2, "entry_ts_ms": 950, "exit_ts_ms": 1000},  # OOS purge head
        {"id": 3, "entry_ts_ms": 1100, "exit_ts_ms": 1500}, # OOS clean
        {"id": 4, "entry_ts_ms": 50, "exit_ts_ms": 200},    # before IS start
    ]
    kept_is, dropped_is = boundary_trim_trades(
        trades, start_ms=100, end_ms=1000, side="is_end", purge_bars=1, bar_ms=100)
    assert [t["id"] for t in kept_is] == [0]
    assert [t["id"] for t in dropped_is] == [1, 2, 3, 4]

    kept_oos, dropped_oos = boundary_trim_trades(
        trades, start_ms=1000, end_ms=2000, side="oos_start", purge_bars=1, bar_ms=100)
    assert [t["id"] for t in kept_oos] == [3]
    assert [t["id"] for t in dropped_oos] == [0, 1, 2, 4]

    # deterministic on repeat
    again = boundary_trim_trades(trades, 100, 1000, "is_end", 1, bar_ms=100)
    assert again == (kept_is, dropped_is)
    with pytest.raises(ValueError):
        boundary_trim_trades(trades, 0, 1, "sideways", 1)


def test_check_trade_causality_backward_compatible_and_purge_metadata():
    trade = {"symbol": "BTCUSDT", "signal_ts_ms": 100, "entry_ts_ms": 200,
             "exit_ts_ms": 400, "holding_bars": 2, "qty_total": 1.0}
    old = causality.check_trade_causality([trade])
    assert old["pass"] and "purge_boundary" not in old
    bad_is = causality.check_trade_causality([trade], split="IS", boundary_ms=500,
                                             purge_bars=2, bar_ms=100)
    assert not bad_is["pass"]
    assert any(f["type"] == "is_purge_boundary" for f in bad_is["failures"])
    assert bad_is["purge_boundary"]["purge_ms"] == 200
