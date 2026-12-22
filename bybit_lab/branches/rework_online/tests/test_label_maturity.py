"""Label-maturity hard-gate tests (synthetic arrays; no market data needed).

These tests fail if warmup/step regress to the pre-fix off-by-H behaviour
(ingesting labels when the feature bar j closed, i.e. using
searchsorted(close_ms, t) instead of the maturity-cutoff
searchsorted(close_ms, t, side) - H / outcome_close_ms <= t).
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from branches.rework_online.features import direction_label, outcome_label  # noqa: E402
from branches.rework_online.model import OnlineRewardModel, Variant  # noqa: E402


def synthetic_case(n: int = 60, H: int = 4):
    close_ms = (np.arange(n, dtype=np.int64) + 1) * 1000
    c = 100.0 + np.arange(n, dtype=float) * 0.5
    X = np.column_stack([np.arange(n, dtype=float), np.sin(np.arange(n, dtype=float))])
    lab = direction_label(close_ms, c, H)
    labels = {"SYN": lab}
    xs = {"SYN": X}
    cms = {"SYN": close_ms}
    return close_ms, X, labels, xs, cms


def make_model(xs, cms, labels, H: int = 4, purge_bars: int = 4):
    log = []
    v = Variant("test", horizon=H, window=6000, threshold=0.5, cadence=16,
                label_kind="direction", weighting="uniform")
    m = OnlineRewardModel(v, xs, cms, labels, purge_bars=purge_bars, ingest_log=log)
    return m, log


class LabelMaturityTests(unittest.TestCase):
    def test_legacy_off_by_H_would_leak(self):
        """Old pre-fix cutoff (feature bar close <= t, no -H) ingests immature labels."""
        close_ms, _, labels, _, _ = synthetic_case()
        H = 4
        t = int(close_ms[20])
        # pre-fix warmup/step selected samples j with close_ms[j] < t / <= t
        legacy_hi = int(np.searchsorted(close_ms, t, side="left"))
        legacy_outcomes = close_ms[np.arange(legacy_hi) + H]
        self.assertTrue(np.any(legacy_outcomes > t),
                        "legacy cutoff must leak at least one outcome after t")
        # the fixed maturity gate on the same grid is searchsorted(...) - H
        fixed_hi = int(np.searchsorted(close_ms, t, side="left")) - H
        fixed_outcomes = close_ms[np.arange(max(0, fixed_hi)) + H]
        self.assertTrue(np.all(fixed_outcomes < t))

    def test_warmup_ingests_only_matured_and_purged(self):
        close_ms, _, labels, xs, cms = synthetic_case()
        m, log = make_model(xs, cms, labels)
        t = int(close_ms[30])
        m.warmup(t, 30)
        warm = [(dt, oc) for phase, dt, oc in log if phase == "warmup"]
        self.assertGreater(len(warm), 0)
        self.assertTrue(all(oc < dt for dt, oc in warm),
                        "warmup must ingest only outcome_close_ms < window_start")
        leads = [(oc - dt) / 1000.0 for dt, oc in warm]
        self.assertLessEqual(max(leads), 0.0)
        # gated candidates (all matured samples considered before trimming) also pass
        self.assertLess(m._warmup_gated_max_outcome_ms, t)

    def test_step_ingests_only_outcome_closed_at_t(self):
        close_ms, _, labels, xs, cms = synthetic_case()
        m, log = make_model(xs, cms, labels)
        m.warmup(int(close_ms[30]), 30)
        log.clear()
        for p in range(31, 50):
            t = int(close_ms[p])
            m.step(p, t)
        step = [(dt, oc) for phase, dt, oc in log if phase == "step"]
        self.assertGreater(len(step), 0)
        self.assertTrue(all(oc <= dt for dt, oc in step),
                        "step must ingest only outcome_close_ms <= decision t")
        leads = [(oc - dt) / 1000.0 for dt, oc in step]
        self.assertLessEqual(max(leads), 0.0)

    def test_warmup_purge_bars_stricter_than_H(self):
        close_ms, _, labels, xs, cms = synthetic_case()
        H = 4
        purge_bars = 8
        m, log = make_model(xs, cms, labels, H=H, purge_bars=purge_bars)
        t = int(close_ms[40])
        m.warmup(t, 40)
        # strict maturity < t already enforces H bars; extra purge enforces purge_bars
        cutoff = t - (purge_bars - H) * 1000
        warm = [(dt, oc) for phase, dt, oc in log if phase == "warmup"]
        self.assertTrue(all(oc < cutoff for dt, oc in warm))

    def test_outcome_label_resolves_within_horizon(self):
        n = 80
        close_ms = (np.arange(n, dtype=np.int64) + 1) * 1000
        # oscillating OHLC to exercise fills and barrier touches
        rng = np.random.default_rng(0)
        c = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
        o = np.r_[c[0], c[:-1]]
        h = np.maximum(o, c) + 0.6
        l = np.minimum(o, c) - 0.6
        import pandas as pd
        df = pd.DataFrame({"close_ms": close_ms, "open": o, "high": h, "low": l,
                           "close": c, "atr14": np.full(n, 1.0)})
        H = 4
        lab = outcome_label(df, H=H)
        valid = lab["valid"]
        self.assertGreater(valid.sum(), 0)
        j = np.flatnonzero(valid)
        self.assertTrue(np.all(lab["outcome_idx"][j] <= j + H))
        self.assertTrue(np.all(lab["outcome_idx"][j] > j))
        self.assertTrue(np.all(lab["outcome_close_ms"][j] <= close_ms[np.minimum(j + H, n - 1)]))


if __name__ == "__main__":
    unittest.main()
