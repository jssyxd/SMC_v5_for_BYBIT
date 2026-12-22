"""Deterministic protocol self-tests for branches.rework_slices.runner.

Fast (~seconds), synthetic only: cutoff formula, half-open window membership,
bucket weights, strict eligibility, and label-maturity probe behaviour.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from smc import causality, specs  # noqa: E402
from branches.rework_slices import runner as R  # noqa: E402

BAR = int(specs.BAR_MS)
H = 4


class ProtocolSelfTests(unittest.TestCase):
    def test_cutoff_formula_primary_and_purge300(self):
        T = 10_000_000_000
        self.assertEqual(R.compute_label_cutoff_ms(T, 4, 4, BAR), T)
        self.assertEqual(R.compute_label_cutoff_ms(T, 300, 4, BAR), T - 296 * BAR)
        # purge_bars < H clamps at 0 (no negative purge)
        self.assertEqual(R.compute_label_cutoff_ms(T, 2, 4, BAR), T)

    def test_half_open_windows_and_recency_weights(self):
        w = [
            {"name": "W_m1", "start_ms": 3000, "end_ms": 4000},
            {"name": "W_m2", "start_ms": 1000, "end_ms": 3000},
            {"name": "W_1y", "start_ms": 0, "end_ms": 1000},
        ]
        cm = np.array([-1, 0, 999, 1000, 2999, 3000, 3999, 4000, 5000], dtype=np.int64)
        bucket, overlaps = R.assign_buckets(cm, windows=w)
        self.assertEqual(overlaps, 0)
        np.testing.assert_array_equal(bucket, [-1, 2, 2, 1, 1, 0, 0, -1, -1])
        wts = R.weights_for_buckets(bucket, R.RECENCY_WEIGHTS, windows=w)
        np.testing.assert_allclose(wts, [0.0, 0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0])
        # end boundary belongs to next window if it starts there; 3000 is W_m1 only
        self.assertEqual(int(bucket[cm == 3000][0]), 0)
        self.assertEqual(int(bucket[cm == 2999][0]), 1)

    def test_eligibility_strict_outcome_and_close_cutoffs(self):
        T = 10_000 * BAR
        # close grid ending before T; outcome = close_ms[j+4]
        n = 30
        close_ms = (np.arange(n, dtype=np.int64) - 10) * BAR
        # index 10 has close_ms=0; outcome close_ms[14]
        outcome = np.empty(n, dtype=np.int64)
        outcome[:n - H] = close_ms[H:]
        outcome[n - H:] = close_ms[-1]
        valid = np.ones(n, dtype=bool)
        bucket = np.zeros(n, dtype=np.int16)
        # choose boundary relative to close grid: T = close_ms[20] + 4*BAR = outcome of j=20? close_ms[20]=10*BAR
        # Let T = close_ms[20] + H*BAR so outcome[20] == T -> must be EXCLUDED (strict <)
        T2 = int(close_ms[20] + H * BAR)
        mask4 = R.eligibility_mask(close_ms, valid, outcome, bucket, T2, 4, H, BAR, causal=True)
        self.assertFalse(mask4[20], "outcome == cutoff must be excluded (strict <)")
        self.assertTrue(mask4[19], "outcome < cutoff must be included")
        # close_ms < T - H*BAR also required: index 20 has close_ms == T - H*BAR -> excluded
        self.assertFalse(mask4[20])
        # purge300 cutoff is T2 - 296 bars: only rows with outcome < that
        mask300 = R.eligibility_mask(close_ms, valid, outcome, bucket, T2, 300, H, BAR, causal=True)
        cutoff300 = R.compute_label_cutoff_ms(T2, 300, H, BAR)
        self.assertTrue(np.all(outcome[mask300] < cutoff300))
        self.assertLess(int(mask300.sum()), int(mask4.sum()))
        # leaky ignores cutoff and close cutoff: includes rows whose outcome > T2
        leaky = R.eligibility_mask(close_ms, valid, outcome, bucket, T2, 4, H, BAR, causal=False)
        self.assertTrue(leaky.all())
        self.assertGreater(int(outcome[leaky].max()), T2)

    def test_canonical_order_and_shuffle_false_determinism(self):
        """Same pooled rows built in different orders produce identical fit input/coefs."""
        rng = np.random.default_rng(0)
        n_per = 75
        # Row keys appear symbol-major in one construction and interleaved in another.
        cm_sym = np.repeat(np.arange(n_per, dtype=np.int64) * 1000, 2)
        rank_sym = np.tile(np.array([0, 1], dtype=np.int64), n_per)
        X_sym = rng.normal(size=(len(cm_sym), 3)).astype(float)
        y_sym = (X_sym[:, 0] + rng.normal(scale=0.5, size=len(cm_sym)) > 0).astype(np.int64)
        w_sym = np.where(rank_sym == 0, 1.0, 0.5)
        # second construction: reverse row order (symbol order/window order changes)
        perm = rng.permutation(len(cm_sym))
        sets = [
            (cm_sym, rank_sym, X_sym, y_sym, w_sym),
            (cm_sym[perm], rank_sym[perm], X_sym[perm], y_sym[perm], w_sym[perm]),
        ]
        results = []
        for cm, rank, X, y, w in sets:
            order = R.canonical_sort_order(cm, rank)
            cm_s, rank_s = cm[order], rank[order]
            digest = R.fit_order_sha256(cm_s, rank_s)
            scaler, clf, info = R.fit_logistic(X[order], y[order], w[order])
            results.append((digest, clf.coef_.copy(), float(clf.intercept_[0]), info["shuffle"]))
        self.assertTrue(np.array_equal(results[0][1], results[1][1]))
        self.assertAlmostEqual(results[0][2], results[1][2], places=12)
        self.assertEqual(results[0][0], results[1][0])
        self.assertFalse(results[0][3])
        # canonical keys are sorted by feature_ts_ms then symbol_rank
        order = R.canonical_sort_order(cm_sym, rank_sym)
        cm_s, rank_s = cm_sym[order], rank_sym[order]
        self.assertTrue(np.all(np.diff(cm_s) >= 0))
        for ts in np.unique(cm_s):
            m = cm_s == ts
            self.assertTrue(np.all(np.diff(rank_s[m]) > 0))

    def test_label_maturity_probe_on_eligible_versus_leaky(self):
        T = 5000
        good = [
            {"decision_ts_ms": T, "outcome_close_ms": T - (k + 1) * 100}
            for k in range(20)
        ]
        res = causality.label_maturity_probe(good)
        self.assertTrue(res["pass"])
        self.assertEqual(res["n_failures"], 0)
        self.assertLessEqual(res["max_lead_bars"], 0.0)
        bad = good + [{"decision_ts_ms": T, "outcome_close_ms": T + 100}]
        res_bad = causality.label_maturity_probe(bad)
        self.assertFalse(res_bad["pass"])
        self.assertEqual(res_bad["n_failures"], 1)
        self.assertGreater(res_bad["max_lead_bars"], 0.0)


if __name__ == "__main__":
    unittest.main()
