"""Deterministic protocol self-tests for branches.rework_slices_r2.runner.

Fast (~seconds), synthetic only: cutoff formula, relative calendar-month
windows, half-open membership, bucket weights, strict eligibility, canonical
order determinism, label-maturity probe behaviour, and TP2 market config.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from smc import causality, params, specs  # noqa: E402
from branches.rework_slices_r2 import runner as R  # noqa: E402

BAR = int(specs.BAR_MS)
H = 4


class ProtocolSelfTests(unittest.TestCase):
    def test_cutoff_formula_primary_and_purge300(self):
        T = 10_000_000_000
        self.assertEqual(R.compute_label_cutoff_ms(T, 4, 4, BAR), T)
        self.assertEqual(R.compute_label_cutoff_ms(T, 300, 4, BAR), T - 296 * BAR)
        # purge_bars < H clamps at 0 (no negative purge)
        self.assertEqual(R.compute_label_cutoff_ms(T, 2, 4, BAR), T)

    def test_relative_month_windows_exact_utc(self):
        expected = {
            "R1": {
                "T": "2026-09-05 00:00:00+00:00",
                "W_m1": ("2026-08-05 00:00:00+00:00", "2026-09-05 00:00:00+00:00"),
                "W_m2": ("2026-06-05 00:00:00+00:00", "2026-08-05 00:00:00+00:00"),
                "W_1y": ("2025-08-05 00:00:00+00:00", "2026-06-05 00:00:00+00:00"),
            },
            "R2": {
                "T": "2026-10-05 00:00:00+00:00",
                "W_m1": ("2026-09-05 00:00:00+00:00", "2026-10-05 00:00:00+00:00"),
                "W_m2": ("2026-07-05 00:00:00+00:00", "2026-09-05 00:00:00+00:00"),
                "W_1y": ("2025-09-05 00:00:00+00:00", "2026-07-05 00:00:00+00:00"),
            },
        }
        for sl, exp in expected.items():
            T = R.SLICES[sl]["boundary_ms"]
            self.assertEqual(str(R.pd.Timestamp(T, unit="ms", tz="UTC")), exp["T"])
            ws = R.SLICE_WINDOWS[sl]
            self.assertEqual([w["name"] for w in ws], ["W_m1", "W_m2", "W_1y"])
            for w in ws:
                self.assertEqual((w["start_utc"], w["end_utc"]), exp[w["name"]])
            # contiguous coverage from T-13m to T with no gaps/overlaps
            self.assertLess(ws[2]["start_ms"], ws[1]["start_ms"])
            self.assertEqual(ws[2]["end_ms"], ws[1]["start_ms"])
            self.assertEqual(ws[1]["end_ms"], ws[0]["start_ms"])
            self.assertEqual(ws[0]["end_ms"], T)
            self.assertEqual(R.month_offset_utc_ms(T, 0), T)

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
        n = 30
        close_ms = (np.arange(n, dtype=np.int64) - 10) * BAR
        outcome = np.empty(n, dtype=np.int64)
        outcome[:n - H] = close_ms[H:]
        outcome[n - H:] = close_ms[-1]
        valid = np.ones(n, dtype=bool)
        bucket = np.zeros(n, dtype=np.int16)
        # T2 = close_ms[20] + H*BAR => outcome[20] == T2 must be excluded (strict <)
        T2 = int(close_ms[20] + H * BAR)
        mask4 = R.eligibility_mask(close_ms, valid, outcome, bucket, T2, 4, H, BAR, causal=True)
        self.assertFalse(mask4[20], "outcome == cutoff must be excluded (strict <)")
        self.assertTrue(mask4[19], "outcome < cutoff must be included")
        self.assertFalse(mask4[20])
        mask300 = R.eligibility_mask(close_ms, valid, outcome, bucket, T2, 300, H, BAR, causal=True)
        cutoff300 = R.compute_label_cutoff_ms(T2, 300, H, BAR)
        self.assertTrue(np.all(outcome[mask300] < cutoff300))
        self.assertLess(int(mask300.sum()), int(mask4.sum()))
        leaky = R.eligibility_mask(close_ms, valid, outcome, bucket, T2, 4, H, BAR, causal=False)
        self.assertTrue(leaky.all())
        self.assertGreater(int(outcome[leaky].max()), T2)

    def test_canonical_order_and_shuffle_false_determinism(self):
        """Same pooled rows built in different orders produce identical fit input/coefs."""
        rng = np.random.default_rng(0)
        n_per = 75
        cm_sym = np.repeat(np.arange(n_per, dtype=np.int64) * 1000, 2)
        rank_sym = np.tile(np.array([0, 1], dtype=np.int64), n_per)
        X_sym = rng.normal(size=(len(cm_sym), 3)).astype(float)
        y_sym = (X_sym[:, 0] + rng.normal(scale=0.5, size=len(cm_sym)) > 0).astype(np.int64)
        w_sym = np.where(rank_sym == 0, 1.0, 0.5)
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

    def test_relative_window_leaky_probe_fails_at_boundary(self):
        # close grid aligned to 15m, T on grid; causal drops last H bars, leaky admits them
        T = R.ts_ms("2026-09-05T00:00:00Z")
        ws = R.SLICE_WINDOWS["R1"]
        n = 200
        # 150 bars before T (inside W_m1) and 50 bars after T so outcomes can exceed T
        close_ms = T + (np.arange(n, dtype=np.int64) - 150) * BAR
        outcome = np.empty(n, dtype=np.int64)
        outcome[:n - H] = close_ms[H:]
        outcome[n - H:] = close_ms[-1]
        valid = np.ones(n, dtype=bool)
        valid[n - H:] = False
        bucket, _ = R.assign_buckets(close_ms, ws)
        m_causal = R.eligibility_mask(close_ms, valid, outcome, bucket, T, 4, H, BAR, causal=True)
        m_leaky = R.eligibility_mask(close_ms, valid, outcome, bucket, T, 4, H, BAR, causal=False)
        self.assertGreater(int(m_leaky.sum()), int(m_causal.sum()))
        probe_good = causality.label_maturity_probe(
            {"decision_ts_ms": T, "outcome_close_ms": int(v)} for v in outcome[m_causal])
        probe_bad = causality.label_maturity_probe(
            {"decision_ts_ms": T, "outcome_close_ms": int(v)} for v in outcome[m_leaky])
        self.assertTrue(probe_good["pass"])
        self.assertFalse(probe_bad["pass"])
        self.assertGreater(probe_bad["max_lead_bars"], 0.0)

    def test_tp2_market_variant_config_and_params(self):
        self.assertEqual(R.VARIANTS["recency"]["tp2_fill_mode"], "limit")
        self.assertEqual(R.VARIANTS["recency_tp2_market"]["tp2_fill_mode"], "market")
        self.assertEqual(R.VARIANTS["recency_tp2_market"]["weights"], R.RECENCY_WEIGHTS)
        p_lim = params.baseline_params()
        p_mkt = params.baseline_params(tp2_fill_mode="market")
        self.assertEqual(p_lim.tp2_fill_mode, "limit")
        self.assertEqual(p_mkt.tp2_fill_mode, "market")
        self.assertNotEqual(p_lim.hash(), p_mkt.hash())


if __name__ == "__main__":
    unittest.main()


class TP2MarketSimulatorTest(unittest.TestCase):
    """Synthetic bar path: entry -> TP1 -> TP2; verify market TP2 leg is taker."""

    def _market(self):
        import pandas as pd
        from smc.simulator import MarketData
        n = 80
        close_ms = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * BAR
        frames = {}
        for sym in specs.SYMBOLS:
            o = np.full(n, 100.0)
            h = np.full(n, 100.2)
            l = np.full(n, 99.8)
            c = np.full(n, 100.0)
            if sym == "BTCUSDT":
                h[62], l[62], c[62] = 101.4, 99.9, 100.0
                h[63], l[63], c[63] = 102.0, 100.0, 101.0
                l[61] = 99.7
            frames[sym] = pd.DataFrame({
                "close_ms": close_ms,
                "open": o, "high": h, "low": l, "close": c,
                "volume": np.full(n, 1000.0),
                "atr14": np.full(n, 1.0),
                "score_long": np.full(n, 70.0),
                "score_short": np.full(n, 10.0),
                "u": np.full(n, 0.2),
                "C": np.full(n, 0.1),
                "b_bull": np.full(n, 0.5),
                "b_bear": np.full(n, 0.5),
                "ready": np.ones(n, dtype=bool),
            })
        return MarketData.from_frames(frames)

    @staticmethod
    def _signal(sym, i, ts_ms, bt):
        if sym == "BTCUSDT" and i == 60:
            return (1, 70.0, 1.0, 1.0)
        return None

    def test_market_tp2_leg_taker_and_slippage(self):
        from smc.simulator import SMCBacktester
        market = self._market()

        def run(tp2_mode, slip):
            p = params.baseline_params(tp2_fill_mode=tp2_mode,
                                       taker_slippage_bps=float(slip))
            bt = SMCBacktester(market, p)
            res = bt.run(int(market.close_ms[55]), int(market.close_ms[75]),
                         signal_fn=self._signal, collect_signals=False)
            return res

        lim = run("limit", 0.0)
        mkt = run("market", 0.0)
        mkt5 = run("market", 5.0)
        self.assertEqual(len(lim["rounds"]), 1)
        self.assertEqual(len(mkt["rounds"]), 1)
        r_lim, r_mkt, r_mkt5 = lim["rounds"][0], mkt["rounds"][0], mkt5["rounds"][0]

        lim_tp2 = [lg for lg in lim["legs"] if lg["reason"] == "TP2"]
        mkt_tp2 = [lg for lg in mkt["legs"] if lg["reason"] == "TP2_MARKET"]
        self.assertEqual(len(lim_tp2), 1)
        self.assertEqual(len(mkt_tp2), 1)
        self.assertTrue(lim_tp2[0]["maker"])
        self.assertFalse(mkt_tp2[0]["maker"])
        self.assertAlmostEqual(mkt_tp2[0]["fee"],
                               mkt_tp2[0]["exit_px"] * mkt_tp2[0]["qty"]
                               * specs.TAKER_FEE_RATE, places=9)
        # market fee > maker fee at same price => lower round net PnL
        self.assertGreater(r_lim["net_pnl"], r_mkt["net_pnl"])
        self.assertAlmostEqual(r_lim["net_pnl"] - r_mkt["net_pnl"],
                               lim_tp2[0]["fee"] * (specs.TAKER_FEE_RATE / specs.MAKER_FEE_RATE - 1.0),
                               places=6)
        # 5 bps adverse slippage lowers the market TP2 exit price further
        mkt5_tp2 = [lg for lg in mkt5["legs"] if lg["reason"] == "TP2_MARKET"][0]
        self.assertLess(mkt5_tp2["exit_px"], mkt_tp2[0]["exit_px"])
        self.assertLess(r_mkt5["net_pnl"], r_mkt["net_pnl"])
        self.assertEqual(r_mkt["tp2_fill_mode"], "market")
        self.assertEqual(r_lim["tp2_fill_mode"], "limit")
