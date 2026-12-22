"""Deterministic self-tests for the slice weight/leakage ablation."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from branches.rework_online.gate import make_gated_signal_fn
from branches.rework_slices_ablation import protocol as P
from branches.rework_slices_ablation import run_ablation as R
from smc import causality as C
from smc import metrics, params, specs


class TestProtocolEligibility(unittest.TestCase):
    def test_slice_windows_and_cutoff(self):
        s1 = P.slice_spec("S1")
        s2 = P.slice_spec("S2")
        self.assertEqual(s1["T_ms"], P.utc_ms("2026-11-05T00:00:00Z"))
        self.assertEqual(s1["is_start_ms"], P.utc_ms("2026-10-20T00:00:00Z"))
        self.assertEqual(s1["oos_end_ms"], P.utc_ms("2026-11-20T00:00:00Z"))
        self.assertEqual(s2["T_ms"], P.utc_ms("2026-12-05T00:00:00Z"))
        self.assertEqual(s2["oos_end_ms"], P.utc_ms("2026-12-20T00:00:00Z"))
        # purge_bars == H == 4 => label cutoff == OOS start
        self.assertEqual(s1["label_cutoff_ms"], s1["T_ms"])
        self.assertEqual(s2["label_cutoff_ms"], s2["T_ms"])
        self.assertEqual(s2["decision_bar_cap_ms"], s2["T_ms"] - 4 * P.BAR_MS)

    def test_causal_mask_excludes_future_leaky_includes(self):
        H = 4
        n = 60
        close_ms = (np.arange(n, dtype=np.int64) + 1) * P.BAR_MS
        # direction label outcome at close_ms[j+H]
        outcome = np.empty(n, dtype=np.int64)
        outcome[:n - H] = close_ms[H:]
        outcome[n - H:] = close_ms[-1]
        valid = np.arange(n) < n - H
        T = int(close_ms[30])
        ws, we = int(close_ms[0]), int(close_ms[-1] + P.BAR_MS)
        causal = P.eligible_mask(close_ms, valid, outcome, ws, we, T, T, causal=True)
        leaky = P.eligible_mask(close_ms, valid, outcome, ws, we, T, T, causal=False)
        # causal: close_ms[j] < T - 4*BAR and outcome < T -> j <= 25 (close_ms[25] = 26*BAR < T-4BAR)
        self.assertTrue(causal[25])
        self.assertFalse(np.any(causal[26:]))
        self.assertFalse(np.any(causal & (outcome >= T)))
        self.assertFalse(np.any(causal & (close_ms >= T - H * P.BAR_MS)))
        # leaky: all valid rows in the literal window, including after OOS start
        self.assertEqual(int(leaky.sum()), int(valid.sum()))
        self.assertTrue(leaky[30])
        self.assertTrue(np.any(leaky & (outcome > T)))

    def test_label_maturity_probe_catches_leaky_rows(self):
        T = 1_000_000_000
        causal_ocs = [T - 4 * P.BAR_MS, T - 8 * P.BAR_MS]
        causal_probe = C.label_maturity_probe(
            ({"decision_ts_ms": T, "outcome_close_ms": int(oc)} for oc in causal_ocs))
        self.assertTrue(causal_probe["pass"])
        self.assertEqual(causal_probe["n_failures"], 0)
        self.assertLessEqual(causal_probe["max_lead_ms"], 0)
        leaky_ocs = causal_ocs + [T + 10 * P.BAR_MS]
        leaky_probe = C.label_maturity_probe(
            ({"decision_ts_ms": T, "outcome_close_ms": int(oc)} for oc in leaky_ocs))
        self.assertFalse(leaky_probe["pass"])
        self.assertEqual(leaky_probe["n_failures"], 1)
        self.assertGreater(leaky_probe["max_lead_ms"], 0)

    def test_profile_weights_match_protocol(self):
        self.assertEqual(P.WINDOW_WEIGHTS["recency"], {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1})
        self.assertEqual(P.WINDOW_WEIGHTS["uniform"], {"W_m1": 1.0, "W_m2": 1.0, "W_1y": 1.0})
        self.assertEqual(P.WINDOW_WEIGHTS["steep"], {"W_m1": 1.0, "W_m2": 0.25, "W_1y": 0.05})
        self.assertEqual(P.WINDOW_WEIGHTS[P.LEAKY_VARIANT],
                         {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1})
        self.assertEqual(len(P.WINDOWS), 3)
        self.assertEqual(P.specs.SYMBOLS, ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])
        self.assertIn(P.NO_ML_VARIANT, P.VARIANTS)
        self.assertNotIn(P.NO_ML_VARIANT, P.WINDOW_WEIGHTS)

    def test_canonical_fit_order_and_hash(self):
        n = 8
        close_ms = (P.utc_ms("2025-10-01T00:00:00Z")
                    + np.arange(n, dtype=np.int64) * P.BAR_MS)
        outcome = np.empty(n, dtype=np.int64)
        outcome[:n - P.HORIZON] = close_ms[P.HORIZON:]
        outcome[n - P.HORIZON:] = close_ms[-1]
        valid = np.arange(n) < n - P.HORIZON
        feats = {}
        for rank, sym in enumerate(P.specs.SYMBOLS):
            X = np.column_stack([
                np.arange(n, dtype=float),
                np.full(n, float(rank)),
            ])
            y = (np.arange(n) % 2).astype(np.int64)
            feats[sym] = {
                "X": X, "close_ms": close_ms,
                "labels": {"direction": {
                    "y": y, "valid": valid, "outcome_close_ms": outcome,
                }},
            }
        ing = P.build_ingest(feats, P.slice_spec("S1"), "recency")
        self.assertEqual(ing["n_ingested"], 4 * int(valid.sum()))
        cs, rk = ing["close_ms"], ing["symbol_rank"]
        # canonical key strictly increasing: close_ms asc, then symbol rank asc
        pairs = list(zip(cs.tolist(), rk.tolist()))
        for a, b in zip(pairs, pairs[1:]):
            self.assertLess(a, b)
        self.assertEqual(ing["fit_order_key"], "(feature_close_ms asc, symbol_rank asc)")
        self.assertEqual(ing["fit_order_sha256"], P.fit_order_sha256(cs, rk))
        # same data built independently yields the same hash
        ing2 = P.build_ingest(dict(reversed(list(feats.items()))),
                              P.slice_spec("S1"), "recency")
        self.assertEqual(ing["fit_order_sha256"], ing2["fit_order_sha256"])
        self.assertTrue(np.array_equal(ing["X"], ing2["X"]))


class TestModelAndGate(unittest.TestCase):
    def test_fit_logistic_deterministic_and_weights_applied(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 5))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
        w = np.where(np.arange(300) < 150, 1.0, 0.5)
        s1, c1 = R.fit_logistic(X, y, w)
        s2, c2 = R.fit_logistic(X, y, w)
        self.assertTrue(np.allclose(s1.mean_, s2.mean_))
        self.assertTrue(np.allclose(c1.coef_, c2.coef_))
        self.assertEqual(int(np.max(c1.n_iter_)), int(np.max(c2.n_iter_)))
        self.assertIs(c1.get_params()["shuffle"], False)
        # changing weights changes the fit
        s3, c3 = R.fit_logistic(X, y, np.ones(300))
        self.assertFalse(np.allclose(c1.coef_, c3.coef_))
        # probability extraction produces (n, 1) in [0, 1]
        self.assertEqual(c1.classes_.tolist(), [0, 1])
        p = c1.predict_proba(s1.transform(X))[:, 1]
        self.assertEqual(p.shape, (300,))
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))

    def test_gate_semantics(self):
        def make_bt(sl, ss, u=0.20, c=0.10, bull=0.55, bear=0.10, atr=100.0, close=50000.0):
            cols = {"BTCUSDT": {
                "score_long": np.array([sl], dtype=float),
                "score_short": np.array([ss], dtype=float),
                "u": np.array([u], dtype=float),
                "C": np.array([c], dtype=float),
                "b_bull": np.array([bull], dtype=float),
                "b_bear": np.array([bear], dtype=float),
                "atr14": np.array([atr], dtype=float),
                "close": np.array([close], dtype=float),
            }}
            return SimpleNamespace(c=cols, p=params.baseline_params())

        variant = R.GateVariant("test", threshold=0.5)
        # long signal: requires p > 0.5
        bt_long = make_bt(70.0, 10.0)
        fn = make_gated_signal_fn({"BTCUSDT": np.array([0.6])}, 0, variant)
        sig = fn("BTCUSDT", 0, 0, bt_long)
        self.assertIsNotNone(sig)
        self.assertEqual(sig[0], 1)
        fn_eq = make_gated_signal_fn({"BTCUSDT": np.array([0.5])}, 0, variant)
        self.assertIsNone(fn_eq("BTCUSDT", 0, 0, bt_long))
        fn_lt = make_gated_signal_fn({"BTCUSDT": np.array([0.49])}, 0, variant)
        self.assertIsNone(fn_lt("BTCUSDT", 0, 0, bt_long))
        # short signal: requires p < 0.5
        bt_short = make_bt(10.0, 70.0)
        fn_s = make_gated_signal_fn({"BTCUSDT": np.array([0.4])}, 0, variant)
        sig_s = fn_s("BTCUSDT", 0, 0, bt_short)
        self.assertIsNotNone(sig_s)
        self.assertEqual(sig_s[0], -1)
        fn_se = make_gated_signal_fn({"BTCUSDT": np.array([0.5])}, 0, variant)
        self.assertIsNone(fn_se("BTCUSDT", 0, 0, bt_short))
        fn_sg = make_gated_signal_fn({"BTCUSDT": np.array([0.51])}, 0, variant)
        self.assertIsNone(fn_sg("BTCUSDT", 0, 0, bt_short))
        # frozen SMC filters
        fn_pass = make_gated_signal_fn({"BTCUSDT": np.array([0.9])}, 0, variant)
        self.assertIsNone(fn_pass("BTCUSDT", 0, 0, make_bt(70.0, 10.0, u=0.99)))
        self.assertIsNone(fn_pass("BTCUSDT", 0, 0, make_bt(70.0, 10.0, c=0.99)))
        self.assertIsNone(fn_pass("BTCUSDT", 0, 0, make_bt(70.0, 10.0, bull=0.1, bear=0.1)))
        self.assertIsNone(fn_pass("BTCUSDT", 0, 0, make_bt(40.0, 10.0)))

    def test_metrics_fee_per_trade_and_consistency(self):
        rounds = [
            {"net_pnl": 10.0, "gross_pnl": 12.0, "fees": 2.0, "r_net": 1.0},
            {"net_pnl": -5.0, "gross_pnl": -3.0, "fees": 2.0, "r_net": -0.5},
        ]
        m = R.metrics_with_fee(rounds)
        base = metrics.round_metrics(rounds, initial_equity=P.INITIAL_EQUITY)
        for k in ("trades", "wins", "win_rate", "gross_pnl", "fees", "net_pnl",
                  "net_expectancy", "net_expectancy_wilson_lb", "profit_factor",
                  "max_drawdown_pct", "total_return_pct"):
            self.assertEqual(m[k], base[k])
        self.assertEqual(m["trades"], 2)
        self.assertAlmostEqual(m["fee_per_trade"], 2.0)
        self.assertEqual(R.metrics_with_fee([])["fee_per_trade"], 0.0)


if __name__ == "__main__":
    unittest.main()
