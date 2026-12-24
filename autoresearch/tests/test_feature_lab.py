"""Focused tests for feature_lab: causal alignment + multiple-testing math."""
import numpy as np
import pytest

import feature_lab as fl


# --- causal alignment ------------------------------------------------------


def _perturb_and_check(build, base, perturb_index):
    """build(arr) must be causal: changing arr[perturb_index] leaves every
    earlier output index unchanged, while the perturbation still propagates
    somewhere forward (i.e. the input is actually used)."""
    ref = build(np.array(base, dtype=float))
    changed = np.array(base, dtype=float)
    changed[perturb_index] = changed[perturb_index] * 3.0 + 7.0
    got = build(changed)
    assert np.allclose(ref[:perturb_index], got[:perturb_index],
                       equal_nan=True), "feature at t leaked future data into the past"
    assert not np.allclose(ref, got, equal_nan=True), "perturbation had no effect anywhere"


def test_wilder_atr_is_causal():
    rng = np.random.default_rng(1)
    n = 120
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0, 1, n)
    low = close - rng.uniform(0, 1, n)

    def build(c):
        return fl.wilder_atr(high, low, c, 14)

    _perturb_and_check(build, close, 80)


def test_realized_vol_is_causal():
    rng = np.random.default_rng(2)
    close = 100 + np.cumsum(rng.normal(0, 1, 200))

    def build(c):
        return fl.realized_vol(c, 4)

    _perturb_and_check(build, close, 150)


def test_atr_percentile_is_causal():
    rng = np.random.default_rng(3)
    atr = 1.0 + np.cumsum(rng.uniform(-0.05, 0.05, 200))

    def build(a):
        return fl.atr_percentile(a, 96)

    _perturb_and_check(build, atr, 160)


def test_rolling_beta_is_causal():
    rng = np.random.default_rng(4)
    n = 200
    x = 100 + np.cumsum(rng.normal(0, 1, n))
    y = 50 + np.cumsum(rng.normal(0, 1, n))

    def build(yy):
        return fl.rolling_beta(yy, x, 96)

    _perturb_and_check(build, y, 150)


# --- multiple-testing correction math --------------------------------------


def test_benjamini_hochberg_known_values():
    p = np.array([0.01, 0.04, 0.2, 0.5, 0.001])
    q = fl.benjamini_hochberg(p)
    expected = np.array([0.025, 0.0666667, 0.25, 0.5, 0.005])
    assert np.allclose(q, expected, atol=1e-6)


def test_benjamini_hochberg_bounds_and_monotonicity():
    p = np.array([0.001, 0.003, 0.01, 0.02, 0.05, 0.5])
    q = fl.benjamini_hochberg(p)
    assert np.all(q >= p), "BH q-values must not be below raw p"
    assert np.all(q <= 1.0)
    assert np.all(q >= 0.0)
    assert np.array_equal(np.argsort(q), np.argsort(p))


def test_benjamini_hochberg_empty():
    assert fl.benjamini_hochberg(np.array([])).size == 0


def test_bonferroni_threshold():
    assert fl.bonferroni_threshold(0.05, 11) == pytest.approx(0.05 / 11)
    assert fl.bonferroni_threshold(0.05, 1) == pytest.approx(0.05)


def test_ic_from_r_null_and_extreme():
    t0, p0 = fl.ic_from_r(0.0, 100)
    assert t0 == pytest.approx(0.0)
    assert p0 == pytest.approx(1.0)
    t1, p1 = fl.ic_from_r(0.999, 100)
    assert t1 > 100 and p1 < 1e-10


def test_spearman_ic_recovers_known_correlation():
    rng = np.random.default_rng(7)
    x = rng.normal(size=5000)
    y = 0.25 * x + rng.normal(size=5000)
    r = fl.spearman_ic(x, y)
    assert abs(r["ic"] - 0.25) < 0.05
    assert r["n"] == 5000
    assert r["p"] < 1e-20
