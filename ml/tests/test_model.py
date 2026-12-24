"""Unit + smoke tests for the neural policy models and deterministic training.

Runs on synthetic data only (the data layer is a sibling module), so these tests
do not require ``ml.features`` / ``ml.labels`` / ``ml.windows_e2e``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

import numpy as np
import pytest
import torch

from ml.config import E2EConfig
from ml.contracts import BAR_MS, EMBARGO_MS, PURGE_MS
from ml.dataset import build_sample_indices, build_validation_indices, gather_windows
from ml.models import (
    MLPPolicy,
    TCNPolicy,
    build_model,
    count_parameters,
    predict_windows,
    seed_all,
)
from ml.train import fit_fold, make_synthetic_data, predict_for_panel, train_on_cutoff

F = 8
L = 12
B = 3


def _cfg(**kw) -> E2EConfig:
    base = dict(arch="tcn", hidden=16, layers=2, context_len=8, steps=2,
                batch_size=16, seed=42, dropout=0.0, threads=1)
    base.update(kw)
    return E2EConfig(**base)


# --------------------------------------------------------------------------- #
# Forward shapes
# --------------------------------------------------------------------------- #
def test_mlp_forward_shape():
    model = MLPPolicy(F, hidden=16, layers=2, dropout=0.0)
    x = torch.randn(B, L, F)
    out = model(x)
    assert out.shape == (B, 4)


def test_tcn_forward_shape():
    model = TCNPolicy(F, hidden=16, layers=2, kernel_size=3, dropout=0.0)
    x = torch.randn(B, L, F)
    out = model(x)
    assert out.shape == (B, 4)


def test_build_model_variants():
    for arch in ("mlp", "tcn", "transformer"):
        cfg = _cfg(arch=arch, hidden=16)
        model = build_model(cfg, feature_dim=F)
        out = model(torch.randn(B, L, F))
        assert out.shape == (B, 4)
        assert model.context_len == cfg.context_len


# --------------------------------------------------------------------------- #
# Causality
# --------------------------------------------------------------------------- #
def test_tcn_is_causal():
    torch.manual_seed(0)
    model = TCNPolicy(F, hidden=16, layers=2, kernel_size=3, dropout=0.0)
    model.eval()
    x = torch.randn(1, 10, F)
    h = model.sequence_features(x)

    x2 = x.clone()
    x2[:, 5:, :] += 100.0
    h2 = model.sequence_features(x2)

    # features at t <= 4 must be unchanged; t >= 5 may change.
    assert torch.allclose(h[:, :5], h2[:, :5], atol=1e-5)
    assert not torch.allclose(h[:, 5:], h2[:, 5:])


def test_transformer_is_causal():
    torch.manual_seed(0)
    model = build_model(_cfg(arch="transformer", hidden=16), feature_dim=F)
    model.eval()
    x = torch.randn(1, 8, F)
    h = model.sequence_features(x)
    x2 = x.clone()
    x2[:, 4:, :] += 100.0
    h2 = model.sequence_features(x2)
    assert torch.allclose(h[:, :4], h2[:, :4], atol=1e-5)


# --------------------------------------------------------------------------- #
# Parameter scaling
# --------------------------------------------------------------------------- #
def test_param_scaling_monotonic_tcn():
    small = count_parameters(TCNPolicy(F, 16, 2, 3))
    med = count_parameters(TCNPolicy(F, 32, 2, 3))
    large = count_parameters(TCNPolicy(F, 32, 4, 3))
    assert small < med < large


def test_param_scaling_monotonic_mlp():
    small = count_parameters(MLPPolicy(F, 16, 2))
    med = count_parameters(MLPPolicy(F, 32, 2))
    large = count_parameters(MLPPolicy(F, 32, 4))
    assert small < med < large


def test_param_counts_reported():
    for hidden, layers in [(16, 2), (64, 4), (256, 6)]:
        cfg = _cfg(hidden=hidden, layers=layers)
        model = build_model(cfg, feature_dim=F)
        assert count_parameters(model) > 0


# --------------------------------------------------------------------------- #
# Window gathering / prediction
# --------------------------------------------------------------------------- #
def test_gather_windows_zero_padding():
    X = np.arange(5 * 2 * 3, dtype=np.float32).reshape(5, 2, 3)
    indices = np.array([[0, 0], [3, 1]], dtype=np.int64)
    windows = gather_windows(X, indices, context_len=4)
    assert windows.shape == (2, 4, 3)
    # first window: only the last position is real (t=0), rest zero-padded
    assert np.all(windows[0, :3] == 0.0)
    assert np.all(windows[0, 3] == X[0, 0])


def test_predict_windows_shape_and_determinism():
    panel, _ = make_synthetic_data(seed=1, T=40, S=2, F=F)
    cfg = _cfg(arch="mlp", context_len=8)
    model = build_model(cfg, feature_dim=F)
    indices = np.array([[10, 0], [20, 1], [30, 0]], dtype=np.int64)
    p1 = predict_windows(model, panel, indices, context_len=8)
    p2 = predict_windows(model, panel, indices, context_len=8)
    assert p1.shape == (3, 4)
    assert np.array_equal(p1, p2)


def test_predict_windows_bar_index_form():
    """1-D bar indices -> [N, S, 4]; must agree with the explicit pair form."""
    panel, _ = make_synthetic_data(seed=1, T=40, S=2, F=F)
    cfg = _cfg(arch="mlp", context_len=8)
    model = build_model(cfg, feature_dim=F)
    bars = np.array([10, 20, 30], dtype=np.int64)
    p_bars = predict_windows(model, panel, bars, context_len=8)
    assert p_bars.shape == (3, 2, 4)
    pairs = np.array([[10, 0], [10, 1], [20, 0], [20, 1], [30, 0], [30, 1]], dtype=np.int64)
    p_pairs = predict_windows(model, panel, pairs, context_len=8)
    assert p_pairs.shape == (6, 4)
    assert np.allclose(p_bars.reshape(6, 4), p_pairs)


def test_predict_windows_rejects_bad_index_shape():
    panel, _ = make_synthetic_data(seed=1, T=40, S=2, F=F)
    model = build_model(_cfg(arch="mlp"), feature_dim=F)
    with pytest.raises(ValueError):
        predict_windows(model, panel, np.zeros((2, 3), dtype=np.int64), context_len=8)


# --------------------------------------------------------------------------- #
# Sample index builder
# --------------------------------------------------------------------------- #
def test_build_sample_indices_maturity_and_window():
    panel, labels = make_synthetic_data(seed=0, T=64, S=2, F=F, hold_bars=8)
    bar = BAR_MS
    cutoff = 40 * bar
    windows = [{"window_start_ms": 0, "window_end_ms": 30 * bar, "weight": 0.5}]
    out = build_sample_indices(panel, labels, windows, cutoff)
    idx = out["indices"]
    assert idx.ndim == 2 and idx.shape[1] == 2
    assert out["win"].shape[1] == 2
    assert out["net_r"].shape[1] == 2
    assert out["dir_valid"].shape[1] == 2
    assert out["weight"].shape == (len(idx),)
    assert len(idx) > 0
    # every selected bar must be < cutoff - purge
    assert np.all(labels.close_ms[idx[:, 0]] < cutoff - PURGE_MS)
    # every selected label must mature by cutoff - embargo
    oc = labels.outcome_close_ms[idx[:, 0], idx[:, 1], :]
    dv = out["dir_valid"]
    assert np.all((oc <= cutoff - EMBARGO_MS) | (~dv))
    # recency weight applied
    assert np.allclose(np.unique(out["weight"]), [0.5])


def test_build_validation_indices():
    panel, labels = make_synthetic_data(seed=0, T=64, S=2, F=F, hold_bars=8)
    bar = BAR_MS
    cutoff = 64 * bar
    out = build_validation_indices(panel, labels, 40 * bar, 64 * bar, cutoff)
    assert len(out["indices"]) > 0
    assert np.allclose(np.unique(out["weight"]), [1.0])


# --------------------------------------------------------------------------- #
# Deterministic training
# --------------------------------------------------------------------------- #
def _train_once(seed: int):
    panel, labels = make_synthetic_data(seed=0, T=96, S=2, F=F, hold_bars=8)
    cfg = _cfg(seed=seed, steps=6, batch_size=16, hidden=8, layers=1, context_len=8)
    bar = BAR_MS
    windows = [{"window_start_ms": 0, "window_end_ms": 48 * bar, "weight": 1.0}]
    metrics = train_on_cutoff(cfg, panel, labels, cutoff_ms=48 * bar,
                              weighted_windows=windows)
    return metrics["model"], metrics


def test_deterministic_same_seed_identical_weights():
    model_a, _ = _train_once(seed=123)
    model_b, _ = _train_once(seed=123)
    for (ka, va), (kb, vb) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
        assert ka == kb
        assert torch.equal(va, vb), f"weight mismatch in {ka}"


def test_training_reduces_loss_and_saves_artifacts(tmp_path):
    panel, labels = make_synthetic_data(seed=0, T=96, S=2, F=F, hold_bars=8)
    cfg = _cfg(seed=5, steps=10, batch_size=32, hidden=8, layers=1, context_len=8)
    bar = BAR_MS
    windows = [{"window_start_ms": 0, "window_end_ms": 48 * bar, "weight": 1.0}]
    metrics = train_on_cutoff(cfg, panel, labels, cutoff_ms=48 * bar,
                              weighted_windows=windows, out_dir=tmp_path / "out")
    hist = metrics["history"]["train_loss"]
    assert hist[-1] < hist[0]
    assert (tmp_path / "out" / "model.pt").exists()
    assert (tmp_path / "out" / "config.json").exists()
    assert (tmp_path / "out" / "manifest.json").exists()
    assert (tmp_path / "out" / "metrics.json").exists()
    manifest = __import__("json").loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["seed"] == 5
    assert manifest["params_count"] == metrics["params_count"]
    assert manifest["dataset_sha256"] == metrics["dataset_sha256"]


def test_fit_fold_and_predict_for_panel():
    panel, labels = make_synthetic_data(seed=0, T=64, S=2, F=F, hold_bars=8)
    cfg = _cfg(seed=7, steps=4, hidden=8, layers=1, context_len=8)
    bar = BAR_MS
    folds = [{
        "stage": "IS", "split": "0",
        "fold_cutoff_ms": 32 * bar,
        "eval_start_ms": 32 * bar,
        "eval_end_ms": 48 * bar,
        "window_start_ms": 0,
        "window_end_ms": 32 * bar,
        "weight": 1.0,
    }]
    metrics = fit_fold(cfg, panel, labels, folds, 0)
    model = metrics["model"]
    pred = predict_for_panel(model, panel, 32 * bar, 48 * bar)
    n_sel = int(((panel.close_ms >= 32 * bar) & (panel.close_ms < 48 * bar)).sum())
    assert pred["dirs"].shape == (n_sel, 2)
    assert pred["probs"].shape == (n_sel, 2, 2)
    assert pred["ev"].shape == (n_sel, 2, 2)


def test_pooled_weighted_windows_excludes_holdout_and_trims_at_cutoff():
    from ml.train import _pooled_weighted_windows

    bar = BAR_MS
    folds = [
        {"stage": "W_1", "split": "IS", "fold_cutoff_ms": 10 * bar,
         "window_start_ms": 0, "window_end_ms": 20 * bar, "weight": 1.0},
        {"stage": "W_1", "split": "OOS", "fold_cutoff_ms": 20 * bar,
         "window_start_ms": 0, "window_end_ms": 20 * bar, "weight": 1.0},
        {"stage": "W_2", "split": "IS", "fold_cutoff_ms": 30 * bar,
         "window_start_ms": 20 * bar, "window_end_ms": 40 * bar, "weight": 0.5},
        {"stage": "HOLDOUT", "split": "OOS", "fold_cutoff_ms": 40 * bar,
         "window_start_ms": 40 * bar, "window_end_ms": 50 * bar, "weight": 0.0},
    ]
    pooled = _pooled_weighted_windows(folds, cutoff_ms=20 * bar)
    # The IS/OOS pair of W_1 collapses into one entry; W_2 is trimmed to a
    # zero-length span at this cutoff and dropped; HOLDOUT never enters.
    assert pooled == [{"window_start_ms": 0, "window_end_ms": 20 * bar, "weight": 1.0}]
    # A cutoff before a window start drops that window entirely.
    early = _pooled_weighted_windows(folds, cutoff_ms=1 * bar)
    assert early == [{"window_start_ms": 0, "window_end_ms": 1 * bar, "weight": 1.0}]


def test_validation_indices_just_eval_mode():
    """`matured_by_cutoff=False` keeps valid labels that matured after the cutoff."""
    panel, labels = make_synthetic_data(seed=0, T=64, S=2, F=F, hold_bars=8)
    bar = BAR_MS
    cutoff = 20 * bar
    strict = build_validation_indices(panel, labels, 8 * bar, 20 * bar, cutoff)
    loose = build_validation_indices(panel, labels, 8 * bar, 20 * bar, cutoff,
                                      matured_by_cutoff=False)
    assert len(strict["indices"]) > 0
    assert len(strict["indices"]) < len(loose["indices"])
    # The loose set keeps every valid label inside the eval range, including
    # those that only matured after the cutoff.
    n_loose_unmatured = 0
    for t, s in loose["indices"]:
        dv = labels.valid[t, s]
        assert dv.any()
        oc = labels.outcome_close_ms[t, s]
        if (oc[dv] > cutoff - EMBARGO_MS).any():
            n_loose_unmatured += 1
    assert n_loose_unmatured > 0


def test_fit_fold_degrades_when_no_eligible_samples():
    """A cutoff with no matured label yields no model instead of crashing."""
    from ml.train import NoEligibleSamples

    panel, labels = make_synthetic_data(seed=0, T=64, S=2, F=F, hold_bars=8)
    cfg = _cfg(seed=1, steps=2, hidden=8, layers=1, context_len=8)
    bar = BAR_MS
    # Cutoff before any bar can mature -> zero eligible samples.
    folds = [{
        "stage": "W_1", "split": "IS", "fold_cutoff_ms": 1 * bar,
        "eval_start_ms": 1 * bar, "eval_end_ms": 8 * bar,
        "window_start_ms": 0, "window_end_ms": 32 * bar, "weight": 1.0,
    }]
    metrics = fit_fold(cfg, panel, labels, folds, 0)
    assert metrics["model"] is None
    assert metrics["status"] == "no_eligible_samples"
    assert metrics["n_train_samples"] == 0
    # The underlying exception type is a ValueError so existing callers that
    # catch ValueError still work.
    assert issubclass(NoEligibleSamples, ValueError)


def test_train_on_cutoff_raises_without_eligible_samples():
    from ml.train import NoEligibleSamples, train_on_cutoff

    panel, labels = make_synthetic_data(seed=0, T=64, S=2, F=F, hold_bars=8)
    cfg = _cfg(seed=1, steps=2, hidden=8, layers=1, context_len=8)
    bar = BAR_MS
    with pytest.raises(NoEligibleSamples):
        train_on_cutoff(cfg, panel, labels, cutoff_ms=1 * bar,
                        weighted_windows=[{"window_start_ms": 0,
                                           "window_end_ms": 32 * bar,
                                           "weight": 1.0}])

# --------------------------------------------------------------------------- #
# CLI --quick smoke
# --------------------------------------------------------------------------- #
def test_cli_quick_smoke(tmp_path):
    out = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "-m", "ml.train", "--quick", "--out", str(out)],
        capture_output=True, text=True, timeout=180, cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert (out / "model.pt").exists()
    assert (out / "manifest.json").exists()
