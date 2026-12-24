"""Tests for the causal E2E abstention-threshold selection."""
from __future__ import annotations

import numpy as np
import pytest

from ml.config import E2EConfig
from ml.selection import select_ev_threshold


class _StubModel:
    """Model stub: ``predict_windows`` is patched in the test body."""

    context_len = 4


def _panel_labels(n: int = 200, S: int = 2, F: int = 3):
    close_ms = (np.arange(n) * 900_000 + 1_700_000_000_000).astype(np.int64)
    X = np.zeros((n, S, F), dtype=np.float32)
    X[:, :, 0] = np.linspace(-1.0, 1.0, n)[:, None]
    panel = type("P", (), {})()
    panel.X = X
    panel.close_ms = close_ms
    panel.symbols = tuple(f"S{i}" for i in range(S))
    panel.atr14 = np.full((n, S), 10.0)
    panel.close = np.full((n, S), 100.0)
    panel.valid = np.ones(n, dtype=bool)

    labels = type("L", (), {})()
    labels.close_ms = close_ms
    labels.net_r = np.zeros((n, S, 2), dtype=np.float32)
    labels.win = np.zeros((n, S, 2), dtype=bool)
    labels.outcome_close_ms = np.zeros((n, S, 2), dtype=np.int64)
    labels.valid = np.ones((n, S, 2), dtype=bool)
    labels.frequency = np.ones((n, S, 2), dtype=np.float32)
    labels.schema_version = "e2e_triple_barrier_v1"
    return panel, labels


def _patch_predict(monkeypatch, preds: np.ndarray):
    import ml.models as models_mod

    def fake(model, panel, indices, context_len=None, device="cpu", batch_size=256):
        idx = np.asarray(indices)
        return preds[idx[:, 0], idx[:, 1], :]

    monkeypatch.setattr(models_mod, "predict_windows", fake)


def test_threshold_requires_enough_validation_samples(monkeypatch):
    panel, labels = _panel_labels(n=60)
    cfg = E2EConfig(context_len=4)
    preds = np.zeros((60, 2, 4), dtype=np.float64)
    _patch_predict(monkeypatch, preds)
    out = select_ev_threshold(_StubModel(), panel, labels, cfg,
                              int(panel.close_ms[-1]), min_trades=1000)
    assert out["reason"] == "insufficient_trades(min=1000)"
    # Fail-closed: an unusable validation tail must not fall back to trading.
    assert out["threshold"] == float("inf")
    assert out["n_selected"] == 0


def test_threshold_picks_conservative_candidate(monkeypatch):
    panel, labels = _panel_labels(n=300)
    cfg = E2EConfig(context_len=4)
    # Predicted net R grows with the bar index; realised net R is positive only
    # for the later half, so the best threshold must sit in the upper region.
    n = len(panel.close_ms)
    preds = np.zeros((n, 2, 4), dtype=np.float64)
    ramp = np.linspace(-1.0, 1.0, n)
    preds[:, :, 2] = ramp[:, None]     # long EV
    preds[:, :, 3] = ramp[:, None] - 0.2
    _patch_predict(monkeypatch, preds)

    labels.net_r[:, :, 0] = ramp[:, None]
    labels.net_r[:, :, 1] = ramp[:, None] - 0.2
    labels.win[:, :, 0] = ramp[:, None] > 0
    labels.win[:, :, 1] = False
    labels.outcome_close_ms[:, :, 0] = panel.close_ms[:, None]
    labels.outcome_close_ms[:, :, 1] = panel.close_ms[:, None]

    out = select_ev_threshold(_StubModel(), panel, labels, cfg,
                              int(panel.close_ms[-1]), min_trades=5,
                              grid_points=10)
    assert out["reason"] == "selected"
    assert out["threshold"] > 0.0
    assert out["n_selected"] >= 5
    assert out["objective"] is not None


def test_selection_is_causal_uses_only_matured_labels(monkeypatch):
    """A label that matures after the cutoff must not influence the choice."""
    panel, labels = _panel_labels(n=300)
    cfg = E2EConfig(context_len=4)
    n = len(panel.close_ms)
    preds = np.zeros((n, 2, 4), dtype=np.float64)
    ramp = np.linspace(-1.0, 1.0, n)
    preds[:, :, 2] = ramp[:, None]
    preds[:, :, 3] = ramp[:, None]
    _patch_predict(monkeypatch, preds)

    labels.net_r[:, :, 0] = ramp[:, None]
    labels.win[:, :, 0] = ramp[:, None] > 0
    labels.outcome_close_ms[:, :, 0] = panel.close_ms[:, None] + 1
    labels.outcome_close_ms[:, :, 1] = panel.close_ms[:, None] + 1

    cutoff = int(panel.close_ms[-1])
    base = select_ev_threshold(_StubModel(), panel, labels, cfg, cutoff,
                               min_trades=5, grid_points=8)

    # Same model, but the last 20% of outcomes now mature before the cutoff
    # and carry a huge positive R: if the selector used them, the threshold
    # would move.  It must not, because the tail is bounded by the cutoff.
    labels.net_r[int(n * 0.8):, :, 0] = 50.0
    labels.outcome_close_ms[:, :, 0] = np.minimum(
        labels.outcome_close_ms[:, :, 0], cutoff - 1)
    after = select_ev_threshold(_StubModel(), panel, labels, cfg, cutoff,
                                min_trades=5, grid_points=8)
    assert after["n_validation"] == base["n_validation"]
    assert after["threshold"] == pytest.approx(base["threshold"])
