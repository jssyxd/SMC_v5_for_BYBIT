"""LightGBM 15m directional model (branches/wu_e2e).

Predicts P(up) = P(close[t+H] > close[t]) for H = features.LABEL_H bars (1 hour).
Direction = sign(P(up) - 0.5), confidence = |P(up) - 0.5|.  The confidence threshold is
selected on IS by frozen-geometry net expectancy (never raw win rate, per
LESSONS_TP_FITTING.md), then frozen for OOS.
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb

from . import features


def make_model(n_estimators: int = 150, n_jobs: int = 1):
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.08,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=n_jobs,
        random_state=42,
        verbosity=-1,
    )


def fit_predict(train_X: np.ndarray, train_y: np.ndarray, predict_X: np.ndarray,
                n_estimators: int = 150, n_jobs: int = 1) -> tuple[np.ndarray, object]:
    """Train on binary up/down label, return P(up) on predict_X."""
    y_bin = (train_y > 0).astype(np.int32)
    m = make_model(n_estimators=n_estimators, n_jobs=n_jobs)
    m.fit(train_X, y_bin)
    p = m.predict_proba(predict_X)[:, 1].astype(np.float32)
    return p, m


def confidence(p_up: np.ndarray) -> np.ndarray:
    return np.abs(p_up - 0.5).astype(np.float32)


THRESHOLD_GRID = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15]


def select_threshold(grid_metrics: list[dict], min_trades: int = 20) -> tuple[float, dict]:
    """Pick confidence threshold by net_expectancy_wilson_lb on IS (fallback net_pnl, WR)."""
    eligible = [g for g in grid_metrics if g["metrics"]["trades"] >= min_trades]
    if not eligible:
        eligible = list(grid_metrics)
    best = max(eligible, key=lambda g: (g["metrics"]["net_expectancy_wilson_lb"],
                                        g["metrics"]["net_pnl"], g["metrics"]["win_rate"]))
    return best["tau"], best
