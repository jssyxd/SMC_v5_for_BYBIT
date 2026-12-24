"""Dataset construction: sample indices, weights, and lazy context gathering.

Works directly against the frozen ``FeaturePanel`` / ``LabelSet`` dataclasses in
``ml.contracts`` — no dependency on ``ml.features`` / ``ml.labels``, so it can be
unit-tested on synthetic panels before the data layer lands.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .contracts import EMBARGO_MS, PURGE_MS

__all__ = [
    "gather_windows",
    "build_sample_indices",
    "build_validation_indices",
    "SequenceDataset",
    "weighted_sampler",
]


def gather_windows(X, indices, context_len: int) -> np.ndarray:
    """Vectorised causal window gather ``-> [N, L, F]``.

    ``indices`` is ``[N, 2]`` of ``(bar_i, symbol_idx)``.  Positions before the
    sequence start are zero-padded; the final column of each window is ``bar_i``.
    """
    X = np.asarray(X, dtype=np.float32)      # [T, S, F]
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
    F = X.shape[2]
    n = len(indices)
    if n == 0:
        return np.zeros((0, context_len, F), dtype=np.float32)

    ts = indices[:, 0]                       # [N]
    ss = indices[:, 1]                       # [N]
    offs = np.arange(context_len, dtype=np.int64)[None, :]   # [1, L]
    col = ts[:, None] - (context_len - 1 - offs)             # [N, L]
    mask = col >= 0
    col = np.clip(col, 0, None)
    windows = X[col, ss[:, None], :]         # [N, L, F]
    windows = windows * mask[:, :, None].astype(np.float32)
    return windows.astype(np.float32)


def _bar_window_weights(close_ms: np.ndarray, weighted_windows: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(in_window, window_weight)`` for each bar."""
    t = len(close_ms)
    in_window = np.zeros(t, dtype=bool)
    window_weight = np.zeros(t, dtype=np.float64)
    for w in weighted_windows:
        ws = int(w["window_start_ms"])
        we = int(w["window_end_ms"])
        wt = float(w.get("weight", 1.0))
        m = (close_ms >= ws) & (close_ms < we)
        in_window |= m
        window_weight[m] = wt
    return in_window, window_weight


def _select(
    close_ms: np.ndarray,
    valid: np.ndarray,
    outcome_close_ms: np.ndarray,
    win: np.ndarray,
    net_r: np.ndarray,
    frequency: np.ndarray,
    bar_mask: np.ndarray,
    window_weight: np.ndarray,
    cutoff_ms: int,
    purge_ms: int,
    embargo_ms: int,
    apply_window_weight: bool,
    min_weight: float | None,
) -> dict[str, Any]:
    embargo_bound = cutoff_ms - embargo_ms
    matured = (outcome_close_ms <= embargo_bound) & valid            # [T, S, 2]
    any_dir = matured.any(axis=2)                                    # [T, S]
    sample_mask = bar_mask[:, None] & any_dir                        # [T, S]
    rows = np.argwhere(sample_mask)                                  # [N, 2] (t, s)
    if len(rows) == 0:
        return {
            "indices": np.zeros((0, 2), dtype=np.int64),
            "win": np.zeros((0, 2), dtype=np.float32),
            "net_r": np.zeros((0, 2), dtype=np.float32),
            "dir_valid": np.zeros((0, 2), dtype=bool),
            "weight": np.zeros((0,), dtype=np.float64),
        }

    t_idx = rows[:, 0]
    s_idx = rows[:, 1]
    dir_valid = matured[t_idx, s_idx, :]                              # [N, 2]
    win_out = np.where(dir_valid, win[t_idx, s_idx, :], 0.0).astype(np.float32)
    net_r_out = np.where(dir_valid, net_r[t_idx, s_idx, :], 0.0).astype(np.float32)
    freq = np.where(dir_valid, frequency[t_idx, s_idx, :], 0.0)

    if apply_window_weight:
        w_window = window_weight[t_idx]
    else:
        w_window = np.ones(len(rows), dtype=np.float64)

    n_valid = dir_valid.sum(axis=1).clip(min=1)
    avg_uniq = freq.sum(axis=1) / n_valid
    weight = w_window * avg_uniq

    if min_weight is not None:
        keep = weight >= min_weight
        t_idx, s_idx = t_idx[keep], s_idx[keep]
        dir_valid, win_out, net_r_out, weight = dir_valid[keep], win_out[keep], net_r_out[keep], weight[keep]

    return {
        "indices": np.column_stack([t_idx, s_idx]).astype(np.int64),
        "win": win_out.astype(np.float32),
        "net_r": net_r_out.astype(np.float32),
        "dir_valid": dir_valid.astype(bool),
        "weight": weight.astype(np.float64),
    }


def build_sample_indices(
    panel,
    labels,
    weighted_windows: Sequence[dict],
    cutoff_ms: int,
    purge_ms: int = PURGE_MS,
    embargo_ms: int = EMBARGO_MS,
    min_weight: float | None = None,
) -> dict[str, Any]:
    """Select ``(bar_i, symbol_idx)`` training samples inside weighted windows.

    A sample is eligible when the bar is inside a weighted window and
    ``bar_close_ms < cutoff_ms - purge_ms``, and at least one direction has a
    valid, matured outcome (``outcome_close_ms <= cutoff_ms - embargo_ms``).
    The per-sample weight is ``recency_window_weight * mean(uniqueness over
    valid directions)`` (``frequency`` is label uniqueness ``1/concurrency``).
    """
    close_ms = np.asarray(labels.close_ms, dtype=np.int64)
    valid = np.asarray(labels.valid, dtype=bool)
    outcome = np.asarray(labels.outcome_close_ms, dtype=np.int64)
    win = np.asarray(labels.win, dtype=np.float32)
    net_r = np.asarray(labels.net_r, dtype=np.float32)
    freq = np.asarray(labels.frequency, dtype=np.float32)

    bar_ok = close_ms < (cutoff_ms - purge_ms)
    in_window, window_weight = _bar_window_weights(close_ms, weighted_windows)
    bar_mask = bar_ok & in_window

    return _select(
        close_ms, valid, outcome, win, net_r, freq,
        bar_mask, window_weight, cutoff_ms, purge_ms, embargo_ms,
        apply_window_weight=True, min_weight=min_weight,
    )


def build_validation_indices(
    panel,
    labels,
    eval_start_ms: int,
    eval_end_ms: int,
    cutoff_ms: int,
    purge_ms: int = PURGE_MS,
    embargo_ms: int = EMBARGO_MS,
    matured_by_cutoff: bool = True,
) -> dict[str, Any]:
    """Validation samples inside ``[eval_start_ms, eval_end_ms)`` (weight 1).

    ``matured_by_cutoff=True`` (default) keeps only labels that matured before
    ``cutoff_ms - embargo_ms`` — the honest, leak-free validation set for a
    model trained at that cutoff.  ``matured_by_cutoff=False`` is the "just
    eval" mode: every *valid* label inside the eval range is used regardless of
    when it matured.  That is only sound for an OOS segment whose labels
    matured after the fold cutoff (a segment that is scored, never trained on).
    """
    close_ms = np.asarray(labels.close_ms, dtype=np.int64)
    valid = np.asarray(labels.valid, dtype=bool)
    outcome = np.asarray(labels.outcome_close_ms, dtype=np.int64)
    win = np.asarray(labels.win, dtype=np.float32)
    net_r = np.asarray(labels.net_r, dtype=np.float32)
    freq = np.asarray(labels.frequency, dtype=np.float32)

    in_eval = (close_ms >= eval_start_ms) & (close_ms < eval_end_ms)
    window_weight = np.zeros(len(close_ms), dtype=np.float64)

    if matured_by_cutoff:
        # Leak-free: the eval bars must also sit before the cutoff's purge
        # boundary, so a validation label can never overlap the training span.
        bar_mask = in_eval & (close_ms < (cutoff_ms - purge_ms))
        return _select(
            close_ms, valid, outcome, win, net_r, freq,
            bar_mask, window_weight, cutoff_ms, purge_ms, embargo_ms,
            apply_window_weight=False, min_weight=None,
        )

    # "just eval": the eval segment is *after* the cutoff by construction, so
    # the purge must bound the training side, not the eval bars.  Every valid
    # label inside the eval range is used regardless of when it matured.
    bar_mask = in_eval
    any_valid = valid.any(axis=2)                                  # [T, S]
    sample_mask = bar_mask[:, None] & any_valid
    rows = np.argwhere(sample_mask)
    if len(rows) == 0:
        return {
            "indices": np.zeros((0, 2), dtype=np.int64),
            "win": np.zeros((0, 2), dtype=np.float32),
            "net_r": np.zeros((0, 2), dtype=np.float32),
            "dir_valid": np.zeros((0, 2), dtype=bool),
            "weight": np.zeros((0,), dtype=np.float64),
        }
    t_idx = rows[:, 0]
    s_idx = rows[:, 1]
    dir_valid = valid[t_idx, s_idx, :]
    win_out = np.where(dir_valid, win[t_idx, s_idx, :], 0.0).astype(np.float32)
    net_r_out = np.where(dir_valid, net_r[t_idx, s_idx, :], 0.0).astype(np.float32)
    return {
        "indices": np.column_stack([t_idx, s_idx]).astype(np.int64),
        "win": win_out,
        "net_r": net_r_out,
        "dir_valid": dir_valid.astype(bool),
        "weight": np.ones(len(rows), dtype=np.float64),
    }


class SequenceDataset(Dataset):
    """Lazy causal-context dataset over ``(bar_i, symbol_idx)`` indices.

    ``__getitem__`` gathers one window on demand (no eager materialisation of
    the full ``[N, L, F]`` tensor).  When target arrays are supplied, each item
    is ``(x, win, net_r, dir_mask, weight)``; otherwise just ``x``.
    """

    def __init__(
        self,
        panel,
        indices,
        context_len: int,
        win=None,
        net_r=None,
        dir_mask=None,
        weight=None,
    ) -> None:
        # No copy: the panel is the single owner of the feature matrix.
        self.X = panel.X if getattr(panel.X, "dtype", None) == np.float32 else np.asarray(panel.X, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
        self.context_len = int(context_len)
        self.win = None if win is None else np.asarray(win, dtype=np.float32)
        self.net_r = None if net_r is None else np.asarray(net_r, dtype=np.float32)
        self.dir_mask = None if dir_mask is None else np.asarray(dir_mask, dtype=bool)
        self.weight = None if weight is None else np.asarray(weight, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        # Single source of truth for the window gather (see gather_windows).
        x = torch.from_numpy(
            gather_windows(self.X, self.indices[idx:idx + 1], self.context_len)[0]
        )
        if self.win is None:
            return x
        return (
            x,
            torch.from_numpy(self.win[idx]),
            torch.from_numpy(self.net_r[idx]),
            torch.from_numpy(self.dir_mask[idx]),
            torch.tensor(self.weight[idx], dtype=torch.float32),
        )


def weighted_sampler(weights: np.ndarray, num_samples: int, generator=None):
    """Torch ``WeightedRandomSampler`` over sample weights (replacement)."""
    w = torch.as_tensor(np.asarray(weights, dtype=np.float64))
    return torch.utils.data.WeightedRandomSampler(
        w, int(num_samples), replacement=True, generator=generator
    )
