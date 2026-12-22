"""Mandatory causality-gate purge utilities for IS/OOS splits.

Pure functions only: no I/O, deterministic, no mutation of inputs.

Purging for SMC parameter selection trims trades whose signal/entry/exit falls
within the purge window around the IS/OOS boundary. The purge length covers
both the label horizon (a training sample's outcome closes at close_ms[j+H])
and any slow memory (e.g. an online model refit window) so that no IS decision
can see a label whose outcome lands in, or too close to, the OOS window.
"""
from __future__ import annotations

import numpy as np


def eligible_indices(close_ms, t_ms: int, horizon: int) -> np.ndarray:
    """Indices j whose label has matured by t_ms: close_ms[j + horizon] <= t_ms.

    ``close_ms`` must be non-decreasing. The result is clamped to sample indices
    ``0 .. n - horizon - 1`` (never indexes past the final bar) and is sorted.
    Equality is eligible: ``close_ms[j + horizon] == t_ms`` is admitted.
    """
    close_ms = np.asarray(close_ms)
    n = int(close_ms.shape[0])
    H = int(horizon)
    if H < 0:
        raise ValueError(f"horizon must be >= 0, got {horizon}")
    if n <= H:
        return np.empty(0, dtype=np.int64)
    # last index k with close_ms[k] <= t_ms
    k = int(np.searchsorted(close_ms, t_ms, side="right")) - 1
    last = min(k - H, n - H - 1)
    if last < 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, last + 1, dtype=np.int64)


def purge_bars(horizon: int, bar_ms: int = 900000, slow_memory_bars: int = 0) -> int:
    """Purge length in bars: max(label horizon, slow-memory lookback).

    ``bar_ms`` is accepted for API symmetry with the other helpers (bars are
    already the unit of ``horizon`` and ``slow_memory_bars``); it must be > 0.
    """
    H = int(horizon)
    M = int(slow_memory_bars)
    if H < 0 or M < 0:
        raise ValueError("horizon and slow_memory_bars must be >= 0")
    if bar_ms <= 0:
        raise ValueError("bar_ms must be > 0")
    return max(H, M)


def purge_mask(close_ms, train_end_ms: int, test_start_ms: int, horizon: int,
               bar_ms: int = 900000, slow_memory_bars: int = 0) -> dict:
    """Build the IS training-sample admission mask for one IS/OOS boundary.

    A train sample j (decision at ``close_ms[j]``, label closing at
    ``close_ms[j + horizon]``) is admitted only when:

      1. its label has matured inside IS: ``close_ms[j + horizon] <= train_end_ms``;
      2. it keeps at least the purge margin before ``test_start_ms``:
         ``close_ms[j + horizon] <= test_start_ms - bar_ms * purge_bars``.

    The split is valid only when ``test_start_ms - train_end_ms >= bar_ms *
    purge_bars``. Otherwise ``ok`` is False and ``violations`` names the overlap
    or short-embargo problem explicitly.

    Returns ``{mask, purge_bars, boundary_ms, violations, ok}`` where ``mask`` is
    a bool array over sample indices ``j = 0 .. n - horizon - 1`` (length
    ``max(0, n - horizon)``) and ``boundary_ms`` is ``train_end_ms``.
    """
    close_ms = np.asarray(close_ms)
    n = int(close_ms.shape[0])
    H = int(horizon)
    p_bars = purge_bars(H, bar_ms=bar_ms, slow_memory_bars=slow_memory_bars)
    boundary_ms = int(train_end_ms)
    violations: list[str] = []
    gap_ms = int(test_start_ms) - int(train_end_ms)
    required_ms = int(bar_ms) * p_bars
    if test_start_ms < train_end_ms:
        violations.append(
            f"overlap: test_start_ms={int(test_start_ms)} < train_end_ms={int(train_end_ms)}"
        )
    if gap_ms < required_ms:
        violations.append(
            f"insufficient_embargo: gap_ms={gap_ms} < required_ms={required_ms} "
            f"(purge_bars={p_bars}, bar_ms={int(bar_ms)})"
        )
    if n <= H:
        mask = np.zeros(0, dtype=bool)
    else:
        j = np.arange(n - H, dtype=np.int64)
        mature_close = close_ms[j + H]
        margin_end = int(test_start_ms) - required_ms
        mask = (mature_close <= train_end_ms) & (mature_close <= margin_end)
    return {
        "mask": mask,
        "purge_bars": p_bars,
        "boundary_ms": boundary_ms,
        "violations": violations,
        "ok": not violations,
    }


def _trade_ts(trade, key: str) -> int:
    if isinstance(trade, dict):
        if key not in trade:
            raise KeyError(f"trade missing {key}")
        return int(trade[key])
    if not hasattr(trade, key):
        raise AttributeError(f"trade missing {key}")
    return int(getattr(trade, key))


def boundary_trim_trades(trades, start_ms: int, end_ms: int, side: str,
                         purge_bars: int, bar_ms: int = 900000):
    """Trim trades overlapping the purge window at an IS/OOS boundary.

    ``trades`` is an iterable of dicts or objects with ``entry_ts_ms`` and
    ``exit_ts_ms``. ``start_ms``/``end_ms`` delimit the window for ``side``:

    * ``side`` in ("is_end", "is", "train_end"): IS window ``[start_ms, end_ms]``;
      keep trades with ``entry_ts_ms >= start_ms`` and
      ``exit_ts_ms <= end_ms - purge_bars * bar_ms`` (drop trades whose exit
      falls in the purge tail).
    * ``side`` in ("oos_start", "oos", "test_start"): OOS window
      ``[start_ms, end_ms]``; keep trades with
      ``start_ms + purge_bars * bar_ms <= entry_ts_ms <= end_ms`` (drop trades
      whose entry falls in the purge head).

    Returns ``(kept, dropped)`` lists in original input order. Deterministic.
    """
    key = str(side).lower()
    p_bars = int(purge_bars)
    if p_bars < 0:
        raise ValueError("purge_bars must be >= 0")
    if bar_ms <= 0:
        raise ValueError("bar_ms must be > 0")
    purge_ms = p_bars * int(bar_ms)
    kept: list = []
    dropped: list = []
    if key in ("is_end", "is", "train_end"):
        cutoff = int(end_ms) - purge_ms
        for t in trades:
            entry = _trade_ts(t, "entry_ts_ms")
            exit_ = _trade_ts(t, "exit_ts_ms")
            (kept if (entry >= int(start_ms) and exit_ <= cutoff) else dropped).append(t)
    elif key in ("oos_start", "oos", "test_start"):
        floor = int(start_ms) + purge_ms
        for t in trades:
            entry = _trade_ts(t, "entry_ts_ms")
            (kept if (floor <= entry <= int(end_ms)) else dropped).append(t)
    else:
        raise ValueError(f"unknown side: {side!r}")
    return kept, dropped
