"""Integrity checks for the Bybit governed lake.

Pure functions over pandas frames: no network, no filesystem side effects.
Callers supply synthetic or on-disk frames; this module reports grid
alignment, OHLC envelope, price/volume sign, duplicate count, missing bars
and funding settlement continuity.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

FUNDING_INTERVAL_HOURS = 8
FUNDING_INTERVAL_MS = FUNDING_INTERVAL_HOURS * 60 * 60 * 1000


def sha256_file(path: str | Path) -> str:
    """Hex sha256 of a file, streamed so large parquet files fit memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_gaps(ts: np.ndarray, bar_ms: int) -> tuple[int, list[dict]]:
    """Missing grid slots between consecutive timestamps.

    Returns ``(total_missing, gaps)`` where each gap names the UTC window and
    how many bars are absent.  ``ts`` must be sorted ascending.
    """
    ts = np.asarray(ts, dtype=np.int64)
    if len(ts) < 2:
        return 0, []
    n_extra = np.diff(ts) // bar_ms - 1
    gap_idx = np.where(n_extra > 0)[0]
    total = int(n_extra[gap_idx].sum()) if len(gap_idx) else 0
    gaps = []
    for i in gap_idx:
        gaps.append({
            "after_utc": str(pd.Timestamp(int(ts[i]), unit="ms", tz="UTC")),
            "start_utc": str(pd.Timestamp(int(ts[i]) + bar_ms, unit="ms", tz="UTC")),
            "end_utc": str(pd.Timestamp(int(ts[i + 1]) - bar_ms, unit="ms", tz="UTC")),
            "missing_bars": int(n_extra[i]),
        })
    return total, gaps


def validate_ohlc(df: pd.DataFrame, *, bar_ms: int,
                  require_positive: bool = True,
                  has_volume: bool = True) -> dict:
    """Validate an OHLC frame on the ``bar_ms`` grid.

    ``require_positive`` is False for the premium index series (it can be
    negative); ``has_volume`` is False for mark/premium frames.
    """
    failures: list[str] = []
    if len(df) == 0:
        failures.append("empty frame")
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    if len(ts) and not np.all(np.diff(ts) > 0):
        failures.append("timestamps not strictly increasing")
    dup = int(len(ts) - len(np.unique(ts)))
    if dup:
        failures.append(f"{dup} duplicate timestamps")
    if len(ts) and np.any(ts % bar_ms != 0):
        failures.append("timestamps not aligned to grid")
    if len(df):
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        if require_positive:
            envelope_ok = (np.all(h >= np.maximum(o, c))
                           and np.all(l <= np.minimum(o, c))
                           and np.all(h >= l))
        else:
            # premium index can be negative and its exchange ``open`` is a
            # previous-close reference that may fall outside the bar range;
            # high/low must still bound close and stay ordered.
            envelope_ok = (np.all(h >= c) and np.all(l <= c) and np.all(h >= l))
        if not envelope_ok:
            failures.append("OHLC envelope violation")
        if require_positive and not (np.all(o > 0) and np.all(h > 0)
                                     and np.all(l > 0) and np.all(c > 0)):
            failures.append("non-positive price")
        if has_volume:
            v = df["volume"].to_numpy(dtype=float)
            qv = df["quote_volume"].to_numpy(dtype=float)
            if not (np.all(v >= 0) and np.all(qv >= 0)):
                failures.append("negative volume")
    total_missing, gaps = compute_gaps(ts, bar_ms) if len(ts) >= 2 else (0, [])
    if total_missing:
        failures.append(f"{total_missing} missing bars")
    return {
        "status": "fail" if failures else "pass",
        "failures": failures,
        "rows": int(len(df)),
        "duplicate_count": dup,
        "missing_bars": total_missing,
        "gaps": gaps,
        "first_utc": str(pd.Timestamp(int(ts[0]), unit="ms", tz="UTC")) if len(ts) else None,
        "last_utc": str(pd.Timestamp(int(ts[-1]), unit="ms", tz="UTC")) if len(ts) else None,
    }


def validate_funding(df: pd.DataFrame, *,
                     interval_ms: int = FUNDING_INTERVAL_MS) -> dict:
    """Validate a funding frame and assert 8h settlement continuity."""
    failures: list[str] = []
    if len(df) == 0:
        failures.append("empty funding frame")
    ts = df["ts_event"].to_numpy(dtype=np.int64)
    if len(ts) and not np.all(np.diff(ts) > 0):
        failures.append("ts_event not strictly increasing")
    dup = int(len(ts) - len(np.unique(ts)))
    if dup:
        failures.append(f"{dup} duplicate ts_event")
    if "funding_interval_hours" in df.columns and len(df) and \
            not (df["funding_interval_hours"].to_numpy(dtype=np.int64)
                 == FUNDING_INTERVAL_HOURS).all():
        failures.append("unexpected funding interval")
    if len(df):
        fr = df["funding_rate"].to_numpy(dtype=float)
        if not np.all(np.isfinite(fr)):
            failures.append("non-finite funding_rate")
    total_missing, gaps = compute_gaps(ts, interval_ms) if len(ts) >= 2 else (0, [])
    if total_missing:
        failures.append(f"{total_missing} missing funding settlements")
    return {
        "status": "fail" if failures else "pass",
        "failures": failures,
        "rows": int(len(df)),
        "duplicate_count": dup,
        "missing_bars": total_missing,
        "gaps": gaps,
        "first_utc": str(pd.Timestamp(int(ts[0]), unit="ms", tz="UTC")) if len(ts) else None,
        "last_utc": str(pd.Timestamp(int(ts[-1]), unit="ms", tz="UTC")) if len(ts) else None,
    }
