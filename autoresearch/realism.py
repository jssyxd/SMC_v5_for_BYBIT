"""P0 evaluation realism helpers for the Bybit SMC port.

Owns the sealed 12-month holdout protocol geometry, calendar-month sub-slicing,
monthly-cluster counting, and the fail-closed funding-continuity check.  These
are pure functions over timestamps and round rows so they stay unit-testable
without the LightGBM/data stack.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from windows import (
    BAR_MS,
    DAY_MS,
    HOUR_MS,
    STAGE_WEIGHTS as _W,
    cycle_date_local,
    local_day_start_ms,
    pack_windows,
    snap_bar,
)

# Bybit linear perpetuals settle funding every 8h (funding_interval_hours == 8).
FUNDING_INTERVAL_MS = 8 * HOUR_MS

STAGE_WEIGHTS = _W

# 12-month holdout must span at least this many distinct calendar months.
MIN_MONTH_CLUSTERS = 6


def sealed12m_windows(t_ms: int) -> dict:
    """Sealed 12-month holdout protocol windows on pack time weights.

    Training stages are the pack windows anchored 365 days before the current
    cycle date D; their validation window precedes the holdout.  The sealed
    holdout is [C, D-2 00:00) with C = (D-365)-2 days, weight zero and
    evaluated once.  The release window [D-2 00:00, T] is the current-cycle
    pack holdout.
    """
    t = snap_bar(int(t_ms))
    d = cycle_date_local(t)
    base = pack_windows(t, d)
    d_sealed = d - timedelta(days=365)
    c = local_day_start_ms(d_sealed, -2)
    sealed = pack_windows(c, d_sealed)
    ws = dict(sealed["windows"])
    ws["HOLDOUT"] = {"start_ms": int(c), "end_ms": int(base["windows"]["HOLDOUT"]["start_ms"]),
                     "weight": 0.0}
    ws["RELEASE"] = dict(base["windows"]["HOLDOUT"])
    return {
        "T_close_ms": t,
        "cycle_date_local": d.isoformat(),
        "cutoff_ms": base["cutoff_ms"],
        "C_holdout_start_ms": int(c),
        "release_start_ms": int(ws["RELEASE"]["start_ms"]),
        "windows": ws,
    }


def monthly_slice_bounds(start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    """Split [start_ms, end_ms) into calendar-month buckets (UTC, ms ints).

    The first bucket starts at start_ms and ends at the next UTC month start;
    later buckets are whole calendar months; the last bucket ends at end_ms.
    """
    start = pd.Timestamp(start_ms, unit="ms", tz="UTC")
    end = pd.Timestamp(end_ms, unit="ms", tz="UTC")
    bounds: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        nxt = cur.normalize() + pd.offsets.MonthBegin(1)
        if nxt > end:
            nxt = end
        bounds.append((int(cur.value // 10**6), int(nxt.value // 10**6)))
        cur = nxt
    return bounds


def count_month_clusters(rows: list[dict]) -> int:
    """Distinct calendar months (UTC) present in round entry timestamps."""
    return len({pd.Timestamp(int(r["entry_ts_ms"]), unit="ms", tz="UTC").strftime("%Y-%m")
                for r in rows})


def count_block5d_clusters(rows: list[dict]) -> int:
    """Distinct 5-day blocks present in round entry timestamps."""
    return len({int(r["entry_ts_ms"]) // (5 * DAY_MS) for r in rows})


def verify_funding_coverage(rows: list[dict], funding: dict[str, pd.DataFrame]) -> dict:
    """Fail-closed funding-continuity check over round holding intervals.

    A round held (entry_ts_ms, exit_ts_ms] is expected to accrue
    floor((exit-entry)/8h) funding settlements.  The funding frame must contain
    at least that many settlements in the half-open interval; a shortfall flags
    the round funding_incomplete and the window's cost coverage INVALID_COSTS.
    Never silently fills zero: a missing symbol or a truncated frame counts as
    missing settlements.  Mutates each row with per-round diagnostic fields.
    """
    total = 0
    incomplete = 0
    for r in rows:
        total += 1
        sym = r["symbol"]
        entry = int(r["entry_ts_ms"])
        exit_ = int(r["exit_ts_ms"])
        expected = max(0, (exit_ - entry) // FUNDING_INTERVAL_MS)
        present = 0
        df = funding.get(sym) if funding else None
        if df is not None and len(df):
            ts = df["ts_event"].to_numpy(dtype=np.int64)
            i0 = int(np.searchsorted(ts, entry, side="right"))
            i1 = int(np.searchsorted(ts, exit_, side="right"))
            present = int(i1 - i0)
        r["funding_incomplete"] = bool(present < expected)
        r["funding_expected_settlements"] = int(expected)
        r["funding_present_settlements"] = int(present)
        if present < expected:
            incomplete += 1
    status = "OK" if incomplete == 0 else "INVALID_COSTS"
    return {"trades_total": int(total), "trades_incomplete": int(incomplete),
            "status": status}
