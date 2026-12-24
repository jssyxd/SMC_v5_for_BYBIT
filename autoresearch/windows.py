"""Pack time-window contract (0.constitution.md section B).

All boundaries are Asia/Shanghai local calendar day starts, stored internally
as UTC milliseconds.  Anchored on the cycle date D; T_close is the latest
fully closed 15m bar at the D 10:30 local snapshot cutoff.

  W_25y      [D-1882, D-1217)  weight 0.02
  W_2y       [D-1217, D-487)   weight 0.05
  W_1y       [D-487,  D-122)   weight 0.10
  W_m2       [D-122,  D-62)    weight 0.50
  W_m1       [D-62,   D-32)    weight 1.00
  VALIDATION [D-32,   D-3)     selection only, never fitted, weight 0
  HOLDOUT    [D-2,    T_close] final test, never fitted, weight 0

Training samples outside the five weighted windows carry weight zero.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

BAR_MS = 900_000
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
CUTOFF_LOCAL_HOUR = 10
CUTOFF_LOCAL_MINUTE = 30

# (name, start offset days, end offset days, time weight); chronological order.
WEIGHTED_WINDOWS = (
    ("W_25y", -1882, -1217, 0.02),
    ("W_2y", -1217, -487, 0.05),
    ("W_1y", -487, -122, 0.10),
    ("W_m2", -122, -62, 0.50),
    ("W_m1", -62, -32, 1.00),
)
VALIDATION_OFFSETS = (-32, -3)
HOLDOUT_OFFSETS = (-2, 0)

STAGE_WEIGHTS = tuple((name, weight) for name, _s, _e, weight in WEIGHTED_WINDOWS)


def snap_bar(ms: int) -> int:
    return int(ms // BAR_MS) * BAR_MS


def local_day_start_ms(d: date, offset_days: int) -> int:
    day = d + timedelta(days=offset_days)
    ts = datetime(day.year, day.month, day.day, tzinfo=SH_TZ)
    return int(ts.timestamp() * 1000)


def cycle_date_local(ts_ms: int) -> date:
    return datetime.fromtimestamp(ts_ms / 1000, tz=SH_TZ).date()


def cutoff_ms(cycle_date: date) -> int:
    ts = datetime(cycle_date.year, cycle_date.month, cycle_date.day,
                  CUTOFF_LOCAL_HOUR, CUTOFF_LOCAL_MINUTE, tzinfo=SH_TZ)
    return int(ts.timestamp() * 1000)


def pack_windows(t_close_ms: int, cycle_date: date | None = None) -> dict:
    """Build the pack window set for one research cycle.

    t_close_ms is the latest fully closed 15m bar close at the snapshot; it may
    not exceed the D 10:30 local cutoff.  cycle_date defaults to the local
    calendar date of t_close_ms.
    """
    t = snap_bar(int(t_close_ms))
    d = cycle_date or cycle_date_local(t)
    cut = cutoff_ms(d)
    if t > cut:
        raise ValueError(f"t_close {t} is after the D 10:30 local cutoff {cut}")
    hold_start = local_day_start_ms(d, HOLDOUT_OFFSETS[0])
    if t < hold_start:
        raise ValueError(f"t_close {t} is before HOLDOUT start {hold_start}")
    windows: dict[str, dict] = {}
    for name, off0, off1, weight in WEIGHTED_WINDOWS:
        windows[name] = {
            "start_ms": local_day_start_ms(d, off0),
            "end_ms": local_day_start_ms(d, off1),
            "weight": float(weight),
        }
    v0, v1 = VALIDATION_OFFSETS
    windows["VALIDATION"] = {
        "start_ms": local_day_start_ms(d, v0),
        "end_ms": local_day_start_ms(d, v1),
        "weight": 0.0,
    }
    windows["HOLDOUT"] = {
        "start_ms": hold_start,
        "end_ms": t,
        "weight": 0.0,
    }
    return {
        "T_close_ms": t,
        "cycle_date_local": d.isoformat(),
        "cutoff_ms": cut,
        "windows": windows,
    }


def weighted_window_list(pack: dict) -> list[tuple[str, int, int, float]]:
    """Chronological (name, start_ms, end_ms, weight) tuples for fitting."""
    ws = pack["windows"]
    return [(name, ws[name]["start_ms"], ws[name]["end_ms"], ws[name]["weight"])
            for name, _w in STAGE_WEIGHTS]


def validation_window(pack: dict) -> tuple[int, int]:
    v = pack["windows"]["VALIDATION"]
    return int(v["start_ms"]), int(v["end_ms"])
