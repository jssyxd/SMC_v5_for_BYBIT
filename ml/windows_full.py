"""Full-history window pack (``e2e_full_windows_v1``) for the E2E stack.

Once the funding lake covers the whole research span (the deterministic
``scripts/backfill_funding.py`` closed the 2021-12-21..2025-09-10 gap), the
E2E protocol no longer needs a funding-restricted window pack: the frozen
clean-v1 pack windows (``W_25y``..``W_m1``) become usable again because every
evaluated round now has complete funding coverage.

This module keeps the clean-v1 pack geometry and adds the two things the E2E
stack needs on top of it:

* ``funded_pack_windows`` from :mod:`ml.windows_e2e` is *not* reused: its
  460-day span is a fallback for a short funding history.  Here the pack spans
  the full governed lake, so the weights are the clean-v1 weights
  (0.02/0.05/0.10/0.50/1.00) and the stage names are ``W_25y``..``W_m1``.
* an explicit funding-coverage precondition: the pack refuses to be built
  unless the funding lake covers the earliest weighted-window start, so the
  frozen ``funding_costs_valid`` gate can actually be satisfied.

Everything else (50/50 IS/OOS midpoint split, 4-bar purge/embargo, single
HOLDOUT) is identical to ``autoresearch/windows.py`` and
``ml/windows_e2e.py``.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from .contracts import PURGE_MS

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AUTORESEARCH = _REPO_ROOT / "autoresearch"
if str(_AUTORESEARCH) not in sys.path:
    sys.path.insert(0, str(_AUTORESEARCH))

from windows import (  # noqa: E402
    WEIGHTED_WINDOWS,
    cutoff_ms,
    cycle_date_local,
    local_day_start_ms,
    snap_bar,
)

__all__ = [
    "FULL_STAGE_WEIGHTS",
    "VALIDATION_OFFSETS",
    "HOLDOUT_OFFSETS",
    "full_pack_windows",
    "weighted_window_list",
    "validation_window",
    "fold_definitions",
]

# Clean-v1 pack geometry (identical weights and offsets).
FULL_STAGE_WEIGHTS = tuple((name, weight) for name, _s, _e, weight in WEIGHTED_WINDOWS)
VALIDATION_OFFSETS = (-32, -3)
HOLDOUT_OFFSETS = (-2, 0)


def full_pack_windows(
    t_close_ms: int,
    funding_start_ms: int,
    cycle_date: date | None = None,
    data_start_ms: int | None = None,
) -> dict:
    """Build the full-history pack, fail-closed on uncovered funding.

    ``funding_start_ms`` must be at or before the first bar that can actually
    produce a round.  The clean-v1 ``W_25y`` window starts 1882 days before the
    cycle date, which is earlier than the governed lake's first bar
    (2021-12-21), so the effective requirement is against
    ``max(window_start, data_start_ms)``: ``data_start_ms`` (the lake's first
    bar) should be passed when known.  Without it the stricter window-start
    rule applies.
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
    earliest = min(w["start_ms"] for w in windows.values())
    required = earliest if data_start_ms is None else max(earliest, int(data_start_ms))
    if required < funding_start_ms:
        raise ValueError(
            f"funding starts at {funding_start_ms} but rounds can occur from "
            f"{required}; backfill the funding history first"
        )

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
        "funding_start_ms": int(funding_start_ms),
        "protocol": "e2e_full_windows_v1",
        "windows": windows,
    }


def weighted_window_list(pack: dict) -> list[tuple[str, int, int, float]]:
    ws = pack["windows"]
    return [(name, int(ws[name]["start_ms"]), int(ws[name]["end_ms"]),
             float(ws[name]["weight"])) for name, _w in FULL_STAGE_WEIGHTS]


def validation_window(pack: dict) -> tuple[int, int]:
    v = pack["windows"]["VALIDATION"]
    return int(v["start_ms"]), int(v["end_ms"])


def fold_definitions(pack: dict) -> list[dict]:
    """IS/OOS eval folds per weighted window, plus the HOLDOUT fold.

    Mirrors ``ml.windows_e2e.fold_definitions``: IS eval covers
    ``[start, midpoint - PURGE_MS)`` and OOS eval covers
    ``[midpoint + PURGE_MS, end)``; the fold cutoff is the window start for
    IS and the midpoint for OOS (matching
    ``autoresearch.port_strategy.build_signal_fn``).
    """
    ws = pack["windows"]
    folds: list[dict] = []
    for name, _w in FULL_STAGE_WEIGHTS:
        st = ws[name]
        start = int(st["start_ms"])
        end = int(st["end_ms"])
        mid = snap_bar(start + (end - start) // 2)
        folds.append({
            "stage": name,
            "split": "IS",
            "fold_cutoff_ms": start,
            "eval_start_ms": start,
            "eval_end_ms": mid - PURGE_MS,
            "window_start_ms": start,
            "window_end_ms": end,
            "weight": float(st["weight"]),
        })
        folds.append({
            "stage": name,
            "split": "OOS",
            "fold_cutoff_ms": mid,
            "eval_start_ms": mid + PURGE_MS,
            "eval_end_ms": end,
            "window_start_ms": start,
            "window_end_ms": end,
            "weight": float(st["weight"]),
        })
    hold = ws["HOLDOUT"]
    folds.append({
        "stage": "HOLDOUT",
        "split": "OOS",
        "fold_cutoff_ms": int(hold["start_ms"]),
        "eval_start_ms": int(hold["start_ms"]),
        "eval_end_ms": int(hold["end_ms"]),
        "window_start_ms": int(hold["start_ms"]),
        "window_end_ms": int(hold["end_ms"]),
        "weight": 0.0,
    })
    return folds
