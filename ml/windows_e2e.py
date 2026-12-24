"""E2E funded window pack contract (spec section 5, protocol ``e2e_funded_windows_v1``).

Mirrors the anchoring of ``autoresearch/windows.py`` (Asia/Shanghai day starts
and the D 10:30 local cutoff) but scopes the weighted stages to the funding
coverage window (funding only exists from 2025-09-10):

    W_4        [D-460, D-330)   weight 0.10
    W_3        [D-330, D-210)   weight 0.25
    W_2        [D-210, D-120)   weight 0.50
    W_1        [D-120, D-32)    weight 1.00
    VALIDATION [D-32,  D-3)     weight 0   (selection only)
    HOLDOUT    [D-2,   T]       weight 0   (one frozen evaluation only)

Each weighted window splits 50/50 at its midpoint into IS/OOS eval segments
with ``PURGE_MS`` (4 bars) trimmed on both sides of the midpoint boundary.

Fail-closed: raises if ``t_close_ms`` exceeds the D 10:30 cutoff, if it precedes
the HOLDOUT start, or if the earliest weighted-window start precedes
``funding_start_ms`` (i.e. funding does not cover the fitted span).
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

# Flat module in autoresearch/ (no package __init__); reused, not reimplemented.
from windows import (  # noqa: E402
    cutoff_ms,
    cycle_date_local,
    local_day_start_ms,
    snap_bar,
)

# (name, start offset days, end offset days, time weight); chronological order.
E2E_WEIGHTED_WINDOWS = (
    ("W_4", -460, -330, 0.10),
    ("W_3", -330, -210, 0.25),
    ("W_2", -210, -120, 0.50),
    ("W_1", -120, -32, 1.00),
)
VALIDATION_OFFSETS = (-32, -3)
HOLDOUT_OFFSETS = (-2, 0)

E2E_STAGE_WEIGHTS = tuple(
    (name, weight) for name, _s, _e, weight in E2E_WEIGHTED_WINDOWS
)


def funded_pack_windows(
    t_close_ms: int,
    funding_start_ms: int,
    cycle_date: date | None = None,
) -> dict:
    """Build the E2E funded window pack for one research cycle.

    ``t_close_ms`` is the latest fully closed 15m bar close at the snapshot.
    ``funding_start_ms`` is the first funding settlement timestamp (fail-closed
    lower bound on the earliest weighted-window start).  ``cycle_date`` defaults
    to the local (Asia/Shanghai) calendar date of ``t_close_ms``.
    """
    t = snap_bar(int(t_close_ms))
    d = cycle_date or cycle_date_local(t)
    cut = cutoff_ms(d)
    if t > cut:
        raise ValueError(f"t_close {t} is after the D 10:30 local cutoff {cut}")
    hold_start = local_day_start_ms(d, HOLDOUT_OFFSETS[0])
    if t < hold_start:
        raise ValueError(f"t_close {t} is before HOLDOUT start {hold_start}")
    w0_start = local_day_start_ms(d, E2E_WEIGHTED_WINDOWS[0][1])  # D-460
    if w0_start < funding_start_ms:
        raise ValueError(
            f"earliest weighted-window start {w0_start} precedes "
            f"funding_start_ms {funding_start_ms}"
        )

    windows: dict[str, dict] = {}
    for name, off0, off1, weight in E2E_WEIGHTED_WINDOWS:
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
        "funding_start_ms": int(funding_start_ms),
        "windows": windows,
    }


def weighted_window_list(pack: dict) -> list[tuple[str, int, int, float]]:
    """Chronological ``(name, start_ms, end_ms, weight)`` tuples for fitting."""
    ws = pack["windows"]
    return [
        (name, int(ws[name]["start_ms"]), int(ws[name]["end_ms"]), float(ws[name]["weight"]))
        for name, _w in E2E_STAGE_WEIGHTS
    ]


def validation_window(pack: dict) -> tuple[int, int]:
    v = pack["windows"]["VALIDATION"]
    return int(v["start_ms"]), int(v["end_ms"])


def fold_definitions(pack: dict) -> list[dict]:
    """IS/OOS eval folds per weighted window, plus the HOLDOUT fold.

    The midpoint boundary is ``snap_bar(start + (end - start) // 2)``.  IS eval
    covers ``[start, midpoint - PURGE_MS)`` and OOS eval covers
    ``[midpoint + PURGE_MS, end)``.  ``fold_cutoff_ms`` mirrors
    ``autoresearch.port_strategy.build_signal_fn``: IS -> window start, OOS ->
    midpoint, HOLDOUT -> holdout start.
    """
    ws = pack["windows"]
    folds: list[dict] = []
    for name, _w in E2E_STAGE_WEIGHTS:
        st = ws[name]
        start = int(st["start_ms"])
        end = int(st["end_ms"])
        weight = float(st["weight"])
        mid = snap_bar(start + (end - start) // 2)
        folds.append({
            "stage": name,
            "split": "IS",
            "fold_cutoff_ms": start,
            "eval_start_ms": start,
            "eval_end_ms": mid - PURGE_MS,
            "window_start_ms": start,
            "window_end_ms": end,
            "weight": weight,
        })
        folds.append({
            "stage": name,
            "split": "OOS",
            "fold_cutoff_ms": mid,
            "eval_start_ms": mid + PURGE_MS,
            "eval_end_ms": end,
            "window_start_ms": start,
            "window_end_ms": end,
            "weight": weight,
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
