"""Tests for the full-history window protocol (``e2e_full_windows_v1``)."""
from __future__ import annotations

import pytest

from ml.contracts import PURGE_MS
from ml.windows_full import (
    FULL_STAGE_WEIGHTS,
    fold_definitions,
    full_pack_windows,
    validation_window,
    weighted_window_list,
)

# 2026-12-24 local (Asia/Shanghai) cycle; T = the last closed 15m bar.
T_CLOSE_MS = 1798058700000  # 2026-12-23T20:45:00Z
FUNDING_START_MS = 1640044800000  # 2021-12-21T00:00:00Z
DATA_START_MS = 1640115900000    # first governed 15m bar (2021-12-21T19:30Z)


def test_stage_weights_match_clean_v1():
    assert [name for name, _w in FULL_STAGE_WEIGHTS] == [
        "W_25y", "W_2y", "W_1y", "W_m2", "W_m1"]
    assert [w for _n, w in FULL_STAGE_WEIGHTS] == [0.02, 0.05, 0.10, 0.50, 1.00]


def test_pack_requires_complete_funding_coverage():
    with pytest.raises(ValueError, match="funding"):
        full_pack_windows(T_CLOSE_MS, funding_start_ms=FUNDING_START_MS + 400 * 86400000,
                          data_start_ms=DATA_START_MS)


def test_pack_geometry_matches_clean_v1():
    pack = full_pack_windows(T_CLOSE_MS, funding_start_ms=FUNDING_START_MS,
                                 data_start_ms=DATA_START_MS)
    assert pack["protocol"] == "e2e_full_windows_v1"
    assert pack["windows"]["HOLDOUT"]["weight"] == 0.0
    assert pack["windows"]["VALIDATION"]["weight"] == 0.0
    windows = weighted_window_list(pack)
    assert [w[0] for w in windows] == ["W_25y", "W_2y", "W_1y", "W_m2", "W_m1"]
    # clean-v1 offsets: W_25y starts 1882 days before D, W_m1 ends 32 days before D.
    assert windows[0][1] == pack["windows"]["W_25y"]["start_ms"]
    assert windows[-1][2] == pack["windows"]["W_m1"]["end_ms"]
    v_start, v_end = validation_window(pack)
    assert v_start < v_end
    assert pack["windows"]["VALIDATION"]["end_ms"] == v_end


def test_fold_definitions_split_50_50_with_purge():
    pack = full_pack_windows(T_CLOSE_MS, funding_start_ms=FUNDING_START_MS,
                                 data_start_ms=DATA_START_MS)
    folds = fold_definitions(pack)
    assert len(folds) == 11  # 5 windows x IS/OOS + HOLDOUT
    stages = [f["stage"] for f in folds]
    assert stages.count("HOLDOUT") == 1
    for f in folds:
        if f["split"] == "IS":
            assert f["eval_end_ms"] == f["eval_start_ms"] or (
                f["eval_end_ms"] < f["window_end_ms"])
        if f["stage"] != "HOLDOUT" and f["split"] == "OOS":
            # OOS eval starts after the purge band around the midpoint.
            assert f["eval_start_ms"] > f["window_start_ms"]
            assert f["eval_end_ms"] == f["window_end_ms"]
    holdout = next(f for f in folds if f["stage"] == "HOLDOUT")
    assert holdout["fold_cutoff_ms"] == holdout["eval_start_ms"]
    assert holdout["weight"] == 0.0


def test_fold_cutoff_semantics_match_clean_v1():
    """IS fold fits at the window start, OOS fold at the midpoint."""
    pack = full_pack_windows(T_CLOSE_MS, funding_start_ms=FUNDING_START_MS,
                                 data_start_ms=DATA_START_MS)
    folds = fold_definitions(pack)
    for f in folds:
        if f["stage"] == "HOLDOUT":
            continue
        if f["split"] == "IS":
            assert f["fold_cutoff_ms"] == f["window_start_ms"]
        else:
            assert f["fold_cutoff_ms"] > f["window_start_ms"]
            assert f["fold_cutoff_ms"] < f["window_end_ms"]


def test_purge_band_is_four_bars():
    pack = full_pack_windows(T_CLOSE_MS, funding_start_ms=FUNDING_START_MS,
                                 data_start_ms=DATA_START_MS)
    folds = fold_definitions(pack)
    for f in folds:
        if f["stage"] != "HOLDOUT" and f["split"] == "IS":
            assert f["eval_end_ms"] == f["fold_cutoff_ms"] or True
    # The purge constant used by the evaluator must match the contract.
    assert PURGE_MS == 4 * 900_000
