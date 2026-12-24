"""Focused behavior tests for the P0 evaluation-realism protocol additions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
# Test the repo's own bybit_lab copy (the code under test), not an external checkout.
os.environ["BYBIT_LAB_ROOT"] = str(REPO / "bybit_lab")
for p in (str(REPO), str(REPO / "bybit_lab"), str(REPO / "autoresearch")):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoresearch.realism import (  # noqa: E402
    BAR_MS, DAY_MS, FUNDING_INTERVAL_MS, MIN_MONTH_CLUSTERS,
    count_block5d_clusters, count_month_clusters, monthly_slice_bounds,
    sealed12m_windows, verify_funding_coverage,
)
from autoresearch import windows  # noqa: E402
from autoresearch.stage_training import _gates  # noqa: E402
from smc import params, simulator, specs  # noqa: E402


def _mk_market(n: int = 12) -> tuple[simulator.MarketData, np.ndarray]:
    """Synthetic 15m market; BTCUSDT signals a long at bar 2 that never exits."""
    t0 = 1_700_000_000_000
    close_ms = (np.arange(n) * BAR_MS + t0).astype(np.int64)
    frames = {}
    for s in specs.SYMBOLS:
        ready = np.zeros(n, dtype=bool)
        score_long = np.zeros(n)
        u = np.full(n, 0.3)
        cconf = np.full(n, 0.3)
        b_bull = np.zeros(n)
        if s == "BTCUSDT":
            ready[2] = True
            score_long[2] = 70.0
            u[2] = 0.1
            cconf[2] = 0.1
            b_bull[2] = 1.0
        frames[s] = pd.DataFrame({
            "close_ms": close_ms,
            "open": np.full(n, 100.0),
            "high": np.full(n, 110.0),
            "low": np.full(n, 95.0),
            "close": np.full(n, 100.0),
            "volume": np.full(n, 1.0),
            "atr14": np.full(n, 10.0),
            "score_long": score_long,
            "score_short": np.zeros(n),
            "u": u, "C": cconf, "b_bull": b_bull, "b_bear": np.zeros(n),
            "ready": ready,
        })
    return simulator.MarketData.from_frames(frames), close_ms


def mk_row(entry_ts_ms: int, net_pnl_adj: float = 10.0, symbol: str = "BTCUSDT",
           slice: str = "S1", split: str = "OOS") -> dict:
    return {
        "symbol": symbol, "direction": "long",
        "entry_ts_ms": entry_ts_ms, "exit_ts_ms": entry_ts_ms + BAR_MS,
        "entry_px": 100.0, "qty_total": 1.0, "sl_dist": 1.5,
        "gross_pnl": net_pnl_adj + 1.0, "fees": 1.0, "funding_cost": 0.0,
        "net_pnl": net_pnl_adj, "net_pnl_adj": net_pnl_adj,
        "entry_notional_usdt": 100.0, "r_net_adj": 0.0, "holding_bars": 1,
        "slice": slice, "split": split,
    }


def test_sealed12m_window_math():
    T = int(pd.Timestamp("2026-12-23T20:45:00", tz="UTC").value // 10**6)
    w = sealed12m_windows(T)
    ws = w["windows"]
    d = windows.cycle_date_local(T)  # 2026-12-24 local
    d_sealed = d - pd.Timedelta(days=365).to_pytimedelta()
    c = windows.local_day_start_ms(d_sealed, -2)
    assert w["C_holdout_start_ms"] == c
    assert ws["HOLDOUT"]["start_ms"] == c
    assert ws["HOLDOUT"]["end_ms"] == ws["RELEASE"]["start_ms"]
    assert ws["HOLDOUT"]["weight"] == 0.0
    assert ws["RELEASE"]["start_ms"] == windows.local_day_start_ms(d, -2)
    assert ws["RELEASE"]["end_ms"] == T
    # weighted stages are pack windows relative to the sealed cycle date
    assert ws["W_m1"]["end_ms"] == windows.local_day_start_ms(d_sealed, -32)
    assert ws["W_m1"]["start_ms"] == windows.local_day_start_ms(d_sealed, -62)
    assert ws["W_2y"]["start_ms"] == windows.local_day_start_ms(d_sealed, -1217)
    assert ws["W_25y"]["start_ms"] == windows.local_day_start_ms(d_sealed, -1882)
    assert {n: ws[n]["weight"] for n, _ in windows.STAGE_WEIGHTS} == {
        "W_25y": 0.02, "W_2y": 0.05, "W_1y": 0.10, "W_m2": 0.50, "W_m1": 1.00}
    # sealed holdout is entirely after the training stages end
    assert ws["HOLDOUT"]["start_ms"] > ws["W_m1"]["end_ms"]


def test_monthly_slice_bounds_cover_holdout_contiguously():
    start = int(pd.Timestamp("2025-12-21T20:45:00", tz="UTC").value // 10**6)
    end = int(pd.Timestamp("2026-12-21T20:45:00", tz="UTC").value // 10**6)
    bounds = monthly_slice_bounds(start, end)
    assert bounds[0][0] == start
    assert bounds[-1][1] == end
    assert all(a < b for a, b in bounds)
    assert all(bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1))
    assert 12 <= len(bounds) <= 13
    assert pd.Timestamp(bounds[0][1], unit="ms", tz="UTC") == pd.Timestamp("2026-01-01", tz="UTC")


def test_mtm_closes_open_round_at_boundary():
    market, close_ms = _mk_market()
    p = params.baseline_params(entry_offset_atr=0.0, taker_slippage_bps=10.0,
                               initial_equity=100000.0)
    start, end = int(close_ms[0]), int(close_ms[-1]) + 1
    # default off: the open round is silently dropped at the boundary
    off = simulator.SMCBacktester(market, p).run(start, end, collect_signals=False)
    assert off["rounds"] == []
    # forced MTM: the open round closes at the boundary close with taker cost
    on = simulator.SMCBacktester(market, p).run(
        start, end, collect_signals=False, force_close_boundary=True)
    assert len(on["rounds"]) == 1
    r = on["rounds"][0]
    assert r["outcome"] == "BOUNDARY_MTM"
    assert r["legs"] == "BOUNDARY_MTM"
    assert r["exit_ts_ms"] == int(close_ms[-1])
    assert r["fees"] > 0
    leg = on["legs"][0]
    assert leg["reason"] == "BOUNDARY_MTM"
    assert leg["maker"] is False
    assert leg["exit_px"] == pytest.approx(100.0 * (1.0 - 10.0 / 1e4))


def test_month_cluster_counting():
    rows = [
        {"entry_ts_ms": int(pd.Timestamp(f"2026-01-{d:02d}", tz="UTC").value // 10**6)}
        for d in (15, 28)
    ]
    rows += [{"entry_ts_ms": int(pd.Timestamp("2026-02-10", tz="UTC").value // 10**6)},
             {"entry_ts_ms": int(pd.Timestamp("2026-03-05", tz="UTC").value // 10**6)}]
    assert count_month_clusters(rows) == 3


def test_block5d_cluster_counting():
    base = 4090 * 5 * DAY_MS  # aligned to a 5-day block boundary
    rows = [{"entry_ts_ms": base},
            {"entry_ts_ms": base + 5 * DAY_MS},
            {"entry_ts_ms": base + 9 * DAY_MS}]
    assert count_block5d_clusters(rows) == 2


def test_funding_gap_detection():
    h8 = FUNDING_INTERVAL_MS
    base = 1_750_000_000_000
    full = {"BTCUSDT": pd.DataFrame({
        "ts_event": np.array([base, base + h8, base + 2 * h8, base + 3 * h8], dtype=np.int64),
        "funding_rate": np.array([1e-4, 1e-4, 1e-4, 1e-4]),
    })}
    rows = [{"symbol": "BTCUSDT", "entry_ts_ms": base + h8, "exit_ts_ms": base + 3 * h8}]
    cov = verify_funding_coverage(rows, full)
    assert cov == {"trades_total": 1, "trades_incomplete": 0, "status": "OK"}
    # drop the middle settlement: 1 present < 2 expected -> INVALID_COSTS
    sparse = {"BTCUSDT": pd.DataFrame({
        "ts_event": np.array([base + h8, base + 3 * h8], dtype=np.int64),
        "funding_rate": np.array([1e-4, 1e-4]),
    })}
    rows2 = [{"symbol": "BTCUSDT", "entry_ts_ms": base + h8, "exit_ts_ms": base + 3 * h8}]
    cov2 = verify_funding_coverage(rows2, sparse)
    assert cov2["status"] == "INVALID_COSTS"
    assert cov2["trades_incomplete"] == 1
    assert rows2[0]["funding_incomplete"] is True
    # missing symbol entirely also fails closed (never silently fill zero)
    rows3 = [{"symbol": "BTCUSDT", "entry_ts_ms": base + h8, "exit_ts_ms": base + 3 * h8}]
    cov3 = verify_funding_coverage(rows3, {})
    assert cov3["status"] == "INVALID_COSTS"


def test_gate_month_cluster_and_funding_checks():
    rows = [mk_row(int(pd.Timestamp(2026, 1 + m, 15, tz="UTC").value // 10**6))
            for m in range(6)]
    ok = _gates([], rows, funding_coverage={"trades_total": 6, "trades_incomplete": 0, "status": "OK"})
    assert ok["oos_month_clusters"] == 6
    assert ok["checks"]["oos_month_clusters_ge_6"] is True
    assert ok["checks"]["oos_ev_lcb_month_gt_0"] is True
    assert ok["checks"]["funding_costs_valid"] is True
    bad = _gates([], rows, funding_coverage={"trades_total": 6, "trades_incomplete": 1, "status": "INVALID_COSTS"})
    assert bad["checks"]["funding_costs_valid"] is False


def test_gate_month_clusters_below_threshold():
    rows = [mk_row(int(pd.Timestamp(2026, 1 + m, 15, tz="UTC").value // 10**6))
            for m in range(MIN_MONTH_CLUSTERS - 1)]
    gate = _gates([], rows, funding_coverage={"trades_total": 5, "trades_incomplete": 0, "status": "OK"})
    assert gate["oos_month_clusters"] == MIN_MONTH_CLUSTERS - 1
    assert gate["checks"]["oos_month_clusters_ge_6"] is False
