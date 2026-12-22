"""Foundation checks: causality, incremental parity, simulator/Nautilus parity."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc import causality, data, nautilus_engine, params, simulator, specs  # noqa: E402


def test_feature_causality():
    r = causality.check_feature_causality("BTCUSDT", n_probe=3)
    assert r["pass"], f"causality failures: {r['failures'][:5]}"


def test_incremental_matches_vectorized():
    r = causality.check_incremental_parity("BTCUSDT", start=50000, length=300)
    assert r["pass"], f"incremental diff: {r['max_diff']}"


def test_rolling_blocks_protocol():
    blocks = __import__("smc.rolling", fromlist=["generate_blocks"]).generate_blocks(2022, 1, 2026, 10)
    assert len(blocks) == 29
    for b in blocks:
        # IS = H1 only, OOS = H2 only, no overlap
        assert b.is_windows[0][1] == b.oos_windows[0][0]
        assert b.oos_windows[0][1] == b.is_windows[1][0]
        assert b.is_windows[1][1] == b.oos_windows[1][0]


def test_simulator_nautilus_parity_small():
    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    p = params.baseline_params(
        intrabar_mode="nautilus", portfolio_mode="independent",
        min_score={s: 60.0 for s in specs.SYMBOLS}, initial_equity=100000.0,
    )
    start_ms = int(pd.Timestamp("2025-01-01", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2025-01-15", tz="UTC").timestamp() * 1000)
    bt = simulator.SMCBacktester(market, p, swing_cache={})
    sim_res = bt.run(start_ms, end_ms, collect_signals=False)
    nres = nautilus_engine.run_nautilus_window(market, p, start_ms, end_ms, warmup_bars=300)
    sim_n = len(sim_res["rounds"]); nau_n = len(nres["rounds"])
    # compare round keys and win rate; allow small fill-timing differences
    sim_wr = np.mean([r["win"] for r in sim_res["rounds"]]) if sim_n else 0.0
    nau_wr = np.mean([r["win"] for r in nres["rounds"]]) if nau_n else 0.0
    print("PARITY sim_n", sim_n, "nau_n", nau_n, "sim_wr", round(float(sim_wr), 4), "nau_wr", round(float(nau_wr), 4))
    assert abs(sim_n - nau_n) <= max(3, int(0.1 * max(sim_n, 1))), (sim_n, nau_n)
    assert abs(sim_wr - nau_wr) < 0.08, (sim_wr, nau_wr)
    # matched entry timestamps
    sim_keys = {(r["symbol"], r["entry_ts_ms"]) for r in sim_res["rounds"]}
    nau_keys = {(r["symbol"], r["entry_ts_ms"]) for r in nres["rounds"]}
    overlap = len(sim_keys & nau_keys)
    print("PARITY entry overlap", overlap, "/", min(sim_n, nau_n))
    assert overlap >= 0.8 * min(sim_n, nau_n) if min(sim_n, nau_n) else True
