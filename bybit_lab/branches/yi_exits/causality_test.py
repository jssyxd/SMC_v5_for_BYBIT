"""Branch-specific causality tests for yi_exits (exit policies C/D).

Two future-mutation tests prove the exit mechanisms are causal:

1. `swing_levels_causal` — `compute_swing_levels` (policy D input) at bar t must be
   unchanged when all bars strictly after t are mutated. A pivot is only usable after
   `lookback` confirming bars, so the last-confirmed level during bar t depends only on
   bars <= t-1.

2. `exit_decisions_causal` — end-to-end: rebuild features from bars mutated after a
   probe time, re-run the simulator, and confirm every trade exited at or before the
   probe is byte-identical. Entry decisions reuse the shared causal feature path; the
   branch-specific addition is the structure stop (policy D).

Both mirror the mutation convention in `smc.causality.check_feature_causality`
(multiply future OHLC/V by 3.7 and require the pre-probe prefix to be unchanged).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from smc import data, params, simulator, specs  # noqa: E402


def swing_levels_causal(symbol: str = "BTCUSDT", n_probe: int = 6, seed: int = 7) -> dict:
    df = data.load_bars(symbol, "15m")
    rng = np.random.default_rng(seed)
    n = len(df)
    probes = sorted(rng.choice(np.arange(1000, n - 500), size=n_probe, replace=False).tolist())
    failures = []
    for lookback in (2, 3):
        base_lo, base_hi = simulator.compute_swing_levels(df, lookback)
        for p in probes:
            d2 = df.copy()
            d2.loc[p + 1:, ["high", "low"]] *= 3.7
            alt_lo, alt_hi = simulator.compute_swing_levels(d2, lookback)
            if not np.allclose(base_lo[: p + 1], alt_lo[: p + 1], equal_nan=True):
                failures.append({"lookback": lookback, "probe": int(p), "level": "lo"})
            if not np.allclose(base_hi[: p + 1], alt_hi[: p + 1], equal_nan=True):
                failures.append({"lookback": lookback, "probe": int(p), "level": "hi"})
    return {"symbol": symbol, "probes": len(probes), "lookbacks": [2, 3],
            "failures": failures, "pass": not failures}


def exit_decisions_causal(policy: str = "D", window: tuple[str, str] = ("2025-03-01", "2025-03-15"),
                          n_probe: int = 2, seed: int = 11) -> dict:
    frames = data.load_all_features(use_cache=True)
    raw = {s: data.load_bars(s, "15m") for s in specs.SYMBOLS}
    start_ms = int(pd.Timestamp(window[0], tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(window[1], tz="UTC").timestamp() * 1000)
    p = params.baseline_params(
        exit_policy=policy, structure_lookback=2, trail_atr_mult=0.6,
        u_max=0.30, c_max=0.30, min_score={s: 50.0 for s in specs.SYMBOLS},
    )
    mkt = simulator.MarketData.from_frames(frames)
    bt = simulator.SMCBacktester(mkt, p, swing_cache={})
    base_rounds = bt.run(start_ms, end_ms, collect_signals=False)["rounds"]

    lo, hi = mkt.window(start_ms, end_ms)
    close_ms = mkt.close_ms
    rng = np.random.default_rng(seed)
    # candidate probes: bars inside the window; keep ones with trades already closed.
    cand = sorted(rng.choice(np.arange(lo + 200, hi - 200), size=n_probe * 4, replace=False).tolist())
    probes = []
    for p_idx in cand:
        probe_ts = int(close_ms[p_idx])
        if any(r["exit_ts_ms"] <= probe_ts for r in base_rounds):
            probes.append((p_idx, probe_ts))
        if len(probes) >= n_probe:
            break

    def key(r):
        return (r["symbol"], r["direction"], r["signal_ts_ms"], r["entry_ts_ms"], r["exit_ts_ms"],
                round(float(r["entry_px"]), 6), round(float(r["net_pnl"]), 6), r["legs"])

    failures = []
    for p_idx, probe_ts in probes:
        before = [r for r in base_rounds if r["exit_ts_ms"] <= probe_ts]
        mutated = {}
        for s in specs.SYMBOLS:
            d = raw[s].copy()
            d.loc[d["close_ms"] > probe_ts, ["open", "high", "low", "close", "volume"]] *= 3.7
            mutated[s] = data.compute_raw_features(d)
        mkt2 = simulator.MarketData.from_frames(mutated)
        bt2 = simulator.SMCBacktester(mkt2, p, swing_cache={})
        alt_rounds = bt2.run(start_ms, end_ms, collect_signals=False)["rounds"]
        alt_before = [r for r in alt_rounds if r["exit_ts_ms"] <= probe_ts]
        if sorted(key(r) for r in before) != sorted(key(r) for r in alt_before):
            failures.append({"probe_ts_ms": int(probe_ts), "n_before": len(before), "n_alt": len(alt_before)})
    return {"policy": policy, "window": window, "probes": len(probes), "probe_ts_ms": [int(ts) for _, ts in probes],
            "failures": failures, "pass": not failures and len(probes) > 0}


if __name__ == "__main__":
    print(json.dumps({
        "swing_levels_causal": swing_levels_causal(n_probe=4),
        "exit_decisions_causal_D": exit_decisions_causal(policy="D", n_probe=2),
    }, indent=2, ensure_ascii=False))
