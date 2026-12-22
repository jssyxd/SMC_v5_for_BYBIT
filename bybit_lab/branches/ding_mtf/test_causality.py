#!/usr/bin/env python3
"""Explicit MTF alignment/causality test for branch 丁.

Verifies, on the real 1h/4h/15m data:
  1. Backward merge: no higher-tf bar with close_ms > 15m decision close_ms is used,
     and the merged bar is the *latest* eligible one (no skipped eligible bar).
  2. Future-mutation: mutating all 1h/4h closes after a probe leaves every variant's
     filter values at/before the probe bit-identical.
  3. Gate parity: a permissive signal_fn reproduces the default SMC gate exactly.

Exit code 0 iff all pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smc import data, params, simulator, specs  # noqa: E402
from mtf import (VARIANTS, build_filters, make_signal_fn,  # noqa: E402
                 merge_hf_to_15m, mtf_causality_test)


def gate_parity_test() -> dict:
    frames = data.load_all_features(use_cache=True)
    mkt = simulator.MarketData.from_frames(frames)
    bt = simulator.SMCBacktester(mkt, params.baseline_params())
    cm = frames["BTCUSDT"]["close_ms"].to_numpy(dtype=np.int64)
    s0, e0 = int(cm[30000]), int(cm[34000])
    r_def = bt.run(s0, e0, collect_signals=False)
    long_ok = {s: np.ones(len(frames[s]), bool) for s in specs.SYMBOLS}
    short_ok = {s: np.ones(len(frames[s]), bool) for s in specs.SYMBOLS}
    r_fn = bt.run(s0, e0, collect_signals=False, signal_fn=make_signal_fn(long_ok, short_ok))

    def key(rs):
        return [(r["symbol"], r["direction"], r["entry_ts_ms"], r["exit_ts_ms"],
                 round(r["net_pnl"], 6), round(r["entry_px"], 6)) for r in rs["rounds"]]

    identical = key(r_def) == key(r_fn)
    return {"default_rounds": len(r_def["rounds"]), "signal_fn_rounds": len(r_fn["rounds"]),
            "identical": identical, "pass": identical}


def main():
    frames = data.load_all_features(use_cache=True)
    hf1 = data.load_higher_tf("1h")
    hf4 = data.load_higher_tf("4h")
    res = mtf_causality_test(frames, hf1, hf4)
    parity = gate_parity_test()
    report = {"mtf_alignment_causality": res, "gate_parity": parity,
              "pass": res["pass"] and parity["pass"]}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
