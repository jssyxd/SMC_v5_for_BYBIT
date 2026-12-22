"""Branch 丙 (bing_online): precomputed causal online gate per window.

Instead of stepping the model + predict_proba per candidate bar inside the signal
function (which calls sklearn once per candidate signal), we precompute the model's
long-probability for every bar in the window *once*, in cadence-sized chunks, using
only matured labels. The signal function then just indexes a precomputed array.
This keeps the exact same causal semantics (model at bar t sees labels with
outcome_close_ms <= t, refit at 16-bar boundaries) while making the simulator loop
cheap.
"""
from __future__ import annotations

import numpy as np

from smc import specs


def precompute_plong(market, feats, model, start_ms: int, end_ms: int) -> dict:
    lo, hi = market.window(start_ms, end_ms)
    syms = specs.SYMBOLS
    plong = {s: np.full(hi - lo, 0.5, dtype=float) for s in syms}
    wsb = int(np.searchsorted(market.close_ms, start_ms, side="left"))
    model.warmup(start_ms, wsb)
    cadence = model.variant.cadence
    bar = lo
    while bar < hi:
        chunk_end = min(bar + cadence, hi)
        model.step(bar, int(market.close_ms[bar]))
        for s in syms:
            plong[s][bar - lo:chunk_end - lo] = model.predict_proba_batch(feats[s]["X"][bar:chunk_end])
        bar = chunk_end
    return plong


def make_gated_signal_fn(plong: dict, lo: int, variant) -> callable:
    """Signal fn that replicates the baseline SMC gate and applies the online gate."""
    th = variant.threshold

    def _fn(sym: str, i: int, ts_ms: int, bt) -> "tuple | None":
        cols = bt.c
        sl_s, ss_s = float(cols[sym]["score_long"][i]), float(cols[sym]["score_short"][i])
        p = bt.p
        min_sc = p.min_score_for(sym)
        if sl_s >= min_sc and sl_s > ss_s:
            direction, score = 1, sl_s
        elif ss_s >= min_sc and ss_s > sl_s:
            direction, score = -1, ss_s
        else:
            return None
        u_val, c_val = float(cols[sym]["u"][i]), float(cols[sym]["C"][i])
        if not (u_val <= p.u_max and c_val < p.c_max
                and max(float(cols[sym]["b_bull"][i]), float(cols[sym]["b_bear"][i])) >= p.max_belief_min):
            return None
        # online gate from precomputed long-probability
        pl = float(plong[sym][i - lo])
        if direction == 1 and pl <= th:
            return None
        if direction == -1 and pl >= (1.0 - th):
            return None
        atr_sig = float(cols[sym]["atr14"][i])
        c_close = float(cols[sym]["close"][i])
        sl_dist = max(atr_sig * p.sl_atr_mult, c_close * p.sl_floor_pct)
        return (direction, score, sl_dist, atr_sig)
    return _fn
