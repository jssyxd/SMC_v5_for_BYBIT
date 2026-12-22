"""Rework causal precomputed gate: supports single models and 4-slice ensembles."""
from __future__ import annotations

import numpy as np

from smc import specs


def precompute_plong(market, feats, model, start_ms: int, end_ms: int,
                     collect_components: bool = False) -> dict:
    """Precompute model long-probability for every bar in the window.

    Calls model.warmup(start_ms, ...) then model.step at cadence-sized chunk
    boundaries, so the exact same ingestion path (and instrumented ingest_log)
    is used as the signal gate.
    """
    lo, hi = market.window(start_ms, end_ms)
    syms = specs.SYMBOLS
    plong = {s: np.full(hi - lo, 0.5, dtype=float) for s in syms}
    is_slices = model.variant.weighting == "slices"
    comps = None
    if collect_components:
        k = len(model._alpha) if is_slices else 1
        comps = {s: np.full((hi - lo, k), 0.5, dtype=float) for s in syms}
    wsb = int(np.searchsorted(market.close_ms, start_ms, side="left"))
    model.warmup(start_ms, wsb)
    cadence = model.variant.cadence
    bar = lo
    while bar < hi:
        chunk_end = min(bar + cadence, hi)
        model.step(bar, int(market.close_ms[bar]))
        for s in syms:
            Xc = feats[s]["X"][bar:chunk_end]
            if is_slices:
                C = model.predict_components_batch(Xc)
                if comps is not None:
                    comps[s][bar - lo:chunk_end - lo] = C
                plong[s][bar - lo:chunk_end - lo] = C @ model._alpha
            else:
                plong[s][bar - lo:chunk_end - lo] = model.predict_proba_batch(Xc)
        bar = chunk_end
    if collect_components:
        return {"plong": plong, "components": comps, "lo": lo, "hi": hi}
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


def combined_plong(components: dict, alpha, lo: int) -> dict:
    a = np.asarray(alpha, dtype=float)
    a = a / a.sum()
    return {s: components[s] @ a for s in components}


def _simplex_grid(k: int, step: float = 0.1) -> np.ndarray:
    units = int(round(1.0 / step))
    out = []

    def rec(pos, remaining, cur):
        if pos == k - 1:
            out.append(cur + [remaining])
            return
        for v in range(remaining + 1):
            rec(pos + 1, remaining - v, cur + [v])
    rec(0, units, [])
    return np.asarray(out, dtype=float) * step


def calibrate_slice_alpha(feats, comps: dict, lo: int, hi: int,
                          calib_cutoff_ms: int, label_kind: str,
                          step: float = 0.1) -> dict:
    """Calibrate 4-slice ensemble weights alpha on IS labels only (purged).

    Uses only labels in the IS window whose outcome bar closed at or before
    calib_cutoff_ms (= IS end - purge). Minimises log-loss of the weighted
    component probabilities against the chosen label family.
    """
    k = next(iter(comps.values())).shape[1]
    P_parts, y_parts = [], []
    idx = np.arange(lo, hi)
    for s in specs.SYMBOLS:
        lab = feats[s]["labels"][label_kind]
        valid = lab["valid"][idx]
        oc = lab["outcome_close_ms"][idx]
        mask = valid & (oc <= calib_cutoff_ms)
        if mask.any():
            P_parts.append(comps[s][np.flatnonzero(mask)])
            y_parts.append(lab["y"][idx[mask]])
    uniform = np.full(k, 1.0 / k, dtype=float)
    if not P_parts:
        return {"alpha": uniform.tolist(), "n_calib": 0, "fallback": True,
                "is_logloss_uniform": None, "is_logloss_calibrated": None,
                "label_kind": label_kind}
    P = np.concatenate(P_parts, axis=0)
    y = np.concatenate(y_parts, axis=0).astype(float)
    if len(y) < 50 or len(np.unique(y)) < 2:
        return {"alpha": uniform.tolist(), "n_calib": int(len(y)), "fallback": True,
                "is_logloss_uniform": None, "is_logloss_calibrated": None,
                "label_kind": label_kind}
    A = _simplex_grid(k, step)
    p = np.clip(P @ A.T, 1e-6, 1.0 - 1e-6)          # (N, C)
    ll = -(y[:, None] * np.log(p) + (1.0 - y[:, None]) * np.log(1.0 - p)).mean(axis=0)
    best_i = int(np.argmin(ll))
    alpha = A[best_i]
    p_uniform = np.clip(P @ uniform, 1e-6, 1.0 - 1e-6)
    ll_uniform = float(-(y * np.log(p_uniform) + (1.0 - y) * np.log(1.0 - p_uniform)).mean())
    return {
        "alpha": [float(x) for x in alpha],
        "alpha_dict": {f"slice_{i}": float(x) for i, x in enumerate(alpha)},
        "n_calib": int(len(y)),
        "pos_rate": float(y.mean()),
        "is_logloss_uniform": ll_uniform,
        "is_logloss_calibrated": float(ll[best_i]),
        "fallback": False,
        "label_kind": label_kind,
    }
