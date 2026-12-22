"""Rework online features + two causal label families.

Label A (direction): y = sign(forward return over H bars); sample j matures at
close_ms[j+H] (outcome bar closed).

Label B (outcome): y = 1 if a long round (limit entry at close - 0.2*ATR, valid
for 3 bars, SL = max(1.5*ATR, 0.5%*close), TP1 = 1.5R) touches TP1 before SL
within H bars from the decision bar; y = 0 if SL touches first; conservative
intrabar rule (SL wins when SL and TP1 are touched in the same bar). Samples
where the limit never fills or neither barrier is touched inside H are marked
invalid (not ingested). Sample j matures at the touch bar's close (<= j+H).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smc import data, specs


def _zscore_shifted(x: np.ndarray, min_periods: int = 60) -> np.ndarray:
    """Causal z-score: expanding mean/std computed on bars < t (shift 1)."""
    s = pd.Series(x)
    mean = s.expanding(min_periods=min_periods).mean().shift(1)
    std = s.expanding(min_periods=min_periods).std(ddof=0).shift(1)
    std = std.where(std > 1e-9, 1.0)
    z = (s - mean) / std
    return z.fillna(0.0).to_numpy(dtype=float)


def _merge_higher_tf(base_ms: np.ndarray, htf: pd.DataFrame, col: str) -> np.ndarray:
    """Backward merge_asof of a higher-tf column onto the 15m close grid."""
    src = pd.DataFrame({"close_ms": htf["close_ms"].to_numpy(dtype=np.int64),
                        col: htf[col].to_numpy(dtype=float)}).sort_values("close_ms")
    dst = pd.DataFrame({"close_ms": base_ms})
    merged = pd.merge_asof(dst, src, on="close_ms", direction="backward")
    return merged[col].to_numpy(dtype=float)


def _finish_label(close_ms: np.ndarray, y: np.ndarray, valid: np.ndarray,
                  outcome_idx: np.ndarray, outcome_close_ms: np.ndarray) -> dict:
    valid = valid.astype(bool)
    valid_idx = np.flatnonzero(valid)
    order = valid_idx[np.argsort(outcome_close_ms[valid_idx], kind="stable")]
    return {
        "y": y.astype(np.int64),
        "valid": valid,
        "outcome_idx": outcome_idx.astype(np.int64),
        "outcome_close_ms": outcome_close_ms.astype(np.int64),
        "order": order.astype(np.int64),
        "sorted_outcome_ms": outcome_close_ms[order].astype(np.int64),
        "sorted_y": y[order].astype(np.int64),
    }


def direction_label(close_ms: np.ndarray, c: np.ndarray, H: int) -> dict:
    n = len(c)
    y = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    outcome_idx = np.arange(n, dtype=np.int64)
    if n > H:
        fwd = c[H:] / c[:-H] - 1.0
        y[:n - H] = (fwd > 0).astype(np.int64)
        valid[:n - H] = True
        outcome_idx[:n - H] = np.arange(H, n)
    oc = close_ms[np.minimum(outcome_idx, n - 1)]
    return _finish_label(close_ms, y, valid, outcome_idx, oc)


def outcome_label(df: pd.DataFrame, H: int = 4, pending_bars: int = 3,
                  sl_atr: float = 1.5, sl_floor: float = 0.005,
                  entry_offset_atr: float = 0.20, tp1_r: float = 1.5) -> dict:
    """First-touch TP1 vs SL outcome label for a LONG round (short mirrors sign).

    Maturity is the touch bar close (<= decision bar + H). Incomplete rounds
    (no fill or neither barrier touched within H) are invalid.
    """
    n = len(df)
    close_ms = df["close_ms"].to_numpy(dtype=np.int64)
    c = df["close"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    atr = df["atr14"].to_numpy(dtype=float)

    y = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    outcome_idx = np.arange(n, dtype=np.int64)
    outcome_close_ms = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)

    m = max(0, n - H)
    if m == 0:
        return _finish_label(close_ms, y, valid, outcome_idx, outcome_close_ms)
    cj = c[:m]
    aj = atr[:m]
    finite = np.isfinite(aj) & (aj > 0)
    sl_dist = np.where(finite, np.maximum(sl_atr * aj, sl_floor * cj), 0.0)
    entry_px = cj - entry_offset_atr * aj
    sl = entry_px - sl_dist
    tp1 = entry_px + tp1_r * sl_dist

    # pending long limit fill: first bar j+k (k=1..pending_bars) with low <= entry
    fill_k = np.zeros(m, dtype=np.int64)
    for k in range(1, min(pending_bars, H) + 1):
        hit = finite & (fill_k == 0) & (l[k:k + m] <= entry_px)
        fill_k[hit] = k

    resolved = np.zeros(m, dtype=bool)
    # exit checks begin on the bar after the fill (simulator semantics)
    for k in range(2, H + 1):
        active = (fill_k > 0) & (fill_k < k) & (~resolved)
        if not active.any():
            continue
        sl_hit = l[k:k + m] <= sl
        tp_hit = h[k:k + m] >= tp1
        done = active & (sl_hit | tp_hit)
        if not done.any():
            continue
        # conservative: SL wins when SL and TP1 are both touched in one bar
        y_here = (~sl_hit).astype(np.int64)
        j_idx = np.flatnonzero(done)
        y[j_idx] = y_here[j_idx]
        valid[j_idx] = True
        outcome_idx[j_idx] = j_idx + k
        resolved[j_idx] = True

    outcome_close_ms[valid] = close_ms[outcome_idx[valid]]
    return _finish_label(close_ms, y, valid, outcome_idx, outcome_close_ms)


def _symbol_features(df: pd.DataFrame, htf1: pd.DataFrame, htf4: pd.DataFrame,
                     label_horizon: int = 4, with_outcome: bool = True) -> dict:
    c = df["close"].to_numpy(dtype=float)
    atr = df["atr14"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    close_ms = df["close_ms"].to_numpy(dtype=np.int64)

    ret1 = np.full(len(c), np.nan)
    ret4 = np.full(len(c), np.nan)
    ret16 = np.full(len(c), np.nan)
    for k, arr in ((1, ret1), (4, ret4), (16, ret16)):
        arr[k:] = c[k:] / c[:-k] - 1.0

    r = pd.Series(np.concatenate([[0.0], np.diff(c) / c[:-1]]))
    vol16 = r.rolling(16, min_periods=16).std(ddof=0).shift(1).to_numpy()
    vol16 = np.where(np.isnan(vol16), 0.0, vol16)
    volz = _zscore_shifted(v)

    ema20d = (c - df["ema20"].to_numpy()) / np.maximum(atr, 1e-9)
    ema50d = (c - df["ema50"].to_numpy()) / np.maximum(atr, 1e-9)
    ema96d = (c - df["ema96"].to_numpy()) / np.maximum(atr, 1e-9)

    h1e20 = _merge_higher_tf(close_ms, htf1, "ema20")
    h1e96 = _merge_higher_tf(close_ms, htf1, "ema96")
    h4e20 = _merge_higher_tf(close_ms, htf4, "ema20")
    h4e96 = _merge_higher_tf(close_ms, htf4, "ema96")
    mtf1h = np.where(np.isnan(h1e20), 0.0, c / h1e20 - 1.0)
    mtf96h = np.where(np.isnan(h1e96), 0.0, c / h1e96 - 1.0)
    mtf4h20 = np.where(np.isnan(h4e20), 0.0, c / h4e20 - 1.0)
    mtf4h96 = np.where(np.isnan(h4e96), 0.0, c / h4e96 - 1.0)

    raw = {
        "score_long": df["score_long"].to_numpy(dtype=float),
        "score_short": df["score_short"].to_numpy(dtype=float),
        "atr_ratio": df["atr_ratio"].to_numpy(dtype=float),
        "vol_ratio": df["vol_ratio"].to_numpy(dtype=float),
        "clv": df["clv"].to_numpy(dtype=float),
        "ema20_dist": ema20d, "ema50_dist": ema50d, "ema96_dist": ema96d,
        "ret1": ret1, "ret4": ret4, "ret16": ret16,
        "vol16": vol16, "volz": volz, "qv_log": np.log1p(df["quote_volume"].to_numpy(dtype=float)),
        "mtf1h_ema20": mtf1h, "mtf1h_ema96": mtf96h,
        "mtf4h_ema20": mtf4h20, "mtf4h_ema96": mtf4h96,
    }
    raw["dir_diff"] = raw["score_long"] - raw["score_short"]
    feature_names = list(raw.keys())
    X = np.column_stack([_zscore_shifted(np.nan_to_num(raw[k], nan=0.0))
                         for k in feature_names]).astype(float)

    labels = {
        "direction": direction_label(close_ms, c, label_horizon),
    }
    if with_outcome:
        labels["outcome"] = outcome_label(df, H=label_horizon)

    return {"X": X, "close_ms": close_ms, "labels": labels,
            "feature_names": feature_names, "raw": raw}


def build_features(use_cache: bool = True, label_horizon: int = 4,
                   with_outcome: bool = True) -> dict:
    frames = data.load_all_features(use_cache=use_cache)
    htf1 = data.load_higher_tf("1h")
    htf4 = data.load_higher_tf("4h")
    out = {}
    for s in specs.SYMBOLS:
        out[s] = _symbol_features(frames[s], htf1[s], htf4[s],
                                  label_horizon=label_horizon, with_outcome=with_outcome)
    return out


def rebuild_symbol_features(symbol: str, mutated_15m_df: pd.DataFrame,
                            label_horizon: int = 4) -> dict:
    feat = data.compute_raw_features(mutated_15m_df)
    htf1 = data.load_higher_tf("1h")[symbol]
    htf4 = data.load_higher_tf("4h")[symbol]
    return _symbol_features(feat, htf1, htf4, label_horizon=label_horizon, with_outcome=True)


if __name__ == "__main__":
    import json
    feats = build_features()
    out = {}
    for s in specs.SYMBOLS:
        d = feats[s]["labels"]["direction"]
        o = feats[s]["labels"]["outcome"]
        out[s] = {
            "rows": int(len(feats[s]["X"])),
            "features": len(feats[s]["feature_names"]),
            "direction": {"valid": int(d["valid"].sum()), "pos_rate": float(d["y"][d["valid"]].mean())},
            "outcome": {"valid": int(o["valid"].sum()), "pos_rate": float(o["y"][o["valid"]].mean()) if o["valid"].any() else 0.0},
        }
    print(json.dumps(out, indent=2))
