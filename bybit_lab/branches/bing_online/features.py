"""Branch 丙 (bing_online): causal online-feature matrix + forward-return labels.

Every feature is computed from bars <= t only. No global scaler: z-scores use a
shifted expanding mean/std (z_t uses bars < t only). Labels are the sign of the
forward return over horizon H; a label at bar j matures at outcome_close_ms[j+H],
which is exactly the time the outcome bar has fully closed.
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


def _symbol_features(df: pd.DataFrame, htf1: pd.DataFrame, htf4: pd.DataFrame) -> dict:
    """Build one symbol's online feature matrix + labels from a raw-features frame.

    `df` is the output of data.compute_raw_features (or load_features) for one symbol;
    `htf1`/`htf4` are that symbol's 1h/4h bars (with ema20/50/96 columns).
    """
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

    labels = {}
    for H in (1, 4):
        y = np.zeros(len(c), dtype=int)
        fwd = np.full(len(c), np.nan)
        fwd[:len(c) - H] = c[H:] / c[:-H] - 1.0
        valid = ~np.isnan(fwd)
        y[valid] = (fwd[valid] > 0).astype(int)
        labels[H] = {"y": y, "valid": valid, "outcome_idx": np.arange(len(c)) + H}

    return {"X": X, "close_ms": close_ms, "labels": labels,
            "feature_names": feature_names, "raw": raw}


def build_features(use_cache: bool = True) -> dict:
    """Return {symbol: {X, close_ms, labels}} with H1/H4 labels precomputed."""
    frames = data.load_all_features(use_cache=use_cache)
    htf1 = data.load_higher_tf("1h")
    htf4 = data.load_higher_tf("4h")
    out = {}
    for s in specs.SYMBOLS:
        out[s] = _symbol_features(frames[s], htf1[s], htf4[s])
    return out


def rebuild_symbol_features(symbol: str, mutated_15m_df: pd.DataFrame) -> dict:
    """Recompute one symbol's features from a (possibly mutated) 15m bar frame.

    Uses the *real* (unmutated) 1h/4h bars, which is the correct causal dependency:
    higher-tf context at bar t only reads higher-tf closes <= t, unaffected by
    mutating 15m bars after the probe.
    """
    feat = data.compute_raw_features(mutated_15m_df)
    htf1 = data.load_higher_tf("1h")[symbol]
    htf4 = data.load_higher_tf("4h")[symbol]
    return _symbol_features(feat, htf1, htf4)


if __name__ == "__main__":
    import json
    feats = build_features()
    s = specs.SYMBOLS[0]
    print(json.dumps({
        "symbol": s, "n_rows": int(len(feats[s]["X"])),
        "n_features": int(feats[s]["X"].shape[1]),
        "feature_names": feats[s]["feature_names"],
        "nan_rows": int(np.isnan(feats[s]["X"]).sum()),
    }, indent=2))
