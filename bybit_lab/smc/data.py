"""Bybit governed OHLCV loading, invariant checks, and cached causal features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import specs

VALID_TFS = ("15m", "30m", "1h", "4h")
TF_MS = {"15m": specs.BAR_MS, "30m": 30 * 60 * 1000, "1h": specs.HOUR_MS, "4h": specs.FOUR_HOUR_MS}


def parquet_path(symbol: str, tf: str = "15m") -> Path:
    return specs.BYBIT_DATA_ROOT / symbol / tf / f"{symbol}_{tf}.parquet"


def load_bars(symbol: str, tf: str = "15m", validate: bool = True) -> pd.DataFrame:
    """Load one Bybit symbol/timeframe, left-open UTC timestamps in ms.

    Returns columns: timestamp, datetime, open, high, low, close, volume,
    quote_volume, open_time (UTC), close_time (UTC), close_ms.
    """
    if tf not in TF_MS:
        raise ValueError(f"unsupported tf: {tf}")
    df = pd.read_parquet(parquet_path(symbol, tf))
    df = df.sort_values("timestamp").reset_index(drop=True)
    if validate:
        validate_bars(df, symbol, tf)
    df["open_time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["close_ms"] = df["timestamp"].astype("int64") + TF_MS[tf]
    df["close_time"] = pd.to_datetime(df["close_ms"], unit="ms", utc=True)
    return df


def validate_bars(df: pd.DataFrame, symbol: str, tf: str) -> None:
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    if len(ts) == 0:
        raise ValueError(f"{symbol} {tf}: empty")
    if not np.all(np.diff(ts) > 0):
        raise ValueError(f"{symbol} {tf}: timestamps not strictly increasing")
    if len(np.unique(ts)) != len(ts):
        raise ValueError(f"{symbol} {tf}: duplicate timestamps")
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    if not (np.all(h >= np.maximum(o, c)) and np.all(l <= np.minimum(o, c)) and np.all(h >= l)):
        raise ValueError(f"{symbol} {tf}: OHLC envelope violation")
    if not (np.all(o > 0) and np.all(h > 0) and np.all(l > 0) and np.all(c > 0)):
        raise ValueError(f"{symbol} {tf}: non-positive price")
    if not (np.all(df["volume"].to_numpy(dtype=float) >= 0)
            and np.all(df["quote_volume"].to_numpy(dtype=float) >= 0)):
        raise ValueError(f"{symbol} {tf}: negative volume")
    # Grid alignment: allow real gaps (defects.json says 0 for Bybit), but report.
    diffs = np.diff(ts)
    if np.any(diffs % TF_MS[tf] != 0):
        raise ValueError(f"{symbol} {tf}: timestamps not aligned to {tf} grid")


def _ewm_recursive(x: np.ndarray, alpha: float, start: int = 0) -> np.ndarray:
    """Recursive EMA starting at first valid index (matches smc_core/live)."""
    out = np.full(len(x), np.nan, dtype=float)
    val = None
    for i in range(start, len(x)):
        v = x[i]
        if np.isnan(v):
            continue
        val = float(v) if val is None else alpha * float(v) + (1.0 - alpha) * val
        out[i] = val
    return out


def compute_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal SMC v5 features (vectorized, matches backtest/smc_core.py)."""
    n = len(df)
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)

    ema20 = _ewm_recursive(c, 2.0 / 21.0)
    ema50 = _ewm_recursive(c, 2.0 / 51.0)
    ema96 = _ewm_recursive(c, 2.0 / 97.0)

    tr = np.full(n, np.nan)
    if n > 1:
        tr[1:] = np.maximum.reduce([
            h[1:] - l[1:],
            np.abs(h[1:] - c[:-1]),
            np.abs(l[1:] - c[:-1]),
        ])
    atr14 = _ewm_recursive(tr, 1.0 / 14.0, start=1)
    atr50 = _ewm_recursive(tr, 1.0 / 50.0, start=1)

    vol_sma20 = pd.Series(v).rolling(20, min_periods=20).mean().to_numpy()
    vol_ratio = v / (vol_sma20 + 1e-9)
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-9)
    clv = ((c - l) - (h - c)) / rng
    is_bull = c > o
    is_bear = c < o
    atr_ratio = atr14 / (atr50 + 1e-9)

    score_long = (
        30.0 * ((c > ema20) & (ema20 > ema50) & (c > ema96))
        + 25.0 * ((vol_ratio > 1.30) & is_bull & (body > 0.30 * rng))
        + 15.0 * (clv > 0.35)
        + 15.0 * ((atr_ratio >= 0.45) & (atr_ratio <= 2.00))
        + 15.0 * (is_bull & (np.abs(l - ema20) / (atr14 + 1e-9) < 0.50))
    )
    score_short = (
        30.0 * ((c < ema20) & (ema20 < ema50) & (c < ema96))
        + 25.0 * ((vol_ratio > 1.30) & is_bear & (body > 0.30 * rng))
        + 15.0 * (clv < -0.35)
        + 15.0 * ((atr_ratio >= 0.45) & (atr_ratio <= 2.00))
        + 15.0 * (is_bear & (np.abs(h - ema20) / (atr14 + 1e-9) < 0.50))
    )

    bull_ev = score_long / 10.0
    bear_ev = score_short / 10.0
    S = (bull_ev + 1.0) + (bear_ev + 1.0) + 2.0
    u = 3.0 / S
    b_bull = bull_ev / S
    b_bear = bear_ev / S
    tot = bull_ev + bear_ev
    C = np.where(tot > 1e-6, 2.0 * np.minimum(bull_ev, bear_ev) / np.maximum(tot, 1e-9), 0.0)
    ready = np.arange(n) >= 55

    out = pd.DataFrame({
        "timestamp": df["timestamp"].to_numpy(dtype=np.int64),
        "close_ms": (df["timestamp"].to_numpy(dtype=np.int64) + specs.BAR_MS),
        "open": o, "high": h, "low": l, "close": c, "volume": v,
        "quote_volume": df["quote_volume"].to_numpy(dtype=float),
        "ema20": ema20, "ema50": ema50, "ema96": ema96,
        "atr14": atr14, "atr50": atr50, "vol_sma20": vol_sma20,
        "vol_ratio": vol_ratio, "clv": clv, "atr_ratio": atr_ratio,
        "score_long": score_long, "score_short": score_short,
        "u": u, "b_bull": b_bull, "b_bear": b_bear, "C": C,
        "ready": ready,
    })
    return out


def load_features(symbol: str, tf: str = "15m", use_cache: bool = True) -> pd.DataFrame:
    """Load cached causal features for a symbol (15m by default)."""
    if tf != "15m":
        raise ValueError("compute_raw_features is defined for 15m SMC bars")
    specs.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = specs.CACHE_DIR / f"features_{symbol}_15m_v1.parquet"
    if use_cache and cache.exists() and cache.stat().st_mtime > parquet_path(symbol, "15m").stat().st_mtime:
        return pd.read_parquet(cache)
    df = load_bars(symbol, "15m")
    feat = compute_raw_features(df)
    feat["datetime"] = df["close_time"].to_numpy()
    feat.to_parquet(cache, index=False)
    return feat


def load_all_features(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    return {s: load_features(s, "15m", use_cache) for s in specs.SYMBOLS}


def load_higher_tf(tf: str = "1h") -> dict[str, pd.DataFrame]:
    """Load 1h/4h bars with causal close_ms used for backward merge_asof."""
    out = {}
    for s in specs.SYMBOLS:
        df = load_bars(s, tf)
        df["ema20"] = _ewm_recursive(df["close"].to_numpy(dtype=float), 2.0 / 21.0)
        df["ema50"] = _ewm_recursive(df["close"].to_numpy(dtype=float), 2.0 / 51.0)
        df["ema96"] = _ewm_recursive(df["close"].to_numpy(dtype=float), 2.0 / 97.0)
        out[s] = df
    return out


def sanity_report() -> dict:
    report = {"data_root": str(specs.BYBIT_DATA_ROOT), "symbols": {}}
    for s in specs.SYMBOLS:
        df = load_bars(s, "15m")
        report["symbols"][s] = {
            "rows": int(len(df)),
            "start_utc": str(df["open_time"].iloc[0]),
            "end_close_utc": str(df["close_time"].iloc[-1]),
            "missing_grid_bars": int(((df["timestamp"].diff().dropna() != specs.BAR_MS)).sum()),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(sanity_report(), indent=2))
