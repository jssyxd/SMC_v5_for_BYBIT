"""Causal 15m feature set for the 戊 (if-line E) E2E ML decision model.

Every feature at decision bar t uses only bars with close_ms <= t (left-open timestamps,
close_ms = timestamp + TF_MS).  Higher-timeframe context is merged with a backward
`merge_asof` on close_ms so the 1h/4h bar that contributes is the last one that closed
at or before t.

No historical L2 orderbook / funding / trade-tick data exists in the Bybit lake, so all
"盘口"/orderflow features are *bar proxies*: CLV, CLV*volume signed-flow z-score, taker
buy/sell imbalance proxy, volume/quote-volume z-score.  This is stated in REPORT.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smc import data as smc_data
from smc import specs

BAR_MS = specs.BAR_MS
HORIZONS = (1, 4)

# Feature columns used by the model (numeric).  Symbol dummies are added at assembly.
FEATURE_COLS = [
    # returns / momentum (scale-free)
    "ret_1", "ret_2", "ret_4", "ret_8", "ret_16", "ret_32",
    "mom_24", "mom_96", "mom_384",
    # volatility / range / structure
    "rvol_20", "rvol_50", "range_pct", "body_pct", "upper_wick", "lower_wick",
    # volume / orderflow proxies
    "vol_ratio", "vol_z", "qv_z", "vol_chg", "qv_vol_ratio",
    "clv", "clv_ma", "signed_flow_z", "taker_imb", "taker_imb_ma",
    # SMC v5 causal context (from smc.data.compute_raw_features)
    "ema20", "ema50", "ema96", "atr14", "atr50", "atr_ratio",
    "score_long", "score_short", "u", "C", "b_bull", "b_bear",
    "dist_ema20", "dist_ema96", "ema20_50_gap",
    # 1h context (backward merge_asof, suffix _h1)
    "ema20_h1", "ema50_h1", "ema96_h1", "atr14_h1", "ret_1_h1", "ret_4_h1",
    "dist_ema20_h1", "dist_ema96_h1",
    # 4h context (suffix _h4)
    "ema20_h4", "ema50_h4", "ema96_h4", "atr14_h4", "ret_1_h4", "ret_4_h4",
    "dist_ema20_h4", "dist_ema96_h4",
    # cross-asset regime
    "mkt_ret_4", "mkt_ret_16", "btc_ret_4", "btc_ret_16",
]

SYMBOL_DUMMY_COLS = ["sym_BTCUSDT", "sym_ETHUSDT", "sym_SOLUSDT", "sym_BNBUSDT"]

LABEL_H = 4  # primary label horizon in 15m bars (1 hour)


def _ewm(x: pd.Series, alpha: float) -> pd.Series:
    return x.ewm(alpha=alpha, adjust=False).mean()


def _htf_context(symbol: str, tf: str) -> pd.DataFrame:
    """Causal higher-tf context (EMA/ATR/returns) with close_ms for backward merge_asof."""
    b = smc_data.load_bars(symbol, tf)
    ms = smc_data.TF_MS[tf]
    out = pd.DataFrame({"close_ms": b["timestamp"].to_numpy(dtype=np.int64) + ms,
                        "close": b["close"].to_numpy(dtype=float)})
    c = out["close"]
    for p in (20, 50, 96):
        out[f"ema{p}"] = _ewm(c, 2.0 / (p + 1)).to_numpy()
    h = b["high"].to_numpy(dtype=float)
    l = b["low"].to_numpy(dtype=float)
    cprev = c.shift(1)
    tr = pd.concat([pd.Series(h - l), (pd.Series(h) - cprev).abs(), (pd.Series(l) - cprev).abs()],
                   axis=1).max(axis=1)
    out["atr14"] = _ewm(tr, 1.0 / 14.0).to_numpy()
    out["ret_1"] = c.pct_change(1).to_numpy()
    out["ret_4"] = c.pct_change(4).to_numpy()
    atr = out["atr14"].to_numpy(dtype=float)
    for p in (20, 96):
        out[f"dist_ema{p}"] = (c - out[f"ema{p}"]) / (pd.Series(atr) + 1e-9)
    return out


def build_symbol_features(symbol: str) -> pd.DataFrame:
    raw = smc_data.load_bars(symbol, "15m")
    f = smc_data.load_features(symbol, "15m")  # SMC causal features (ema/atr/clv/vol_ratio/u/C/...)

    df = raw[["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]].copy()
    df["close_ms"] = df["timestamp"].to_numpy(dtype=np.int64) + BAR_MS
    c = df["close"]; o = df["open"]; h = df["high"]; l = df["low"]
    v = df["volume"]; qv = df["quote_volume"]

    for k in (1, 2, 3, 4, 8, 16, 32):
        df[f"ret_{k}"] = c.pct_change(k)
    for k in (24, 96, 384):
        df[f"mom_{k}"] = c / c.shift(k) - 1.0

    r1 = df["ret_1"]
    df["rvol_20"] = r1.rolling(20).std()
    df["rvol_50"] = r1.rolling(50).std()

    df["range_pct"] = (h - l) / c
    df["body_pct"] = (c - o).abs() / c
    df["upper_wick"] = (h - np.maximum(o, c)) / c
    df["lower_wick"] = (np.minimum(o, c) - l) / c

    vma20 = v.rolling(20).mean(); vstd20 = v.rolling(20).std()
    qma20 = qv.rolling(20).mean(); qstd20 = qv.rolling(20).std()
    df["vol_ratio"] = f["vol_ratio"].to_numpy()
    df["vol_z"] = (v - vma20) / (vstd20 + 1e-9)
    df["qv_z"] = (qv - qma20) / (qstd20 + 1e-9)
    df["vol_chg"] = v.pct_change(4)
    avg_px = qv / (v + 1e-9)
    df["qv_vol_ratio"] = avg_px / (avg_px.rolling(20).mean() + 1e-9)

    clv = f["clv"].to_numpy(dtype=float)
    rng = np.maximum(h.to_numpy() - l.to_numpy(), 1e-9)
    df["clv"] = clv
    df["clv_ma"] = pd.Series(clv).rolling(20).mean()
    signed_flow = clv * v.to_numpy()
    sf_ma = pd.Series(signed_flow).rolling(20).mean(); sf_std = pd.Series(signed_flow).rolling(20).std()
    df["signed_flow_z"] = (signed_flow - sf_ma) / (sf_std + 1e-9)
    buy = v * (c.to_numpy() - l.to_numpy()) / rng
    sell = v * (h.to_numpy() - c.to_numpy()) / rng
    imb = (buy - sell) / (buy + sell + 1e-9)
    df["taker_imb"] = imb
    df["taker_imb_ma"] = pd.Series(imb).rolling(20).mean()

    df["ema20"] = f["ema20"].to_numpy(); df["ema50"] = f["ema50"].to_numpy()
    df["ema96"] = f["ema96"].to_numpy()
    df["atr14"] = f["atr14"].to_numpy(); df["atr50"] = f["atr50"].to_numpy()
    df["atr_ratio"] = f["atr_ratio"].to_numpy()
    df["score_long"] = f["score_long"].to_numpy(); df["score_short"] = f["score_short"].to_numpy()
    df["u"] = f["u"].to_numpy(); df["C"] = f["C"].to_numpy()
    df["b_bull"] = f["b_bull"].to_numpy(); df["b_bear"] = f["b_bear"].to_numpy()
    atr14 = f["atr14"].to_numpy(dtype=float)
    df["dist_ema20"] = (c.to_numpy() - f["ema20"].to_numpy()) / (atr14 + 1e-9)
    df["dist_ema96"] = (c.to_numpy() - f["ema96"].to_numpy()) / (atr14 + 1e-9)
    df["ema20_50_gap"] = (f["ema20"].to_numpy() - f["ema50"].to_numpy()) / (atr14 + 1e-9)

    # ---- higher-tf context (backward merge_asof: close_ms <= t) ----
    df = df.sort_values("close_ms")
    for tf, prefix in (("1h", "h1"), ("4h", "h4")):
        ctx = _htf_context(symbol, tf)
        ctx = ctx.sort_values("close_ms")
        keep = [cc for cc in ctx.columns if cc != "close_ms"]
        df = pd.merge_asof(df, ctx[["close_ms"] + keep], on="close_ms", direction="backward",
                           suffixes=("", f"_{prefix}"))

    # ---- forward labels (causal: label uses bars t+1..t+H, used only in training) ----
    for k in HORIZONS:
        df[f"fwd_ret_{k}"] = c.shift(-k) / c - 1.0
        df[f"y_{k}"] = np.sign(df[f"fwd_ret_{k}"].to_numpy())
        df[f"label_close_ms_{k}"] = df["timestamp"].shift(-k).to_numpy(dtype=np.float64) + BAR_MS

    df["symbol"] = symbol
    df = df.reset_index(drop=True)
    return df


def add_cross_asset(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Add equal-weight market returns and BTC returns (cross-asset regime) to each frame."""
    ret4 = pd.DataFrame({s: frames[s]["ret_4"] for s in specs.SYMBOLS})
    ret16 = pd.DataFrame({s: frames[s]["ret_16"] for s in specs.SYMBOLS})
    mkt4 = ret4.mean(axis=1)
    mkt16 = ret16.mean(axis=1)
    btc4 = frames["BTCUSDT"]["ret_4"]
    btc16 = frames["BTCUSDT"]["ret_16"]
    for s in specs.SYMBOLS:
        f = frames[s]
        # market = mean of the OTHER three symbols (avoids self-correlation)
        others = [x for x in specs.SYMBOLS if x != s]
        f["mkt_ret_4"] = ret4[others].mean(axis=1).to_numpy()
        f["mkt_ret_16"] = ret16[others].mean(axis=1).to_numpy()
        f["btc_ret_4"] = btc4.to_numpy()
        f["btc_ret_16"] = btc16.to_numpy()
        # alignment guard (all symbols share the 15m grid)
        assert np.array_equal(frames["BTCUSDT"]["close_ms"].to_numpy(dtype=np.int64),
                              f["close_ms"].to_numpy(dtype=np.int64)), f"{s}: grid mismatch"
    return frames


def build_feature_store(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    frames = {s: build_symbol_features(s) for s in specs.SYMBOLS}
    frames = add_cross_asset(frames)
    # cast feature columns to float32 to bound memory
    for s in frames:
        cols = [cc for cc in FEATURE_COLS if cc in frames[s].columns]
        frames[s][cols] = frames[s][cols].astype(np.float32)
        for d in SYMBOL_DUMMY_COLS:
            frames[s][d] = np.float32(1.0 if d == f"sym_{s}" else 0.0)
    return frames


def assemble_training_matrix(frames, symbols, index_mask) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate feature rows (symbols in order) for the given boolean mask per symbol."""
    Xs, ys = [], []
    for s in symbols:
        f = frames[s]
        m = index_mask[s]
        sub = f.loc[m, FEATURE_COLS + SYMBOL_DUMMY_COLS]
        Xs.append(sub.to_numpy(dtype=np.float32))
        ys.append(f.loc[m, f"y_{LABEL_H}"].to_numpy(dtype=np.float32))
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    return X, y
