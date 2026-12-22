"""Bounded, strictly causal factor grid inspired by AlphaGPT's formula operators.

AlphaGPT represents a factor as a token sequence of base features and 12 stack
operators (ADD, SUB, MUL, DIV, NEG, ABS, SIGN, GATE, JUMP, DECAY, DELAY1, MAX3)
executed by a StackVM and scored by a backtest. It trains a Transformer with RL
to generate formula tokens. This experiment does not train that Transformer:
it evaluates a small, fixed, auditable grid over Bybit 15m bars.

All features use bars <= t. In particular, unlike AlphaGPT's reference code,
normalisation/JUMP statistics are rolling causal statistics (not global per-series
median/mean) and lags never wrap (no torch.roll boundary contamination).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12
BAR_MS = 900_000
DAY_MS = 86_400_000
HORIZONS = (1, 2, 4, 8)
PRIMARY_HORIZON = 4


def rolling_z(s: pd.Series, window: int = 96) -> pd.Series:
    minp = max(10, window // 2)
    mu = s.rolling(window, min_periods=minp).mean()
    sd = s.rolling(window, min_periods=minp).std()
    return (s - mu) / (sd + EPS)


def op_gate(cond: pd.Series, x: pd.Series, y: pd.Series) -> pd.Series:
    return x.where(cond > 0, y)


def op_decay(x: pd.Series) -> pd.Series:
    return x + 0.8 * x.shift(1) + 0.6 * x.shift(2)


def op_max3(x: pd.Series) -> pd.Series:
    return pd.concat([x, x.shift(1), x.shift(2)], axis=1).max(axis=1)


def op_jump_causal(x: pd.Series, window: int = 96) -> pd.Series:
    z = rolling_z(x, window)
    return (z - 3.0).clip(lower=0.0)


def _bos(high: pd.Series, low: pd.Series, close: pd.Series,
         atr: pd.Series, window: int) -> pd.Series:
    ph = high.rolling(window, min_periods=window).max().shift(1)
    pl = low.rolling(window, min_periods=window).min().shift(1)
    up = (close - ph) / (atr + EPS)
    down = (close - pl) / (atr + EPS)
    return up.where(close > ph, down.where(close < pl, 0.0))


def compute_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Return (factor matrix indexed like df, catalog rows)."""
    o = df["open"].astype(float).reset_index(drop=True)
    h = df["high"].astype(float).reset_index(drop=True)
    l = df["low"].astype(float).reset_index(drop=True)
    c = df["close"].astype(float).reset_index(drop=True)
    v = df["volume"].astype(float).reset_index(drop=True)
    ts = df["timestamp"].to_numpy(dtype=np.int64)

    ret1 = np.log(c / c.shift(1))
    ret4 = np.log(c / c.shift(4))
    ret8 = np.log(c / c.shift(8))
    ret16 = np.log(c / c.shift(16))
    ret32 = np.log(c / c.shift(32))

    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    ema96 = c.ewm(span=96, adjust=False, min_periods=96).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr50 = tr.rolling(50, min_periods=50).mean()
    atr_ratio = atr14 / (atr50 + EPS) - 1.0
    atr_pct = atr14 / (c + EPS)

    delta = c.diff()
    avg_gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    avg_loss = (-delta).clip(lower=0.0).rolling(14, min_periods=14).mean()
    rs = (avg_gain + EPS) / (avg_loss + EPS)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi_c = (rsi - 50.0) / 50.0

    rng = h - l + EPS
    clv = 2.0 * (c - l) / rng - 1.0
    close_pos = (c - l) / rng - 0.5
    pressure = np.tanh(3.0 * (c - o) / rng)
    hl_range = (h - l) / (c + EPS)

    vol_sma20 = v.rolling(20, min_periods=20).mean()
    vol_ratio = v / (vol_sma20 + EPS) - 1.0
    vol_chg = v / (v.shift(1) + EPS) - 1.0
    fomo = (vol_chg - vol_chg.shift(1)).clip(-5.0, 5.0)
    vol_z = rolling_z(np.log1p(v), 96)
    vol_cluster = (ret1.rolling(20, min_periods=20).std()
                   / (ret1.rolling(96, min_periods=48).std() + EPS))

    dev20 = c / (c.rolling(20, min_periods=20).mean() + EPS) - 1.0
    typical = (h + l + c) / 3.0
    vwap20 = ((typical * v).rolling(20, min_periods=20).sum()
              / (v.rolling(20, min_periods=20).sum() + EPS))
    vwap_dev = c / (vwap20 + EPS) - 1.0

    bos20 = _bos(h, l, c, atr14, 20)
    bos50 = _bos(h, l, c, atr14, 50)
    fvg = (np.maximum(l - h.shift(2), 0.0)
           + np.minimum(h - l.shift(2), 0.0)) / (atr14 + EPS)
    liq_high = h.rolling(20, min_periods=20).max().shift(1)
    liq_low = l.rolling(20, min_periods=20).min().shift(1)
    bull_sweep = ((l < liq_low) & (c > liq_low)).astype(float) * (c - liq_low) / (atr14 + EPS)
    bear_sweep = ((h > liq_high) & (c < liq_high)).astype(float) * (liq_high - c) / (atr14 + EPS)
    sweep = bull_sweep - bear_sweep
    range_pos20 = ((c - l.rolling(20, min_periods=20).min())
                   / (h.rolling(20, min_periods=20).max()
                      - l.rolling(20, min_periods=20).min() + EPS) - 0.5)
    wick_imb = ((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / (atr14 + EPS)

    slot = ((ts % DAY_MS) // BAR_MS).astype(np.int64)
    intraday_slot = ret1.groupby(slot).transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).mean()
    )
    hour = ((ts % DAY_MS) // 3_600_000).astype(float)
    hour_sin = pd.Series(np.sin(2 * np.pi * hour / 24.0), index=ret1.index)
    hour_cos = pd.Series(np.cos(2 * np.pi * hour / 24.0), index=ret1.index)

    rsi_rev = -rsi_c
    jump_ret1 = op_jump_causal(ret1, 96)
    decay_ret1 = op_decay(ret1)
    max3_ret1 = op_max3(ret1)
    max3_clv = op_max3(clv)
    decay_rsi = op_decay(rsi_c)

    factors: dict[str, pd.Series] = {}
    catalog: list[dict] = []

    def add(name: str, category: str, formula: str, ops: str,
            series: pd.Series, description: str) -> None:
        factors[name] = series
        catalog.append({
            "factor": name, "category": category, "formula": formula,
            "alpha_gpt_ops": ops, "description": description,
            "strictly_causal": True,
        })

    # Momentum / reversal
    add("ret1", "momentum_reversal", "log(close_t / close_{t-1})", "feature", ret1, "1-bar log return")
    add("ret4", "momentum_reversal", "log(close_t / close_{t-4})", "feature", ret4, "4-bar log return")
    add("ret8", "momentum_reversal", "log(close_t / close_{t-8})", "feature", ret8, "8-bar log return")
    add("ret16", "momentum_reversal", "log(close_t / close_{t-16})", "feature", ret16, "16-bar log return")
    add("ret32", "momentum_reversal", "log(close_t / close_{t-32})", "feature", ret32, "32-bar log return")
    add("neg_ret1", "momentum_reversal", "NEG(ret1)", "NEG", -ret1, "1-bar reversal")
    add("decay_ret1", "momentum_reversal", "DECAY(ret1)=ret1+0.8*ret1[-1]+0.6*ret1[-2]", "DECAY", decay_ret1, "AlphaGPT decayed return")
    add("delay1_ret1", "momentum_reversal", "DELAY1(ret1)", "DELAY1", ret1.shift(1), "Delayed 1-bar return")
    add("max3_ret1", "momentum_reversal", "MAX3(ret1)", "MAX3", max3_ret1, "Max of last 3 returns")
    add("mom_accel", "momentum_reversal", "SUB(ret4, ret16)", "SUB", ret4 - ret16, "Short minus medium momentum")
    add("reversal_flag", "momentum_reversal", "1[sign(ret4)*sign(ret4[-1])<0]", "feature", (ret4 * ret4.shift(1) < 0).astype(float), "AlphaGPT momentum-reversal flag")
    add("ret1_atr", "momentum_reversal", "DIV(ret1, atr14/close)", "DIV", ret1 / (atr_pct + EPS), "ATR-normalised 1-bar return")

    # Technicals
    add("ema_gap_20_50", "technical", "ema20/ema50-1", "feature", ema20 / (ema50 + EPS) - 1.0, "EMA20-EMA50 spread")
    add("ema_gap_50_96", "technical", "ema50/ema96-1", "feature", ema50 / (ema96 + EPS) - 1.0, "EMA50-EMA96 spread")
    add("price_vs_ema20", "technical", "close/ema20-1", "feature", c / (ema20 + EPS) - 1.0, "Price deviation from EMA20")
    add("macd_hist_norm", "technical", "(MACD-signal)/atr14", "feature", (macd - macd_sig) / (atr14 + EPS), "ATR-normalised MACD histogram")
    add("rsi14_centered", "technical", "(RSI14-50)/50", "feature", rsi_c, "Centered RSI14")
    add("rsi14_reversal", "technical", "NEG(rsi14_centered)", "NEG", rsi_rev, "RSI reversal")
    add("clv", "technical", "2*(close-low)/(high-low)-1", "feature", clv, "Close location value")
    add("close_pos", "technical", "(close-low)/(high-low)-0.5", "feature", close_pos, "Centered close position in bar range")
    add("pressure", "technical", "tanh(3*(close-open)/(high-low))", "feature", pressure, "AlphaGPT buy/sell pressure proxy")
    add("dev20", "technical", "close/ma20-1", "feature", dev20, "AlphaGPT deviation from 20-bar mean")

    # Volatility / ATR
    add("atr_ratio", "volatility_atr", "atr14/atr50-1", "feature", atr_ratio, "Short vs long ATR")
    add("atr_pct", "volatility_atr", "atr14/close", "feature", atr_pct, "ATR as fraction of price")
    add("abs_ret1", "volatility_atr", "ABS(ret1)", "ABS", ret1.abs(), "Absolute return (volatility proxy)")
    add("vol_cluster", "volatility_atr", "std(ret1,20)/std(ret1,96)", "feature", vol_cluster, "AlphaGPT volatility clustering")
    add("hl_range_z", "volatility_atr", "rolling_z((high-low)/close,96)", "feature", rolling_z(hl_range, 96), "High-low range z-score")
    add("jump_ret1", "volatility_atr", "JUMP_causal(ret1)=relu(rolling_z(ret1,96)-3)", "JUMP", jump_ret1, "Causal extreme-return jump")
    add("vol_of_vol", "volatility_atr", "SUB(atr_ratio, DELAY4(atr_ratio))", "SUB", atr_ratio - atr_ratio.shift(4), "ATR-ratio change")

    # Volume / liquidity
    add("vol_ratio", "volume_liquidity", "volume/vol_sma20-1", "feature", vol_ratio, "Relative volume")
    add("vol_z", "volume_liquidity", "rolling_z(log1p(volume),96)", "feature", vol_z, "Log-volume z-score")
    add("fomo", "volume_liquidity", "volume_chg_t - volume_chg_{t-1}", "feature", fomo, "AlphaGPT volume acceleration")
    add("vol_trend", "volume_liquidity", "volume_t/volume_{t-1}-1", "feature", vol_chg, "AlphaGPT volume trend")
    add("pressure_vol", "volume_liquidity", "MUL(pressure, ADD(1, vol_ratio))", "MUL,ADD", pressure * (1.0 + vol_ratio), "Volume-confirmed pressure")
    add("clv_vol", "volume_liquidity", "MUL(clv, ADD(1, vol_ratio))", "MUL,ADD", clv * (1.0 + vol_ratio), "Volume-confirmed CLV")
    add("ret1_vol", "volume_liquidity", "MUL(ret1, ADD(1, vol_ratio))", "MUL,ADD", ret1 * (1.0 + vol_ratio), "Volume-confirmed return")
    add("delay1_vol_ratio", "volume_liquidity", "DELAY1(vol_ratio)", "DELAY1", vol_ratio.shift(1), "Delayed relative volume")

    # SMC-structure proxies
    add("bos20", "smc_proxy", "close vs prior 20-bar high/low / atr14", "feature", bos20, "Break-of-structure proxy (20 bars)")
    add("bos50", "smc_proxy", "close vs prior 50-bar high/low / atr14", "feature", bos50, "Break-of-structure proxy (50 bars)")
    add("fvg", "smc_proxy", "(bullish gap + bearish gap)/atr14, 3-bar", "feature", fvg, "Fair-value-gap proxy")
    add("sweep", "smc_proxy", "liquidity sweep beyond prior 20-bar high/low / atr14", "feature", sweep, "Liquidity sweep/rejection proxy")
    add("range_pos20", "smc_proxy", "(close-min20)/(max20-min20)-0.5", "feature", range_pos20, "Position in 20-bar range")
    add("wick_imb", "smc_proxy", "((min(o,c)-low)-(high-max(o,c)))/atr14", "feature", wick_imb, "Intrabar wick imbalance")
    add("vwap_dev", "smc_proxy", "close/vwap20-1", "feature", vwap_dev, "Deviation from 20-bar VWAP")
    add("bos20_vol", "smc_proxy", "MUL(bos20, ADD(1, vol_ratio))", "MUL,ADD", bos20 * (1.0 + vol_ratio), "Volume-confirmed BOS")
    add("fvg_vol", "smc_proxy", "MUL(fvg, ADD(1, vol_ratio))", "MUL,ADD", fvg * (1.0 + vol_ratio), "Volume-confirmed FVG")
    add("sweep_vol", "smc_proxy", "MUL(sweep, ADD(1, vol_ratio))", "MUL,ADD", sweep * (1.0 + vol_ratio), "Volume-confirmed sweep")

    # Intraday seasonality
    add("intraday_slot", "intraday_seasonality", "mean(ret1 at same 15m slot over prior 7 days)", "feature", intraday_slot, "Causal intraday slot seasonality")
    add("hour_sin", "intraday_seasonality", "sin(2*pi*hour/24)", "feature", hour_sin, "Intraday hour sine")
    add("hour_cos", "intraday_seasonality", "cos(2*pi*hour/24)", "feature", hour_cos, "Intraday hour cosine")

    # AlphaGPT gate / combination operators
    add("gate_ret1_vol", "operator_combo", "GATE(vol_ratio, ret1, NEG(ret1))", "GATE,NEG", op_gate(vol_ratio, ret1, -ret1), "Volume-gated return")
    add("gate_ret4_trend", "operator_combo", "GATE(ema_gap_20_50, ret4, NEG(ret4))", "GATE,NEG", op_gate(ema20 - ema50, ret4, -ret4), "Trend-gated 4-bar momentum")
    add("gate_clv_vol", "operator_combo", "GATE(vol_ratio, clv, NEG(clv))", "GATE,NEG", op_gate(vol_ratio, clv, -clv), "Volume-gated CLV")
    add("gate_bos_vol", "operator_combo", "GATE(vol_ratio, bos20, NEG(bos20))", "GATE,NEG", op_gate(vol_ratio, bos20, -bos20), "Volume-gated BOS")
    add("gate_fvg_vol", "operator_combo", "GATE(vol_ratio, fvg, NEG(fvg))", "GATE,NEG", op_gate(vol_ratio, fvg, -fvg), "Volume-gated FVG")
    add("gate_rsi_trend", "operator_combo", "GATE(ema_gap_20_50, rsi14_reversal, rsi14_centered)", "GATE", op_gate(ema20 - ema50, rsi_rev, rsi_c), "Trend-gated RSI")
    add("decay_rsi", "operator_combo", "DECAY(rsi14_centered)", "DECAY", decay_rsi, "Decayed RSI")
    add("max3_clv", "operator_combo", "MAX3(clv)", "MAX3", max3_clv, "Max of last 3 CLV values")
    add("add_ret4_ema", "operator_combo", "ADD(ret4, ema_gap_20_50)", "ADD", ret4 + (ema20 / (ema50 + EPS) - 1.0), "Return plus trend")
    add("sub_ret4_volcluster", "operator_combo", "SUB(ret4, vol_cluster)", "SUB", ret4 - vol_cluster, "Return minus volatility clustering")
    add("mul_ret1_clv", "operator_combo", "MUL(ret1, clv)", "MUL", ret1 * clv, "Return times CLV")
    add("sign_ret1", "operator_combo", "SIGN(ret1)", "SIGN", pd.Series(np.sign(ret1), index=ret1.index), "Sign of 1-bar return")

    matrix = pd.DataFrame(factors)
    # Replace infinities with NaN; caller drops warmup rows.
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    return matrix, catalog
