"""P1 alpha candidate validation for the Bybit SMC meta-label.

Pre-registered candidate feature builders plus a strictly validation-window
evaluation against the triple-barrier ``net_R`` label from
``port_strategy._simulate_outcome``.

Data contract
  * 15m OHLCV from the governed Bybit lake
    ``.../bybit_perpetuals/{SYM}/15m/{SYM}_15m.parquet`` (4 symbols).
  * Funding from ``.../funding_rate_bybit/{SYM}/{SYM}_funding_rate.parquet``.
  * No cryptohftdata derived files are present, so the orderflow and
    liquidation hypotheses (H12/H13) are recorded but marked ``not_evaluated``.

Causal contract
  * A feature at bar ``t`` uses only data available at or before ``t``'s close.
  * The label for a validation sample must mature before the sealed holdout
    start ``C = T - 2d - 365d`` (``outcome_close_ms < C``); no holdout data is
    ever consumed.  The ``T-2..T`` release window is inside the holdout and is
    likewise never touched.

Pure helpers (feature builders, BH-FDR, t-stat, Bonferroni) are importable
without the lake or the ``smc`` package so the tests in
``autoresearch/tests/test_feature_lab.py`` can exercise them in isolation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get(
    "BYBIT_DATA_ROOT",
    r"W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals",
))
FUNDING_ROOT = Path(os.environ.get(
    "BYBIT_FUNDING_ROOT",
    r"W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit",
))
# The smc package reads these at import time; point them at the governed lake.
os.environ.setdefault("BYBIT_DATA_ROOT", str(DATA_ROOT))
os.environ.setdefault("BYBIT_FUNDING_ROOT", str(FUNDING_ROOT))
os.environ.setdefault("BYBIT_LAB_CACHE", str(AR / ".cache"))
os.environ.setdefault("BYBIT_LAB_SHARED", str(AR.parent / "bybit_lab"))
os.environ.setdefault("BYBIT_LAB_ARTIFACTS", str(AR / "feature_lab_artifacts"))

# Three-instrument universe matches bybit_lab/smc/specs.py.
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]

BAR_MS = 15 * 60 * 1000
DAY_MS = 86_400_000
ALPHA = 0.05

# --- pure multiple-testing helpers -----------------------------------------


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH-FDR q-values for a family of raw p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    q_sorted = p_sorted * m / np.arange(1, m + 1, dtype=float)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q = np.empty(m, dtype=float)
    q[order] = q_sorted
    return np.minimum(q, 1.0)


def bonferroni_threshold(alpha: float, m: int) -> float:
    return alpha / m


def ic_from_r(r: float, n: int) -> tuple[float, float]:
    """Fisher-transform t-stat and two-sided p for a rank IC ``r`` at sample ``n``."""
    if n <= 2:
        return np.nan, np.nan
    r = float(r)
    if abs(r) >= 1.0:
        t = np.inf if r > 0 else -np.inf
    else:
        t = r * np.sqrt((n - 2.0) / max(1.0 - r * r, 1e-12))
    p = 2.0 * float(stats.t.sf(abs(t), n - 2))
    return float(t), float(p)


def spearman_ic(x: np.ndarray, y: np.ndarray) -> dict:
    """Rank IC (Spearman) of ``x`` vs ``y`` on the finite intersection."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(len(x))
    if n < 10:
        return {"n": n, "ic": np.nan, "t": np.nan, "p": np.nan}
    r = float(stats.spearmanr(x, y).statistic)
    t, p = ic_from_r(r, n)
    return {"n": n, "ic": r, "t": t, "p": p}


def decile_ev_uplift(x: np.ndarray, y: np.ndarray, n_q: int = 10) -> float:
    """Mean(y) of the top quantile minus mean(y) of the bottom quantile of x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < n_q * 2:
        return np.nan
    q = np.quantile(x, np.linspace(0.0, 1.0, n_q + 1))
    idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, n_q - 1)
    top_grp = y[idx == n_q - 1]
    bot_grp = y[idx == 0]
    if len(top_grp) == 0 or len(bot_grp) == 0:
        return np.nan
    return float(top_grp.mean() - bot_grp.mean())


# --- pure causal feature builders (self-contained; no lake, no smc) --------


def _ema(x: np.ndarray, alpha: float, start: int = 0) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=float)
    val = None
    for i in range(start, len(x)):
        v = x[i]
        if np.isnan(v):
            continue
        val = float(v) if val is None else alpha * float(v) + (1.0 - alpha) * val
        out[i] = val
    return out


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Wilder ATR (matches smc.data._ewm_recursive with alpha = 1/period)."""
    n = len(close)
    tr = np.full(n, np.nan, dtype=float)
    if n > 1:
        tr[1:] = np.maximum.reduce([
            high[1:] - low[1:],
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ])
    return _ema(tr, 1.0 / period, start=1)


def realized_vol(close: np.ndarray, window: int) -> np.ndarray:
    """Sample std of trailing ``window`` log returns (NaN warm-up)."""
    logret = np.diff(np.log(np.asarray(close, dtype=float)))
    out = pd.Series(logret).rolling(window).std(ddof=1).to_numpy(dtype=float)
    rv = np.full(len(close), np.nan, dtype=float)
    rv[1:] = out
    return rv


def atr_percentile(atr14: np.ndarray, window: int) -> np.ndarray:
    """Fraction of the trailing ``window`` ATR14 values strictly below the current one.

    Causal: the window is ``[t-window+1 .. t]`` and the current value is ``t``.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    atr = np.asarray(atr14, dtype=float)
    n = len(atr)
    out = np.full(n, np.nan, dtype=float)
    if n < window:
        return out
    w = sliding_window_view(atr, window)
    last = w[:, -1:]
    valid = np.isfinite(w)
    below = (w < last) & valid
    cnt = below.sum(axis=1).astype(float)
    denom = valid.sum(axis=1).astype(float) - 1.0
    out[window - 1:] = cnt / np.maximum(denom, 1.0)
    return out


def rolling_beta(y: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
    """Rolling OLS beta of ``y`` log-returns on ``x`` log-returns."""
    ly = pd.Series(np.log(np.asarray(y, dtype=float))).diff()
    lx = pd.Series(np.log(np.asarray(x, dtype=float))).diff()
    cov = ly.rolling(window).cov(lx)
    var = lx.rolling(window).var(ddof=0)
    return (cov / var).to_numpy(dtype=float)


def build_symbol_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-bar causal features from raw 15m OHLCV (positional index, same as close_ms)."""
    close = bars["close"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    atr14 = wilder_atr(high, low, close, 14)
    atr50 = wilder_atr(high, low, close, 50)
    n = len(close)
    ret4 = np.full(n, np.nan, dtype=float)
    ret16 = np.full(n, np.nan, dtype=float)
    if n > 4:
        ret4[4:] = close[4:] / close[:-4] - 1.0
    if n > 16:
        ret16[16:] = close[16:] / close[:-16] - 1.0
    return pd.DataFrame({
        "close": close,
        "high": high,
        "low": low,
        "atr14": atr14,
        "atr50": atr50,
        "atr_ratio": atr14 / (atr50 + 1e-12),
        "ret4": ret4,
        "ret16": ret16,
        "atr_pctile": atr_percentile(atr14, 96),
        "rv4": realized_vol(close, 4),
        "rv16": realized_vol(close, 16),
        "hour": (bars["close_ms"].to_numpy(dtype=np.int64) // 3_600_000) % 24,
    })


def build_funding_features(symbol: str, close_ms: np.ndarray) -> pd.DataFrame:
    """As-of (causal) funding features aligned to ``close_ms`` (0-indexed rows)."""
    p = FUNDING_ROOT / symbol / f"{symbol}_funding_rate.parquet"
    df = pd.read_parquet(p).sort_values("ts_event").reset_index(drop=True)
    fr = df["funding_rate"].to_numpy(dtype=float)
    s = pd.Series(fr)
    mean21 = s.rolling(21, min_periods=5).mean().to_numpy(dtype=float)
    std21 = s.rolling(21, min_periods=5).std(ddof=0).to_numpy(dtype=float)
    mean3 = s.rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    z = (fr - mean21) / np.where(std21 > 1e-12, std21, np.nan)
    ev = pd.DataFrame({
        "ts_event": df["ts_event"].to_numpy(dtype=np.int64),
        "funding_rate": fr,
        "funding_z": z,
        "basis_proxy": mean3,
    })
    idx = pd.DataFrame({"close_ms": np.asarray(close_ms, dtype=np.int64)})
    joined = pd.merge_asof(idx, ev, left_on="close_ms", right_on="ts_event",
                           direction="backward")
    return joined[["funding_rate", "funding_z", "basis_proxy"]]


def cross_sectional_rank_ret16(features: dict[str, pd.DataFrame],
                               symbols: list[str]) -> dict[str, np.ndarray]:
    """Cross-sectional rank ([-0.5, 0.5]) of each symbol's trailing 16-bar return."""
    mats = {s: features[s]["ret16"].to_numpy(dtype=float) for s in symbols}
    stack = np.stack([mats[s] for s in symbols], axis=0)
    n_sym = len(symbols)
    ranks = np.empty_like(stack, dtype=float)
    for j in range(stack.shape[1]):
        col = stack[:, j]
        a = np.where(np.isnan(col), -1e18, col)
        order = np.argsort(np.argsort(a, axis=0), axis=0).astype(float) / (n_sym - 1.0) - 0.5
        order = np.where(np.isnan(col), 0.0, order)
        ranks[:, j] = order
    return {s: ranks[i] for i, s in enumerate(symbols)}


# --- hypothesis registry ---------------------------------------------------


def load_registry() -> dict:
    with open(AR / "hypothesis_registry.json", "r", encoding="utf-8") as f:
        return json.load(f)


# --- label machinery (deferred import; needs the lake + smc package) -------


def _load_market():
    LAB = AR.parent / "bybit_lab"
    sys.path.insert(0, str(LAB))
    sys.path.insert(0, str(AR))
    from smc import data, simulator, specs  # noqa: E402
    import port_strategy  # noqa: E402
    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    return data, simulator, port_strategy, specs, frames, market


def _validation_samples(port_strategy, market, C: int) -> list[dict]:
    port_strategy.configure_windows((("W_val", 0, C, 1.0),))
    samples = port_strategy._build_dataset(market)
    return [s for s in samples
            if s["feature_close_ms"] < C and s["outcome_close_ms"] < C]


# --- feature assembly ------------------------------------------------------


def _assemble_features(market, frames, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Per-symbol feature frames aligned to the common close_ms grid."""
    close_ms = market.close_ms
    feats: dict[str, pd.DataFrame] = {}
    for s in symbols:
        feats[s] = build_symbol_features(frames[s])
    cs_rank = cross_sectional_rank_ret16(feats, symbols)
    btc = feats["BTCUSDT"]
    for s in symbols:
        f = feats[s]
        f["alt_rank"] = cs_rank[s]
        if s == "BTCUSDT":
            f["btc_ret4"] = np.nan
            f["btc_atr_ratio"] = np.nan
            f["alt_beta"] = np.nan
        else:
            f["btc_ret4"] = btc["ret4"].to_numpy(dtype=float)
            f["btc_atr_ratio"] = btc["atr_ratio"].to_numpy(dtype=float)
            f["alt_beta"] = rolling_beta(f["close"].to_numpy(dtype=float),
                                         btc["close"].to_numpy(dtype=float), 96)
        fnd = build_funding_features(s, close_ms)
        f["funding_rate"] = fnd["funding_rate"].to_numpy(dtype=float)
        f["funding_z"] = fnd["funding_z"].to_numpy(dtype=float)
        f["basis_proxy"] = fnd["basis_proxy"].to_numpy(dtype=float)
    return feats


_FEATURE_COLUMN = {
    "funding_rate": "funding_rate",
    "funding_z": "funding_z",
    "basis_proxy": "basis_proxy",
    "btc_ret4": "btc_ret4",
    "btc_atr_ratio": "btc_atr_ratio",
    "alt_beta": "alt_beta",
    "alt_rank": "alt_rank",
    "atr_pctile": "atr_pctile",
    "rv4": "rv4",
    "rv16": "rv16",
    "session": "hour",
}


def _kruskal_wallis_session(xs: np.ndarray, ys: np.ndarray) -> dict:
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[mask], ys[mask]
    n = int(len(xs))
    groups = []
    for h in range(24):
        groups.append(ys[xs == h])
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2 or n < 10:
        return {"n": n, "ic": None, "t": np.nan, "p": np.nan,
                "decile_ev_uplift": np.nan}
    H, p = stats.kruskal(*groups)
    eps2 = float(H / (n - 1))
    return {"n": n, "ic": None, "t": float(H), "p": float(p),
            "decile_ev_uplift": eps2, "chi2": float(H), "epsilon2": eps2}


def evaluate() -> dict:
    """Run the pre-registered evaluation on validation data and return the summary."""
    data, simulator, port_strategy, specs, frames, market = _load_market()
    symbols = [s for s in SYMBOLS if s in frames]
    T = int(market.close_ms[-1])
    C = T - 2 * DAY_MS - 365 * DAY_MS
    registry = load_registry()

    feats = _assemble_features(market, frames, symbols)
    idx = market.close_time_index
    samples = _validation_samples(port_strategy, market, C)

    results = []
    evaluable = [h for h in registry["hypotheses"] if h.get("status") != "not_evaluated"]
    for h in evaluable:
        col = _FEATURE_COLUMN[h["feature"]]
        xs, ys = [], []
        for s in samples:
            sym = s["symbol"]
            f = feats[sym]
            j = idx.get(s["feature_close_ms"])
            if j is None or j >= len(f):
                continue
            v = float(f[col].iloc[j])
            if h.get("direction_aligned"):
                v = v * float(s["direction"])
            xs.append(v)
            ys.append(float(s["net_r"]))
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        if h["feature"] == "session":
            res = _kruskal_wallis_session(xs, ys)
        else:
            r = spearman_ic(xs, ys)
            res = {"n": r["n"], "ic": r["ic"], "t": r["t"], "p": r["p"],
                   "decile_ev_uplift": decile_ev_uplift(xs, ys)}
        res["id"] = h["id"]
        res["feature"] = h["feature"]
        res["family"] = h["family"]
        res["expected_sign"] = h["expected_sign"]
        res["observed_sign"] = "none" if res.get("ic") is None or np.isnan(res["ic"]) \
            else ("positive" if res["ic"] > 0 else "negative")
        results.append((h, res))

    m = len(results)
    bonf = bonferroni_threshold(ALPHA, m)
    fams = {}
    for h, res in results:
        fams.setdefault(h["family"], []).append(res)
    for fam, lst in fams.items():
        p = np.array([r["p"] for r in lst], dtype=float)
        q = benjamini_hochberg(p)
        for r, qv in zip(lst, q):
            r["bh_q"] = float(qv)
    for h, res in results:
        res["bonferroni_threshold"] = bonf
        res["verdict"] = "PASS" if (res.get("bh_q", 1.0) < ALPHA \
                                    and res["p"] < bonf) else "FAIL"

    not_evaluated = [h for h in registry["hypotheses"]
                     if h.get("status") == "not_evaluated"]
    passing = sorted([r for _, r in results if r["verdict"] == "PASS"],
                     key=lambda r: -abs(r.get("ic") or 0.0))

    base_features = [
        "score_max", "score_min", "u", "C", "belief_max", "atr_ratio", "vol_ratio",
        "d_clv", "d_ema20_dist", "d_ema50_dist", "d_ema96_dist", "d_ret1", "d_ret4",
        "d_ret16", "range_atr",
    ]
    additions = [r["feature"] for r in passing]
    if len(base_features) + len(additions) > 20:
        additions = additions[: max(0, 20 - len(base_features))]
    recommended = base_features + additions

    return {
        "meta": {
            "title": "P1 alpha candidate validation (feature lab)",
            "T_ms": T,
            "C_ms": C,
            "C_utc": str(pd.to_datetime(C, unit="ms", utc=True)),
            "evaluation_window": "feature_close_ms < C AND outcome_close_ms < C",
            "symbols": symbols,
            "total_samples": len(samples),
            "trial_count_evaluable": m,
            "alpha": ALPHA,
            "bonferroni_threshold": bonf,
            "correction": "BH-FDR q within family + Bonferroni (alpha / trial_count)",
            "label": "triple-barrier net_R (port_strategy._simulate_outcome)",
        },
        "results": [r for _, r in results],
        "not_evaluated": not_evaluated,
        "recommended_features": recommended,
        "recommended_count": len(recommended),
        "notes": [
            "orderflow (taker_buy_imbalance) and liquidation_spike are not evaluated: "
            "cryptohftdata derived files are absent on the VPS (/opt/smc-v5-data/crypto_hft).",
            "funding features (H01-H03) are limited to the funding lake start 2025-09-10, "
            "so they are validated on only the final ~3.4 months of the pre-holdout window.",
            "alt_rank (H07) overlaps the existing v27 cross-sectional d*ret16 rank "
            "(base index 13); it is kept to measure marginal value.",
            "univariate IC is reported; marginal value over the existing 15 base features "
            "is not measured here, so PASS features should still be screened against "
            "redundancy with the base set before adoption.",
            "vol-regime ICs (H08-H10) are partly mechanical: net_R is scaled by the entry "
            "ATR14, so a fast-expanding realized vol (rv16/rv4) or ATR percentile predicts "
            "larger R-multiples when it outruns the lagging ATR. Treat these as vol-targeting "
            "signals and re-screen for marginal value over the base atr_ratio feature.",
            "H05 (btc_atr_ratio) passes correction but with the OPPOSITE sign to pre-registration "
            "(expected negative, observed positive +0.16): the mechanism was falsified even though "
            "the feature is informative. Adopt only with the observed sign and a revised story.",
        ],
    }


def main() -> int:
    summary = evaluate()
    out_dir = AR / "feature_lab_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"wrote {out_path}")
    print(f"symbols={summary['meta']['symbols']} "
          f"trial_count={summary['meta']['trial_count_evaluable']} "
          f"bonferroni={summary['meta']['bonferroni_threshold']:.6g}")
    for r in summary["results"]:
        ic = r.get("ic")
        ic_s = "NaN" if ic is None or (isinstance(ic, float) and np.isnan(ic)) else f"{ic:+.4f}"
        print(f"  {r['id']} {r['feature']:<16} n={r['n']:>6} ic={ic_s} "
              f"t={r['t']:>8.3f} p={r['p']:.4f} q={r['bh_q']:.4f} -> {r['verdict']}")
    print(f"recommended={summary['recommended_count']} features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
