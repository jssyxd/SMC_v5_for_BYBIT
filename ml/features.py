"""Causal E2E feature panel (spec section 6 / Agent A).

Builds a strictly causal ``FeaturePanel`` from SMC raw features plus raw,
scale-free non-SMC features.  No raw price levels enter the feature matrix:
returns/volatility/range/body are normalized, time features are cyclical, and
cross-symbol information enters as cross-sectional ranks and BTC-relative
momentum.  Funding is merged as-of (backward) per bar; missing funding is
handled gracefully (``funding_available`` False, rate 0).

The feature matrix ``X`` is ``float32`` shaped ``[T, S, F]`` and is finite
everywhere (warm-up rows are zero-padded); ``valid[t]`` is true only once every
symbol has completed the feature warm-up (and SMC ``ready``) at bar ``t``.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .contracts import (
    BAR_MS,
    DAY_MS,
    DEFAULT_SYMBOLS,
    FEATURE_SCHEMA_VERSION,
    FeaturePanel,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LAB = _REPO_ROOT / "bybit_lab"
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

WARMUP_BARS = 96
EPS = 1e-9
HTF_TFS = ("1h", "4h")

# --- canonical feature-name ordering (deterministic schema) ----------------

_SMC_FEATURES = (
    "smc_u",
    "smc_c",
    "smc_b_bull",
    "smc_b_bear",
    "smc_score_long",
    "smc_score_short",
    "smc_vol_ratio",
    "smc_clv",
    "smc_atr_ratio",
)
_RET_FEATURES = ("ret_1", "ret_4", "ret_16", "ret_96")
_RVOL_FEATURES = ("rvol_4", "rvol_16", "rvol_96")
_RANGE_FEATURES = ("range_atr", "body_atr")
_MISC_FEATURES = ("atr_pctile", "volume_z")
_TIME_FEATURES = ("tod_sin", "tod_cos", "dow_sin", "dow_cos")
_FUNDING_FEATURES = ("funding_rate", "funding_z", "funding_available")
_RELMOM_FEATURES = ("rel_mom_16", "rel_mom_96")

_HTF_FEATURES = tuple(
    f"htf{tf}_ema20_50" for tf in HTF_TFS
) + tuple(f"htf{tf}_ema96_dist" for tf in HTF_TFS)

# (feature name, source feature it ranks across symbols) in schema order.
_CS_RANK_SOURCES = (
    ("cs_rank_ret_16", "ret_16"),
    ("cs_rank_ret_96", "ret_96"),
    ("cs_rank_rvol_96", "rvol_96"),
    ("cs_rank_volume_z", "volume_z"),
    ("cs_rank_atr_pctile", "atr_pctile"),
    ("cs_rank_funding_rate", "funding_rate"),
    ("cs_rank_smc_score_long", "smc_score_long"),
    ("cs_rank_smc_score_short", "smc_score_short"),
)
_CS_FEATURES = tuple(name for name, _src in _CS_RANK_SOURCES)

FEATURE_NAMES: tuple[str, ...] = (
    _SMC_FEATURES
    + _RET_FEATURES
    + _RVOL_FEATURES
    + _RANGE_FEATURES
    + _MISC_FEATURES
    + _TIME_FEATURES
    + _FUNDING_FEATURES
    + _RELMOM_FEATURES
    + _HTF_FEATURES
    + _CS_FEATURES
)

# SMC feature columns read directly from the raw feature frames.
_SMC_SRC_MAP = {
    "smc_u": "u",
    "smc_c": "C",
    "smc_b_bull": "b_bull",
    "smc_b_bear": "b_bear",
    "smc_score_long": "score_long",
    "smc_score_short": "score_short",
    "smc_vol_ratio": "vol_ratio",
    "smc_clv": "clv",
    "smc_atr_ratio": "atr_ratio",
}


# --- small helpers ---------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _atr_percentile(atr14: np.ndarray, window: int) -> np.ndarray:
    """Fraction of the trailing ``window`` ATR14 values strictly below current."""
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


def _funding_asof(funding_df: pd.DataFrame | None, close_ms: np.ndarray) -> dict:
    """As-of (backward) funding rate/z/availability aligned to ``close_ms``."""
    n = len(close_ms)
    rate = np.zeros(n, dtype=float)
    z = np.zeros(n, dtype=float)
    avail = np.zeros(n, dtype=bool)
    if funding_df is not None and len(funding_df):
        ts = funding_df["ts_event"].to_numpy(dtype=np.int64)
        fr = funding_df["funding_rate"].to_numpy(dtype=float)
        s = pd.Series(fr)
        mean21 = s.rolling(21, min_periods=5).mean().to_numpy(dtype=float)
        std21 = s.rolling(21, min_periods=5).std(ddof=0).to_numpy(dtype=float)
        z_ev = np.where(std21 > 1e-12, (fr - mean21) / np.where(std21 > 1e-12, std21, 1.0), np.nan)
        idx = np.searchsorted(ts, close_ms, side="right") - 1
        has = idx >= 0
        ic = np.clip(idx, 0, len(ts) - 1)
        rate = np.where(has, fr[ic], 0.0)
        z = np.where(has & np.isfinite(z_ev[ic]), z_ev[ic], 0.0)
        avail = has
    return {
        "funding_rate": rate,
        "funding_z": z,
        "funding_available": avail.astype(float),
    }


def _htf_asof(htf_df: pd.DataFrame | None, close_ms: np.ndarray, tf: str) -> dict:
    """Backward as-of 1h/4h EMA trend features onto the 15m grid."""
    n = len(close_ms)
    e20_50 = np.zeros(n, dtype=float)
    e96_dist = np.zeros(n, dtype=float)
    if htf_df is not None and len(htf_df):
        hts = htf_df["close_ms"].to_numpy(dtype=np.int64)
        ch = htf_df["close"].to_numpy(dtype=float)
        e20 = htf_df["ema20"].to_numpy(dtype=float)
        e50 = htf_df["ema50"].to_numpy(dtype=float)
        e96 = htf_df["ema96"].to_numpy(dtype=float)
        v = np.where(ch > 0, (e20 - e50) / ch, 0.0)
        w = np.where(ch > 0, (ch - e96) / ch, 0.0)
        idx = np.searchsorted(hts, close_ms, side="right") - 1
        has = idx >= 0
        ic = np.clip(idx, 0, len(hts) - 1)
        e20_50 = np.where(has, v[ic], 0.0)
        e96_dist = np.where(has, w[ic], 0.0)
    return {f"htf{tf}_ema20_50": e20_50, f"htf{tf}_ema96_dist": e96_dist}


def _cs_rank(stack: np.ndarray) -> np.ndarray:
    """Per-column percentile rank across symbols in [0, 1] (axis 0 = symbols)."""
    n_sym = stack.shape[0]
    if n_sym < 2:
        return np.zeros_like(stack, dtype=float)
    a = np.where(np.isfinite(stack), stack, -np.inf)
    order = np.argsort(np.argsort(a, axis=0), axis=0).astype(float)
    return order / (n_sym - 1.0)


def _ensure_smc_frame(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Compute SMC raw features on ``frame`` if they are not already present."""
    if "atr14" in frame.columns:
        return frame
    from smc import data  # noqa: E402 (deferred; light import)

    return data.compute_raw_features(frame)


# --- base per-symbol features ---------------------------------------------


def _base_features_one(frame: pd.DataFrame, close_ms: np.ndarray) -> dict:
    n = len(frame)
    o = frame["open"].to_numpy(dtype=float)
    h = frame["high"].to_numpy(dtype=float)
    l = frame["low"].to_numpy(dtype=float)
    c = frame["close"].to_numpy(dtype=float)
    v = frame["volume"].to_numpy(dtype=float)
    atr14 = frame["atr14"].to_numpy(dtype=float)

    out: dict[str, np.ndarray] = {}

    # SMC scale-free features (causal, computed in smc.data).
    for feat, src in _SMC_SRC_MAP.items():
        out[feat] = frame[src].to_numpy(dtype=float)

    # log returns + realized volatility.
    logret = np.zeros(n, dtype=float)
    logret[1:] = np.log(c[1:] / c[:-1])
    rvol: dict[int, np.ndarray] = {}
    for k in (4, 16, 96):
        rvol[k] = pd.Series(logret).rolling(k, min_periods=k).std(ddof=1).to_numpy(dtype=float)
        out[f"rvol_{k}"] = rvol[k]
    rv96 = np.where(np.isfinite(rvol[96]), rvol[96], np.nan)

    # multi-bar returns normalized by trailing 96-bar volatility (z-score-like).
    for k in (1, 4, 16, 96):
        if k == 1:
            ret = logret
        else:
            ret = np.full(n, np.nan, dtype=float)
            ret[k:] = np.log(c[k:] / c[:-k])
        denom = rv96 * np.sqrt(k) + EPS
        out[f"ret_{k}"] = ret / denom

    # normalized range / body.
    atr_safe = np.where(np.isfinite(atr14) & (atr14 > 0), atr14, np.nan)
    out["range_atr"] = (h - l) / (atr_safe + EPS)
    out["body_atr"] = (c - o) / (atr_safe + EPS)

    # ATR percentile + volume z-score.
    out["atr_pctile"] = _atr_percentile(atr14, 96)
    vmean = pd.Series(v).rolling(96, min_periods=96).mean().to_numpy(dtype=float)
    vstd = pd.Series(v).rolling(96, min_periods=96).std(ddof=0).to_numpy(dtype=float)
    out["volume_z"] = (v - vmean) / (vstd + EPS)

    # cyclical time-of-day / day-of-week.
    tod_frac = (close_ms.astype(np.int64) % DAY_MS) / DAY_MS
    out["tod_sin"] = np.sin(2.0 * np.pi * tod_frac)
    out["tod_cos"] = np.cos(2.0 * np.pi * tod_frac)
    weekday = pd.to_datetime(close_ms, unit="ms", utc=True).dayofweek.to_numpy(dtype=float)
    out["dow_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)

    return out


# --- public API -----------------------------------------------------------


def panel_manifest(
    feature_names: Sequence[str],
    symbols: Sequence[str],
    n_bars: int,
    source_hashes: dict | None = None,
    funding_coverage: dict | None = None,
    git_sha: str = "",
    extra: dict | None = None,
) -> dict:
    """Compute the feature-schema hash + dataset hash and assemble the manifest."""
    schema_hash = hashlib.sha256("\n".join(feature_names).encode()).hexdigest()
    payload = {
        "feature_schema_hash": schema_hash,
        "symbols": sorted(symbols),
        "n_bars": int(n_bars),
        "source_hashes": source_hashes or {},
        "funding_coverage": funding_coverage or {},
        "git_sha": git_sha,
    }
    dataset_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    manifest = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": schema_hash,
        "dataset_sha256": dataset_hash,
        "symbols": list(symbols),
        "n_bars": int(n_bars),
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "source_hashes": source_hashes or {},
        "funding_coverage": funding_coverage or {},
        "git_sha": git_sha,
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def build_feature_panel(
    frames: dict[str, pd.DataFrame],
    funding: dict[str, pd.DataFrame] | None = None,
    symbols: Sequence[str] | None = None,
    extra_frames: dict[str, dict[str, pd.DataFrame]] | None = None,
    *,
    source_hashes: dict | None = None,
    funding_coverage: dict | None = None,
    git_sha: str = "",
) -> FeaturePanel:
    """Build an aligned causal feature panel from SMC feature frames.

    ``frames`` maps symbol -> DataFrame with at least OHLCV + ``close_ms``
    (+ ``atr14``, or SMC features are computed on the fly).  ``funding`` maps
    symbol -> funding frame with ``ts_event``/``funding_rate`` columns.
    ``extra_frames`` maps higher timeframe name ("1h"/"4h") -> symbol -> frame.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    if symbols is None:
        # canonical order when possible, else deterministic sorted order.
        present = set(frames)
        ordered = [s for s in DEFAULT_SYMBOLS if s in present]
        ordered += sorted(present - set(ordered))
        symbols = tuple(ordered)
    else:
        symbols = tuple(symbols)
    missing = [s for s in symbols if s not in frames]
    if missing:
        raise ValueError(f"frames missing symbols: {missing}")

    # Aligned common close_ms grid (fail-closed on mismatch, like the simulator).
    close_ms = frames[symbols[0]]["close_ms"].to_numpy(dtype=np.int64)
    for s in symbols[1:]:
        other = frames[s]["close_ms"].to_numpy(dtype=np.int64)
        if len(other) != len(close_ms) or not np.array_equal(other, close_ms):
            raise ValueError(f"{s}: 15m close_ms grid mismatch")
    T = len(close_ms)

    funding = funding or {}
    extra_frames = extra_frames or {}
    btc_key = "BTCUSDT" if "BTCUSDT" in symbols else symbols[0]

    # Per-symbol base features (NaN during warm-up) + OHLCV/atr/funding fields.
    base: dict[str, dict[str, np.ndarray]] = {}
    atr14_by: dict[str, np.ndarray] = {}
    ready_by: dict[str, np.ndarray] = {}
    funding_rate_by: dict[str, np.ndarray] = {}
    funding_avail_by: dict[str, np.ndarray] = {}
    for s in symbols:
        frame = _ensure_smc_frame(frames[s], s)
        feats = _base_features_one(frame, close_ms)

        # funding as-of.
        fnd = _funding_asof(funding.get(s), close_ms)
        feats.update(fnd)

        # higher-timeframe trend (backward merge_asof).
        for tf in HTF_TFS:
            htf_df = extra_frames.get(tf, {}).get(s) if extra_frames else None
            feats.update(_htf_asof(htf_df, close_ms, tf))

        base[s] = feats
        atr14_by[s] = frame["atr14"].to_numpy(dtype=float)
        ready_by[s] = (
            frame["ready"].to_numpy(dtype=bool)
            if "ready" in frame.columns
            else np.ones(T, dtype=bool)
        )
        funding_rate_by[s] = feats["funding_rate"]
        funding_avail_by[s] = feats["funding_available"].astype(bool)

    # BTC-relative momentum (scale-free spread of normalized returns).
    for s in symbols:
        for k in (16, 96):
            base[s][f"rel_mom_{k}"] = base[s][f"ret_{k}"] - base[btc_key][f"ret_{k}"]

    # valid[t] = every symbol has finite base features and SMC ready at bar t.
    finite_all = np.ones(T, dtype=bool)
    for s in symbols:
        for name in [n for grp in (_SMC_FEATURES, _RET_FEATURES, _RVOL_FEATURES,
                                   _RANGE_FEATURES, _MISC_FEATURES, _RELMOM_FEATURES)
                     for n in grp]:
            finite_all &= np.isfinite(base[s][name])
    ready_all = np.ones(T, dtype=bool)
    for s in symbols:
        ready_all &= ready_by[s]
    valid = finite_all & ready_all

    # Zero-pad the feature matrix, then compute cross-sectional ranks on it.
    for s in symbols:
        for name, arr in list(base[s].items()):
            base[s][name] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    cs_rank_by: dict[str, dict[str, np.ndarray]] = {s: {} for s in symbols}
    for cs_name, src in _CS_RANK_SOURCES:
        stack = np.stack([base[s][src] for s in symbols], axis=0)
        ranks = _cs_rank(stack)
        for i, s in enumerate(symbols):
            cs_rank_by[s][cs_name] = ranks[i]

    # Assemble X[T, S, F] in canonical schema order.
    X = np.zeros((T, len(symbols), len(FEATURE_NAMES)), dtype=np.float32)
    for si, s in enumerate(symbols):
        for fi, name in enumerate(FEATURE_NAMES):
            if name in base[s]:
                X[:, si, fi] = base[s][name]
            else:
                X[:, si, fi] = cs_rank_by[s][name]

    # Panel-level aligned OHLCV / atr / funding fields.
    open_arr = np.column_stack([frames[s]["open"].to_numpy(dtype=float) for s in symbols])
    high_arr = np.column_stack([frames[s]["high"].to_numpy(dtype=float) for s in symbols])
    low_arr = np.column_stack([frames[s]["low"].to_numpy(dtype=float) for s in symbols])
    close_arr = np.column_stack([frames[s]["close"].to_numpy(dtype=float) for s in symbols])
    volume_arr = np.column_stack([frames[s]["volume"].to_numpy(dtype=float) for s in symbols])
    atr14_arr = np.column_stack([np.nan_to_num(atr14_by[s], nan=0.0) for s in symbols])
    funding_rate_arr = np.column_stack([funding_rate_by[s] for s in symbols])
    funding_avail_arr = np.column_stack([funding_avail_by[s] for s in symbols])

    manifest = panel_manifest(
        FEATURE_NAMES, symbols, T,
        source_hashes=source_hashes, funding_coverage=funding_coverage,
        git_sha=git_sha,
        extra={"htf_tfs": list(HTF_TFS), "warmup_bars": WARMUP_BARS},
    )
    # Raw funding *events* (ts_event/rate) travel with the panel so the label
    # builder can price the half-open holding interval (entry, exit] exactly.
    manifest["funding_events"] = {
        s: {
            "ts_event": [int(x) for x in funding[s]["ts_event"].to_numpy(dtype=np.int64)],
            "funding_rate": [float(x) for x in funding[s]["funding_rate"].to_numpy(dtype=float)],
        }
        for s in symbols
        if s in funding and len(funding[s]) > 0
    }

    return FeaturePanel(
        symbols=symbols,
        feature_names=FEATURE_NAMES,
        close_ms=close_ms,
        X=X,
        open=open_arr,
        high=high_arr,
        low=low_arr,
        close=close_arr,
        volume=volume_arr,
        atr14=atr14_arr,
        funding_rate=funding_rate_arr,
        funding_available=funding_avail_arr,
        valid=valid,
        manifest=manifest,
        feature_schema_hash=manifest["feature_schema_hash"],
        dataset_sha256=manifest["dataset_sha256"],
    )


def _load_funding(funding_root: Path, symbols: Sequence[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        p = funding_root / s / f"{s}_funding_rate.parquet"
        if p.exists():
            out[s] = pd.read_parquet(p).sort_values("ts_event").reset_index(drop=True)
    return out


def _funding_coverage(funding: dict[str, pd.DataFrame]) -> dict:
    cov: dict[str, dict] = {}
    for s, df in funding.items():
        ts = df["ts_event"].to_numpy(dtype=np.int64)
        cov[s] = {
            "n_events": int(len(df)),
            "start_ms": int(ts.min()),
            "end_ms": int(ts.max()),
        }
    return cov


def load_panel(
    data_root: str | Path | None = None,
    funding_root: str | Path | None = None,
    symbols: Sequence[str] | None = None,
) -> FeaturePanel:
    """Load SMC features + funding + higher-timeframes from the lake and build the panel."""
    from smc import data, specs  # noqa: E402 (deferred; light import)

    data_root = Path(data_root or os.environ.get("BYBIT_DATA_ROOT", specs.BYBIT_DATA_ROOT))
    funding_root = Path(
        funding_root or os.environ.get("BYBIT_FUNDING_ROOT", data_root.parent / "funding_rate_bybit")
    )
    syms = tuple(symbols) if symbols else tuple(DEFAULT_SYMBOLS)

    frames = data.load_all_features(use_cache=True)
    frames = {s: frames[s] for s in syms}
    # Higher timeframes are optional: a data snapshot that only carries 15m
    # (e.g. the Kaggle dataset) must still build a panel, with the HTF
    # features zero-filled instead of failing the whole run.
    htf: dict[str, dict] = {}
    for tf in ("1h", "4h"):
        try:
            htf[tf] = data.load_higher_tf(tf)
        except (FileNotFoundError, OSError, ValueError):
            htf[tf] = {}
    funding = _load_funding(funding_root, syms)

    source_hashes: dict[str, dict] = {"15m": {}, "funding": {}}
    for s in syms:
        source_hashes["15m"][s] = _sha256_file(data.parquet_path(s, "15m"))
        fp = funding_root / s / f"{s}_funding_rate.parquet"
        if fp.exists():
            source_hashes["funding"][s] = _sha256_file(fp)

    return build_feature_panel(
        frames,
        funding=funding,
        symbols=syms,
        extra_frames=htf,
        source_hashes=source_hashes,
        funding_coverage=_funding_coverage(funding),
        git_sha=_git_sha(_REPO_ROOT),
    )
