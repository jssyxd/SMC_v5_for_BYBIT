"""Bybit SMC port candidate v2: causal SMC primary + triple-barrier meta-label
gate + validation-selected retrainable SMC gate parameters.

Protocol (matches 3/4/5/6 task files):
  * Symbols: Bybit USDT-linear perpetuals BTCUSDT/ETHUSDT/BNBUSDT, 15m.
  * Primary signals: SMC v5 score + Dirichlet evidence gate (frozen geometry:
    ATR14/50, EMA20/50/96, VOL SMA20, pullback 0.5ATR, entry offset 0.20ATR,
    SL=max(1.5*ATR14,0.5%), TP1=1.5R 30%, TP2=2.0R 70%, policy A, risk 1%,
    3-loss 48-bar cooldown, max 4 concurrent, maker 2.0 / taker 5.5 bps).
  * Retrainable (every fold, at least monthly; >= the required every 2 months):
      - base gate (u_max, c_max, min_score) selected on the 30-day validation
        window immediately before the fold cutoff by max IS net-EV Wilson LB
        (>=20 trades), frozen for the fold;
      - meta-label LightGBM regressor on triple-barrier expected net R, with a
        threshold selected on the same validation tail (shrunk to retain at
        least 40% of validation samples) and frozen for the fold.
    The OOS fold is preceded by its slice IS half: cutoff = OOS boundary, so
    training/validation includes only labels that matured causally before the
    boundary (purge 4 bars, embargo 4 bars).  IS fold cutoff = slice start.
  * Label (meta): triple-barrier net R of the actual candidate trade --
    limit entry valid 3 bars, SL/TP1/TP2 geometry, fees/slippage, policy-A
    fallback, 96-bar timeout at market.  NOT sign(close[t+4]-close[t]).
  * Features (15, scale-free, direction-aligned; no raw price/EMA/ATR levels):
    aligned/other score, u, C, max belief, ATR ratio, clipped volume ratio,
    direction-aligned CLV, EMA20/50/96 distances / ATR, 1/4/16-bar returns
    normalized by ATR, bar range / ATR.
  * Weights: pack recency window weight (W_m1 1.00 / W_m2 0.50 / W_1y 0.10 /
    W_2y 0.05 / W_25y 0.02, windows.py) times label uniqueness (1/concurrency).
    Validation [D-32, D-3) is selection-only, weight zero, never fitted.
  * Outputs: predicted expected net R (gate) plus a Platt-calibrated win
    probability fitted on validation (diagnostic).
  * Cost overlay: funding is applied by the benchmark from the Bybit funding
    lake; labels do not include funding (lake ends 2026-11-01, disclosed).
"""
from __future__ import annotations

import heapq
import math
from typing import Callable, Optional

import numpy as np
import pandas as pd

from smc import params, specs
from windows import pack_windows, validation_window, weighted_window_list

BAR_MS = 900_000
DAY_MS = 86_400_000
PURGE_BARS = 4
PURGE_MS = PURGE_BARS * BAR_MS
EMBARGO_MS = PURGE_BARS * BAR_MS
HOLD_BARS = 96
MAKER_RATE = float(specs.MAKER_FEE_RATE)
TAKER_RATE = float(specs.TAKER_FEE_RATE)
SLIPPAGE_BPS = 2.0
SLIP = SLIPPAGE_BPS / 1e4
TP1_R = 1.5
TP2_R = 2.0
TP1_FRACTION = 0.30
TP2_FRACTION = 0.70
VAL_DAYS = 30
VAL_GAP_MS = DAY_MS
VAL_KEEP_FRACTION = 0.40
MIN_VAL_TRADES = 30
BASELINE_VARIANT = "l1_n120_l7"
ONE_SE_MARGIN = True
MIN_SCORE = {"BTCUSDT": 60.0, "ETHUSDT": 60.0, "BNBUSDT": 60.0}
# Candidate pool / gate parameter grid (frozen geometry; these are the only
# retrainable knobs).  Pool is deliberately wider than the selected gate so
# the meta-label can learn from rejected candidates as well.
POOL_SCORE_MIN = 50.0
POOL_U_MAX = 0.40
POOL_C_MAX = 0.45
POOL_BELIEF_MIN = 0.50
GRID_U = (0.20, 0.30, 0.40)
GRID_C = (0.25, 0.30, 0.35, 0.45)
GRID_SCORE = (50.0, 58.0, 60.0)
# Small pre-registered meta-model variant set; the variant + threshold are
# chosen on each fold's validation tail only (never on OOS).
VARIANTS = (
    {"name": "l2_n120_l7", "objective": "l2", "leaves": 7, "nest": 120, "min_frac": 0.40},
    {"name": "l1_n120_l7", "objective": "l1", "leaves": 7, "nest": 120, "min_frac": 0.115},
    {"name": "l2_n60_l7", "objective": "l2", "leaves": 7, "nest": 60, "min_frac": 0.40},
    {"name": "l2_n120_l15", "objective": "l2", "leaves": 15, "nest": 120, "min_frac": 0.40},
    {"name": "l2_n120_mf25", "objective": "l2", "leaves": 7, "nest": 120, "min_frac": 0.25},
    {"name": "l1_q30_n120_l7", "objective": "quantile", "alpha": 0.30, "leaves": 7,
     "nest": 120, "min_frac": 0.40, "mcs": 40},
    {"name": "l1_q20_n120_l7", "objective": "quantile", "alpha": 0.20, "leaves": 7,
     "nest": 120, "min_frac": 0.40, "mcs": 40},
)
DESCRIPTION = ("SMC v5 Bybit port v27: one-SE parsimony (L1 keep11.5) + 101pt grid + "
               "15 scale-free + 7 cross-sectional rank features + validation-selected "
               "LightGBM net-R meta-label variant/threshold (incl. quantile a=0.2/0.3) + Platt calibration")

_DATASET_CACHE: dict = {}
_FOLD_CACHE: dict = {}
_GATE_CACHE: dict = {}
_DIAGNOSTICS: dict = {}
_CS_CACHE: dict = {}
CS_COLUMNS = (0, 5, 6, 7, 8, 12, 13)  # base15 indices ranked cross-sectionally


def _cross_sectional_features(market) -> dict:
    """Per-bar cross-sectional ranks (across BTC/ETH/BNB) of 7 base features.

    Ranks use only information at the same bar index across the 3 configured
    symbols, so they are strictly causal.  Values in [-0.5, 0.5].
    """
    key = (str(specs.BYBIT_DATA_ROOT), int(len(market.close_ms)))
    if key in _CS_CACHE:
        return _CS_CACHE[key]
    syms = list(specs.SYMBOLS)
    mats = []
    for s in syms:
        arrs = {k: np.asarray(v) for k, v in market.cols[s].items()}
        mats.append(_feature_matrix(s, arrs))
    allf = np.stack([M[:, CS_COLUMNS] for M in mats], axis=0)
    n_sym = len(syms)
    cs = np.empty_like(allf)
    for k in range(allf.shape[2]):
        arr = allf[:, :, k]
        a = np.nan_to_num(arr, nan=-1e18)
        order = np.argsort(np.argsort(a, axis=0), axis=0).astype(float) / (n_sym - 1.0) - 0.5
        order = np.where(np.isnan(arr), 0.0, order)
        cs[:, :, k] = order
    out = {s: cs[i] for i, s in enumerate(syms)}
    _CS_CACHE[key] = out
    return out


def ts_ms(s: str) -> int:
    t = pd.Timestamp(s)
    if t.tz is None:
        t = t.tz_localize("UTC")
    return int(t.value // 10**6)


_PACK_ANCHOR = pack_windows(ts_ms("2026-12-24T02:30:00Z"))
DEFAULT_WINDOWS = tuple(weighted_window_list(_PACK_ANCHOR))
DEFAULT_VALIDATION = validation_window(_PACK_ANCHOR)
WINDOWS = DEFAULT_WINDOWS
VALIDATION_WINDOW = DEFAULT_VALIDATION
WINDOW_MIN = min(w[1] for w in WINDOWS)
WINDOW_MAX = max(max(w[2] for w in WINDOWS), VALIDATION_WINDOW[1])


def configure_windows(windows=None, validation=None) -> None:
    """Override the training windows and reset every cached dataset/fold.

    windows: chronological (name, start_ms, end_ms, weight) tuples.  Samples
    outside them carry weight zero and never enter a fit.  validation: optional
    (start_ms, end_ms) selection-only window; samples in it keep weight zero
    and are used only for variant/threshold/gate selection.  Pass None for both
    to restore the pack anchor defaults.  Fold and gate caches are keyed by
    cutoff only, so they must be cleared with the dataset cache.
    """
    global WINDOWS, VALIDATION_WINDOW, WINDOW_MIN, WINDOW_MAX
    if windows is None and validation is None:
        WINDOWS, VALIDATION_WINDOW = DEFAULT_WINDOWS, DEFAULT_VALIDATION
    else:
        WINDOWS = DEFAULT_WINDOWS if windows is None else tuple(windows)
        VALIDATION_WINDOW = ((0, 0) if validation is None
                             else (int(validation[0]), int(validation[1])))
    WINDOW_MIN = min(w[1] for w in WINDOWS)
    WINDOW_MAX = max(max(w[2] for w in WINDOWS), VALIDATION_WINDOW[1])
    _DATASET_CACHE.clear()
    _FOLD_CACHE.clear()
    _GATE_CACHE.clear()


def configure_pack_windows(t_close_ms: int, cycle_date=None) -> dict:
    """Configure the pack windows for one research cycle; returns the pack."""
    pack = pack_windows(t_close_ms, cycle_date)
    configure_windows(weighted_window_list(pack), validation_window(pack))
    return pack


def candidate_params(taker_slippage_bps: float = 2.0) -> params.StrategyParams:
    """Frozen SMC v5 geometry on Bybit. Costs include taker slippage/spread."""
    p = params.baseline_params()
    p.version = "v5.0.0-bybit-port-meta2"
    p.u_max = 0.30
    p.c_max = 0.30
    p.min_score = dict(MIN_SCORE)
    p.taker_slippage_bps = float(taker_slippage_bps)
    return p


def _window_weight(close_ms: int) -> float:
    """Time weight for a decision-time close; zero outside weighted windows."""
    for _name, start, end, w in WINDOWS:
        if start <= close_ms < end:
            return w
    return 0.0


def _feature_matrix(symbol: str, arrs: dict) -> np.ndarray:
    """Direction-aligned scale-free features (n_bars x 15) for fast batch predict."""
    close = arrs["close"].astype(float)
    high = arrs["high"].astype(float)
    low = arrs["low"].astype(float)
    atr14 = arrs["atr14"].astype(float)
    ema20 = arrs["ema20"].astype(float)
    ema50 = arrs["ema50"].astype(float)
    ema96 = arrs["ema96"].astype(float)
    slong = arrs["score_long"].astype(float)
    sshort = arrs["score_short"].astype(float)
    u = arrs["u"].astype(float)
    c_conf = arrs["C"].astype(float)
    b_bull = arrs["b_bull"].astype(float)
    b_bear = arrs["b_bear"].astype(float)
    vol_ratio = arrs["vol_ratio"].astype(float)
    clv = arrs["clv"].astype(float)
    atr_ratio = arrs["atr_ratio"].astype(float)
    n = len(close)
    d = np.where(slong > sshort, 1.0, np.where(sshort > slong, -1.0, 0.0))
    eps = 1e-12
    atr_safe = np.where(atr14 > eps, atr14, np.nan)
    close_safe = np.where(close > eps, close, np.nan)
    ret1 = np.full(n, np.nan)
    ret4 = np.full(n, np.nan)
    ret16 = np.full(n, np.nan)
    ret1[1:] = close[1:] / close[:-1] - 1.0
    ret4[4:] = close[4:] / close[:-4] - 1.0
    ret16[16:] = close[16:] / close[:-16] - 1.0
    feats = np.column_stack([
        np.maximum(slong, sshort) / 100.0,
        np.minimum(slong, sshort) / 100.0,
        u,
        c_conf,
        np.maximum(b_bull, b_bear),
        atr_ratio,
        np.clip(vol_ratio, 0.0, 6.0),
        d * clv,
        d * (close - ema20) / atr_safe,
        d * (close - ema50) / atr_safe,
        d * (close - ema96) / atr_safe,
        d * ret1 * close_safe / atr_safe,
        d * ret4 * close_safe / atr_safe,
        d * ret16 * close_safe / atr_safe,
        (high - low) / atr_safe,
    ])
    feats = np.where(np.isfinite(feats), feats, np.nan)
    return feats.astype(np.float64)


def _feature_matrix_one(arrs: dict, i: int, d: int) -> np.ndarray:
    close = float(arrs["close"][i])
    high = float(arrs["high"][i])
    low = float(arrs["low"][i])
    atr14 = float(arrs["atr14"][i])
    ema20 = float(arrs["ema20"][i])
    ema50 = float(arrs["ema50"][i])
    ema96 = float(arrs["ema96"][i])
    slong = float(arrs["score_long"][i])
    sshort = float(arrs["score_short"][i])
    u = float(arrs["u"][i])
    c_conf = float(arrs["C"][i])
    b_bull = float(arrs["b_bull"][i])
    b_bear = float(arrs["b_bear"][i])
    vol_ratio = float(arrs["vol_ratio"][i])
    clv = float(arrs["clv"][i])
    atr_ratio = float(arrs["atr_ratio"][i])

    def ret(k: int) -> float:
        j = i - k
        if j < 0 or close <= 0:
            return np.nan
        prev = float(arrs["close"][j])
        return close / prev - 1.0 if prev > 0 else np.nan

    atr_safe = atr14 if atr14 > 1e-12 else np.nan
    close_safe = close if close > 1e-12 else np.nan
    vals = [
        max(slong, sshort) / 100.0,
        min(slong, sshort) / 100.0,
        u,
        c_conf,
        max(b_bull, b_bear),
        atr_ratio,
        min(max(vol_ratio, 0.0), 6.0),
        d * clv,
        d * (close - ema20) / atr_safe,
        d * (close - ema50) / atr_safe,
        d * (close - ema96) / atr_safe,
        d * ret(1) * close_safe / atr_safe,
        d * ret(4) * close_safe / atr_safe,
        d * ret(16) * close_safe / atr_safe,
        (high - low) / atr_safe,
    ]
    arr = np.array(vals, dtype=np.float64)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _simulate_outcome(arrs: dict, i: int, d: int, spec: dict) -> Optional[dict]:
    """Triple-barrier net-R outcome of the SMC candidate at bar i (long d=+1)."""
    n = len(arrs["close"])
    close = arrs["close"]
    high = arrs["high"]
    low = arrs["low"]
    atr14 = float(arrs["atr14"][i])
    close_i = float(close[i])
    sl_dist = max(1.5 * atr14, 0.005 * close_i)
    if not (sl_dist > 0) or i + 1 >= n:
        return None
    from smc.simulator import round_price
    px_limit = round_price(close_i - d * 0.20 * atr14, spec)
    fill_j = None
    for j in range(i + 1, min(i + 4, n)):
        if d == 1 and float(low[j]) <= px_limit:
            fill_j = j
            break
        if d == -1 and float(high[j]) >= px_limit:
            fill_j = j
            break
    if fill_j is None:
        return None
    entry_px = px_limit
    sl = entry_px - d * sl_dist
    tp1 = entry_px + d * TP1_R * sl_dist
    tp2 = entry_px + d * TP2_R * sl_dist

    def leg(trigger_px: float, qty: float, maker: bool) -> tuple[float, float]:
        if maker:
            px = trigger_px
            fee = px * qty * MAKER_RATE
        else:
            px = trigger_px * (1.0 - d * SLIP)
            fee = px * qty * TAKER_RATE
        gross = (px - entry_px) * d * qty
        return gross, fee

    entry_fee = entry_px * MAKER_RATE
    legs: list[tuple[float, float]] = []
    done = False
    tp1_filled = False
    armed = False
    exit_bar = None
    for k in range(fill_j + 1, min(fill_j + HOLD_BARS, n)):
        h = float(high[k])
        l = float(low[k])
        hit_sl = (l <= sl) if d == 1 else (h >= sl)
        hit_tp1 = (h >= tp1) if d == 1 else (l <= tp1)
        hit_tp2 = (h >= tp2) if d == 1 else (l <= tp2)
        if not tp1_filled:
            if hit_sl and (hit_tp1 or hit_tp2):
                legs.append(leg(sl, 1.0, maker=False))
                exit_bar = k
                done = True
                break
            if hit_tp1:
                legs.append(leg(tp1, TP1_FRACTION, maker=True))
                tp1_filled = True
                if hit_tp2:
                    legs.append(leg(tp2, TP2_FRACTION, maker=True))
                    exit_bar = k
                    done = True
                    break
                armed = (h > tp1) if d == 1 else (l < tp1)
                continue
            if hit_sl:
                legs.append(leg(sl, 1.0, maker=False))
                exit_bar = k
                done = True
                break
        else:
            fb = armed and ((l <= tp1) if d == 1 else (h >= tp1))
            if hit_sl and (hit_tp2 or fb):
                legs.append(leg(sl, TP2_FRACTION, maker=False))
                exit_bar = k
                done = True
                break
            if hit_tp2:
                legs.append(leg(tp2, TP2_FRACTION, maker=True))
                exit_bar = k
                done = True
                break
            if fb:
                legs.append(leg(tp1, TP2_FRACTION, maker=False))
                exit_bar = k
                done = True
                break
            if hit_sl:
                legs.append(leg(sl, TP2_FRACTION, maker=False))
                exit_bar = k
                done = True
                break
            if (h > tp1) if d == 1 else (l < tp1):
                armed = True
    if not done:
        k = min(fill_j + HOLD_BARS, n) - 1
        if k <= fill_j:
            return None
        rem_qty = 1.0 if not tp1_filled else TP2_FRACTION
        px = float(close[k]) * (1.0 - d * SLIP)
        fee = px * rem_qty * TAKER_RATE
        gross = (px - entry_px) * d * rem_qty
        legs.append((gross, fee))
        exit_bar = k
    gross_total = sum(g for g, _ in legs)
    fee_total = entry_fee + sum(f for _, f in legs)
    net_pnl = gross_total - fee_total
    r_net = net_pnl / sl_dist
    return {
        "entry_ts_ms": int(arrs["close_ms"][fill_j]),
        "outcome_close_ms": int(arrs["close_ms"][exit_bar]),
        "entry_px": entry_px,
        "net_r": float(r_net),
        "y": int(r_net > 0),
    }


def _build_dataset(market) -> list[dict]:
    """Build all candidate samples + triple-barrier labels once (causal features)."""
    samples: list[dict] = []
    cs_feats = _cross_sectional_features(market)
    for s in specs.SYMBOLS:
        arrs = {k: np.asarray(v) for k, v in market.cols[s].items()}
        close_ms = arrs["close_ms"].astype(np.int64)
        sl = arrs["score_long"].astype(float)
        ss = arrs["score_short"].astype(float)
        u = arrs["u"].astype(float)
        c_conf = arrs["C"].astype(float)
        bb = arrs["b_bull"].astype(float)
        be = arrs["b_bear"].astype(float)
        ready = arrs["ready"].astype(bool)
        long_ok = (sl >= POOL_SCORE_MIN) & (sl > ss)
        short_ok = (ss >= POOL_SCORE_MIN) & (ss > sl)
        gate_ok = (u <= POOL_U_MAX) & (c_conf < POOL_C_MAX) & (np.maximum(bb, be) >= POOL_BELIEF_MIN)
        in_range = (close_ms >= WINDOW_MIN) & (close_ms < WINDOW_MAX)
        cand_idx = np.flatnonzero(ready & gate_ok & (long_ok | short_ok) & in_range)
        spec = specs.INSTRUMENT_SPECS[s]
        for i in cand_idx:
            i = int(i)
            d = 1 if long_ok[i] else -1
            w = _window_weight(int(close_ms[i]))
            out = _simulate_outcome(arrs, i, d, spec)
            if out is None:
                continue
            samples.append({
                "symbol": s,
                "direction": d,
                "feature_close_ms": int(close_ms[i]),
                "window_weight": float(w),
                "x": np.concatenate([_feature_matrix_one(arrs, i, d), cs_feats[s][i]]),
                **out,
            })
    for s in specs.SYMBOLS:
        sub = sorted([r for r in samples if r["symbol"] == s],
                     key=lambda r: (r["entry_ts_ms"], r["outcome_close_ms"]))
        heap: list[int] = []
        for r in sub:
            while heap and heap[0] <= r["entry_ts_ms"]:
                heapq.heappop(heap)
            heapq.heappush(heap, r["outcome_close_ms"])
            r["uniqueness"] = 1.0 / max(1, len(heap))
            r["weight"] = r["window_weight"] * r["uniqueness"]
    return samples


def _select_base_gate(market, cutoff_ms: int) -> dict:
    """Select retrainable SMC gate params on the 30-day validation window."""
    from smc import metrics, simulator
    from smc import params as smc_params
    val_start = cutoff_ms - VAL_DAYS * DAY_MS
    val_end = cutoff_ms - VAL_GAP_MS
    best_obj = -1e18
    best_cfg = None
    best_n = 0
    for u in GRID_U:
        for c in GRID_C:
            for ms in GRID_SCORE:
                p = candidate_params(2.0)
                p.u_max = u
                p.c_max = c
                p.min_score = {s: ms for s in specs.SYMBOLS}
                res = simulator.SMCBacktester(market, p).run(val_start, val_end, collect_signals=False)
                mm = metrics.round_metrics(res["rounds"])
                if mm["trades"] < 20:
                    continue
                obj = float(mm["net_expectancy_wilson_lb"])
                if obj > best_obj:
                    best_obj, best_cfg, best_n = obj, (float(u), float(c), float(ms)), int(mm["trades"])
    if best_cfg is None:
        best_cfg = (0.30, 0.30, 60.0)
    # Coordinate refinement of per-symbol min_score on the same validation
    # window (per-symbol min_score over the three-instrument universe).
    u_b, c_b, ms_b = best_cfg
    ms_map = {s: float(ms_b) for s in specs.SYMBOLS}
    best_mm = None

    def _eval_validation(ms_d: dict):
        p = candidate_params(2.0)
        p.u_max = u_b
        p.c_max = c_b
        p.min_score = {s: float(v) for s, v in ms_d.items()}
        res = simulator.SMCBacktester(market, p).run(val_start, val_end, collect_signals=False)
        return metrics.round_metrics(res["rounds"])

    best_mm = _eval_validation(ms_map)
    best_lcb = float(best_mm["net_expectancy_wilson_lb"])
    for _ in range(2):
        changed = False
        for s in specs.SYMBOLS:
            for val in (50.0, 58.0, 60.0):
                trial = dict(ms_map)
                trial[s] = val
                mm = _eval_validation(trial)
                lcb = float(mm["net_expectancy_wilson_lb"])
                if mm["trades"] >= 20 and lcb > best_lcb + 1e-9:
                    best_lcb = lcb
                    ms_map = trial
                    best_mm = mm
                    changed = True
        if not changed:
            break
    return {
        "u_max": u_b, "c_max": c_b, "min_score": float(ms_b),
        "min_score_map": {k: float(v) for k, v in ms_map.items()},
        "val_trades": int(best_mm["trades"]) if best_mm is not None else best_n,
        "val_ev_lcb": float(best_lcb if best_mm is not None else (best_obj if best_obj > -1e17 else 0.0)),
    }


def _platt_calibrate(p_raw: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Fit sigmoid(a*logit(p)+b) on validation scores; returns (a, b)."""
    from sklearn.linear_model import LogisticRegression
    p = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
    lr.fit(z, y, sample_weight=w)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _fit_fold(market, samples: list[dict], cutoff_ms: int) -> dict:
    """Fit base gate + meta model strictly on labels matured before cutoff."""
    info: dict = {"cutoff_ms": int(cutoff_ms)}
    base = _select_base_gate(market, cutoff_ms)
    info["base_gate"] = base
    u, c, ms = base["u_max"], base["c_max"], base["min_score"]
    ms_map = base.get("min_score_map") or {s: float(ms) for s in specs.SYMBOLS}
    sub = [r for r in samples
           if r["x"][2] <= u + 1e-12 and r["x"][3] < c + 1e-12
           and r["x"][0] >= ms_map[r["symbol"]] / 100.0 - 1e-12]
    elig = [r for r in sub
            if r["feature_close_ms"] < cutoff_ms - PURGE_MS
            and r["outcome_close_ms"] <= cutoff_ms - EMBARGO_MS]
    info["n_eligible"] = len(elig)
    if len(elig) < 200:
        info["reason"] = "insufficient_eligible"
        return {"base": base, "model": None, "threshold": None, "calib": (1.0, 0.0), "info": info}
    val_floor = cutoff_ms - VAL_DAYS * DAY_MS
    val_ceiling = cutoff_ms - VAL_GAP_MS
    tr = [r for r in elig if r["outcome_close_ms"] < val_floor and r["window_weight"] > 0]
    val = [r for r in elig if val_floor <= r["outcome_close_ms"] < val_ceiling]
    if len(tr) < 150 or len(val) < 60:
        ordered = sorted(elig, key=lambda r: r["outcome_close_ms"])
        n_val = max(30, int(0.20 * len(ordered)))
        val = ordered[-n_val:]
        tr = [r for r in ordered[:-n_val] if r["window_weight"] > 0]
    info.update({"n_train": len(tr), "n_val": len(val)})
    X_tr = np.vstack([r["x"] for r in tr])
    r_tr = np.array([r["net_r"] for r in tr], dtype=float)
    y_tr = np.array([r["y"] for r in tr], dtype=int)
    w_tr = np.array([r["weight"] for r in tr], dtype=float)
    X_val = np.vstack([r["x"] for r in val])
    r_val = np.array([r["net_r"] for r in val], dtype=float)
    y_val = np.array([r["y"] for r in val], dtype=int)
    w_val = np.array([r["weight"] for r in val], dtype=float)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2:
        info["reason"] = "single_class"
        return {"base": base, "model": None, "threshold": None, "calib": (1.0, 0.0), "info": info}

    from lightgbm import LGBMRegressor, LGBMClassifier

    def _mk_reg(v: dict) -> LGBMRegressor:
        kw = dict(
            n_estimators=v["nest"], learning_rate=0.03, num_leaves=v["leaves"], max_depth=3,
            min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=1, verbose=-1,
        )
        if v["objective"] == "l1":
            kw["objective"] = "regression_l1"
        elif v["objective"] == "huber":
            kw["objective"] = "huber"
            kw["alpha"] = 1.0
        elif v["objective"] == "quantile":
            kw["objective"] = "quantile"
            kw["alpha"] = float(v.get("alpha", 0.5))
        return LGBMRegressor(**kw)

    packs = []
    val_variants = []
    for v in VARIANTS:
        reg = _mk_reg(v)
        reg.fit(X_tr, r_tr, sample_weight=w_tr)
        p_val = reg.predict(X_val)
        q_hi = max(0.0, 1.0 - v["min_frac"])
        grid = sorted(set(float(np.quantile(p_val, q)) for q in np.linspace(0.0, q_hi, 101)))
        min_n = max(MIN_VAL_TRADES, int(v["min_frac"] * len(val)))
        best_obj, best_t, best_n, best_se = -1e18, None, 0, 0.0
        for t in grid:
            mask = p_val >= t
            n_sel = int(mask.sum())
            if n_sel < min_n:
                continue
            vals = r_val[mask]
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1)) if n_sel > 1 else 0.0
            se = sd / math.sqrt(n_sel)
            obj = mean - se
            if obj > best_obj:
                best_obj, best_t, best_n, best_se = obj, float(t), n_sel, float(se)
        if best_t is None:
            best_t = float(grid[0])
            mask = p_val >= best_t
            best_n = int(mask.sum())
            vals = r_val[mask]
            best_obj = float(vals.mean()) if best_n else 0.0
            best_se = float(vals.std(ddof=1) / math.sqrt(best_n)) if best_n > 1 else 0.0
        val_variants.append({"variant": v["name"], "val_obj": round(float(best_obj), 5),
                             "val_se": round(float(best_se), 5),
                             "val_selected_trades": int(best_n)})
        packs.append({"obj": float(best_obj), "se": float(best_se), "t": float(best_t),
                      "n": int(best_n), "model": reg, "p_val": p_val, "variant": v})
    if not packs:
        info["reason"] = "no_variants"
        return {"base": base, "model": None, "threshold": None, "calib": (1.0, 0.0), "info": info}
    base_pack = next((p for p in packs if p["variant"]["name"] == BASELINE_VARIANT), None)
    if ONE_SE_MARGIN and base_pack is not None:
        # Parsimony / one-standard-error rule: keep the simple baseline variant
        # unless a more complex variant beats it by at least one validation SE.
        margin = base_pack["obj"] + base_pack["se"]
        challengers = [p for p in packs if p["variant"]["name"] != BASELINE_VARIANT
                       and p["obj"] > margin]
        best_pack = max(challengers, key=lambda p: p["obj"]) if challengers else base_pack
        info["variant_one_se_baseline"] = base_pack["variant"]["name"]
        info["variant_one_se_margin"] = float(margin)
    else:
        best_pack = max(packs, key=lambda p: p["obj"])
    reg = best_pack["model"]
    p_val = best_pack["p_val"]
    best_t = best_pack["t"]
    best_n = best_pack["n"]
    best_obj = best_pack["obj"]
    # calibrated win probability (diagnostic; not used to gate)
    clf = LGBMClassifier(
        n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=1, verbose=-1,
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    p_clf_val = clf.predict_proba(X_val)[:, 1]
    calib = _platt_calibrate(p_clf_val, y_val, w_val)
    p_cal = 1.0 / (1.0 + np.exp(-(calib[0] * np.log(np.clip(p_clf_val, 1e-6, 1 - 1e-6) /
                                                       (1 - np.clip(p_clf_val, 1e-6, 1 - 1e-6))) + calib[1])))
    info.update({
        "variant": best_pack["variant"]["name"],
        "variant_validation": val_variants,
        "threshold": best_t,
        "val_selected_trades": int(best_n),
        "val_selected_fraction": round(best_n / max(1, len(val)), 4),
        "val_selected_mean_r": float(r_val[p_val >= best_t].mean()) if best_n else 0.0,
        "val_selected_obj": float(best_obj),
        "val_calibrated_win_rate": float(p_cal.mean()),
        "val_actual_win_rate": float(y_val.mean()),
        "val_reg_quantile_min": float(np.quantile(p_val, 0.10)),
    })
    return {"base": base, "model": reg, "threshold": float(best_t),
            "clf": clf, "calib": calib, "info": info}


def _predict_batch(fold: dict, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0, dtype=float)
    p = fold["model"].predict(X)
    bad = ~np.all(np.isfinite(X), axis=1)
    return np.where(bad, -1e9, p)


def build_signal_fn(
    *,
    market,
    slice_name: str,
    split: str = "OOS",
    slice_start_ms: int,
    boundary_ms: int,
    end_ms: int,
    eval_start_ms: Optional[int] = None,
    eval_end_ms: Optional[int] = None,
) -> Optional[Callable]:
    """Return gating signal_fn trained causally before the fold cutoff."""
    cutoff_ms = boundary_ms if split == "OOS" else slice_start_ms
    key_data = (str(specs.BYBIT_DATA_ROOT), int(len(market.close_ms)))
    if key_data not in _DATASET_CACHE:
        _DATASET_CACHE[key_data] = _build_dataset(market)
    samples = _DATASET_CACHE[key_data]

    key_fold = (key_data, int(cutoff_ms))
    if key_fold not in _FOLD_CACHE:
        fold = _fit_fold(market, samples, cutoff_ms)
        _FOLD_CACHE[key_fold] = fold
        _DIAGNOSTICS[f"{cutoff_ms}"] = fold["info"]
    fold = _FOLD_CACHE[key_fold]
    if fold["model"] is None:
        return None
    threshold = float(fold["threshold"])
    base = fold["base"]
    u_sel, c_sel, ms_sel = base["u_max"], base["c_max"], base["min_score"]
    ms_sel_map = base.get("min_score_map") or {s: float(ms_sel) for s in specs.SYMBOLS}

    ev_lo = int(eval_start_ms if eval_start_ms is not None else cutoff_ms)
    ev_hi = int(eval_end_ms if eval_end_ms is not None else end_ms)
    lo = int(np.searchsorted(market.close_ms, ev_lo, side="left"))
    hi = int(np.searchsorted(market.close_ms, ev_hi, side="left"))
    key_gate = (key_fold, lo, hi)
    if key_gate not in _GATE_CACHE:
        allowed = {}
        cs_feats = _cross_sectional_features(market)
        for s in specs.SYMBOLS:
            arrs = {k: np.asarray(v) for k, v in market.cols[s].items()}
            feats = np.hstack([_feature_matrix(s, arrs), cs_feats[s]])[lo:hi]
            p = _predict_batch(fold, feats)
            allowed[s] = np.zeros(len(market.close_ms), dtype=bool)
            allowed[s][lo:hi] = p >= threshold
        _GATE_CACHE[key_gate] = allowed
    allowed = _GATE_CACHE[key_gate]

    def _fn(sym: str, i: int, ts_ms: int, bt) -> "tuple | None":
        cols = bt.c
        sl_s = float(cols[sym]["score_long"][i])
        ss_s = float(cols[sym]["score_short"][i])
        p = bt.p
        ms_req = ms_sel_map.get(sym, ms_sel)
        if sl_s >= ms_req and sl_s > ss_s:
            direction, score = 1, sl_s
        elif ss_s >= ms_req and ss_s > sl_s:
            direction, score = -1, ss_s
        else:
            return None
        u_val = float(cols[sym]["u"][i])
        c_val = float(cols[sym]["C"][i])
        if not (u_val <= u_sel and c_val < c_sel
                and max(float(cols[sym]["b_bull"][i]), float(cols[sym]["b_bear"][i])) >= 0.50):
            return None
        if not bool(allowed[sym][i]):
            return None
        atr_sig = float(cols[sym]["atr14"][i])
        c_close = float(cols[sym]["close"][i])
        sl_dist = max(atr_sig * p.sl_atr_mult, c_close * p.sl_floor_pct)
        return (direction, score, sl_dist, atr_sig)

    return _fn


def diagnostics() -> dict:
    """Return per-fold selection/training diagnostics for audit artifacts."""
    return {"description": DESCRIPTION, "folds": _DIAGNOSTICS}
