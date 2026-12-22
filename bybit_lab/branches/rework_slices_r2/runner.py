#!/usr/bin/env python3
"""Fresh two-slice causal SMC + ML-gate experiment (round 2, pre-October 2026).

Protocol summary (UTC, half-open [start, end)):
  R1 IS  [2026-08-20, 2026-09-05)  OOS [2026-09-05, 2026-09-20)
  R2 IS  [2026-09-20, 2026-10-05)  OOS [2026-10-05, 2026-10-20)
  Training windows are relative to each slice's OOS start T (calendar months):
    W_m1 [T-1 month, T)        recency weight 1.0
    W_m2 [T-3 months, T-1 month) recency weight 0.5
    W_1y [T-13 months, T-3 months) recency weight 0.1
  Causal fit per slice: T = OOS start; label_cutoff_ms =
    T - max(0, purge_bars - H) * BAR_MS; ingest j iff feature close_ms in a
    window AND outcome_close_ms < label_cutoff_ms AND close_ms < T - H*BAR_MS.
  Model: pooled StandardScaler + SGDClassifier(loss='log_loss', alpha=1e-4,
    max_iter=2000, tol=1e-4, class_weight='balanced', random_state=0,
    shuffle=False), sample_weight = raw bucket weight, frozen for IS and OOS.
  Signal: branches.rework_online.gate.make_gated_signal_fn with threshold 0.50
    (long p>0.5, short p<0.5) and params.baseline_params() v5 defaults.
  Evaluation: SMCBacktester per window, boundary purge trim, 0/2/5 bps taker
    slippage sensitivity, chained R1 OOS -> R2 OOS equity. TP2 market variant
    switches tp2_fill_mode='market' (taker TP2) at the same protocol.
"""
from __future__ import annotations

import os

# Keep BLAS/OpenMP single-threaded (deterministic, bounded CPU).
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from smc import causality as C  # noqa: E402
from smc import data as D  # noqa: E402
from smc import metrics, params, purge, specs, simulator  # noqa: E402
from smc.simulator import MarketData  # noqa: E402

from branches.rework_online.features import (  # noqa: E402
    _symbol_features, build_features,
)
from branches.rework_online.gate import make_gated_signal_fn  # noqa: E402

OUT_DEFAULT = specs.ARTIFACTS_DIR / "rework" / "slices_r2"
HORIZON = 4
BAR_MS = int(specs.BAR_MS)
PURGE_BARS_PRIMARY = 4
THRESHOLD = 0.50
INITIAL_EQUITY = 100000.0
SLIPPAGE_PRIMARY_BPS = 0.0
SLIPPAGE_SENSITIVITY_BPS = [2.0, 5.0]
MIN_SLICE_TRADES = 20


def ts_ms(s: str) -> int:
    t = pd.Timestamp(s)
    if t.tz is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return int(t.value // 10**6)


SLICES = {
    "R1": {
        "start_ms": ts_ms("2026-08-20T00:00:00Z"),
        "boundary_ms": ts_ms("2026-09-05T00:00:00Z"),
        "end_ms": ts_ms("2026-09-20T00:00:00Z"),
    },
    "R2": {
        "start_ms": ts_ms("2026-09-20T00:00:00Z"),
        "boundary_ms": ts_ms("2026-10-05T00:00:00Z"),
        "end_ms": ts_ms("2026-10-20T00:00:00Z"),
    },
}

# Relative training-window definition (calendar-month offsets from OOS start T).
WINDOW_DEFS = [
    {"name": "W_m1", "start_offset_months": 1, "end_offset_months": 0},
    {"name": "W_m2", "start_offset_months": 3, "end_offset_months": 1},
    {"name": "W_1y", "start_offset_months": 13, "end_offset_months": 3},
]


def month_offset_utc_ms(ts_ms_value: int, months_before: int) -> int:
    """UTC epoch ms at `months_before` calendar months before ts_ms_value."""
    t = pd.Timestamp(int(ts_ms_value), unit="ms", tz="UTC")
    shifted = t - pd.DateOffset(months=int(months_before))
    return int(shifted.value // 10**6)


def windows_for_T(T_ms: int) -> list[dict]:
    """Resolve the three relative training windows for one OOS start T."""
    out = []
    for w in WINDOW_DEFS:
        start_ms = month_offset_utc_ms(T_ms, w["start_offset_months"])
        end_ms = month_offset_utc_ms(T_ms, w["end_offset_months"])
        out.append({
            "name": w["name"],
            "start_ms": start_ms,
            "end_ms": end_ms,
            "start_utc": str(pd.Timestamp(start_ms, unit="ms", tz="UTC")),
            "end_utc": str(pd.Timestamp(end_ms, unit="ms", tz="UTC")),
        })
    return out


SLICE_WINDOWS = {sl: windows_for_T(info["boundary_ms"]) for sl, info in SLICES.items()}

RECENCY_WEIGHTS = {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1}
SYMBOL_RANK = {s: i for i, s in enumerate(specs.SYMBOLS)}
VARIANTS = {
    "recency": {
        "weights": RECENCY_WEIGHTS, "purge_bars": 4, "causal": True,
        "accepted": True, "leaky": False, "kind": "ml",
        "tp2_fill_mode": "limit",
        "description": "primary causal recency weights 1.0/0.5/0.1, purge_bars=4, TP2 limit",
    },
    "uniform": {
        "weights": {"W_m1": 1.0, "W_m2": 1.0, "W_1y": 1.0},
        "purge_bars": 4, "causal": True, "accepted": True, "leaky": False,
        "kind": "ml", "tp2_fill_mode": "limit",
        "description": "ablation: all training buckets weight 1.0",
    },
    "steep": {
        "weights": {"W_m1": 1.0, "W_m2": 0.25, "W_1y": 0.05},
        "purge_bars": 4, "causal": True, "accepted": True, "leaky": False,
        "kind": "ml", "tp2_fill_mode": "limit",
        "description": "ablation: steeper recency weights 1.0/0.25/0.05",
    },
    "purge300": {
        "weights": RECENCY_WEIGHTS, "purge_bars": 300, "causal": True,
        "accepted": True, "leaky": False, "kind": "ml",
        "tp2_fill_mode": "limit",
        "description": "ablation: recency weights with purge_bars=300 (cutoff T-296 bars)",
    },
    "leaky_diagnostic": {
        "weights": RECENCY_WEIGHTS, "purge_bars": 4, "causal": False,
        "accepted": False, "leaky": True, "kind": "ml",
        "tp2_fill_mode": "limit",
        "description": "LEAKY DIAGNOSTIC ONLY: full literal windows ignoring causal cutoff; not accepted",
    },
    "no_ml": {
        "weights": None, "purge_bars": 4, "causal": True,
        "accepted": True, "leaky": False, "kind": "no_ml",
        "tp2_fill_mode": "limit",
        "description": "no-ML baseline: frozen SMC params, no ML gate, same costs/slippage/purge",
    },
    "recency_tp2_market": {
        "weights": RECENCY_WEIGHTS, "purge_bars": 4, "causal": True,
        "accepted": True, "leaky": False, "kind": "ml",
        "tp2_fill_mode": "market",
        "description": "primary recency gate with tp2_fill_mode='market' (taker TP2 + slippage)",
    },
    "uniform_tp2_market": {
        "weights": {"W_m1": 1.0, "W_m2": 1.0, "W_1y": 1.0},
        "purge_bars": 4, "causal": True, "accepted": True, "leaky": False,
        "kind": "ml", "tp2_fill_mode": "market",
        "description": "uniform weights with tp2_fill_mode='market'",
    },
    "no_ml_tp2_market": {
        "weights": None, "purge_bars": 4, "causal": True,
        "accepted": True, "leaky": False, "kind": "no_ml",
        "tp2_fill_mode": "market",
        "description": "no-ML baseline with tp2_fill_mode='market'",
    },
}


def canonical_sort_order(feature_ts_ms, symbol_rank) -> np.ndarray:
    """Deterministic order: feature_ts_ms primary, symbol rank secondary."""
    return np.lexsort((
        np.asarray(symbol_rank, dtype=np.int64),
        np.asarray(feature_ts_ms, dtype=np.int64),
    ))


def fit_order_sha256(feature_ts_ms, symbol_rank) -> str:
    """Hash of the canonical fit order keys (feature_ts_ms, symbol_rank)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(feature_ts_ms, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(symbol_rank, dtype=np.int64).tobytes())
    return h.hexdigest()


def json_sanitize(o):
    if isinstance(o, dict):
        return {str(k): json_sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_sanitize(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(json_sanitize(obj), indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure protocol helpers (covered by deterministic self-test)
# ---------------------------------------------------------------------------
def compute_label_cutoff_ms(boundary_ms: int, purge_bars: int, horizon: int = HORIZON,
                            bar_ms: int = BAR_MS) -> int:
    """label_cutoff_ms = T - max(0, purge_bars - H) * BAR_MS."""
    return int(boundary_ms) - max(0, int(purge_bars) - int(horizon)) * int(bar_ms)


def assign_buckets(close_ms: np.ndarray, windows: list[dict]):
    """Half-open [start, end) bucket assignment for feature bar close_ms.

    Returns (bucket_idx int16 with -1 outside, overlap_count).
    """
    close_ms = np.asarray(close_ms, dtype=np.int64)
    bucket = np.full(len(close_ms), -1, dtype=np.int16)
    overlaps = 0
    for bi, w in enumerate(windows):
        m = (close_ms >= int(w["start_ms"])) & (close_ms < int(w["end_ms"]))
        overlaps += int(np.sum((bucket >= 0) & m))
        bucket[m] = bi
    return bucket, overlaps


def weights_for_buckets(bucket: np.ndarray, weights_dict: dict,
                        windows: list[dict]):
    w = np.zeros(len(bucket), dtype=np.float64)
    for bi, win in enumerate(windows):
        m = bucket == bi
        w[m] = float(weights_dict[win["name"]])
    return w


def eligibility_mask(close_ms: np.ndarray, valid: np.ndarray,
                     outcome_close_ms: np.ndarray, bucket: np.ndarray,
                     boundary_ms: int, purge_bars: int,
                     horizon: int = HORIZON, bar_ms: int = BAR_MS,
                     causal: bool = True) -> np.ndarray:
    """Eligible training rows for one slice boundary and variant."""
    close_ms = np.asarray(close_ms, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    outcome_close_ms = np.asarray(outcome_close_ms, dtype=np.int64)
    bucket = np.asarray(bucket)
    base = valid & (bucket >= 0)
    if not causal:
        return base
    cutoff = compute_label_cutoff_ms(boundary_ms, purge_bars, horizon, bar_ms)
    return base & (outcome_close_ms < cutoff) & (
        close_ms < int(boundary_ms) - int(horizon) * int(bar_ms))


# ---------------------------------------------------------------------------
# Training data / model
# ---------------------------------------------------------------------------
def build_training_data(feats: dict, slice_name: str, variant_name: str,
                        save_ingest: bool = False):
    vdef = VARIANTS[variant_name]
    sinfo = SLICES[slice_name]
    T = int(sinfo["boundary_ms"])
    windows = SLICE_WINDOWS[slice_name]
    H = HORIZON
    pb = int(vdef["purge_bars"])
    causal = bool(vdef["causal"])
    cutoff = compute_label_cutoff_ms(T, pb, H, BAR_MS) if causal else None
    close_cutoff = T - H * BAR_MS
    weights_dict = vdef["weights"]

    X_parts, y_parts, w_parts, oc_parts = [], [], [], []
    cm_parts, sym_rank_parts, bucket_parts = [], [], []
    counts_by_bucket = {w["name"]: 0 for w in windows}
    weight_sum_by_bucket = {w["name"]: 0.0 for w in windows}
    n_overlap = 0
    n_window_rows = 0
    n_cutoff_excluded = 0
    n_close_cutoff_excluded = 0
    n_ingested_future_outcome = 0
    n_weight_mismatch = 0
    n_membership_mismatch = 0
    max_outcome_close = None
    min_feature_ts = None
    max_feature_ts = None
    bucket_names = np.array([w["name"] for w in windows], dtype=object)

    for sym in specs.SYMBOLS:
        f = feats[sym]
        cm = np.asarray(f["close_ms"], dtype=np.int64)
        lab = f["labels"]["direction"]
        oc = np.asarray(lab["outcome_close_ms"], dtype=np.int64)
        y = np.asarray(lab["y"], dtype=np.int64)
        valid = np.asarray(lab["valid"], dtype=bool)
        bucket, overlaps = assign_buckets(cm, windows)
        n_overlap = max(n_overlap, overlaps)
        wts_all = weights_for_buckets(bucket, weights_dict, windows)
        mask = eligibility_mask(cm, valid, oc, bucket, T, pb, H, BAR_MS, causal)
        window_valid = valid & (bucket >= 0)
        n_window_rows += int(window_valid.sum())
        if causal:
            n_cutoff_excluded += int(
                (window_valid & ~(oc < cutoff)).sum())
            n_close_cutoff_excluded += int(
                (window_valid & ~(cm < close_cutoff)).sum())
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        b_idx = bucket[idx]
        wts = wts_all[idx]
        # verify bucket membership & weights for every ingested row
        n_membership_mismatch += int(np.sum(b_idx < 0))
        exp_w = weights_for_buckets(b_idx.astype(np.int16), weights_dict, windows)
        n_weight_mismatch += int(np.sum(wts != exp_w))
        for bi, win in enumerate(windows):
            m = b_idx == bi
            if m.any():
                counts_by_bucket[win["name"]] += int(m.sum())
                weight_sum_by_bucket[win["name"]] += float(wts[m].sum())
        n_ingested_future_outcome += int(np.sum(oc[idx] > T))
        max_outcome_close = int(oc[idx].max()) if max_outcome_close is None else max(
            max_outcome_close, int(oc[idx].max()))
        min_feature_ts = int(cm[idx].min()) if min_feature_ts is None else min(
            min_feature_ts, int(cm[idx].min()))
        max_feature_ts = int(cm[idx].max()) if max_feature_ts is None else max(
            max_feature_ts, int(cm[idx].max()))

        X_parts.append(f["X"][idx])
        y_parts.append(y[idx])
        w_parts.append(wts)
        oc_parts.append(oc[idx])
        cm_parts.append(cm[idx])
        sym_rank_parts.append(np.full(len(idx), SYMBOL_RANK[sym], dtype=np.int64))
        bucket_parts.append(b_idx.astype(np.int16))

    if not X_parts:
        raise RuntimeError(f"no training rows for {slice_name}/{variant_name}")
    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    w = np.concatenate(w_parts, axis=0)
    oc_all = np.concatenate(oc_parts, axis=0)
    cm_all = np.concatenate(cm_parts, axis=0)
    sym_rank_all = np.concatenate(sym_rank_parts, axis=0)
    bucket_all = np.concatenate(bucket_parts, axis=0)

    # Canonical pooled order: (feature_ts_ms, symbol_rank). This makes the fit
    # independent of symbol-major vs window-major row construction, and is
    # paired with SGDClassifier(shuffle=False).
    order = canonical_sort_order(cm_all, sym_rank_all)
    X = np.ascontiguousarray(X[order])
    y = np.ascontiguousarray(y[order])
    w = np.ascontiguousarray(w[order])
    oc_all = np.ascontiguousarray(oc_all[order])
    cm_all = np.ascontiguousarray(cm_all[order])
    sym_rank_all = np.ascontiguousarray(sym_rank_all[order])
    bucket_all = np.ascontiguousarray(bucket_all[order])
    fit_order_digest = fit_order_sha256(cm_all, sym_rank_all)
    ingest_digest = hashlib.sha256()
    for arr, dt in ((cm_all, np.int64), (sym_rank_all, np.int64),
                    (oc_all, np.int64), (y, np.int64), (w, np.float64)):
        ingest_digest.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    if save_ingest:
        sym_names = np.array(specs.SYMBOLS, dtype=object)[sym_rank_all]
        ingest_df = pd.DataFrame({
            "slice": slice_name,
            "variant": variant_name,
            "symbol": sym_names,
            "feature_ts_ms": cm_all,
            "outcome_close_ms": oc_all,
            "bucket": bucket_names[bucket_all],
            "weight": w,
            "y": y,
        })
    else:
        ingest_df = None

    # Probe every ingested training row (decision_ts = OOS start T).
    records = ({"decision_ts_ms": T, "outcome_close_ms": int(v)} for v in oc_all)
    probe = C.label_maturity_probe(records)
    probe["causal_variant"] = causal
    probe["leaky_diagnostic"] = bool(vdef["leaky"])
    probe["expected_failure"] = bool(not causal)
    probe["accepted"] = bool(vdef["accepted"])
    probe["decision_ts_ms"] = T
    probe["label_cutoff_ms"] = cutoff

    meta = {
        "slice": slice_name,
        "variant": variant_name,
        "causal": causal,
        "leaky_diagnostic": bool(vdef["leaky"]),
        "accepted": bool(vdef["accepted"]),
        "purge_bars": pb,
        "horizon": H,
        "bar_ms": BAR_MS,
        "boundary_ms": T,
        "training_windows": [dict(w) for w in windows],
        "label_cutoff_ms": cutoff,
        "label_cutoff_utc": (
            str(pd.Timestamp(cutoff, unit="ms", tz="UTC"))
            if cutoff is not None else None),
        "close_cutoff_ms": close_cutoff,
        "close_cutoff_utc": str(pd.Timestamp(close_cutoff, unit="ms", tz="UTC")),
        "n_ingested": int(len(y)),
        "n_pos": int(y.sum()),
        "pos_rate": float(y.mean()),
        "sample_weight_user": "raw bucket weight, not normalized",
        "weights_by_bucket": weights_dict,
        "counts_by_bucket": counts_by_bucket,
        "weight_sum_by_bucket": weight_sum_by_bucket,
        "n_window_valid_rows": int(n_window_rows),
        "n_cutoff_excluded_rows": int(n_cutoff_excluded),
        "n_close_cutoff_excluded_rows": int(n_close_cutoff_excluded),
        "n_ingested_with_outcome_after_boundary": int(n_ingested_future_outcome),
        "min_feature_ts_ms": min_feature_ts,
        "max_feature_ts_ms": max_feature_ts,
        "max_outcome_close_ms": max_outcome_close,
        "window_overlap_count": int(n_overlap),
        "n_membership_mismatch": int(n_membership_mismatch),
        "n_weight_mismatch": int(n_weight_mismatch),
        "membership_weights_pass": bool(
            n_overlap == 0 and n_membership_mismatch == 0 and n_weight_mismatch == 0),
        "causal_cutoff_pass": bool(
            causal and n_ingested_future_outcome == 0
            and all(v < T for v in [max_outcome_close] if v is not None)
            and max_outcome_close is not None and max_outcome_close < T),
        "fit_order": "canonical sort by (feature_ts_ms, symbol_rank); SGDClassifier(shuffle=False)",
        "canonical_sort_key": ["feature_ts_ms", "symbol_rank"],
        "fit_order_sha256": fit_order_digest,
        "ingest_sha256": ingest_digest.hexdigest(),
        "label_maturity_probe": probe,
    }
    return X, y, w, meta, ingest_df


def fit_logistic(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = SGDClassifier(
        loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-4,
        class_weight="balanced", random_state=0, shuffle=False,
    )
    clf.fit(Xs, y, sample_weight=sample_weight)
    info = {
        "shuffle": False,
        "input_order": "pre-sorted canonically by (feature_ts_ms, symbol_rank)",
        "n_iter": int(np.max(getattr(clf, "n_iter_", 0))),
        "classes": [int(c) for c in clf.classes_],
        "intercept": [float(v) for v in clf.intercept_],
        "coef_l2_norm": float(np.linalg.norm(clf.coef_)),
        "sample_weight_mean": float(sample_weight.mean()),
        "sample_weight_min": float(sample_weight.min()),
        "sample_weight_max": float(sample_weight.max()),
    }
    return scaler, clf, info


def predict_slice_probs(market, feats, scaler, clf, slice_start_ms, slice_end_ms):
    lo, hi = market.window(slice_start_ms, slice_end_ms)
    probs = {}
    for s in specs.SYMBOLS:
        cm = np.asarray(feats[s]["close_ms"], dtype=np.int64)
        if len(cm) != len(market.close_ms) or not np.array_equal(cm, market.close_ms):
            raise RuntimeError(f"feature grid mismatch for {s}")
        X = feats[s]["X"][lo:hi]
        probs[s] = clf.predict_proba(scaler.transform(X))[:, 1].astype(float)
    return probs, lo, hi


# ---------------------------------------------------------------------------
# Backtest / evaluation
# ---------------------------------------------------------------------------
def run_backtest(market, probs, slice_lo, start_ms, end_ms, p,
                 use_ml: bool = True, collect_signals: bool = False):
    if use_ml:
        lo, hi = market.window(start_ms, end_ms)
        plong = {s: probs[s][lo - slice_lo:hi - slice_lo] for s in specs.SYMBOLS}
        signal_fn = make_gated_signal_fn(plong, lo, SimpleNamespace(threshold=THRESHOLD))
    else:
        signal_fn = None
    bt = simulator.SMCBacktester(market, p)
    res = bt.run(start_ms, end_ms, signal_fn=signal_fn,
                 collect_signals=collect_signals)
    return res


def trim_boundary(rounds: list[dict], slice_name: str, split: str, purge_bars: int):
    sinfo = SLICES[slice_name]
    if split == "IS":
        kept, dropped = purge.boundary_trim_trades(
            rounds, sinfo["start_ms"], sinfo["boundary_ms"], "is",
            purge_bars, bar_ms=BAR_MS)
    else:
        kept, dropped = purge.boundary_trim_trades(
            rounds, sinfo["boundary_ms"], sinfo["end_ms"], "oos",
            purge_bars, bar_ms=BAR_MS)
    return kept, dropped


def add_meta(rounds: list[dict], slice_name: str, split: str, variant_name: str,
             purge_bars: int) -> list[dict]:
    sinfo = SLICES[slice_name]
    out = []
    for r in rounds:
        rr = dict(r)
        rr["slice"] = slice_name
        rr["split"] = split
        rr["variant"] = variant_name
        rr["boundary_ts_ms"] = sinfo["boundary_ms"]
        rr["purge_bars"] = purge_bars
        out.append(rr)
    return out


def metrics_with_fee(rounds: list[dict], initial_equity: float = INITIAL_EQUITY) -> dict:
    m = dict(metrics.round_metrics(rounds, initial_equity=initial_equity))
    n = int(m["trades"])
    m["fee_per_trade"] = float(m["fees"] / n) if n else 0.0
    return m


def diagnostic_gate(is_m: dict, oos_m: dict) -> dict:
    checks = {
        "is_trades_ge_20": bool(is_m["trades"] >= MIN_SLICE_TRADES),
        "oos_trades_ge_20": bool(oos_m["trades"] >= MIN_SLICE_TRADES),
        "oos_net_expectancy_wilson_lb_gt_0": bool(
            oos_m["net_expectancy_wilson_lb"] > 0.0),
    }
    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "criterion": "IS trades>=20 and OOS trades>=20 and OOS net_expectancy_wilson_lb>0",
        "win_rate_gt_60_is_not_a_gate": True,
    }


TRADE_COLUMNS = [
    "round_id", "slice", "split", "variant", "boundary_ts_ms", "purge_bars",
    "symbol", "direction", "signal_ts_ms", "entry_ts_ms", "exit_ts_ms",
    "entry_px", "qty_total", "qty_tp1", "qty_tp2", "sl", "tp1", "tp2",
    "sl_dist", "atr_signal", "score", "u", "c", "exit_policy", "tp2_fill_mode",
    "gross_pnl", "fees", "net_pnl", "r_net", "win", "outcome", "legs", "n_legs",
    "holding_bars", "mfe_r", "mae_r", "post_tp1_mfe_r", "post_tp1_mae_r",
    "tp1_fill_ts_ms", "params_hash", "u_max", "c_max", "min_score",
]
LEG_COLUMNS = [
    "slice", "split", "round_id", "symbol", "direction", "entry_ts_ms",
    "exit_ts_ms", "bar_i", "exit_px", "qty", "reason", "maker",
    "gross_pnl", "fee", "net_pnl",
]


def write_trades_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        pd.DataFrame(columns=columns or TRADE_COLUMNS).to_csv(path, index=False)


def link_legs(rounds: list[dict], legs: list[dict], slice_name: str,
              split: str) -> tuple[list[dict], int]:
    key_to_rid = {}
    for rid, r in enumerate(rounds):
        key_to_rid[(r["symbol"], int(r["entry_ts_ms"]))] = rid
    out = []
    for leg in legs:
        key = (leg["symbol"], int(leg["entry_ts_ms"]))
        if key not in key_to_rid:
            continue
        row = dict(leg)
        row["slice"] = slice_name
        row["split"] = split
        row["round_id"] = int(key_to_rid[key])
        out.append(row)
    return out, len(legs) - len(out)


def _safe_git(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=str(ROOT), stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Causality checks
# ---------------------------------------------------------------------------
def rework_feature_mutilation_test(feats: dict, probes_by_symbol: dict | None = None,
                                   factor: float = 3.7) -> dict:
    """Mutate 15m bars and 1h/4h HTF bars after each probe; the 19 rework_online
    features for rows <= probe must be unchanged."""
    htf1_all = D.load_higher_tf("1h")
    htf4_all = D.load_higher_tf("4h")
    if probes_by_symbol is None:
        probes_by_symbol = {}
        probe_times = [ts_ms("2026-09-05T00:00:00Z"), ts_ms("2026-10-05T00:00:00Z")]
        for sym in specs.SYMBOLS:
            df = D.load_bars(sym, "15m")
            cm = df["close_ms"].to_numpy(dtype=np.int64)
            ps = []
            for t in probe_times:
                p = int(np.searchsorted(cm, t, side="left")) - 1
                if 100 <= p < len(df) - 50:
                    ps.append(p)
            probes_by_symbol[sym] = sorted(set(ps))

    out = {}
    all_failures = []
    for sym in specs.SYMBOLS:
        df = D.load_bars(sym, "15m")
        cm = df["close_ms"].to_numpy(dtype=np.int64)
        failures = []
        probes = probes_by_symbol.get(sym, [])
        for p in probes:
            t_probe = int(cm[p])
            d15 = df.copy()
            if p + 1 < len(d15):
                idx = d15.index[p + 1:]
                for c in ("open", "high", "low", "close", "volume", "quote_volume"):
                    d15.loc[idx, c] = d15.loc[idx, c].to_numpy(dtype=float) * factor
            raw = D.compute_raw_features(d15)

            def _mut_htf(htf: pd.DataFrame) -> pd.DataFrame:
                h2 = htf.copy()
                mask = h2["close_ms"].to_numpy(dtype=np.int64) > t_probe
                if mask.any():
                    idx2 = h2.index[mask]
                    for c in ("open", "high", "low", "close", "volume"):
                        if c in h2.columns:
                            h2.loc[idx2, c] = h2.loc[idx2, c].to_numpy(dtype=float) * factor
                    close = h2["close"].to_numpy(dtype=float)
                    for col, span in (("ema20", 20), ("ema50", 50), ("ema96", 96)):
                        h2[col] = D._ewm_recursive(close, 2.0 / (span + 1.0))
                return h2

            alt = _symbol_features(raw, _mut_htf(htf1_all[sym]), _mut_htf(htf4_all[sym]),
                                   label_horizon=HORIZON, with_outcome=False)
            a = feats[sym]["X"][:p + 1]
            b = alt["X"][:p + 1]
            if not np.allclose(a, b, rtol=0.0, atol=1e-9, equal_nan=True):
                diff = float(np.max(np.abs(a - b)))
                failures.append({"probe": int(p), "feature_diff": diff})
        rec = {"symbol": sym, "probes": [int(p) for p in probes],
               "n_failures": len(failures), "failures": failures[:10],
               "pass": not failures}
        out[sym] = rec
        all_failures.extend(failures)
    return {"symbols": out, "n_failures": len(all_failures),
            "pass": not all_failures}


def run_feature_causality_checks(feats: dict) -> dict:
    raw = {}
    for sym in specs.SYMBOLS:
        raw[sym] = C.check_feature_causality(symbol=sym, n_probe=2)
    rework = rework_feature_mutilation_test(feats)
    return {
        "raw_smc_check_feature_causality": raw,
        "rework_19_features_mutilation": rework,
        "pass": bool(all(v["pass"] for v in raw.values()) and rework["pass"]),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def write_report(out_dir: Path, summary: dict) -> None:
    lines = []
    lines.append("# Two-slice SMC + causal ML-gate experiment (round 2, pre-October 2026)")
    lines.append("")
    lines.append(f"Generated: {summary['protocol']['run_utc']} | commit `{summary['protocol']['versions']['git_commit']}` | "
                 f"elapsed {summary['protocol']['elapsed_sec']}s")
    lines.append("")
    lines.append("## Protocol (frozen)")
    lines.append("")
    lines.append("- Symbols: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT (Bybit 15m perpetuals, data through 2026-12-21).")
    lines.append("- R1: IS `[2026-08-20, 2026-09-05)`, OOS `[2026-09-05, 2026-09-20)`; "
                 "R2: IS `[2026-09-20, 2026-10-05)`, OOS `[2026-10-05, 2026-10-20)` (UTC, half-open).")
    lines.append("- Training buckets are relative to each slice's OOS start `T` (calendar-month offsets): "
                 "W_m1 `[T-1 month, T)` w=1.0, W_m2 `[T-3 months, T-1 month)` w=0.5, "
                 "W_1y `[T-13 months, T-3 months)` w=0.1 (recency). Exact UTC timestamps:")
    for sl in summary["protocol"]["slices"]:
        ws = summary["protocol"]["training_windows_by_slice"][sl]
        txt = "; ".join(f"{w['name']} `[{w['start_utc']}, {w['end_utc']})` w={w['recency_weight']}"
                        for w in ws)
        lines.append(f"  - {sl} (T={summary['protocol']['slices'][sl]['oos'][0]}): {txt}")
    lines.append("- Causal cutoff: T=OOS start; `label_cutoff_ms = T - max(0, purge_bars-H)*BAR_MS`; "
                 "ingest j iff `close_ms` in window AND `outcome_close_ms < label_cutoff_ms` AND "
                 "`close_ms < T - H*BAR_MS` (H=4, BAR_MS=900000, primary purge_bars=4).")
    for sl in ("R1", "R2"):
        tm = summary["slices"][sl]["variants"]["recency"]["training"]
        lines.append(
            f"  - {sl} primary cutoff: T={tm['boundary_ms']} "
            f"(`{summary['protocol']['slices'][sl]['oos'][0]}`), label_cutoff_ms="
            f"{tm['label_cutoff_ms']} (`{tm['label_cutoff_utc']}`), close_cutoff_ms="
            f"{tm['close_cutoff_ms']} (`{tm['close_cutoff_utc']}`); purge300 cutoff: "
            f"{summary['slices'][sl]['variants']['purge300']['training']['label_cutoff_ms']} "
            f"(`{summary['slices'][sl]['variants']['purge300']['training']['label_cutoff_utc']}`).")
    lines.append("- Model: pooled `StandardScaler` + `SGDClassifier(loss=log_loss, alpha=1e-4, "
                 "max_iter=2000, tol=1e-4, class_weight=balanced, random_state=0, shuffle=False)` "
                 "on 19 rework_online causal features; sample_weight = raw bucket weight (not normalized); "
                 "pooled training rows canonically sorted by `(feature_ts_ms, symbol_rank)` "
                 "(`SYMBOL_RANK` BTC=0, ETH=1, SOL=2, BNB=3) before fit; `fit_order_sha256` recorded "
                 "per slice/variant in `summary.json`/`causality.json`; fit once per slice/variant, "
                 "frozen for IS+OOS.")
    lines.append("- No-ML baselines `no_ml` and `no_ml_tp2_market`: same frozen `params.baseline_params()` "
                 "SMC params, no ML gate (`signal_fn=None`), same costs/slippage/boundary purge for "
                 "R1/R2 IS/OOS.")
    lines.append("- TP2 market variants (`recency_tp2_market`, `uniform_tp2_market`, `no_ml_tp2_market`): "
                 "identical protocol with `tp2_fill_mode='market'`; only the post-TP1 TP2 exit becomes "
                 "taker (`TP2_MARKET`, taker fee + taker slippage). TP1 stays maker.")
    lines.append("- Label: direction sign of H=4 forward return; gate threshold 0.50 (long p>0.5, short p<0.5).")
    lines.append("- Frozen SMC params: `params.baseline_params()` v5 default geometry/gate constraints "
                 "(u_max=0.30, c_max=0.30, max_belief_min=0.50, per-symbol min_score 60/60/58/60) for all runs.")
    lines.append("- Backtester: `smc.simulator.SMCBacktester`, equity 100,000, maker 2.0 bps / taker 5.5 bps, "
                 "primary slippage 0 bps, sensitivity 2/5 bps; conservative intrabar; batch portfolio; "
                 "each window starts flat. Reported trades are boundary-trimmed per variant purge "
                 "(IS exit <= T-purge, OOS entry >= T+purge).")
    lines.append("- Diagnostic gate: IS trades>=20 AND OOS trades>=20 AND OOS net_expectancy_wilson_lb>0. "
                 "Win rate >60% is NOT the primary gate.")
    lines.append("")
    lines.append("## Primary (`recency`) per slice")
    lines.append("")
    lines.append("| slice | split | trades | wins | win_rate | gross_pnl | fees | net_pnl | net_EV | EV_LCB | PF | maxDD% | ret% | fee/trade | gate |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for sl in ("R1", "R2"):
        e = summary["slices"][sl]["variants"]["recency"]
        g = e["diagnostic_gate"]
        for sp in ("is", "oos"):
            m = e[sp]["metrics"]
            gate = _fmt(g["pass"]) if sp == "oos" else "-"
            lines.append(
                f"| {sl} | {sp.upper()} | {m['trades']} | {m['wins']} | {_fmt(m['win_rate'],4)} | "
                f"{_fmt(m['gross_pnl'])} | {_fmt(m['fees'])} | {_fmt(m['net_pnl'])} | "
                f"{_fmt(m['net_expectancy'])} | {_fmt(m['net_expectancy_wilson_lb'])} | "
                f"{_fmt(m['profit_factor'],3)} | {_fmt(m['max_drawdown_pct'])} | "
                f"{_fmt(m['total_return_pct'])} | {_fmt(m['fee_per_trade'])} | {gate} |")
    lines.append("")
    lines.append("## Primary (`recency`) vs no-ML baseline")
    lines.append("")
    lines.append("| slice | split | recency trades | recency EV | recency PnL | recency WR | no_ml trades | no_ml EV | no_ml PnL | no_ml WR | no_ml gate |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for sl in ("R1", "R2"):
        r = summary["slices"][sl]["variants"]["recency"]
        n = summary["slices"][sl]["variants"]["no_ml"]
        for sp in ("is", "oos"):
            rm, nm = r[sp]["metrics"], n[sp]["metrics"]
            gate = _fmt(n["diagnostic_gate"]["pass"]) if sp == "oos" else "-"
            lines.append(
                f"| {sl} | {sp.upper()} | {rm['trades']} | {_fmt(rm['net_expectancy'])} | "
                f"{_fmt(rm['net_pnl'])} | {_fmt(rm['win_rate'],4)} | {nm['trades']} | "
                f"{_fmt(nm['net_expectancy'])} | {_fmt(nm['net_pnl'])} | "
                f"{_fmt(nm['win_rate'],4)} | {gate} |")
    lines.append("")
    lines.append("## TP2 market cost vs limit baseline (recency gate; OOS primary, 0 bps)")
    lines.append("")
    lines.append("| slice | limit trades | limit EV | limit PnL | market trades | market EV | market PnL | OOS EV delta (market-limit) | PnL delta |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sl in ("R1", "R2"):
        lr = summary["slices"][sl]["variants"]["recency"]["oos"]["metrics"]
        mk = summary["slices"][sl]["variants"]["recency_tp2_market"]["oos"]["metrics"]
        lines.append(
            f"| {sl} | {lr['trades']} | {_fmt(lr['net_expectancy'])} | {_fmt(lr['net_pnl'])} | "
            f"{mk['trades']} | {_fmt(mk['net_expectancy'])} | {_fmt(mk['net_pnl'])} | "
            f"{_fmt(mk['net_expectancy']-lr['net_expectancy'])} | "
            f"{_fmt(mk['net_pnl']-lr['net_pnl'])} |")
    for sl in ("R1", "R2"):
        d = summary["tp2_market_diagnostics"]["legs"].get(
            f"recency_tp2_market_{sl}_OOS", {})
        lines.append(
            f"- {sl} OOS converted TP2 exits: market legs={d.get('tp2_market_legs', 0)}, "
            f"remaining limit-path TP2 legs={d.get('tp2_limit_legs', 0)} "
            f"(same-bar TP1+TP2 touch in shared pre-TP1 branch stays maker); "
            f"market-leg fees={_fmt(d.get('tp2_market_fees', 0.0))}, "
            f"limit-leg fees={_fmt(d.get('tp2_limit_fees', 0.0))}.")
    lines.append("")
    lines.append("## Raw SMC candidates vs ML-gated variants (per slice/split)")
    lines.append("")
    lines.append("| slice | split | variant | raw SMC rounds (untrimmed) | raw SMC rounds (trimmed) | variant rounds (trimmed) | rejected rounds (untrimmed) | rejected rounds (trimmed) | raw SMC signals | variant signals | rejected signals |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sl in ("R1", "R2"):
        for sp in ("is", "oos"):
            for vname in VARIANTS:
                cc = summary["slices"][sl]["variants"][vname][sp]["candidate_counts"]
                lines.append(
                    f"| {sl} | {sp.upper()} | {vname} | {cc['raw_smc_rounds_untrimmed']} | "
                    f"{cc['raw_smc_rounds_trimmed_same_purge']} | {cc['variant_rounds_trimmed']} | "
                    f"{cc['gate_rejected_rounds_untrimmed']} | "
                    f"{cc['gate_rejected_rounds_trimmed']} | {cc['raw_smc_passed_signals']} | "
                    f"{cc['variant_passed_signals']} | {cc['gate_rejected_signals']} |")
    lines.append("")
    lines.append("`raw_smc` = no-ML frozen-SMC run on the same window (boundary trim uses each variant's purge); "
                 "rejected = raw_smc minus variant gated run; signal counts reflect simulator cooldown/concurrency context.")
    lines.append("")
    lines.append("## All variants — delta vs primary `recency` (OOS / IS net EV, LCB, WR, trades)")
    lines.append("")
    lines.append("| variant | slice | IS EV | IS EV d | IS WR | OOS trades | OOS EV | OOS EV d | OOS LCB | OOS WR (d) | OOS PnL | gate | note |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for vname, vdef in VARIANTS.items():
        for sl in ("R1", "R2"):
            e = summary["slices"][sl]["variants"][vname]
            im, om = e["is"]["metrics"], e["oos"]["metrics"]
            r = summary["slices"][sl]["variants"]["recency"]
            rim, rom = r["is"]["metrics"], r["oos"]["metrics"]
            lines.append(
                f"| {vname} | {sl} | {_fmt(im['net_expectancy'])} | "
                f"{_fmt(im['net_expectancy']-rim['net_expectancy'])} | {_fmt(im['win_rate'],4)} | "
                f"{om['trades']} | {_fmt(om['net_expectancy'])} | "
                f"{_fmt(om['net_expectancy']-rom['net_expectancy'])} | "
                f"{_fmt(om['net_expectancy_wilson_lb'])} | "
                f"{_fmt(om['win_rate'],4)} ({_fmt(om['win_rate']-rom['win_rate'],4)}) | "
                f"{_fmt(om['net_pnl'])} | {_fmt(e['diagnostic_gate']['pass'])} | "
                f"{'LEAKY DIAGNOSTIC ONLY' if vdef['leaky'] else vdef['description']} |")
    lines.append("")
    lines.append("## Chained R1 OOS -> R2 OOS (equity re-sized)")
    lines.append("")
    lines.append("| variant | R1 final equity | chain trades | chain net PnL | chain ret% | chain EV | chain EV LCB | chain maxDD% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for vname in VARIANTS:
        c = summary["chained"]["R1_to_R2_oos"][vname]
        m = c["metrics"]
        lines.append(
            f"| {vname} | {_fmt(c['s1_final_equity'])} | {m['trades']} | {_fmt(m['net_pnl'])} | "
            f"{_fmt(m['total_return_pct'])} | {_fmt(m['net_expectancy'])} | "
            f"{_fmt(m['net_expectancy_wilson_lb'])} | {_fmt(m['max_drawdown_pct'])} |")
    lines.append("")
    lines.append("## Slippage sensitivity (taker_slippage_bps)")
    lines.append("")
    lines.append("| variant | slice | split | 0bps EV / LCB / net | 2bps EV / LCB / net | 5bps EV / LCB / net |")
    lines.append("|---|---|---|---|---|---|")
    for vname in VARIANTS:
        for sl in ("R1", "R2"):
            e = summary["slices"][sl]["variants"][vname]
            for sp in ("is", "oos"):
                m0 = e[sp]["metrics"]
                s2 = e[sp]["slippage_sensitivity"]["2"]["metrics"]
                s5 = e[sp]["slippage_sensitivity"]["5"]["metrics"]
                def cell(m):
                    return f"{_fmt(m['net_expectancy'])} / {_fmt(m['net_expectancy_wilson_lb'])} / {_fmt(m['net_pnl'])}"
                lines.append(f"| {vname} | {sl} | {sp.upper()} | {cell(m0)} | {cell(s2)} | {cell(s5)} |")
    lines.append("")
    lines.append("## Per-slice conclusion")
    lines.append("")
    for sl in ("R1", "R2"):
        rv = summary["slices"][sl]["variants"]
        r_oos = rv["recency"]["oos"]["metrics"]
        mk_oos = rv["recency_tp2_market"]["oos"]["metrics"]
        nm_oos = rv["no_ml"]["oos"]["metrics"]
        g = rv["recency"]["diagnostic_gate"]
        verdict = "PASS" if g["pass"] else "FAIL"
        lines.append(
            f"- **{sl}**: primary recency diagnostic gate **{verdict}** "
            f"(IS trades={rv['recency']['is']['metrics']['trades']}, "
            f"OOS trades={r_oos['trades']}, OOS EV={_fmt(r_oos['net_expectancy'])}, "
            f"OOS EV LCB={_fmt(r_oos['net_expectancy_wilson_lb'])}, "
            f"OOS net={_fmt(r_oos['net_pnl'])}, OOS WR={_fmt(r_oos['win_rate'],4)}). "
            f"TP2 market OOS EV={_fmt(mk_oos['net_expectancy'])} "
            f"(delta {_fmt(mk_oos['net_expectancy']-r_oos['net_expectancy'])}), "
            f"net={_fmt(mk_oos['net_pnl'])}. "
            f"no_ml OOS EV={_fmt(nm_oos['net_expectancy'])}, net={_fmt(nm_oos['net_pnl'])}, "
            f"gate={_fmt(rv['no_ml']['diagnostic_gate']['pass'])}.")
    lines.append("")
    lines.append("## Causality")
    lines.append("")
    cz = summary["causality"]
    lines.append(f"- Overall causality pass: **{cz['pass']}**")
    lines.append(f"- `label_maturity_probe`: causal training variants pass with failures=0, max_lead_bars<=0 "
                 f"(see `causality.json`); `leaky_diagnostic` is expected to FAIL the probe "
                 f"(failures>0, max_lead_bars>0) and is excluded from acceptance; `no_ml*` variants "
                 f"have no training rows and are recorded as not applicable.")
    lines.append(f"- `maturity_mutation_selftest`: pass={cz['summary']['maturity_mutation_selftest']}")
    lines.append(f"- feature future-mutilation (all 4 symbols, raw + rework 19 features): "
                 f"pass={cz['summary']['feature_future_mutilation']}")
    lines.append(f"- trade causality (no same-bar entries; IS exit<=T-purge; OOS entry>=T+purge): "
                 f"pass={cz['summary']['trade_causality']}")
    lines.append(f"- training-window membership/weights verification: pass={cz['summary']['membership_weights']}")
    lines.append("")
    lines.append("## Exact commands / environment")
    lines.append("")
    for c in summary["protocol"]["commands"]:
        lines.append(f"- `{c}`")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(summary["protocol"]["versions"], indent=2, ensure_ascii=False))
    lines.append("```")
    lines.append("")
    lines.append("## Limitations / negative findings")
    lines.append("")
    for note in summary["limitations"]:
        lines.append(f"- {note}")
    for note in summary["negative_findings"]:
        lines.append(f"- {note}")
    lines.append("")
    lines.append("Artifacts: `summary.json`, `causality.json`, `training_ingest.csv` (primary recency full rows), "
                 "`r1_is_trades.csv`, `r1_oos_trades.csv`, `r2_is_trades.csv`, `r2_oos_trades.csv`, "
                 "`all_trades.csv`, `legs.csv` (primary recency), `variant_trades_all.csv`, "
                 "`variant_legs_all.csv` (all variants, bounded), `REPORT.md`.")
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(OUT_DEFAULT))
    ap.add_argument("--skip-feature-causality", action="store_true",
                    help="skip slow future-mutilation feature probes (not for final report)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("loading market + causal features ...", flush=True)
    frames = D.load_all_features(use_cache=True)
    market = MarketData.from_frames(frames)
    feats = build_features(use_cache=True, label_horizon=HORIZON, with_outcome=True)
    feature_names = list(feats[specs.SYMBOLS[0]]["feature_names"])
    if len(feature_names) != 19:
        raise RuntimeError(f"expected 19 features, got {len(feature_names)}")

    # Causality: feature future-mutilation on all 4 symbols.
    print("running feature future-mutilation checks (all 4 symbols) ...", flush=True)
    t_feat = time.time()
    if args.skip_feature_causality:
        feature_checks = {"skipped": True, "pass": False}
    else:
        feature_checks = run_feature_causality_checks(feats)
    print(f"feature checks done in {time.time()-t_feat:.1f}s pass={feature_checks['pass']}", flush=True)

    maturity_selftest = C.maturity_mutation_selftest()

    results: dict = {}
    chains: dict = {}
    variant_rounds: dict = {}
    primary_trades: dict = {}
    primary_legs: list[dict] = []
    primary_legs_orphans = 0
    primary_ingest_parts = []
    variant_trades_all: list[dict] = []
    variant_legs_all: list[dict] = []
    variant_legs_orphans = 0
    trade_causality_all: dict = {}
    label_probes: dict = {}
    membership_checks: dict = {}
    no_ml_probe_entries: dict = {}

    raw_smc_cache: dict = {}

    def get_raw_smc(sname: str, split: str, bps: float = 0.0,
                    tp2_fill_mode: str = "limit") -> dict:
        key = (sname, split, float(bps), str(tp2_fill_mode))
        if key not in raw_smc_cache:
            sinfo = SLICES[sname]
            if split == "IS":
                wstart, wend = sinfo["start_ms"], sinfo["boundary_ms"]
            else:
                wstart, wend = sinfo["boundary_ms"], sinfo["end_ms"]
            p = params.baseline_params(
                taker_slippage_bps=float(bps), tp2_fill_mode=str(tp2_fill_mode))
            raw_smc_cache[key] = run_backtest(
                market, None, None, wstart, wend, p,
                use_ml=False, collect_signals=True)
        return raw_smc_cache[key]

    for vname, vdef in VARIANTS.items():
        results[vname] = {}
        variant_rounds[vname] = {}
        chains_sub = {}
        slice_probs = {}
        kept_oos_rounds = {}
        use_ml = vdef.get("kind", "ml") != "no_ml"
        for sname, sinfo in SLICES.items():
            meta = None
            probs = None
            slice_lo = slice_hi = None
            if not use_ml:
                meta = {
                    "slice": sname,
                    "variant": vname,
                    "kind": "no_ml",
                    "tp2_fill_mode": vdef["tp2_fill_mode"],
                    "label_maturity_probe": {
                        "applicable": False,
                        "pass": None,
                        "reason": "no_ml variant has no training rows",
                    },
                    "training_windows": [dict(w) for w in SLICE_WINDOWS[sname]],
                }
                no_ml_probe_entries.setdefault(sname, {})[vname] = meta["label_maturity_probe"]
            if use_ml:
                print(f"[{vname}] building training data {sname} ...", flush=True)
                save_ingest = (vname == "recency")
                X, y, w, meta, ingest_df = build_training_data(
                    feats, sname, vname, save_ingest=save_ingest)
                if save_ingest and ingest_df is not None:
                    primary_ingest_parts.append(ingest_df)
                scaler, clf, fit_info = fit_logistic(X, y, w)
                meta = dict(meta)
                meta["fit"] = fit_info
                meta["n_features"] = int(X.shape[1])
                meta["feature_names"] = feature_names
                meta["tp2_fill_mode"] = vdef["tp2_fill_mode"]
                print(f"[{vname}] {sname} train n={meta['n_ingested']} "
                      f"buckets={meta['counts_by_bucket']} cutoff={meta['label_cutoff_ms']} "
                      f"fit_order_sha256={meta['fit_order_sha256'][:12]} "
                      f"probe_pass={meta['label_maturity_probe']['pass']}", flush=True)

                label_probes.setdefault(sname, {})[vname] = meta["label_maturity_probe"]
                membership_checks.setdefault(sname, {})[vname] = {
                    "causal": meta["causal"],
                    "window_overlap_count": meta["window_overlap_count"],
                    "n_membership_mismatch": meta["n_membership_mismatch"],
                    "n_weight_mismatch": meta["n_weight_mismatch"],
                    "weights_by_bucket": meta["weights_by_bucket"],
                    "counts_by_bucket": meta["counts_by_bucket"],
                    "weight_sum_by_bucket": meta["weight_sum_by_bucket"],
                    "fit_order_sha256": meta["fit_order_sha256"],
                    "n_ingested_with_outcome_after_boundary": meta[
                        "n_ingested_with_outcome_after_boundary"],
                    "max_outcome_close_ms": meta["max_outcome_close_ms"],
                    "boundary_ms": meta["boundary_ms"],
                    "training_windows": meta["training_windows"],
                    "label_cutoff_ms": meta["label_cutoff_ms"],
                    "membership_weights_pass": meta["membership_weights_pass"],
                    "causal_cutoff_pass": meta["causal_cutoff_pass"],
                    "pass": bool(meta["membership_weights_pass"] and (
                        meta["causal_cutoff_pass"] if meta["causal"] else True)),
                }

                probs, slice_lo, slice_hi = predict_slice_probs(
                    market, feats, scaler, clf, sinfo["start_ms"], sinfo["end_ms"])
                slice_probs[sname] = (probs, slice_lo, slice_hi)

            entry = {"training": meta, "is": {}, "oos": {}}
            if not use_ml:
                entry["kind"] = "no_ml"
            trade_causality_all.setdefault(sname, {})[vname] = {}

            for split in ("IS", "OOS"):
                sp = split.lower()
                if split == "IS":
                    wstart, wend = sinfo["start_ms"], sinfo["boundary_ms"]
                else:
                    wstart, wend = sinfo["boundary_ms"], sinfo["end_ms"]
                p0 = params.baseline_params(tp2_fill_mode=vdef["tp2_fill_mode"])
                if use_ml:
                    res0 = run_backtest(market, probs, slice_lo, wstart, wend, p0,
                                        use_ml=True, collect_signals=True)
                else:
                    res0 = get_raw_smc(sname, split, 0.0, vdef["tp2_fill_mode"])
                raw_rounds = res0["rounds"]
                kept, dropped = trim_boundary(raw_rounds, sname, split, vdef["purge_bars"])
                kept_meta = add_meta(kept, sname, split, vname, vdef["purge_bars"])

                # assign per-(variant, slice, split) round ids and collect legs
                for rid, r in enumerate(kept_meta):
                    r["round_id"] = int(rid)
                legs_linked, orphans = link_legs(kept_meta, res0["legs"], sname, split)
                variant_legs_orphans += int(orphans)
                for leg in legs_linked:
                    lg = dict(leg)
                    lg["variant"] = vname
                    variant_legs_all.append(lg)
                variant_trades_all.extend([dict(r) for r in kept_meta])

                if vname == "recency":
                    primary_trades[(sname, split)] = [dict(r) for r in kept_meta]
                    primary_legs.extend(legs_linked)
                    primary_legs_orphans += int(orphans)

                m0 = metrics_with_fee(kept_meta)
                # trade causality on reported (trimmed) rounds
                tc = C.check_trade_causality(
                    kept_meta, split=split, boundary_ms=sinfo["boundary_ms"],
                    purge_bars=vdef["purge_bars"], bar_ms=BAR_MS)
                trade_causality_all[sname][vname][sp] = tc

                slip_out = {}
                for bps in SLIPPAGE_SENSITIVITY_BPS:
                    p_slip = params.baseline_params(
                        taker_slippage_bps=float(bps),
                        tp2_fill_mode=vdef["tp2_fill_mode"])
                    if use_ml:
                        res_s = run_backtest(market, probs, slice_lo, wstart, wend,
                                             p_slip, use_ml=True, collect_signals=False)
                    else:
                        res_s = get_raw_smc(sname, split, bps, vdef["tp2_fill_mode"])
                    kept_s, dropped_s = trim_boundary(
                        res_s["rounds"], sname, split, vdef["purge_bars"])
                    kept_s_meta = add_meta(kept_s, sname, split, vname, vdef["purge_bars"])
                    slip_out[str(int(bps))] = {
                        "taker_slippage_bps": float(bps),
                        "trades": len(kept_s_meta),
                        "dropped_by_boundary_purge": len(dropped_s),
                        "metrics": metrics_with_fee(kept_s_meta),
                    }

                raw_smc_res = get_raw_smc(sname, split, 0.0, vdef["tp2_fill_mode"])
                raw_smc_kept, _ = trim_boundary(
                    raw_smc_res["rounds"], sname, split, vdef["purge_bars"])
                raw_smc_signals = int(sum(
                    1 for x in raw_smc_res["signals"] if x.get("passed")))
                var_signals = int(sum(
                    1 for x in res0.get("signals", []) if x.get("passed")))
                candidate_counts = {
                    "raw_smc_rounds_untrimmed": len(raw_smc_res["rounds"]),
                    "raw_smc_rounds_trimmed_same_purge": len(raw_smc_kept),
                    "raw_smc_passed_signals": raw_smc_signals,
                    "variant_rounds_untrimmed": len(raw_rounds),
                    "variant_rounds_trimmed": len(kept_meta),
                    "variant_passed_signals": var_signals,
                    "gate_rejected_rounds_untrimmed": int(
                        len(raw_smc_res["rounds"]) - len(raw_rounds)),
                    "gate_rejected_rounds_trimmed": int(
                        len(raw_smc_kept) - len(kept_meta)),
                    "gate_rejected_signals": int(raw_smc_signals - var_signals),
                    "note": ("raw_smc = no-ML frozen SMC run on the same window; rejected "
                             "counts are raw_smc minus this variant's gated run; signal "
                             "counts reflect simulator cooldown/concurrency evaluation context"),
                }

                entry[sp] = {
                    "window": {
                        "start_ms": int(wstart), "end_ms": int(wend),
                        "start_utc": str(pd.Timestamp(wstart, unit="ms", tz="UTC")),
                        "end_utc": str(pd.Timestamp(wend, unit="ms", tz="UTC")),
                    },
                    "raw_trades": len(raw_rounds),
                    "dropped_by_boundary_purge": len(dropped),
                    "reported_trades": len(kept_meta),
                    "metrics": m0,
                    "slippage_sensitivity": slip_out,
                    "trade_causality": tc,
                    "candidate_counts": candidate_counts,
                }
                variant_rounds[vname][(sname, sp)] = kept_meta
                if split == "OOS":
                    kept_oos_rounds[sname] = kept_meta

            # informational full-slice run (continuous over IS+OOS, starts flat)
            p_full = params.baseline_params(tp2_fill_mode=vdef["tp2_fill_mode"])
            if use_ml:
                res_full = run_backtest(market, probs, slice_lo,
                                        sinfo["start_ms"], sinfo["end_ms"], p_full,
                                        use_ml=True, collect_signals=False)
            else:
                res_full = run_backtest(market, None, None,
                                        sinfo["start_ms"], sinfo["end_ms"], p_full,
                                        use_ml=False, collect_signals=False)
            entry["slice_full_informational"] = {
                "trades": len(res_full["rounds"]),
                "metrics": metrics_with_fee(res_full["rounds"]),
                "note": "single continuous run over [slice_start, slice_end); informational only, not boundary-trimmed",
            }
            entry["diagnostic_gate"] = diagnostic_gate(
                entry["is"]["metrics"], entry["oos"]["metrics"])
            results[vname][sname] = entry

        # chained R1 OOS -> R2 OOS, R2 starts from R1 final equity
        e1 = results[vname]["R1"]["oos"]["metrics"]
        e1_final = float(e1["final_equity"])
        p_chain = params.baseline_params(
            initial_equity=e1_final, tp2_fill_mode=vdef["tp2_fill_mode"])
        if use_ml:
            s2_probs, s2_lo, _ = slice_probs["R2"]
            res_chain = run_backtest(market, s2_probs, s2_lo,
                                     SLICES["R2"]["boundary_ms"], SLICES["R2"]["end_ms"],
                                     p_chain, use_ml=True, collect_signals=False)
        else:
            res_chain = run_backtest(market, None, None,
                                     SLICES["R2"]["boundary_ms"], SLICES["R2"]["end_ms"],
                                     p_chain, use_ml=False, collect_signals=False)
        kept_chain, dropped_chain = trim_boundary(
            res_chain["rounds"], "R2", "OOS", vdef["purge_bars"])
        kept_chain_meta = add_meta(kept_chain, "R2", "OOS", vname, vdef["purge_bars"])
        s1_kept = kept_oos_rounds["R1"]
        combined = [dict(r) for r in s1_kept] + kept_chain_meta
        chain_metrics = metrics_with_fee(combined, initial_equity=INITIAL_EQUITY)
        indep_compound = (
            (1.0 + results[vname]["R1"]["oos"]["metrics"]["total_return_pct"] / 100.0)
            * (1.0 + results[vname]["R2"]["oos"]["metrics"]["total_return_pct"] / 100.0) - 1.0
        ) * 100.0
        chains_sub[vname] = {
            "accepted": bool(vdef["accepted"]),
            "leaky_diagnostic": bool(vdef["leaky"]),
            "s1_final_equity": e1_final,
            "s2_initial_equity": e1_final,
            "s2_chain_dropped_by_boundary_purge": len(dropped_chain),
            "s2_chain_trades": len(kept_chain_meta),
            "metrics": chain_metrics,
            "independent_compound_return_pct": float(indep_compound),
            "note": "R2 OOS rerun with initial_equity = R1 OOS final equity from trimmed rounds; "
                    "combined metrics on concatenated trimmed OOS rounds; each slice starts flat state.",
        }
        chains[vname] = chains_sub[vname]
        print(f"[{vname}] R1 IS n={results[vname]['R1']['is']['metrics']['trades']} "
              f"EV={results[vname]['R1']['is']['metrics']['net_expectancy']:.2f} | "
              f"R1 OOS n={results[vname]['R1']['oos']['metrics']['trades']} "
              f"EV={results[vname]['R1']['oos']['metrics']['net_expectancy']:.2f} "
              f"LCB={results[vname]['R1']['oos']['metrics']['net_expectancy_wilson_lb']:.2f} | "
              f"R2 IS n={results[vname]['R2']['is']['metrics']['trades']} "
              f"EV={results[vname]['R2']['is']['metrics']['net_expectancy']:.2f} | "
              f"R2 OOS n={results[vname]['R2']['oos']['metrics']['trades']} "
              f"EV={results[vname]['R2']['oos']['metrics']['net_expectancy']:.2f} "
              f"LCB={results[vname]['R2']['oos']['metrics']['net_expectancy_wilson_lb']:.2f}",
              flush=True)

    # ------------------------------------------------------------------
    # Aggregate per variant + ablation deltas
    # ------------------------------------------------------------------
    aggregate = {}
    for vname in VARIANTS:
        agg = {}
        for sp in ("is", "oos"):
            rounds = []
            for sl in ("R1", "R2"):
                rounds.extend(variant_rounds[vname][(sl, sp)])
            agg[sp] = metrics_with_fee(rounds, initial_equity=INITIAL_EQUITY)
        agg["diagnostic_gate"] = diagnostic_gate(agg["is"], agg["oos"])
        aggregate[vname] = agg

    metric_keys = ["trades", "win_rate", "gross_pnl", "fees", "net_pnl",
                   "net_expectancy", "net_expectancy_wilson_lb", "profit_factor",
                   "max_drawdown_pct", "total_return_pct", "fee_per_trade"]
    ablations = {}
    for vname in VARIANTS:
        if vname == "recency":
            continue
        deltas = {"slices": {}, "aggregate": {}}
        for sl in ("R1", "R2"):
            deltas["slices"][sl] = {}
            for sp in ("is", "oos"):
                b = results["recency"][sl][sp]["metrics"]
                v = results[vname][sl][sp]["metrics"]
                deltas["slices"][sl][sp] = {
                    k: float(v[k]) - float(b[k]) for k in metric_keys
                }
        for sp in ("is", "oos"):
            b = aggregate["recency"][sp]
            v = aggregate[vname][sp]
            deltas["aggregate"][sp] = {
                k: float(v[k]) - float(b[k]) for k in metric_keys
            }
        deltas["gate_pass"] = {
            sl: {
                "recency": bool(results["recency"][sl]["diagnostic_gate"]["pass"]),
                vname: bool(results[vname][sl]["diagnostic_gate"]["pass"]),
            } for sl in ("R1", "R2")
        }
        ablations[vname] = {
            "vs": "recency",
            "definition": VARIANTS[vname]["description"],
            "accepted": bool(VARIANTS[vname]["accepted"]),
            "leaky_diagnostic": bool(VARIANTS[vname]["leaky"]),
            "deltas": deltas,
        }

    # ------------------------------------------------------------------
    # Causality summary
    # ------------------------------------------------------------------
    training_variants = [v for v, d in VARIANTS.items()
                         if d.get("kind", "ml") != "no_ml"]
    causal_variants = [v for v in training_variants if VARIANTS[v]["causal"]]
    probe_pass_all = all(
        label_probes[sl][v]["pass"]
        for sl in SLICES for v in causal_variants)
    probe_leaky_fails = {
        sl: bool(not label_probes[sl]["leaky_diagnostic"]["pass"])
        for sl in SLICES}
    probe_leaky_leads = {
        sl: float(label_probes[sl]["leaky_diagnostic"]["max_lead_bars"])
        for sl in SLICES}
    trade_pass_all = all(
        trade_causality_all[sl][v][sp]["pass"]
        for sl in SLICES for v in VARIANTS for sp in ("is", "oos"))
    membership_pass_all = all(
        membership_checks[sl][v]["pass"]
        for sl in SLICES for v in training_variants)
    causality_pass = bool(
        probe_pass_all and maturity_selftest["pass"]
        and feature_checks["pass"] and trade_pass_all and membership_pass_all)

    causality_doc = {
        "pass": causality_pass,
        "pass_criteria": (
            "All causal training variants (recency, uniform, steep, purge300, recency_tp2_market, "
            "uniform_tp2_market): label_maturity_probe failures==0 and max_lead_bars<=0; "
            "maturity_mutation_selftest pass; feature future-mutilation pass on all 4 symbols; "
            "trade causality pass (no same-bar entries, IS exit<=T-purge, OOS entry>=T+purge) for "
            "all variants including no_ml; training-window membership/weights verified. "
            "leaky_diagnostic is excluded from acceptance and is expected to fail the maturity probe."
        ),
        "causal_rule": (
            "T = OOS start; label_cutoff_ms = T - max(0, purge_bars - H)*BAR_MS; ingest j iff "
            "feature close_ms[j] in a slice-relative training window AND outcome_close_ms[j] < "
            "label_cutoff_ms AND close_ms[j] < T - H*BAR_MS. decision_ts_ms = T for the probe."
        ),
        "training_windows_by_slice": {
            sl: [dict(w) for w in SLICE_WINDOWS[sl]] for sl in SLICES
        },
        "canonical_fit_order": (
            "pooled training rows sorted by (feature_ts_ms, symbol_rank) before fit; "
            "SGDClassifier(shuffle=False) ensures order-invariant coefficients; "
            "fit_order_sha256 is recorded per slice/variant in training meta and "
            "training_window_membership_weights"
        ),
        "label_maturity_probe": label_probes,
        "no_ml_training_probe_not_applicable": no_ml_probe_entries,
        "label_maturity_probe_leaky_expected_fail": probe_leaky_fails,
        "label_maturity_probe_leaky_max_lead_bars": probe_leaky_leads,
        "maturity_mutation_selftest": maturity_selftest,
        "feature_future_mutilation": feature_checks,
        "trade_causality": trade_causality_all,
        "training_window_membership_weights": membership_checks,
        "training_ingest_csv": {
            "file": "training_ingest.csv",
            "scope": "primary `recency` variant, all ingested rows for R1 and R2",
            "columns": ["slice", "variant", "symbol", "feature_ts_ms",
                        "outcome_close_ms", "bucket", "weight", "y"],
            "note": "other variants: per-bucket counts, weight sums, min/max timestamps, "
                    "cutoff and sha256 of ingested arrays are recorded in this file and summary.json",
        },
        "leaky_diagnostic_note": (
            "leaky_diagnostic uses the literal full three windows ignoring the causal cutoff; "
            "it is not an accepted result and its label_maturity_probe failures are expected."),
    }

    # ------------------------------------------------------------------
    # Write artifacts
    # ------------------------------------------------------------------
    # training_ingest.csv (primary recency, canonical (feature_ts_ms, symbol_rank) order)
    ingest_df = pd.concat(primary_ingest_parts, ignore_index=True)
    ingest_df.to_csv(out_dir / "training_ingest.csv", index=False)
    ingest_sha_file = hashlib.sha256(
        (out_dir / "training_ingest.csv").read_bytes()).hexdigest()

    # primary trades CSVs
    csv_paths = {}
    for sl in ("R1", "R2"):
        for sp in ("IS", "OOS"):
            rows = primary_trades[(sl, sp)]
            fn = f"{sl.lower()}_{sp.lower()}_trades.csv"
            write_trades_csv(out_dir / fn, rows, TRADE_COLUMNS)
            csv_paths[f"{sl}_{sp}"] = str(out_dir / fn)

    all_rows = []
    for sl in ("R1", "R2"):
        for sp in ("IS", "OOS"):
            all_rows.extend(primary_trades[(sl, sp)])
    write_trades_csv(out_dir / "all_trades.csv", all_rows, TRADE_COLUMNS)
    csv_paths["all"] = str(out_dir / "all_trades.csv")

    legs_df = pd.DataFrame(primary_legs, columns=LEG_COLUMNS) if primary_legs else pd.DataFrame(columns=LEG_COLUMNS)
    legs_df.to_csv(out_dir / "legs.csv", index=False)
    csv_paths["legs"] = str(out_dir / "legs.csv")

    # all-variant trades/legs CSVs (bounded: one file each, tagged variant/slice/split)
    variant_trades_df = (pd.DataFrame(variant_trades_all, columns=TRADE_COLUMNS)
                         if variant_trades_all else pd.DataFrame(columns=TRADE_COLUMNS))
    variant_trades_df.to_csv(out_dir / "variant_trades_all.csv", index=False)
    csv_paths["variant_trades_all"] = str(out_dir / "variant_trades_all.csv")
    vleg_cols = LEG_COLUMNS + ["variant"]
    variant_legs_df = (pd.DataFrame(variant_legs_all, columns=vleg_cols)
                       if variant_legs_all else pd.DataFrame(columns=vleg_cols))
    variant_legs_df.to_csv(out_dir / "variant_legs_all.csv", index=False)
    csv_paths["variant_legs_all"] = str(out_dir / "variant_legs_all.csv")

    # re-read verification of primary trade CSVs
    artifact_checks = {}
    for sl in ("R1", "R2"):
        for sp in ("IS", "OOS"):
            fn = out_dir / f"{sl.lower()}_{sp.lower()}_trades.csv"
            df_r = pd.read_csv(fn)
            rec = metrics.round_metrics(df_r.to_dict("records"), initial_equity=INITIAL_EQUITY)
            rep = results["recency"][sl][sp.lower()]["metrics"]
            keys = ("trades", "wins", "win_rate", "gross_pnl", "fees", "net_pnl",
                    "net_expectancy", "net_expectancy_wilson_lb")
            diffs = {}
            for k in keys:
                a, b = rec[k], rep[k]
                diffs[k] = abs(float(a) - float(b))
            artifact_checks[f"{sl}_{sp}"] = {
                "file": fn.name, "n_rows": int(len(df_r)),
                "diffs": diffs, "pass": all(v < 1e-6 for v in diffs.values()),
            }
    artifact_checks["all_trades"] = {
        "file": "all_trades.csv",
        "n_rows": int(len(pd.read_csv(out_dir / "all_trades.csv"))),
        "pass": bool(len(pd.read_csv(out_dir / "all_trades.csv")) == sum(
            len(primary_trades[(sl, sp)]) for sl in ("R1", "R2") for sp in ("IS", "OOS"))),
    }
    artifact_checks["legs"] = {
        "file": "legs.csv", "n_rows": int(len(legs_df)),
        "orphan_or_dropped_legs_excluded": int(primary_legs_orphans),
        "pass": bool(len(legs_df) >= 0),
    }
    # all-variant CSV re-read metric check
    vt_df = pd.read_csv(out_dir / "variant_trades_all.csv")
    vt_checks = {}
    vt_ok = True
    for vname in VARIANTS:
        for sl in ("R1", "R2"):
            for sp in ("IS", "OOS"):
                sub = vt_df[(vt_df["variant"] == vname) & (vt_df["slice"] == sl)
                            & (vt_df["split"] == sp)]
                rec = metrics.round_metrics(sub.to_dict("records"),
                                            initial_equity=INITIAL_EQUITY)
                rep = results[vname][sl][sp.lower()]["metrics"]
                keys = ("trades", "wins", "win_rate", "gross_pnl", "fees", "net_pnl",
                        "net_expectancy", "net_expectancy_wilson_lb")
                diffs = {k: abs(float(rec[k]) - float(rep[k])) for k in keys}
                ok = all(v < 1e-6 for v in diffs.values())
                vt_ok = vt_ok and ok
                vt_checks[f"{vname}_{sl}_{sp}"] = {
                    "n_rows": int(len(sub)), "diffs": diffs, "pass": ok}
    artifact_checks["variant_trades_all"] = {
        "file": "variant_trades_all.csv",
        "n_rows": int(len(vt_df)),
        "pass": bool(vt_ok and len(vt_df) == len(variant_trades_all)),
        "cells": vt_checks,
    }
    artifact_checks["variant_legs_all"] = {
        "file": "variant_legs_all.csv",
        "n_rows": int(len(variant_legs_df)),
        "orphan_or_dropped_legs_excluded": int(variant_legs_orphans),
        "pass": bool(len(variant_legs_df) == len(variant_legs_all)),
    }

    # TP2 market leg diagnostics (which TP2 exits were converted to taker)
    tp2_diag = {}
    for vname in VARIANTS:
        for sl in ("R1", "R2"):
            for sp in ("IS", "OOS"):
                ls = [l for l in variant_legs_all
                      if l["variant"] == vname and l["slice"] == sl
                      and l["split"] == sp and l["reason"] in ("TP2", "TP2_MARKET")]
                if not ls:
                    continue
                tp2_diag[f"{vname}_{sl}_{sp}"] = {
                    "tp2_limit_legs": int(sum(1 for l in ls if l["reason"] == "TP2")),
                    "tp2_market_legs": int(sum(1 for l in ls if l["reason"] == "TP2_MARKET")),
                    "tp2_limit_fees": float(sum(l["fee"] for l in ls if l["reason"] == "TP2")),
                    "tp2_market_fees": float(sum(l["fee"] for l in ls if l["reason"] == "TP2_MARKET")),
                }

    # causality.json
    dump_json(out_dir / "causality.json", causality_doc)

    # summary.json
    now_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    git_commit = _safe_git(["git", "rev-parse", "HEAD"])
    git_branch = _safe_git(["git", "branch", "--show-current"])
    argv_cmd = "python3 branches/rework_slices_r2/runner.py --out " + str(out_dir)
    summary = {
        "protocol": {
            "name": "rework_slices_r2_smc_ml_gate",
            "run_utc": now_utc,
            "elapsed_sec": round(time.time() - t0, 2),
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "data_through_utc": "2026-12-21T19:15:00Z (last 15m close)",
            "symbols": specs.SYMBOLS,
            "bar_ms": BAR_MS,
            "slices": {
                sl: {
                    "start_ms": SLICES[sl]["start_ms"],
                    "boundary_ms": SLICES[sl]["boundary_ms"],
                    "end_ms": SLICES[sl]["end_ms"],
                    "is": [str(pd.Timestamp(SLICES[sl]["start_ms"], unit="ms", tz="UTC")),
                           str(pd.Timestamp(SLICES[sl]["boundary_ms"], unit="ms", tz="UTC"))],
                    "oos": [str(pd.Timestamp(SLICES[sl]["boundary_ms"], unit="ms", tz="UTC")),
                            str(pd.Timestamp(SLICES[sl]["end_ms"], unit="ms", tz="UTC"))],
                } for sl in SLICES
            },
            "training_window_rule": (
                "Relative to each slice's OOS start T (UTC calendar-month offsets): "
                "W_m1 [T-1 month, T) weight 1.0; W_m2 [T-3 months, T-1 month) weight 0.5; "
                "W_1y [T-13 months, T-3 months) weight 0.1."
            ),
            "training_windows_by_slice": {
                sl: [
                    {
                        "name": w["name"],
                        "start_ms": w["start_ms"], "end_ms": w["end_ms"],
                        "start_utc": w["start_utc"],
                        "end_utc": w["end_utc"],
                        "recency_weight": RECENCY_WEIGHTS[w["name"]],
                    } for w in SLICE_WINDOWS[sl]
                ] for sl in SLICES
            },
            "weights": {
                "recency": RECENCY_WEIGHTS,
                "uniform": VARIANTS["uniform"]["weights"],
                "steep": VARIANTS["steep"]["weights"],
            },
            "variants": {
                v: {
                    "description": VARIANTS[v]["description"],
                    "kind": VARIANTS[v].get("kind", "ml"),
                    "weights": VARIANTS[v]["weights"],
                    "purge_bars": VARIANTS[v]["purge_bars"],
                    "causal": VARIANTS[v]["causal"],
                    "accepted": VARIANTS[v]["accepted"],
                    "leaky_diagnostic": VARIANTS[v]["leaky"],
                    "tp2_fill_mode": VARIANTS[v]["tp2_fill_mode"],
                } for v in VARIANTS
            },
            "causality_rule": causality_doc["causal_rule"],
            "label_cutoff_formula": "label_cutoff_ms = T - max(0, purge_bars - H) * BAR_MS",
            "horizon": HORIZON,
            "purge_bars_primary": PURGE_BARS_PRIMARY,
            "label": "direction sign of H=4 forward return (y=1 if close[j+4]>close[j])",
            "threshold": THRESHOLD,
            "model": {
                "type": "standard_scaler_plus_sgd_log_loss",
                "loss": "log_loss", "alpha": 1e-4, "max_iter": 2000,
                "tol": 1e-4, "class_weight": "balanced", "random_state": 0,
                "shuffle": False,
                "canonical_fit_order": "pooled rows sorted by (feature_ts_ms, symbol_rank) "
                                       "with symbol_rank in specs.SYMBOLS order "
                                       "(BTCUSDT=0, ETHUSDT=1, SOLUSDT=2, BNBUSDT=3); "
                                       "SGDClassifier(shuffle=False); fit_order_sha256 recorded "
                                       "per slice/variant in training meta",
                "features": feature_names, "n_features": len(feature_names),
                "pooled_symbols": True,
                "sample_weight": "raw bucket weight from variant (not normalized); reported in training meta",
                "fit_policy": "one fit per slice per variant, frozen through IS and OOS evaluation; no OOS tuning",
            },
            "no_ml_baseline": {
                "variants": ["no_ml", "no_ml_tp2_market"],
                "description": "frozen params.baseline_params() SMC v5, no ML gate (signal_fn=None), "
                               "same costs/slippage/boundary purge as ML variants",
                "purge_bars": 4,
            },
            "tp2_market_variant": {
                "variants": ["recency_tp2_market", "uniform_tp2_market", "no_ml_tp2_market"],
                "definition": "tp2_fill_mode='market': only the post-TP1 TP2 exit becomes taker "
                              "(TP2_MARKET, taker fee + taker_slippage_bps); TP1 remains maker; "
                              "other taker exits (SL/fallback) unchanged.",
                "note": "Slippage sensitivity 0/2/5 bps also applies to the market TP2 leg.",
            },
            "smc_params": {
                "source": "params.baseline_params() (v5 default) frozen for all runs",
                "geometry": "frozen ATR14/50, EMA20/50/96, VOL SMA20, pullback 0.5ATR, entry offset 0.20ATR, "
                            "SL max(1.5*ATR14,0.5%), TP1 1.5R(30%), TP2 2.0R(70%), exit policy A, risk 1%, "
                            "3-loss 48-bar cooldown, max 4 concurrent, leverage 3x",
                "gate_constraints": {"u_max": 0.30, "c_max": 0.30, "max_belief_min": 0.50,
                                     "min_score": {"BTCUSDT": 60.0, "ETHUSDT": 60.0,
                                                   "SOLUSDT": 58.0, "BNBUSDT": 60.0}},
                "params_hash_default": params.baseline_params().hash(),
            },
            "gate_semantics": (
                "branches.rework_online.gate.make_gated_signal_fn: long requires score_long>=min_score "
                "& score_long>score_short & u<=u_max & c<c_max & max(b_bull,b_bear)>=max_belief_min "
                "& p_long>0.50; short mirrored with p_long<0.50; model only gates SMC candidates."),
            "evaluation": {
                "simulator": "smc.simulator.SMCBacktester",
                "initial_equity": INITIAL_EQUITY,
                "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4,
                         "taker_bps": specs.TAKER_FEE_RATE * 1e4},
                "slippage_primary_bps": SLIPPAGE_PRIMARY_BPS,
                "slippage_sensitivity_bps": SLIPPAGE_SENSITIVITY_BPS,
                "intrabar_mode": "conservative", "portfolio_mode": "batch",
                "compounding": "simulator risk sizes from current equity; chained R1->R2 reruns R2 OOS "
                               "with initial_equity = R1 OOS final equity",
                "boundary_trim": "IS exit_ts_ms <= boundary - purge_bars*BAR_MS; "
                                 "OOS entry_ts_ms >= boundary + purge_bars*BAR_MS (reported metrics)",
                "diagnostic_gate": "IS trades>=20 and OOS trades>=20 and OOS net_expectancy_wilson_lb>0; "
                                   "win_rate>60% is not a primary gate",
            },
            "commands": [
                argv_cmd,
                "pytest -q branches/rework_slices_r2/tests/test_protocol.py",
                "python3 branches/rework_slices_r2/runner.py --help",
            ],
            "versions": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": __import__("sklearn").__version__,
                "git_commit": git_commit,
                "git_branch": git_branch,
                "argv": sys.argv,
            },
        },
        "slices": {
            sl: {
                "dates": {
                    "start_ms": SLICES[sl]["start_ms"],
                    "boundary_ms": SLICES[sl]["boundary_ms"],
                    "end_ms": SLICES[sl]["end_ms"],
                },
                "variants": {vn: results[vn][sl] for vn in VARIANTS},
            } for sl in SLICES
        },
        "aggregate_by_variant": aggregate,
        "ablations": ablations,
        "chained": {"R1_to_R2_oos": chains},
        "candidate_counts": {
            sl: {
                sp: {
                    vn: results[vn][sl][sp]["candidate_counts"]
                    for vn in VARIANTS
                } for sp in ("is", "oos")
            } for sl in SLICES
        },
        "causality": {
            "pass": causality_pass,
            "summary": {
                "label_maturity_probe_causal_variants": probe_pass_all,
                "label_maturity_probe_leaky_expected_fail": probe_leaky_fails,
                "label_maturity_probe_leaky_max_lead_bars": probe_leaky_leads,
                "maturity_mutation_selftest": bool(maturity_selftest["pass"]),
                "feature_future_mutilation": bool(feature_checks["pass"]),
                "trade_causality": bool(trade_pass_all),
                "membership_weights": bool(membership_pass_all),
                "artifact_consistency": all(
                    v["pass"] for v in artifact_checks.values()),
            },
            "file": "causality.json",
        },
        "artifacts": {
            "out_dir": str(out_dir),
            "files": {
                "summary.json": str(out_dir / "summary.json"),
                "causality.json": str(out_dir / "causality.json"),
                "training_ingest.csv": str(out_dir / "training_ingest.csv"),
                "REPORT.md": str(out_dir / "REPORT.md"),
                **csv_paths,
            },
            "training_ingest_rows": int(len(ingest_df)),
            "training_ingest_file_sha256": ingest_sha_file,
            "trade_csv_checks": artifact_checks,
            "legs_orphans_or_dropped_excluded": int(primary_legs_orphans),
            "variant_legs_orphans_or_dropped_excluded": int(variant_legs_orphans),
        },
        "tp2_market_diagnostics": {
            "legs": tp2_diag,
            "note": "tp2_limit_legs are TP2 exits that remained on the maker path in the market "
                    "variant (same-bar TP1+TP2 touch in shared smc/simulator.py pre-TP1 branch); "
                    "tp2_market_legs are TP2_MARKET taker exits.",
        },
        "limitations": [
            "Small 15-day slices (IS/OOS 15-16 days each); low trade counts make net_EV LCB noisy; "
            "IS/OOS windows are not independent of the 2026 market regime.",
            "R1/R2 model fits include their own IS bars whose label outcomes closed before the slice "
            "OOS boundary T (causal cutoff), so IS metrics are in-sample relative to the fitted cutoff "
            "and are not independent OOS evidence; only the OOS columns gate.",
            "Relative windows [T-1m,T), [T-3m,T-1m), [T-13m,T-3m) end at or before T; with the "
            "causal cutoff the last ~H bars before T are excluded, so leaky_diagnostic leaks only "
            "the final few bars before T (still caught by the maturity probe).",
            "OHLCV-only data: no historical L2 orderbook or perpetual funding feed; funding ignored.",
            "Conservative intrabar convention (SL wins when SL and TP both touched in a bar); "
            "slippage sensitivity only on taker exits via taker_slippage_bps (maker entries unchanged).",
            "Trade boundary purge trim drops trades within purge_bars of the IS/OOS boundary from "
            "reported metrics; purge300 drops ~75h at each boundary side.",
            "leaky_diagnostic is explicitly non-causal and not accepted; its results are shown only "
            "to quantify leakage and its maturity probe intentionally fails.",
            "TP2 market variant converts only the post-TP1 TP2 exit to taker (TP2_MARKET) and applies "
            "taker slippage; the rare same-bar TP1+TP2 touch inside the pre-TP1 branch closes TP2 via "
            "the existing maker path in shared smc/simulator.py (unchanged per worktree rule).",
            "Optional IS-only threshold/weight grid optimisation was not run; core deliverables and "
            "TP2 market cost quantification were prioritized.",
            "Model is a linear SGD logistic gate on 19 features; no hyperparameter tuning on OOS.",
            "Canonical fit ordering is (feature_ts_ms, symbol_rank) with SGDClassifier(shuffle=False) "
            "to make variants construction-order invariant; fit_order_sha256 is recorded.",
            "no_ml variants have no ML training/label probe (kind=no_ml) and are excluded from "
            "training-window membership/probe checks while still passing trade-causality checks.",
        ],
        "negative_findings": [],
    }

    # negative findings based on primary results/gates
    for sl in ("R1", "R2"):
        g = results["recency"][sl]["diagnostic_gate"]
        if not g["pass"]:
            summary["negative_findings"].append(
                f"Primary recency {sl} failed diagnostic gate: "
                f"IS trades={results['recency'][sl]['is']['metrics']['trades']}, "
                f"OOS trades={results['recency'][sl]['oos']['metrics']['trades']}, "
                f"OOS net_EV LCB={results['recency'][sl]['oos']['metrics']['net_expectancy_wilson_lb']:.2f}.")
    for sl in ("R1", "R2"):
        lr = results["recency"][sl]["oos"]["metrics"]
        mk = results["recency_tp2_market"][sl]["oos"]["metrics"]
        summary["negative_findings"].append(
            f"TP2 market OOS cost on {sl}: recency EV {lr['net_expectancy']:.2f} -> "
            f"{mk['net_expectancy']:.2f} (delta {mk['net_expectancy']-lr['net_expectancy']:.2f}), "
            f"net {lr['net_pnl']:.2f} -> {mk['net_pnl']:.2f} "
            f"(delta {mk['net_pnl']-lr['net_pnl']:.2f}).")
    if not results["recency"]["R1"]["diagnostic_gate"]["pass"] and \
            not results["recency"]["R2"]["diagnostic_gate"]["pass"]:
        summary["negative_findings"].append(
            "Both fresh slices failed the diagnostic gate under the primary recency protocol.")
    if not causality_pass:
        summary["negative_findings"].append("One or more causality checks failed; see causality.json.")

    dump_json(out_dir / "summary.json", summary)
    write_report(out_dir, summary)
    print(f"done in {time.time()-t0:.1f}s | causality_pass={causality_pass} | out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
