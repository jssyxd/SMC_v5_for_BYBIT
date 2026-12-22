"""Frozen protocol for the two-slice SMC/ML-gate weight/leakage ablation.

Pure functions + constants only. UTC half-open windows [start, end).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from smc import specs

BAR_MS = int(specs.BAR_MS)
HORIZON = 4
PRIMARY_PURGE_BARS = 4
INITIAL_EQUITY = 100000.0
MAKER_FEE_RATE = float(specs.MAKER_FEE_RATE)
TAKER_FEE_RATE = float(specs.TAKER_FEE_RATE)
SLIPPAGE_BPS = (0.0, 2.0, 5.0)

LEAKY_VARIANT = "leaky_full_windows"
NO_ML_VARIANT = "no_ml"
CAUSAL_VARIANTS = ("recency", "uniform", "steep")
TRAINED_VARIANTS = CAUSAL_VARIANTS + (LEAKY_VARIANT,)
VARIANTS = TRAINED_VARIANTS + (NO_ML_VARIANT,)

SYMBOL_RANK = {s: i for i, s in enumerate(specs.SYMBOLS)}


def fit_order_sha256(close_ms: np.ndarray, symbol_rank: np.ndarray) -> str:
    """Stable hash of the canonical pooled-row order.

    Format: sha256 over a C-order int64 array of shape (n, 2) whose rows are
    [feature_close_ms, symbol_rank] in the exact order fed to StandardScaler /
    SGDClassifier. Sort key is (feature_close_ms asc, symbol_rank asc).
    """
    arr = np.stack([np.asarray(close_ms, dtype=np.int64),
                    np.asarray(symbol_rank, dtype=np.int64)], axis=1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def utc_ms(ts: str) -> int:
    """Parse an ISO-8601 UTC timestamp to epoch milliseconds."""
    return int(pd.Timestamp(ts).value // 1_000_000)


# Slices: IS and OOS windows (half-open UTC).
SLICES = {
    "S1": {
        "is": ("2026-10-20T00:00:00Z", "2026-11-05T00:00:00Z"),
        "oos": ("2026-11-05T00:00:00Z", "2026-11-20T00:00:00Z"),
    },
    "S2": {
        "is": ("2026-11-20T00:00:00Z", "2026-12-05T00:00:00Z"),
        "oos": ("2026-12-05T00:00:00Z", "2026-12-20T00:00:00Z"),
    },
}

# Fixed training feature windows, applied to both slices.
WINDOWS = (
    ("W_m1", "2026-11-20T00:00:00Z", "2026-12-20T00:00:00Z"),
    ("W_m2", "2026-09-20T00:00:00Z", "2026-11-20T00:00:00Z"),
    ("W_1y", "2025-09-20T00:00:00Z", "2026-09-20T00:00:00Z"),
)

WINDOW_WEIGHTS = {
    "recency": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
    "uniform": {"W_m1": 1.0, "W_m2": 1.0, "W_1y": 1.0},
    "steep": {"W_m1": 1.0, "W_m2": 0.25, "W_1y": 0.05},
    LEAKY_VARIANT: {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
}


def slice_spec(name: str) -> dict:
    """Resolve a slice name into integer millisecond windows and cutoffs."""
    cfg = SLICES[name]
    is_start_ms, is_end_ms = (utc_ms(x) for x in cfg["is"])
    oos_start_ms, oos_end_ms = (utc_ms(x) for x in cfg["oos"])
    if is_end_ms != oos_start_ms:
        raise ValueError(f"{name}: IS end != OOS start")
    T = oos_start_ms
    label_cutoff_ms = T - max(0, PRIMARY_PURGE_BARS - HORIZON) * BAR_MS
    return {
        "name": name,
        "is_start_ms": is_start_ms,
        "is_end_ms": is_end_ms,
        "oos_start_ms": oos_start_ms,
        "oos_end_ms": oos_end_ms,
        "boundary_ms": T,
        "T_ms": T,
        "purge_bars": PRIMARY_PURGE_BARS,
        "horizon": HORIZON,
        "label_cutoff_ms": label_cutoff_ms,
        "decision_bar_cap_ms": T - HORIZON * BAR_MS,
        "is_window_utc": list(cfg["is"]),
        "oos_window_utc": list(cfg["oos"]),
    }


def resolved_windows() -> list[tuple[str, int, int]]:
    return [(name, utc_ms(a), utc_ms(b)) for name, a, b in WINDOWS]


def eligible_mask(close_ms: np.ndarray, valid: np.ndarray, outcome_close_ms: np.ndarray,
                  window_start_ms: int, window_end_ms: int, T_ms: int,
                  label_cutoff_ms: int, causal: bool = True) -> np.ndarray:
    """Training-sample admission mask for one feature window.

    Causal rule (primary, purge_bars=4, H=4):
      - direction label valid (outcome bar exists),
      - feature close_ms[j] in [window_start, window_end),
      - outcome_close_ms[j] < label_cutoff_ms,
      - close_ms[j] < T - H*BAR_MS.

    Diagnostic leaky rule: drop only the two causal cutoffs; still require a
    valid direction label and literal window membership.
    """
    close_ms = np.asarray(close_ms)
    valid = np.asarray(valid, dtype=bool)
    outcome_close_ms = np.asarray(outcome_close_ms)
    mask = valid & (close_ms >= int(window_start_ms)) & (close_ms < int(window_end_ms))
    if causal:
        mask &= outcome_close_ms < int(label_cutoff_ms)
        mask &= close_ms < int(T_ms) - HORIZON * BAR_MS
    return mask


def build_ingest(feats: dict, spec: dict, variant: str) -> dict:
    """Assemble pooled training arrays and per-window/symbol metadata.

    Returns X, y, sample_weight (pooled across symbols and windows), plus
    metadata rows and per-sample outcome_close_ms for maturation probes.
    """
    if variant not in WINDOW_WEIGHTS:
        raise ValueError(f"unknown variant {variant!r}")
    causal = variant != LEAKY_VARIANT
    weights = WINDOW_WEIGHTS[variant]
    T = int(spec["T_ms"])
    cutoff = int(spec["label_cutoff_ms"])

    xs, ys, ws, ocs, cls, sranks = [], [], [], [], [], []
    meta_rows = []
    for wname, w_start, w_end in resolved_windows():
        w_val = float(weights[wname])
        for sym in specs.SYMBOLS:
            close_ms = feats[sym]["close_ms"].astype(np.int64)
            lab = feats[sym]["labels"]["direction"]
            valid = lab["valid"].astype(bool)
            oc = lab["outcome_close_ms"].astype(np.int64)
            y_all = lab["y"].astype(np.int64)
            in_window = valid & (close_ms >= w_start) & (close_ms < w_end)
            elig = eligible_mask(close_ms, valid, oc, w_start, w_end, T, cutoff,
                                 causal=causal)
            idx = np.flatnonzero(elig)
            n_ing = int(len(idx))
            if n_ing:
                xs.append(feats[sym]["X"][idx])
                ys.append(y_all[idx])
                ws.append(np.full(n_ing, w_val, dtype=float))
                ocs.append(oc[idx])
                cls.append(close_ms[idx])
                sranks.append(np.full(n_ing, SYMBOL_RANK[sym], dtype=np.int64))
            n_excl = int((in_window & ~elig).sum()) if causal else 0
            meta = {
                "slice": spec["name"], "variant": variant, "leaky": not causal,
                "window": wname, "weight": w_val, "symbol": sym,
                "T_ms": T, "label_cutoff_ms": cutoff,
                "purge_bars": int(spec["purge_bars"]), "horizon": HORIZON,
                "decision_ts_ms": T,
                "n_valid_in_window": int(in_window.sum()),
                "n_ingested": n_ing,
                "n_excluded_by_causal_cutoff": n_excl,
                "n_feature_close_on_or_after_T_minus_H": int((close_ms[idx] >= T - HORIZON * BAR_MS).sum()) if n_ing else 0,
                "n_feature_close_on_or_after_T": int((close_ms[idx] >= T).sum()) if n_ing else 0,
                "n_outcome_on_or_after_cutoff": int((oc[idx] >= cutoff).sum()) if n_ing else 0,
                "n_outcome_after_T": int((oc[idx] > T).sum()) if n_ing else 0,
                "min_close_ms": int(close_ms[idx].min()) if n_ing else None,
                "max_close_ms": int(close_ms[idx].max()) if n_ing else None,
                "min_outcome_close_ms": int(oc[idx].min()) if n_ing else None,
                "max_outcome_close_ms": int(oc[idx].max()) if n_ing else None,
                "max_lead_ms": int(oc[idx].max() - T) if n_ing else None,
                "n_positive": int(y_all[idx].sum()) if n_ing else 0,
                "pos_rate": float(y_all[idx].mean()) if n_ing else None,
            }
            meta_rows.append(meta)

    if xs:
        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        w = np.concatenate(ws, axis=0)
        oc_all = np.concatenate(ocs, axis=0)
        cs_all = np.concatenate(cls, axis=0)
        rank_all = np.concatenate(sranks, axis=0)
        # Canonical pooled order: (feature close_ms asc, symbol rank asc).
        order = np.lexsort((rank_all, cs_all))
        X, y, w = X[order], y[order], w[order]
        oc_all, cs_all, rank_all = oc_all[order], cs_all[order], rank_all[order]
    else:
        n_feat = feats[specs.SYMBOLS[0]]["X"].shape[1]
        X = np.empty((0, n_feat), dtype=float)
        y = np.empty(0, dtype=np.int64)
        w = np.empty(0, dtype=float)
        oc_all = np.empty(0, dtype=np.int64)
        cs_all = np.empty(0, dtype=np.int64)
        rank_all = np.empty(0, dtype=np.int64)

    if len(y):
        if np.any(cs_all[1:] < cs_all[:-1]):
            raise RuntimeError("canonical fit order is not sorted by close_ms")
    order_sha = fit_order_sha256(cs_all, rank_all)

    return {
        "X": X, "y": y, "sample_weight": w,
        "outcome_close_ms": oc_all, "close_ms": cs_all,
        "symbol_rank": rank_all,
        "fit_order_sha256": order_sha,
        "fit_order_key": "(feature_close_ms asc, symbol_rank asc)",
        "meta_rows": meta_rows,
        "n_ingested": int(len(y)),
        "causal": causal,
        "pos_rate": float(y.mean()) if len(y) else None,
        "max_lead_ms": int(oc_all.max() - T) if len(oc_all) else None,
        "decision_ts_ms": T,
    }
