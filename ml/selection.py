"""Causal selection of the E2E abstention threshold.

The E2E policy predicts, per bar and symbol, the win probability and the
expected net R for both directions.  The *only* free inference knob is the
abstention threshold on the predicted net R (``E2EConfig.ev_threshold``).
Selecting it on the OOS window would be selection on the test set, so it is
selected on a **causal validation tail**: the ``val_days`` window that ends at
the fold cutoff, using only labels that matured at or before that cutoff.

Selection rule (mirrors the clean-v1 meta-label discipline):

* candidate thresholds = quantiles of the predicted ``max(E[R_net])`` on the
  validation tail, plus the raw prediction range;
* a candidate is eligible when it keeps at least ``min_trades`` validation
  samples;
* objective = weighted mean net R of the *chosen* direction minus its standard
  error (so a thin edge with huge variance cannot win);
* one-SE rule: among the candidates whose objective is within one standard
  error of the best, the **most conservative** (highest) threshold wins;
* if no candidate is eligible, the fold abstains (threshold = +inf) and the
  reason is recorded.  A fallback that trades everything is never used: with an
  unproven model the safe action is not to trade.

The selection is a *measurement*, never a training input: the selected
threshold is derived from the fitted model and the pre-cutoff tail only.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import E2EConfig
from .contracts import DAY_MS, EMBARGO_MS, PURGE_MS

__all__ = ["select_ev_threshold", "DEFAULT_VAL_DAYS", "DEFAULT_MIN_TRADES"]

DEFAULT_VAL_DAYS = 30
DEFAULT_MIN_TRADES = 30


def _predict_pairs(model: Any, panel: Any, pairs: np.ndarray,
                   context_len: int) -> np.ndarray:
    from .models import predict_windows

    if len(pairs) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    out = predict_windows(model, panel, pairs, context_len)
    return np.asarray(out, dtype=np.float64)


def select_ev_threshold(
    model: Any,
    panel: Any,
    labels: Any,
    cfg: E2EConfig,
    cutoff_ms: int,
    *,
    val_days: int = DEFAULT_VAL_DAYS,
    min_trades: int = DEFAULT_MIN_TRADES,
    grid_points: int = 20,
) -> dict[str, Any]:
    """Select the abstention threshold on the causal validation tail.

    ``cutoff_ms`` is the fold cutoff.  The tail is
    ``[cutoff - val_days days, cutoff)`` and only labels that matured at or
    before ``cutoff - EMBARGO_MS`` are used, so nothing that happens after the
    fold boundary can influence the selection.
    """
    from .dataset import build_validation_indices

    tail_start = int(cutoff_ms) - int(val_days) * DAY_MS
    data = build_validation_indices(
        panel, labels, tail_start, int(cutoff_ms), int(cutoff_ms),
        purge_ms=PURGE_MS, embargo_ms=EMBARGO_MS, matured_by_cutoff=True,
    )
    indices = np.asarray(data["indices"], dtype=np.int64)
    if len(indices) == 0:
        return {
            "threshold": float("inf"),
            "reason": "no_validation_tail",
            "n_validation": 0,
            "n_selected": 0,
            "objective": None,
            "candidates": [],
            "val_start_ms": tail_start,
            "val_end_ms": int(cutoff_ms),
        }

    pred = _predict_pairs(model, panel, indices, int(cfg.context_len))
    er = pred[:, 2:4]
    ev_max = np.max(er, axis=1)
    chosen = np.argmax(er, axis=1)
    net_r = np.asarray(data["net_r"], dtype=np.float64)
    dir_valid = np.asarray(data["dir_valid"], dtype=bool)
    weight = np.asarray(data["weight"], dtype=np.float64)

    rows = np.arange(len(indices))
    dir_ok = dir_valid[rows, chosen]
    r_sel = net_r[rows, chosen]
    w_sel = weight[rows]
    keep = dir_ok & np.isfinite(r_sel) & np.isfinite(ev_max)
    ev_max, r_sel, w_sel = ev_max[keep], r_sel[keep], w_sel[keep]
    if len(ev_max) == 0:
        return {
            "threshold": float("inf"), "reason": "no_valid_direction",
            "n_validation": int(len(indices)), "n_selected": 0,
            "objective": None, "candidates": [],
            "val_start_ms": tail_start, "val_end_ms": int(cutoff_ms),
        }

    qs = np.linspace(0.0, 0.95, max(2, int(grid_points)))
    candidates = sorted({float(np.quantile(ev_max, q)) for q in qs}
                        | {float(ev_max.min()) - 1e-9, 0.0})
    scored: list[dict[str, Any]] = []
    for thr in candidates:
        mask = ev_max > thr
        n = int(mask.sum())
        if n < int(min_trades):
            continue
        r = r_sel[mask]
        w = w_sel[mask]
        wsum = float(w.sum())
        if wsum <= 0:
            continue
        mean = float((r * w).sum() / wsum)
        var = float((w * (r - mean) ** 2).sum() / wsum)
        se = math.sqrt(var / max(n, 1))
        scored.append({
            "threshold": float(thr), "n": n, "mean_net_r": mean,
            "se": se, "objective": mean - se,
        })

    if not scored:
        return {
            "threshold": float("inf"),
            "reason": f"insufficient_trades(min={int(min_trades)})",
            "n_validation": int(len(ev_max)), "n_selected": 0,
            "objective": None, "candidates": [],
            "val_start_ms": tail_start, "val_end_ms": int(cutoff_ms),
        }

    best = max(scored, key=lambda d: d["objective"])
    one_se = best["objective"] - best["se"]
    eligible = [d for d in scored if d["objective"] >= one_se]
    chosen_row = max(eligible, key=lambda d: d["threshold"])  # most conservative
    return {
        "threshold": float(chosen_row["threshold"]),
        "reason": "selected",
        "n_validation": int(len(ev_max)),
        "n_selected": int(chosen_row["n"]),
        "objective": float(chosen_row["objective"]),
        "mean_net_r": float(chosen_row["mean_net_r"]),
        "se": float(chosen_row["se"]),
        "best_objective": float(best["objective"]),
        "candidates": scored,
        "val_start_ms": tail_start,
        "val_end_ms": int(cutoff_ms),
    }
