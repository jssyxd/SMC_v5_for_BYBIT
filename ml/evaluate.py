"""E2E evaluation: signal builder + SMCBacktester segment/fold runners.

The E2E policy plugs into the frozen SMC execution state machine through
``SMCBacktester.run(signal_fn=...)`` (constitution decision 1).  This module
owns three layers:

* ``build_signal_fn`` -- turn model predictions into the ``signal_fn`` contract
  ``(symbol, i, ts_ms, bt) -> (direction, priority, sl_dist, atr_sig) | None``.
* ``run_segment``   -- simulate one IS/OOS/holdout slice and summarize it.
* ``run_folds``     -- chain every folded segment chronologically, apply the
  frozen gates + funding coverage, and write the deliverable artifacts.

Only ``predict_panel_for_eval`` touches torch (lazy import), so the module is
importable without torch for pure-evaluation / registry scripts.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

# --- repo bootstrap: clean-v1 helpers live at the repo root, not inside ml/ ---
_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("BYBIT_LAB_ROOT", str(_ROOT / "bybit_lab"))
for _p in (str(_ROOT), str(_ROOT / "bybit_lab"), str(_ROOT / "autoresearch")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from smc import params as smc_params, simulator  # noqa: E402
from autoresearch.bench_recent import (  # noqa: E402
    augment_rounds,
    bootstrap_ev_lcb,
    summarize,
)
from autoresearch.realism import verify_funding_coverage  # noqa: E402

from . import gates  # noqa: E402
from .config import E2EConfig  # noqa: E402
from .contracts import (  # noqa: E402
    INITIAL_EQUITY,
    SL_ATR_MULT,
    SL_FLOOR_PCT,
)

__all__ = [
    "build_signal_fn",
    "predict_panel_for_eval",
    "run_segment",
    "run_folds",
    "default_params",
    "sigmoid",
]


# --------------------------------------------------------------------------- #
# signal_fn construction
# --------------------------------------------------------------------------- #
def sigmoid(x: Any) -> Any:
    """Numerically stable sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _align_to_grid(values: np.ndarray, close_ms: np.ndarray | None,
                   grid: np.ndarray, fill: float) -> np.ndarray:
    """Align a per-symbol prediction array onto the panel close_ms grid.

    ``close_ms`` is None -> the array is already length-T (panel grid).  If it
    is a subset of the grid, values are scattered onto their timestamp slots and
    missing bars are filled with ``fill`` (abstain).
    """
    values = np.asarray(values)
    T = len(grid)
    if close_ms is None:
        if len(values) != T:
            raise ValueError(f"prediction length {len(values)} != panel grid {T}")
        return values
    close_ms = np.asarray(close_ms, dtype=np.int64)
    if len(close_ms) != len(values):
        raise ValueError("close_ms length must match prediction arrays")
    if len(close_ms) == T and np.array_equal(close_ms, grid):
        return values
    out = np.full(T, fill, dtype=values.dtype)
    idx = np.searchsorted(grid, close_ms)
    valid = (idx >= 0) & (idx < T) & (grid[idx] == close_ms)
    out[idx[valid]] = values[valid]
    return out


def _normalize_predictions(predictions: Any, panel: Any, cfg: E2EConfig) -> dict[str, dict]:
    """Return ``{symbol: {"dir": int[T], "priority": float[T]}}`` on the panel grid.

    Accepts either a ``[T, S, 4]`` logits array ``(logit_long, logit_short,
    er_long, er_short)`` or a per-symbol dict ``{dir, priority, prob_long,
    prob_short, ev_long, ev_short, close_ms}``.  Applies the frozen inference
    abstention (``max(E[R_net]) <= ev_threshold`` or ``win prob < min_prob``)
    and fail-closes non-positive priorities to zero (abstain).
    """
    T = len(panel.close_ms)
    syms = list(panel.symbols)
    S = len(syms)
    grid = np.asarray(panel.close_ms, dtype=np.int64)
    out: dict[str, dict] = {}

    def _mask_abstain(dir_raw, ev_l, ev_s, prob_l, prob_s, prio_raw):
        dir_raw = np.asarray(dir_raw, dtype=np.int64)
        ev_l = np.asarray(ev_l, dtype=np.float64)
        ev_s = np.asarray(ev_s, dtype=np.float64)
        prob_l = np.asarray(prob_l, dtype=np.float64)
        prob_s = np.asarray(prob_s, dtype=np.float64)
        prio_raw = np.asarray(prio_raw, dtype=np.float64)
        ev_max = np.maximum(ev_l, ev_s)
        prob_chosen = np.where(dir_raw == 1, prob_l, np.where(dir_raw == -1, prob_s, 0.0))
        abstain = (
            (dir_raw == 0)
            | (ev_max <= float(cfg.ev_threshold))
            | (prob_chosen < float(cfg.min_prob))
            | ~np.isfinite(prio_raw)
            | (prio_raw <= 0.0)
        )
        dir_final = np.where(abstain, 0, dir_raw)
        prio_final = np.where(abstain, 0.0, prio_raw)
        return dir_final.astype(np.int64), prio_final

    if isinstance(predictions, np.ndarray) or (isinstance(predictions, (list, tuple))
                                               and len(predictions) and isinstance(predictions[0], (np.ndarray, list, tuple))):
        # [T', S, 4] logits: (logit_long, logit_short, er_long, er_short).
        # T' may be a partial grid (e.g. only bars with a full causal context);
        # it is aligned to the panel grid by position, trailing bars abstain.
        arr = np.asarray(predictions, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"logits must be [T,S,4], got shape {arr.shape}")
        if arr.shape[1] != S:
            raise ValueError(f"logits symbols {arr.shape[1]} != panel symbols {S}")
        if arr.shape[0] > T:
            raise ValueError(f"logits bars {arr.shape[0]} > panel bars {T}")
        if arr.shape[0] < T:
            # Right-aligned: the logits cover the most recent bars of the panel.
            pad = np.zeros((T - arr.shape[0], S, 4), dtype=np.float64)
            arr = np.concatenate([pad, arr], axis=0)
        logit_l = arr[:, :, 0]
        logit_s = arr[:, :, 1]
        ev_l = arr[:, :, 2]
        ev_s = arr[:, :, 3]
        prob_l = sigmoid(logit_l)
        prob_s = sigmoid(logit_s)
        dir_raw = np.where(ev_l > ev_s, 1, np.where(ev_s > ev_l, -1, 0))
        prio_raw = np.where(dir_raw == 1, 100.0 * prob_l, np.where(dir_raw == -1, 100.0 * prob_s, 0.0))
        for k, s in enumerate(syms):
            d, p = _mask_abstain(dir_raw[:, k], ev_l[:, k], ev_s[:, k],
                                 prob_l[:, k], prob_s[:, k], prio_raw[:, k])
            out[s] = {"dir": d, "priority": p}
        return out

    if not isinstance(predictions, dict):
        raise TypeError("predictions must be a [T,S,4] logits array or dict[symbol]->dict")

    for s in syms:
        p = predictions.get(s)
        if p is None:
            out[s] = {"dir": np.zeros(T, dtype=np.int64), "priority": np.zeros(T)}
            continue
        if not isinstance(p, dict):
            raise TypeError(f"predictions[{s!r}] must be a dict")
        p = dict(p)
        close = np.asarray(p["close_ms"], dtype=np.int64) if p.get("close_ms") is not None else None

        ev_l = _align_to_grid(np.asarray(p.get("ev_long", []), dtype=np.float64),
                              close, grid, -np.inf)
        ev_s = _align_to_grid(np.asarray(p.get("ev_short", []), dtype=np.float64),
                              close, grid, -np.inf)
        prob_l = _align_to_grid(np.asarray(p.get("prob_long", []), dtype=np.float64),
                                close, grid, 0.0)
        prob_s = _align_to_grid(np.asarray(p.get("prob_short", []), dtype=np.float64),
                                close, grid, 0.0)

        if "dir" in p:
            dir_raw = _align_to_grid(np.asarray(p["dir"], dtype=np.int64), close, grid, 0)
        else:
            dir_raw = np.where(ev_l > ev_s, 1, np.where(ev_s > ev_l, -1, 0))

        if "priority" in p:
            prio_raw = _align_to_grid(np.asarray(p["priority"], dtype=np.float64),
                                      close, grid, 0.0)
        else:
            prob_chosen = np.where(dir_raw == 1, prob_l, np.where(dir_raw == -1, prob_s, 0.0))
            prio_raw = 100.0 * prob_chosen

        d, prio = _mask_abstain(dir_raw, ev_l, ev_s, prob_l, prob_s, prio_raw)
        out[s] = {"dir": d, "priority": prio}
    return out


def build_signal_fn(predictions: Any, panel: Any, cfg: E2EConfig) -> Callable:
    """Build ``signal_fn(symbol, i, ts_ms, bt) -> (direction, priority, sl_dist, atr_sig) | None``.

    Contract (frozen): ``direction`` in {+1, -1}; ``priority`` strictly > 0;
    ``sl_dist = max(1.5 * ATR14, 0.005 * close)``; ``atr_sig = ATR14``.
    Abstain (return ``None``) when the chosen direction's max net R is
    ``<= ev_threshold``, its win probability is ``< min_prob``, or priority is
    not strictly positive.
    """
    pred = _normalize_predictions(predictions, panel, cfg)
    syms = list(panel.symbols)
    sidx = {s: k for k, s in enumerate(syms)}
    atr_col = np.asarray(panel.atr14, dtype=np.float64)          # [T, S]
    close_col = np.asarray(panel.close, dtype=np.float64)        # [T, S]

    dir_map = {s: pred[s]["dir"] for s in syms}
    prio_map = {s: pred[s]["priority"] for s in syms}
    sl_map: dict[str, np.ndarray] = {}
    atr_map: dict[str, np.ndarray] = {}
    for s in syms:
        k = sidx[s]
        atr = atr_col[:, k]
        close = close_col[:, k]
        sl = np.maximum(SL_ATR_MULT * atr, SL_FLOOR_PCT * close)
        sl_map[s] = sl
        atr_map[s] = atr

    def signal_fn(symbol: str, i: int, ts_ms: int, bt: Any):
        if symbol not in dir_map:
            return None
        d = int(dir_map[symbol][i])
        if d == 0:
            return None
        prio = float(prio_map[symbol][i])
        if not (prio > 0.0) or not math.isfinite(prio):
            return None
        sl = float(sl_map[symbol][i])
        atr = float(atr_map[symbol][i])
        if not (sl > 0.0) or not math.isfinite(sl):
            return None
        if not math.isfinite(atr) or atr <= 0.0:
            return None
        return (d, prio, sl, atr)

    return signal_fn


def predict_panel_for_eval(model: Any, panel: Any, cfg: E2EConfig,
                           device: str = "cpu") -> dict[str, dict]:
    """Predict the full panel via ``ml.models.predict_windows`` (lazy import).

    Returns the per-symbol dict consumed by ``build_signal_fn``:
    ``{symbol: {dir, priority, prob_long, prob_short, ev_long, ev_short, close_ms}}``.
    ``dir`` is the direction with the higher predicted net R (0 = tie/abstain);
    ``priority = 100 * sigmoid(logit_chosen)`` (strictly positive).

    ``ml.models.predict_windows`` returns ``(logit_long, logit_short, er_long,
    er_short)`` per (bar, symbol) pair; bare bar indices give ``[N, S, 4]``.
    """
    try:
        from ml.models import predict_windows  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on sibling module
        raise ImportError(
            "ml.models.predict_windows is unavailable (Agent B module not landed "
            "or torch missing). build a signal_fn directly instead."
        ) from exc

    T = len(panel.close_ms)
    S = len(panel.symbols)
    context_len = int(cfg.context_len)
    # Bars with a full causal context window; all symbols.
    bars = np.arange(context_len - 1, T, dtype=np.int64)
    full = np.asarray(predict_windows(model, panel, bars, context_len, device),
                      dtype=np.float64)
    if full.ndim != 3 or full.shape[2] != 4:
        raise ValueError(f"predict_windows returned {full.shape}, expected [N,S,4]")
    if full.shape[0] != len(bars) or full.shape[1] != S:
        raise ValueError(f"prediction grid {full.shape[:2]} != panel grid [T={T}, S={S}]")

    # Pad to the full panel grid: bars before the first full context window
    # have no prediction -> abstain (dir 0, priority 0).
    lead = int(context_len - 1)
    full4 = np.zeros((T, S, 4), dtype=np.float64)
    full4[lead:, :, :] = full

    logit_l = full4[:, :, 0]
    logit_s = full4[:, :, 1]
    ev_l = full4[:, :, 2]
    ev_s = full4[:, :, 3]
    prob_l = sigmoid(logit_l)
    prob_s = sigmoid(logit_s)
    dir_arr = np.where(ev_l > ev_s, 1, np.where(ev_s > ev_l, -1, 0))
    prob_chosen = np.where(dir_arr == 1, prob_l, np.where(dir_arr == -1, prob_s, 0.0))
    priority = 100.0 * prob_chosen
    dir_arr[:lead, :] = 0
    priority[:lead, :] = 0.0

    grid = np.asarray(panel.close_ms, dtype=np.int64)
    out: dict[str, dict] = {}
    for k, s in enumerate(panel.symbols):
        out[s] = {
            "dir": dir_arr[:, k].astype(np.int64),
            "priority": priority[:, k],
            "prob_long": prob_l[:, k],
            "prob_short": prob_s[:, k],
            "ev_long": ev_l[:, k],
            "ev_short": ev_s[:, k],
            "close_ms": grid,
        }
    return out


# --------------------------------------------------------------------------- #
# params / segment / fold runners
# --------------------------------------------------------------------------- #
def default_params(cfg: E2EConfig | None = None) -> smc_params.StrategyParams:
    """Frozen SMC v5 geometry, TP2 market (mirror live), 2 bps primary slippage."""
    p = smc_params.baseline_params()
    p.tp2_fill_mode = getattr(cfg, "tp2_fill_mode", "market") or "market"
    p.taker_slippage_bps = 2.0
    return p


def run_segment(market: simulator.MarketData, funding: dict, segment: dict,
                signal_fn: Callable | None, params: smc_params.StrategyParams,
                equity_start: float) -> tuple[list[dict], dict, float]:
    """Simulate one evaluated segment; returns (rows, segment_summary, new_equity).

    ``segment`` keys: ``stage``, ``split``, ``eval_start_ms``, ``eval_end_ms``.
    ``params.initial_equity`` is set from ``equity_start`` (chained across
    segments); ``SMCBacktester.run`` force-closes open positions at the boundary.
    """
    name = segment["stage"]
    split = segment["split"]
    run_start = int(segment["eval_start_ms"])
    run_end = int(segment["eval_end_ms"])

    p = copy.copy(params) if params is not None else default_params()
    p.initial_equity = float(equity_start)

    bt = simulator.SMCBacktester(market, p)
    res = bt.run(run_start, run_end, signal_fn=signal_fn,
                 collect_signals=False, force_close_boundary=True)
    rows = augment_rounds(res["rounds"], name, split, funding)
    seg_m = summarize(rows, equity_start=float(equity_start))

    segment_out = {
        "stage": name,
        "split": split,
        "start_ms": run_start,
        "end_ms": run_end,
        "equity_start": round(float(equity_start), 4),
        "ev_lcb_block5d": bootstrap_ev_lcb(rows, "block5d"),
        "ev_lcb_month": bootstrap_ev_lcb(rows, "month"),
        "boundary_mtm_count": sum(1 for r in rows if r.get("outcome") == "BOUNDARY_MTM"),
        **{k: (v if math.isfinite(float(v)) else None) for k, v in seg_m.items()},
    }
    return rows, segment_out, float(equity_start) + float(seg_m["net_pnl"])


def _is_model(obj: Any) -> bool:
    if obj is None:
        return False
    if hasattr(obj, "predict_windows"):
        return True
    try:
        import torch.nn as nn  # type: ignore
        return isinstance(obj, nn.Module)
    except Exception:
        return False


def _resolve_signal_fn(fit_result: Any, panel: Any, cfg: E2EConfig) -> Callable | None:
    """Map ``fit_fn(fold)`` output to a signal_fn (or None for the native SMC gate)."""
    if fit_result is None:
        return None
    if _is_model(fit_result):
        preds = predict_panel_for_eval(fit_result, panel, cfg)
        return build_signal_fn(preds, panel, cfg)
    if callable(fit_result):
        return fit_result
    raise TypeError("fit_fn must return a signal_fn callable, a model, or None")


def _equity_curve(rows: list[dict], equity_start: float) -> list[dict]:
    """Funding-adjusted chronological equity path (mirrors bench_recent)."""
    eq = float(equity_start)
    curve: list[dict] = []
    ordered = sorted(rows, key=lambda r: (int(r["exit_ts_ms"]), int(r["entry_ts_ms"]), r["symbol"]))
    for r in ordered:
        eq += float(r["net_pnl_adj"])
        curve.append({"ts_ms": int(r["exit_ts_ms"]), "equity": eq,
                      "symbol": r["symbol"], "net_pnl_adj": float(r["net_pnl_adj"])})
    return curve


def _stage_names(folds: Sequence[dict]) -> tuple[str, ...]:
    seen: list[str] = []
    for f in sorted(folds, key=lambda f: int(f.get("eval_start_ms", 0))):
        s = f.get("stage")
        if s and s != "HOLDOUT" and s not in seen:
            seen.append(s)
    return tuple(seen)


def run_folds(
    panel: Any,
    market: simulator.MarketData,
    funding: dict,
    labels: Any = None,
    folds: Sequence[dict] | None = None,
    fit_fn: Callable | None = None,
    cfg: E2EConfig | None = None,
    params: smc_params.StrategyParams | None = None,
    equity_start: float = INITIAL_EQUITY,
    out_dir: str | Path | None = None,
) -> dict:
    """Run IS/OOS + HOLDOUT segments chained chronologically; gates + funding.

    ``folds`` is the ``ml.windows_e2e.fold_definitions`` output: a list of dicts
    each carrying ``stage``, ``split``, ``fold_cutoff_ms``, ``eval_start_ms``,
    ``eval_end_ms``, ``window_start_ms``, ``window_end_ms``, ``weight`` (the
    HOLDOUT entry has ``stage == "HOLDOUT"``).  ``fit_fn(fold)`` returns a
    signal_fn (or model) trained causally before ``fold_cutoff_ms``; returning
    ``None`` (or ``fit_fn=None`` entirely) yields the native SMC gate (B0).

    Chains ``equity_start`` across segments exactly like
    ``stage_training._run_segments``, applies the frozen gates + funding
    coverage, and writes ``summary.json`` / ``all_trades.csv`` /
    ``holdout_trades.csv`` / ``equity.csv`` / ``report.md`` when ``out_dir`` is
    given.  ``labels`` is accepted for API parity (fitting happens in
    ``fit_fn``); it is not read directly.
    """
    cfg = cfg or E2EConfig()
    params = params if params is not None else default_params(cfg)
    folds = list(folds or [])

    ordered = sorted(folds, key=lambda f: (int(f.get("eval_start_ms", 0)),
                                           0 if f.get("split") == "IS" else 1))
    all_rows: list[dict] = []
    segments: list[dict] = []
    eq = float(equity_start)
    t0 = time.time()

    for fold in ordered:
        fit_result = None
        fit_error: str | None = None
        if fit_fn is not None:
            try:
                fit_result = fit_fn(fold)
            except Exception as exc:
                # A fold whose training pool is empty (e.g. the earliest window
                # before any label matures) must not abort the whole run.
                # Fall back to the native SMC gate and record the reason.
                fit_error = f"{type(exc).__name__}: {exc}"
        signal_fn = _resolve_signal_fn(fit_result, panel, cfg)
        rows, segment, eq = run_segment(market, funding, fold, signal_fn, params, eq)
        if fit_error is not None:
            segment["fit_error"] = fit_error
            segment["native_gate_fallback"] = True
        all_rows.extend(rows)
        segments.append(segment)

    stage_rows = gates.pool_rows(all_rows, exclude_holdout=True)
    oos_rows = gates.pool_rows(stage_rows, split="OOS")
    is_rows = gates.pool_rows(stage_rows, split="IS")
    holdout_rows = [r for r in all_rows if r.get("slice") == "HOLDOUT"]

    funding_coverage = verify_funding_coverage(list(oos_rows), funding)
    stage_names = _stage_names(ordered)
    gate = gates.gate_checks(stage_rows, oos_rows, funding_coverage=funding_coverage,
                             stage_names=stage_names)

    per_stage: dict[str, dict] = {}
    for name in stage_names:
        per_stage[name] = {
            "is": summarize(gates.pool_rows(stage_rows, stage=name, split="IS")),
            "oos": summarize(gates.pool_rows(stage_rows, stage=name, split="OOS")),
            "oos_ev_lcb_block5d": bootstrap_ev_lcb(
                gates.pool_rows(stage_rows, stage=name, split="OOS"), "block5d"),
            "oos_ev_lcb_month": bootstrap_ev_lcb(
                gates.pool_rows(stage_rows, stage=name, split="OOS"), "month"),
        }

    is_m = summarize(is_rows)
    oos_m = summarize(oos_rows)
    holdout_m = summarize(holdout_rows)
    equity_curve = _equity_curve(all_rows, equity_start)

    summary = {
        "gate": gate,
        "overall_is": is_m,
        "overall_oos": oos_m,
        "overall_oos_ev_lcb_block5d_usdt": bootstrap_ev_lcb(oos_rows, "block5d"),
        "overall_oos_ev_lcb_month_cluster_usdt": bootstrap_ev_lcb(oos_rows, "month"),
        "per_stage": per_stage,
        "segments": segments,
        "holdout": holdout_m,
        "holdout_ev_lcb_block5d": bootstrap_ev_lcb(holdout_rows, "block5d"),
        "funding_coverage": funding_coverage,
        "final_equity": float(eq),
        "initial_equity": float(equity_start),
        "protocol": {
            "schema": cfg.gate_schema,
            "symbols": list(panel.symbols),
            "tp2_fill_mode": params.tp2_fill_mode,
            "taker_slippage_bps": float(params.taker_slippage_bps),
            "baseline_b0": bool(fit_fn is None),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        pd.DataFrame(all_rows).to_csv(out / "all_trades.csv", index=False)
        pd.DataFrame(holdout_rows).to_csv(out / "holdout_trades.csv", index=False)
        pd.DataFrame(equity_curve).to_csv(out / "equity.csv", index=False)
        (out / "report.md").write_text(_render_report(summary), encoding="utf-8")

    return summary


def _render_report(summary: dict) -> str:
    gate = summary["gate"]
    checks = gate["checks"]
    oos = summary["overall_oos"]
    lines: list[str] = [
        "# E2E v1 evaluation report",
        "",
        f"- Verdict: **{'PASS' if gate['pass'] else 'REJECT/ABSTAIN'}**",
        f"- OOS trades: {oos['trades']} | net EV {oos['net_expectancy']:.4f} USDT | "
        f"PF {oos['profit_factor']:.3f} | maxDD {oos['max_drawdown_pct']:.2f}% | "
        f"Sharpe {oos['sharpe']:.3f}",
        f"- Holdout trades: {summary['holdout']['trades']} | "
        f"net EV {summary['holdout']['net_expectancy']:.4f} USDT",
        f"- Final equity: {summary['final_equity']:.2f} USDT "
        f"(elapsed {summary['elapsed_sec']:.1f}s)",
        "",
        "## Gates",
        "",
    ]
    for name, ok in checks.items():
        lines.append(f"- [{'x' if ok else ' '}] {name}")
    lines += [
        "",
        "## Per-stage OOS net expectancy (USDT)",
        "",
    ]
    for name, ev in gate["per_stage_oos_ev"].items():
        lines.append(f"- {name}: {ev:.4f}")
    lines += [
        "",
        f"- OOS month clusters: {gate['oos_month_clusters']}",
        f"- OOS 5-day-block clusters: {gate['oos_block5d_clusters']}",
        f"- Funding coverage: {gate['funding_coverage']['status']} "
        f"({gate['funding_coverage']['trades_incomplete']}/{gate['funding_coverage']['trades_total']} incomplete)",
        "",
    ]
    return "\n".join(lines)
