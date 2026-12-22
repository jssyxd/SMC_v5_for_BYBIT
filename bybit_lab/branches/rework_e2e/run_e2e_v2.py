"""Reworked E2E 15m ML walk-forward runner (purged monthly protocol).

Own code lives in branches/rework_e2e/.  Reuses the causal feature store and the
portfolio backtester from branches/wu_e2e (read-only) so trades stay comparable.

Protocol:
  - 58 monthly blocks 2022-01..2026-10: IS = H1, OOS = H2, retrain every month.
  - Purge >= H=4 bars at the IS/OOS boundary: every training row satisfies
    close_ms[j+H] <= IS end (= OOS start); verified by label_maturity_probe.
  - Model + confidence threshold selected on IS only, frozen for OOS.
  - Acceptance = IS/OOS net expectation Wilson lower bound > 0 with
    IS trades >= 200 and OOS trades >= 50 (WR>60% is legacy diagnostic only;
    protocol.win_threshold=0.60 kept for audit compatibility).
  - Primary label = Label A (forward-return sign).  Label B (simulator TP/SL
    round outcome) is an explicitly separated bounded-set ablation and
    alignment check; labels are never mixed.
  - Bounded compute: shallow LightGBM / logistic / SGD comparison on a
    12-block spread subset; full 58-month run only for the primary config.
"""
from __future__ import annotations

import os

for _k, _v in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
               ("MKL_NUM_THREADS", "1"), ("NUMEXPR_NUM_THREADS", "1")):
    os.environ.setdefault(_k, _v)

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smc import data as smc_data
from smc import metrics as M
from smc import specs
from smc.params import baseline_params
from smc.simulator import MarketData

from branches.wu_e2e import features
from branches.wu_e2e.runner import MLBacktester

from . import labels
from . import models
from . import protocol

COLS = features.FEATURE_COLS + features.SYMBOL_DUMMY_COLS
SYMBOLS = specs.SYMBOLS
ARTIFACT_DIR = specs.ARTIFACTS_DIR / "rework" / "e2e_v2"
PRIMARY_MODEL = "shallow_lgbm"
PRIMARY_LABEL_MODE = "A"
COMPARISON_BLOCK_INDICES = [2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57]
MODEL_COMPARE_NAMES = ["shallow_lgbm", "logistic", "sgd", "shallow_lgbm_label_b"]


def _run_backtest(market, params, pred, conf, tau, windows) -> dict:
    rounds, legs = [], []
    for s, e in windows:
        bt = MLBacktester(market, params, pred, conf, tau)
        res = bt.run(s, e, offline=None)
        rounds.extend(res["rounds"])
        legs.extend(res["legs"])
    return {"rounds": rounds, "legs": legs}


def _gather_label_a_train(frames, is_start: int, is_end: int) -> dict:
    Xs, ys = [], []
    n_rows_raw = n_rows_finite = n_dropped = n_spill_excluded = 0
    max_label_close = 0.0
    max_lead = -float("inf")
    for s in SYMBOLS:
        f = frames[s]
        cm = f["close_ms"].to_numpy(dtype=np.int64)
        lcm = f["label_close_ms_4"].to_numpy(dtype=np.float64)
        is_raw = (cm >= int(is_start)) & (cm < int(is_end))
        finite_lcm = np.isfinite(lcm)
        n_spill_excluded += int((is_raw & finite_lcm & (lcm > float(is_end))).sum())
        mask = protocol.build_train_mask(cm, lcm, is_start, is_end)
        X = f.loc[mask, COLS].to_numpy(dtype=np.float32)
        yv = f.loc[mask, "y_4"].to_numpy(dtype=np.float32)
        finite = np.isfinite(X).all(axis=1) & np.isfinite(yv)
        idx = np.where(mask)[0]
        n_rows_raw += int(mask.sum())
        n_rows_finite += int(finite.sum())
        n_dropped += int((~finite).sum())
        if finite.any():
            ing_idx = idx[finite]
            lc = lcm[ing_idx]
            max_label_close = max(max_label_close, float(lc.max()))
            # actual close_ms[j+H] must be <= is_end
            lead = (lcm[ing_idx] - float(is_end)) / protocol.BAR_MS
            max_lead = max(max_lead, float(lead.max()))
        Xs.append(X[finite])
        ys.append(yv[finite])
    X = np.concatenate(Xs, axis=0) if Xs else np.zeros((0, len(COLS)), np.float32)
    y = np.concatenate(ys, axis=0) if ys else np.zeros(0, np.float32)
    if max_lead == -float("inf"):
        max_lead = 0.0
    return {
        "X": X, "y": y,
        "stats": {
            "n_train_rows_raw": int(n_rows_raw),
            "n_train_rows_finite": int(n_rows_finite),
            "n_dropped_nonfinite": int(n_dropped),
            "n_label_spill_excluded": int(n_spill_excluded),
            "cutoff_ms": int(is_end),
            "max_label_close_ms": float(max_label_close),
            "max_lead_bars": float(max_lead),
            "label_rule": "close_ms[j+H] <= IS end",
            "purge_bars": int(protocol.PURGE_BARS),
        },
    }


def _gather_label_b_train(frames, label_b: dict, is_start: int, is_end: int) -> dict:
    out = {"long": None, "short": None}
    for d in ("long", "short"):
        Xs, ys = [], []
        n_raw = n_fin = n_drop = 0
        max_lead = -float("inf")
        max_mat = 0.0
        for s in SYMBOLS:
            f = frames[s]
            cm = f["close_ms"].to_numpy(dtype=np.int64)
            lb = label_b[s][d]
            mask = protocol.build_outcome_train_mask(
                cm, lb["resolved"], lb["maturity_close_ms"], is_start, is_end)
            X = f.loc[mask, COLS].to_numpy(dtype=np.float32)
            yv = lb["win"][mask].astype(np.float32)
            finite = np.isfinite(X).all(axis=1)
            idx = np.where(mask)[0]
            n_raw += int(mask.sum())
            n_fin += int(finite.sum())
            n_drop += int((~finite).sum())
            if finite.any():
                mat = lb["maturity_close_ms"][idx[finite]]
                max_mat = max(max_mat, float(np.nanmax(mat)) if len(mat) else 0.0)
                max_lead = max(max_lead, float(np.nanmax((mat - float(is_end)) / protocol.BAR_MS)))
            Xs.append(X[finite])
            ys.append(yv[finite])
        if max_lead == -float("inf"):
            max_lead = 0.0
        out[d] = {
            "X": np.concatenate(Xs, axis=0) if Xs else np.zeros((0, len(COLS)), np.float32),
            "y": np.concatenate(ys, axis=0) if ys else np.zeros(0, np.float32),
            "stats": {
                "n_train_rows": int(n_fin),
                "n_train_rows_raw": int(n_raw),
                "n_dropped_nonfinite": int(n_drop),
                "max_maturity_close_ms": float(max_mat),
                "max_lead_bars": float(max_lead),
                "label_rule": "outcome exit close_ms <= IS end and close_ms[j+H] <= IS end",
            },
        }
    return out


def _pred_index_rows(frames, pred_mask: np.ndarray):
    rows = []
    for s in SYMBOLS:
        f = frames[s]
        idx = np.where(pred_mask)[0]
        X = f.loc[pred_mask, COLS].to_numpy(dtype=np.float32)
        rows.append((s, idx, X))
    return rows


def _unpack_predictions(frames, pred_mask, rows, p_flat, conf_flat=None) -> tuple[dict, dict]:
    n = len(frames[SYMBOLS[0]])
    pred = {s: np.full(n, np.nan, dtype=np.float32) for s in SYMBOLS}
    conf = {s: np.full(n, np.nan, dtype=np.float32) for s in SYMBOLS}
    offset = 0
    for s, idx, X in rows:
        k = len(idx)
        p = p_flat[offset:offset + k]
        pred[s][idx] = p
        if conf_flat is not None:
            conf[s][idx] = conf_flat[offset:offset + k]
        else:
            conf[s][idx] = np.abs(p - 0.5).astype(np.float32)
        offset += k
    return pred, conf


def _predict_label_a(model_name: str, train_X, train_y, frames, pred_mask: np.ndarray):
    rows = _pred_index_rows(frames, pred_mask)
    Xp = np.concatenate([X for _, _, X in rows], axis=0)
    finite = np.isfinite(Xp).all(axis=1)
    p_flat = np.full(len(Xp), np.nan, dtype=np.float32)
    meta = {"model": model_name, "n_train": int(len(train_y)),
            "n_pred_rows": int(len(Xp)), "n_pred_nonfinite": int((~finite).sum())}
    if finite.any():
        p, m = models.fit_predict_binary(
            model_name, train_X, (train_y > 0).astype(np.int32), Xp[finite])
        p_flat[finite] = p
        meta.update({k: v for k, v in m.items() if k != "model"})
    pred, conf = _unpack_predictions(frames, pred_mask, rows, p_flat)
    return pred, conf, meta


def _predict_label_b(label_b_train: dict, frames, pred_mask: np.ndarray):
    rows = _pred_index_rows(frames, pred_mask)
    Xp = np.concatenate([X for _, _, X in rows], axis=0)
    finite = np.isfinite(Xp).all(axis=1)
    p_long = np.full(len(Xp), np.nan, dtype=np.float32)
    p_short = np.full(len(Xp), np.nan, dtype=np.float32)
    meta = {"model": "shallow_lgbm_label_b",
            "n_train_long": int(len(label_b_train["long"]["y"])),
            "n_train_short": int(len(label_b_train["short"]["y"])),
            "n_pred_rows": int(len(Xp)), "n_pred_nonfinite": int((~finite).sum())}
    if finite.any():
        pl, ml = models.fit_predict_binary(
            "shallow_lgbm", label_b_train["long"]["X"],
            label_b_train["long"]["y"].astype(np.int32), Xp[finite])
        ps, ms = models.fit_predict_binary(
            "shallow_lgbm", label_b_train["short"]["X"],
            label_b_train["short"]["y"].astype(np.int32), Xp[finite])
        p_long[finite] = pl
        p_short[finite] = ps
        meta["long_fit"] = ml
        meta["short_fit"] = ms
    diff = p_long - p_short
    pred_flat = (0.5 + 0.5 * np.clip(diff, -1.0, 1.0)).astype(np.float32)
    conf_flat = (np.abs(diff) * 0.5).astype(np.float32)
    pred, conf = _unpack_predictions(frames, pred_mask, rows, pred_flat, conf_flat)
    return pred, conf, meta


def evaluate_block(block: protocol.MonthlyBlock, frames, market, params,
                   model_name: str, label_mode: str, label_b: dict | None = None) -> dict:
    is_start, is_end = block.is_windows[0]
    oos_start, oos_end = block.oos_windows[0]
    assert is_end == oos_start
    pred_mask = (frames[SYMBOLS[0]]["close_ms"].to_numpy(dtype=np.int64) >= is_start) & (
        frames[SYMBOLS[0]]["close_ms"].to_numpy(dtype=np.int64) < oos_end)

    train_stats = {}
    if label_mode == "A":
        tr = _gather_label_a_train(frames, is_start, is_end)
        Xtr, ytr = tr["X"], tr["y"]
        train_stats["label_a"] = tr["stats"]
        pred, conf, fit_meta = _predict_label_a(model_name, Xtr, ytr, frames, pred_mask)
    elif label_mode == "B":
        if label_b is None:
            label_b = {s: labels.compute_label_b(frames[s], s, params) for s in SYMBOLS}
        tr = _gather_label_b_train(frames, label_b, is_start, is_end)
        train_stats["label_b"] = {
            "long": tr["long"]["stats"], "short": tr["short"]["stats"]}
        pred, conf, fit_meta = _predict_label_b(tr, frames, pred_mask)
    else:
        raise ValueError(f"unknown label_mode: {label_mode}")

    grid_rows = []
    for tau in protocol.THRESHOLD_GRID:
        r = _run_backtest(market, params, pred, conf, tau, block.is_windows)
        grid_rows.append({"tau": tau, "metrics": M.round_metrics(r["rounds"])})
    tau, selection = protocol.select_threshold(grid_rows, min_trades=protocol.MIN_IS_TRADES)

    is_r = _run_backtest(market, params, pred, conf, tau, block.is_windows)
    is_metrics = M.round_metrics(is_r["rounds"])
    oos_r = _run_backtest(market, params, pred, conf, tau, block.oos_windows)
    oos_metrics = M.round_metrics(oos_r["rounds"])
    gate = protocol.acceptance_gate(is_metrics, oos_metrics)

    label_name = labels.LABEL_A_NAME if label_mode == "A" else labels.LABEL_B_NAME
    for rd in is_r["rounds"]:
        rd.update({"split": "IS", "block": block.label, "block_index": block.index,
                   "model": model_name if label_mode == "A" else models.LABEL_B_MODEL,
                   "label_mode": label_mode, "label_name": label_name, "tau": tau})
    for rd in oos_r["rounds"]:
        rd.update({"split": "OOS", "block": block.label, "block_index": block.index,
                   "model": model_name if label_mode == "A" else models.LABEL_B_MODEL,
                   "label_mode": label_mode, "label_name": label_name, "tau": tau})
    for lg in is_r["legs"]:
        lg.update({"split": "IS", "block": block.label, "block_index": block.index,
                   "model": model_name if label_mode == "A" else models.LABEL_B_MODEL,
                   "label_mode": label_mode, "tau": tau})
    for lg in oos_r["legs"]:
        lg.update({"split": "OOS", "block": block.label, "block_index": block.index,
                   "model": model_name if label_mode == "A" else models.LABEL_B_MODEL,
                   "label_mode": label_mode, "tau": tau})

    return {
        "block": block.label, "index": block.index,
        "model": model_name if label_mode == "A" else models.LABEL_B_MODEL,
        "label_mode": label_mode, "label_name": label_name,
        "selected_tau": tau, "selection": selection,
        "is_windows": [list(w) for w in block.is_windows],
        "oos_windows": [list(w) for w in block.oos_windows],
        "train_stats": train_stats, "fit_meta": fit_meta,
        "is_rounds": is_r["rounds"], "oos_rounds": oos_r["rounds"],
        "legs_is": is_r["legs"], "legs_oos": oos_r["legs"],
        "is_metrics": is_metrics, "oos_metrics": oos_metrics,
        "gate": gate,
    }


def _aggregate(results: list[dict]) -> dict:
    is_rows = [rd for r in results for rd in r["is_rounds"]]
    oos_rows = [rd for r in results for rd in r["oos_rounds"]]
    is_m = M.round_metrics(is_rows)
    oos_m = M.round_metrics(oos_rows)
    acc = protocol.acceptance_gate(is_m, oos_m)
    return {
        "blocks": len(results),
        "block_indices": [r["index"] for r in results],
        "overall_is": is_m,
        "overall_oos": oos_m,
        "blocks_gate_pass": int(sum(1 for r in results if r["gate"]["pass"])),
        "blocks_is_above_60": int(sum(1 for r in results if r["is_metrics"]["win_rate"] > 0.60)),
        "blocks_oos_above_60": int(sum(1 for r in results if r["oos_metrics"]["win_rate"] > 0.60)),
        "blocks_both_above_60": int(sum(
            1 for r in results if r["is_metrics"]["win_rate"] > 0.60
            and r["oos_metrics"]["win_rate"] > 0.60)),
        "acceptance_overall": acc,
        "is_trades": int(is_m["trades"]), "oos_trades": int(oos_m["trades"]),
        "is_net_pnl": float(is_m["net_pnl"]), "oos_net_pnl": float(oos_m["net_pnl"]),
        "is_win_rate": float(is_m["win_rate"]), "oos_win_rate": float(oos_m["win_rate"]),
        "is_net_expectancy": float(is_m["net_expectancy"]),
        "oos_net_expectancy": float(oos_m["net_expectancy"]),
        "is_net_ev_lcb": float(is_m["net_expectancy_wilson_lb"]),
        "oos_net_ev_lcb": float(oos_m["net_expectancy_wilson_lb"]),
    }


def _model_meta_for_selected(r: dict) -> dict:
    if r["label_mode"] == "B":
        return {"label_b": r["fit_meta"]}
    return {
        "model": r["model"],
        "hyperparams": r["fit_meta"].get("params", {}),
        "n_train_samples": r["fit_meta"].get("n_train"),
        "n_pred_rows": r["fit_meta"].get("n_pred_rows"),
        "n_pred_nonfinite": r["fit_meta"].get("n_pred_nonfinite"),
    }


def write_artifacts(results: list[dict], comparison: dict, elapsed_sec: float,
                    output_dir: Path = ARTIFACT_DIR) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    is_rows = [rd for r in results for rd in r["is_rounds"]]
    oos_rows = [rd for r in results for rd in r["oos_rounds"]]
    all_rows = is_rows + oos_rows
    legs_rows = [lg for r in results for lg in (r["legs_is"] + r["legs_oos"])]

    pd.DataFrame(is_rows).to_csv(output_dir / "is_trades.csv", index=False)
    pd.DataFrame(oos_rows).to_csv(output_dir / "oos_trades.csv", index=False)
    pd.DataFrame(all_rows).to_csv(output_dir / "all_trades.csv", index=False)
    pd.DataFrame(legs_rows).to_csv(output_dir / "legs.csv", index=False)

    sel = {}
    for r in results:
        sel[r["block"]] = {
            "model": r["model"], "label_mode": r["label_mode"],
            "label_name": r["label_name"], "tau": r["selected_tau"],
            "purge_bars": protocol.PURGE_BARS, "horizon_bars": protocol.LABEL_H,
            "is_window_ms": r["is_windows"], "oos_window_ms": r["oos_windows"],
            "train_cutoff_ms": r["is_windows"][0][1],
            "frozen_geometry": "SL=max(1.5*ATR14,0.5%), TP1=1.5R@30%, TP2=2.0R@70%, policyA, intrabar=conservative",
            "params_hash": baseline_params().hash(),
            **_model_meta_for_selected(r),
            "train_stats": r["train_stats"],
            "threshold_selection": r["selection"],
            "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"],
            "acceptance_gate": r["gate"],
        }
    (output_dir / "selected_params_by_block.json").write_text(
        json.dumps(sel, indent=2, default=float))

    overall = _aggregate(results)
    is_m = M.round_metrics(is_rows)
    oos_m = M.round_metrics(oos_rows)
    acc_overall = protocol.acceptance_gate(is_m, oos_m)
    max_lead = max(
        (r["train_stats"]["label_a"]["max_lead_bars"] for r in results), default=0.0)
    total_ingested = sum(r["train_stats"]["label_a"]["n_train_rows_finite"] for r in results)

    prior_path = specs.ARTIFACTS_DIR / "branches" / "wu_e2e_monthly" / "summary.json"
    prior = {}
    if prior_path.exists():
        try:
            ps = json.loads(prior_path.read_text())
            prior = {
                "path": str(prior_path),
                "overall_is": ps.get("overall_is"),
                "overall_oos": ps.get("overall_oos"),
                "overall_oos_nohalt": ps.get("overall_oos_nohalt"),
                "blocks_gate_pass": ps.get("blocks_gate_pass"),
            }
        except Exception:
            prior = {}

    summary = {
        "blocks": len(results),
        "primary": {
            "model": PRIMARY_MODEL, "label_mode": PRIMARY_LABEL_MODE,
            "label_name": labels.LABEL_A_NAME,
        },
        "protocol": {
            "win_threshold": 0.60,  # legacy audit compatibility only, NOT acceptance
            "acceptance_metric": "net_expectancy_wilson_lb",
            "acceptance": {
                "min_is_trades": protocol.MIN_IS_TRADES,
                "min_oos_trades": protocol.MIN_OOS_TRADES,
                "require_is_net_ev_lcb_gt": 0.0,
                "require_oos_net_ev_lcb_gt": 0.0,
                "legacy_win_threshold_diagnostic": 0.60,
            },
            "label_A": "sign(close[t+4] - close[t]) forward-return sign (primary)",
            "label_B": "simulator TP/SL frozen-geometry round net outcome win bool (separated ablation)",
            "primary_label": "A",
            "labels_never_mixed": True,
            "horizon_bars": protocol.LABEL_H,
            "purge_bars": protocol.PURGE_BARS,
            "train_rule": "IS rows satisfy close_ms[j+H] <= IS end (= OOS start); verified by label maturity probe",
            "threshold_selection": (
                "IS only: max net_expectancy_wilson_lb over tau grid with IS trades >= 200; "
                "frozen for OOS; grid=" + str(protocol.THRESHOLD_GRID)),
            "frozen_geometry": "SL=max(1.5*ATR14,0.5%), TP1=1.5R@30%, TP2=2.0R@70%, policyA, intrabar=conservative",
            "offline_gate": "disabled in rework (path-dependent WR halt conflicts with net-EV acceptance)",
            "block_windows": "58 monthly blocks 2022-01..2026-10; IS=H1 days 1-15, OOS=H2 days 16-end",
        },
        "overall_is": overall["overall_is"],
        "overall_oos": overall["overall_oos"],
        "blocks_gate_pass": overall["blocks_gate_pass"],
        "blocks_is_above_60": overall["blocks_is_above_60"],
        "blocks_oos_above_60": overall["blocks_oos_above_60"],
        "blocks_both_above_60": overall["blocks_both_above_60"],
        "acceptance_overall": acc_overall,
        "training_ingest": {
            "total_rows_ingested": int(total_ingested),
            "max_lead_bars": float(max_lead),
            "failures": int(sum(1 for r in results if r["train_stats"]["label_a"]["max_lead_bars"] > 0.0)),
        },
        "model_comparison": comparison,
        "prior_wu_e2e_monthly": prior,
        "elapsed_sec": elapsed_sec,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def compare_models(frames, market, params, blocks, block_indices, label_b=None) -> tuple[dict, dict]:
    subset = [b for b in blocks if b.index in set(block_indices)]
    out = {}
    for name in MODEL_COMPARE_NAMES:
        t0 = time.time()
        if name == "shallow_lgbm_label_b":
            results = [evaluate_block(b, frames, market, params, "shallow_lgbm", "B",
                                      label_b=label_b) for b in subset]
        else:
            results = [evaluate_block(b, frames, market, params, name, "A") for b in subset]
        agg = _aggregate(results)
        agg["elapsed_sec"] = round(time.time() - t0, 2)
        out[name] = agg
    return out, {"comparison_block_indices": list(block_indices),
                 "label_b_label_name": labels.LABEL_B_NAME}


def main(output_dir: Path = ARTIFACT_DIR, comparison_blocks=None,
         run_comparison: bool = True, run_primary: bool = True) -> dict:
    t0 = time.time()
    frames = features.build_feature_store(use_cache=True)
    market = MarketData.from_frames(smc_data.load_all_features(use_cache=True))
    params = baseline_params()
    blocks = protocol.generate_monthly_blocks()
    assert len(blocks) == 58, f"expected 58 monthly blocks, got {len(blocks)}"

    comparison = {}
    comparison_meta = {}
    label_b_cache = None
    if run_comparison:
        block_indices = list(comparison_blocks or COMPARISON_BLOCK_INDICES)
        t_lb = time.time()
        label_b_cache = {s: labels.compute_label_b(frames[s], s, params) for s in SYMBOLS}
        comparison, comparison_meta = compare_models(
            frames, market, params, blocks, block_indices, label_b=label_b_cache)
        comparison["_label_b_precompute_sec"] = round(time.time() - t_lb, 2)
        comparison["_meta"] = comparison_meta

    primary_results = []
    if run_primary:
        t1 = time.time()
        primary_results = [
            evaluate_block(b, frames, market, params, PRIMARY_MODEL, PRIMARY_LABEL_MODE)
            for b in blocks
        ]
        primary_elapsed = time.time() - t1
    else:
        primary_elapsed = 0.0

    elapsed = time.time() - t0
    summary = write_artifacts(primary_results, comparison, elapsed, output_dir)

    # Causality / audit (uses produced artifacts + cached frames)
    from . import causality as rework_causality
    caus = rework_causality.run_all(output_dir, frames=frames,
                                    label_b=label_b_cache, market=market, params=params)
    print(json.dumps({
        "output_dir": str(output_dir),
        "blocks": len(primary_results),
        "primary_elapsed_sec": round(primary_elapsed, 1),
        "total_elapsed_sec": round(elapsed, 1),
        "overall_is": {k: summary["overall_is"][k] for k in
                       ("trades", "win_rate", "net_pnl", "net_expectancy_wilson_lb")},
        "overall_oos": {k: summary["overall_oos"][k] for k in
                        ("trades", "win_rate", "net_pnl", "net_expectancy_wilson_lb")},
        "blocks_gate_pass": summary["blocks_gate_pass"],
        "causality_pass": {k: (v.get("pass") if isinstance(v, dict) else v)
                           for k, v in caus.items()},
    }, indent=2, default=float))
    return summary


if __name__ == "__main__":
    main()
