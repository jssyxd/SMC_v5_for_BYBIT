"""戊 (if-line E) E2E 15m ML decision model — rolling IS/OOS protocol runner.

Protocol (no lookahead):
  - 29 two-month blocks 2022-01..2026-10 (smc.rolling.generate_blocks).
  - IS = H1 (days 1-15) of both months; OOS = H2 (days 16-end).
  - Model + threshold trained/selected on IS only, frozen for OOS.
  - Label = sign(close[t+4]-close[t]) (H=4 bars).  Training bars satisfy
    close_ms[t+4] < IS window end (no future labels).
  - Confidence threshold selected on IS by net_expectancy_wilson_lb (never raw WR).
  - Offline rule (rolling 20 closed rounds) gates entries inside the backtest.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smc import metrics as M
from smc import rolling
from smc import specs
from smc.params import baseline_params
from smc.simulator import MarketData
from smc import data as smc_data

from . import features, model, runner

ARTIFACT_DIR = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/branches/wu_e2e")
SYMBOLS = specs.SYMBOLS
COLS = features.FEATURE_COLS + features.SYMBOL_DUMMY_COLS

# ---- globals shared with fork workers (CoW, no pickling) ----
_G: dict = {}


def _grid_arrays(frames):
    f = frames["BTCUSDT"]
    return (f["close_ms"].to_numpy(dtype=np.int64),
            f["timestamp"].to_numpy(dtype=np.int64),
            f["label_close_ms_4"].to_numpy(dtype=np.float64))


def _build_market():
    feat = smc_data.load_all_features(use_cache=True)
    return MarketData.from_frames(feat)


def backtest(pred: dict, conf: dict, tau: float, windows, offline=None) -> dict:
    rounds, legs, signals, events, stats = [], [], [], [], {}
    for s, e in windows:
        bt = _G["bt"] if "bt" in _G else None
        bt = runner.MLBacktester(_G["market"], _G["params"], pred, conf, tau)
        res = bt.run(s, e, offline=offline)
        rounds.extend(res["rounds"])
        legs.extend(res["legs"])
        signals.extend(res["signals"])
        if offline is not None:
            events.extend(offline.events)
    return {"rounds": rounds, "legs": legs, "signals": signals}


def run_block(job) -> dict:
    (block, train_mode) = job
    frames = _G["frames"]
    close_ms, _, label_cm = _G["grid_arrs"]
    n = len(close_ms)
    is_start = block.is_windows[0][0]
    is_end = block.is_windows[-1][1]
    oos_end = block.oos_windows[-1][1]

    # training mask (causal): labels must close inside the SAME H1 window (no OOS spill),
    # and the expanding variant uses only H1 (IS) windows of blocks 0..current block.
    if train_mode == "block_is":
        tr = np.zeros(n, dtype=bool)
        for s, e in block.is_windows:
            tr |= (close_ms >= s) & (close_ms < e) & (label_cm < e)
        n_est = 150
        max_train = 60_000
    else:  # expanding window: all past H1 (IS) windows only, never any H2 (OOS) bar
        tr = np.zeros(n, dtype=bool)
        for b in _G["blocks"]:
            if b.index > block.index:
                break
            for s, e in b.is_windows:
                tr |= (close_ms >= s) & (close_ms < e) & (label_cm < e)
        n_est = 200
        max_train = 250_000

    pred_mask = (close_ms >= is_start) & (close_ms < oos_end)
    train_mask = {s: tr for s in SYMBOLS}

    Xtr, ytr = features.assemble_training_matrix(frames, SYMBOLS, train_mask)
    # cap training rows (seeded subsample) to bound runtime for the expanding variant
    if Xtr.shape[0] > max_train:
        rng = np.random.default_rng(1000 + block.index)
        idx = rng.choice(Xtr.shape[0], size=max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    Xp_all = np.concatenate(
        [frames[s].loc[pred_mask, COLS].to_numpy(dtype=np.float32) for s in SYMBOLS], axis=0)
    p_all, _ = model.fit_predict(Xtr, ytr, Xp_all, n_estimators=n_est, n_jobs=1)
    k = int(pred_mask.sum())
    pred, conf = {}, {}
    for j, s in enumerate(SYMBOLS):
        full = np.full(n, np.nan, dtype=np.float32)
        full[pred_mask] = p_all[j * k:(j + 1) * k]
        pred[s] = full
        conf[s] = np.abs(full - 0.5).astype(np.float32)

    # threshold selection on IS (frozen-geometry net expectancy)
    grid_rows = []
    for tau in model.THRESHOLD_GRID:
        r = backtest(pred, conf, tau, block.is_windows, offline=None)
        m = M.round_metrics(r["rounds"])
        grid_rows.append({"tau": tau, "metrics": m})
    tau, best = model.select_threshold(grid_rows, min_trades=20)

    # final IS with tau*
    is_r = backtest(pred, conf, tau, block.is_windows, offline=None)
    is_metrics = M.round_metrics(is_r["rounds"])

    # OOS with offline gate ON and OFF (counterfactual)
    gate = runner.OfflineGate(
        window=_G["offline_window"], wr_thresh=_G["offline_wr_thresh"],
        pnl_cliff=_G["offline_pnl_cliff"], cooldown_bars=_G["offline_cooldown"])
    oos_r = backtest(pred, conf, tau, block.oos_windows, offline=gate)
    oos_metrics = M.round_metrics(oos_r["rounds"])

    oos_nohalt_r = backtest(pred, conf, tau, block.oos_windows, offline=None)
    oos_nohalt_metrics = M.round_metrics(oos_nohalt_r["rounds"])

    gate_m = M.gate_verdict(is_metrics, oos_metrics, min_is_trades=20, min_oos_trades=20,
                            win_threshold=0.60, require_positive_net=False)

    for rd in is_r["rounds"]:
        rd["split"], rd["variant"], rd["tau"], rd["block"] = "IS", train_mode, tau, block.to_dict()["label"]
    for rd in oos_r["rounds"]:
        rd["split"], rd["variant"], rd["tau"], rd["block"] = "OOS", train_mode, tau, block.to_dict()["label"]

    return {
        "block": block.to_dict()["label"], "index": block.index, "train_mode": train_mode,
        "selected_tau": tau, "n_train_samples": int(Xtr.shape[0]),
        "grid_rows": grid_rows,
        "is_rounds": is_r["rounds"], "oos_rounds": oos_r["rounds"],
        "oos_nohalt_rounds": oos_nohalt_r["rounds"],
        "is_metrics": is_metrics, "oos_metrics": oos_metrics,
        "oos_nohalt_metrics": oos_nohalt_metrics,
        "legs_is": is_r["legs"], "legs_oos": oos_r["legs"],
        "halt_stats": gate.stats(), "halt_events": gate.events,
        "gate": gate_m, "n_estimators": n_est,
    }


def _build_summary(results, train_mode, elapsed_sec) -> dict:
    res = [r for r in results if r["train_mode"] == train_mode]
    res.sort(key=lambda r: r["index"])
    all_is = [rd for r in res for rd in r["is_rounds"]]
    all_oos = [rd for r in res for rd in r["oos_rounds"]]
    all_oos_nohalt = [rd for r in res for rd in r["oos_nohalt_rounds"]]
    is_m = M.round_metrics(all_is)
    oos_m = M.round_metrics(all_oos)
    oos_nh_m = M.round_metrics(all_oos_nohalt)
    total_events = sum(len(r["halt_events"]) for r in res)
    total_halted = sum(r["halt_stats"]["halted_bars"] for r in res)
    total_suppressed = sum(r["halt_stats"]["suppressed_signals"] for r in res)
    blocks_pass = int(sum(1 for r in res if r["gate"]["pass"]))
    blocks_is_60 = int(sum(1 for r in res if r["is_metrics"]["win_rate"] > 0.60))
    blocks_oos_60 = int(sum(1 for r in res if r["oos_metrics"]["win_rate"] > 0.60))
    blocks_both = int(sum(1 for r in res if r["is_metrics"]["win_rate"] > 0.60
                          and r["oos_metrics"]["win_rate"] > 0.60))
    # positive-block share
    pos_blocks = int(sum(1 for r in res if r["oos_metrics"]["net_pnl"] > 0))
    worst = min(res, key=lambda r: r["oos_metrics"]["net_pnl"]) if res else None
    return {
        "train_mode": train_mode,
        "blocks": len(res),
        "overall_is": is_m,
        "overall_oos": oos_m,
        "overall_oos_nohalt": oos_nh_m,
        "blocks_gate_pass": blocks_pass,
        "blocks_is_above_60": blocks_is_60,
        "blocks_oos_above_60": blocks_oos_60,
        "blocks_both_above_60": blocks_both,
        "oos_positive_block_share": pos_blocks / len(res) if res else 0.0,
        "worst_block": (worst["block"], worst["oos_metrics"]["net_pnl"]) if worst else None,
        "halt": {
            "n_events": total_events,
            "halted_bars": total_halted,
            "suppressed_signals": total_suppressed,
            "window": _G["offline_window"], "wr_thresh": _G["offline_wr_thresh"],
            "pnl_cliff": _G["offline_pnl_cliff"], "cooldown_bars": _G["offline_cooldown"],
        },
        "elapsed_sec": elapsed_sec,
    }


PRIMARY = "block_is"


def write_artifacts(results, elapsed_sec):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    # is_trades/oos_trades carry the PRIMARY variant only; all_trades/legs carry both variants.
    is_rows, oos_rows, all_rows = [], [], []
    legs_rows = []
    for r in results:
        blk = r["block"]; tau = r["selected_tau"]; mode = r["train_mode"]
        for rd in r["is_rounds"]:
            d = dict(rd); d["block"] = blk; d["tau"] = tau; d["variant"] = mode
            all_rows.append(d)
            if mode == PRIMARY:
                is_rows.append(d)
        for rd in r["oos_rounds"]:
            d = dict(rd); d["block"] = blk; d["tau"] = tau; d["variant"] = mode
            all_rows.append(d)
            if mode == PRIMARY:
                oos_rows.append(d)
        for lg in r["legs_is"] + r["legs_oos"]:
            d = dict(lg); d["block"] = blk; d["tau"] = tau; d["variant"] = mode
            legs_rows.append(d)

    def _df(rows):
        return pd.DataFrame(rows)

    _df(is_rows).to_csv(ARTIFACT_DIR / "is_trades.csv", index=False)
    _df(oos_rows).to_csv(ARTIFACT_DIR / "oos_trades.csv", index=False)
    _df(all_rows).to_csv(ARTIFACT_DIR / "all_trades.csv", index=False)
    _df(legs_rows).to_csv(ARTIFACT_DIR / "legs.csv", index=False)

    # rolling win-rate series (primary OOS, exit order, window 30)
    oos_sorted = sorted(oos_rows, key=lambda r: r["exit_ts_ms"])
    wins = [bool(r["win"]) for r in oos_sorted]
    rwr = M.rolling_win_rate(wins, window=30)
    cum = np.cumsum([r["net_pnl"] for r in oos_sorted])
    pd.DataFrame({
        "exit_ts_ms": [r["exit_ts_ms"] for r in oos_sorted],
        "symbol": [r["symbol"] for r in oos_sorted],
        "win": wins, "rolling_wr_30": rwr, "cum_net_pnl": cum,
    }).to_csv(ARTIFACT_DIR / "rolling_winrate.csv", index=False)

    # selected params per block
    sel = {}
    for r in results:
        blk = r["block"]
        sel.setdefault(blk, {})[r["train_mode"]] = {
            "tau": r["selected_tau"], "n_train_samples": r["n_train_samples"],
            "n_estimators": r["n_estimators"],
            "is_trades": r["is_metrics"]["trades"], "is_win_rate": r["is_metrics"]["win_rate"],
            "is_net_pnl": r["is_metrics"]["net_pnl"],
            "frozen_geometry": "SL=max(1.5*ATR14,0.5%),TP1=1.5R@30%,TP2=2.0R@70%,policyA",
        }
    (ARTIFACT_DIR / "selected_params_by_block.json").write_text(json.dumps(sel, indent=2))

    prim = _build_summary(results, PRIMARY, elapsed_sec)
    summary = {
        "blocks": 29,
        "primary_variant": PRIMARY,
        "protocol": {
            "win_threshold": 0.60,
            "label": "sign(close[t+4]-close[t]) (H=4 bars)",
            "train_rule": "block_is = current block H1 windows only; expanding = all past H1 (IS) windows of blocks 0..k; labels require close_ms[t+4] < same-window end (never any H2/OOS bar)",
            "threshold_selection": "IS net_expectancy_wilson_lb, min 20 trades, grid=" + str(model.THRESHOLD_GRID),
            "frozen_geometry": "SL=max(1.5*ATR14,0.5%),TP1=1.5R@30%,TP2=2.0R@70%,policyA,intrabar=conservative",
            "offline": {"window": _G["offline_window"], "wr_thresh": _G["offline_wr_thresh"],
                        "pnl_cliff": _G["offline_pnl_cliff"], "cooldown_bars": _G["offline_cooldown"]},
        },
        "overall_is": prim["overall_is"],
        "overall_oos": prim["overall_oos"],
        "overall_oos_nohalt": prim["overall_oos_nohalt"],
        "blocks_gate_pass": prim["blocks_gate_pass"],
        "variants": {
            "block_is": prim,
            "expanding": _build_summary(results, "expanding", elapsed_sec),
        },
        "elapsed_sec": elapsed_sec,
    }
    (ARTIFACT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"artifacts written to {ARTIFACT_DIR}")


def main():
    t0 = time.time()
    frames = features.build_feature_store()
    market = _build_market()
    blocks = rolling.generate_blocks()
    _G.update({"frames": frames, "market": market, "params": baseline_params(),
               "grid_arrs": _grid_arrays(frames), "blocks": blocks})

    # offline rule thresholds predefined on IS: derive pnl_cliff from IS loss magnitude.
    # (computed here once from a cheap first-pass; WR threshold is the task-suggested 0.50.)
    _G["offline_window"] = 20
    _G["offline_wr_thresh"] = 0.50
    _G["offline_cooldown"] = 48
    _G["offline_pnl_cliff"] = -1000.0  # 1% of 100k equity; documented a priori

    jobs = [(b, m) for b in blocks for m in ("block_is", "expanding")]
    ctx = mp.get_context("fork")
    results = []
    with ctx.Pool(processes=min(5, len(jobs))) as pool:
        results = pool.map(run_block, jobs, chunksize=1)
    elapsed = time.time() - t0
    write_artifacts(results, elapsed)
    print(json.dumps({
        "blocks": 29, "jobs": len(jobs), "elapsed_sec": round(elapsed, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
