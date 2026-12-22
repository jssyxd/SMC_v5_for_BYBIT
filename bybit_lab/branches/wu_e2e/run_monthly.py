"""戊 (if-line E) E2E 15m ML — STRICT MONTHLY protocol (captain correction).

Replaces the withdrawn pair protocol. 58 months 2022-01..2026-10:
  IS = H1(M) (days 1-15), OOS = H2(M) (days 16-end); retrain every month.
No lookahead: training rows satisfy label_close_ms <= H1_end (== H2_start); H2 labels never
enter training/threshold.  `expanding` variant uses all data with label_close_ms < H2_start.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from smc import metrics as M
from smc import specs
from smc import data as smc_data
from smc.params import baseline_params
from smc.simulator import MarketData

from . import features, model, runner
from . import causality_test

ARTIFACT_DIR = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/branches/wu_e2e_monthly")
OLD_DIR = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/branches/wu_e2e")
SYMBOLS = specs.SYMBOLS
COLS = features.FEATURE_COLS + features.SYMBOL_DUMMY_COLS
PRIMARY = "block_is"
THRESHOLD_GRID = [0.05, 0.08, 0.10, 0.15]

_G: dict = {}


def _ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _add_month(y: int, m: int, n: int = 1) -> tuple[int, int]:
    mm = m - 1 + n
    return y + mm // 12, mm % 12 + 1


@dataclass
class MonthlyBlock:
    index: int
    year: int
    month: int
    is_windows: list
    oos_windows: list

    def to_dict(self) -> dict:
        return {"label": f"{self.year}-{self.month:02d}", "index": self.index}


def generate_monthly_blocks(sy=2022, sm=1, ey=2026, em=10) -> list[MonthlyBlock]:
    blocks, idx = [], 0
    y, m = sy, sm
    while True:
        if y > ey or (y == ey and m > em):
            break
        m_start = datetime(y, m, 1); m_mid = datetime(y, m, 16)
        y2, m2 = _add_month(y, m, 1); m_end = datetime(y2, m2, 1)
        blocks.append(MonthlyBlock(idx, y, m,
                                   [(_ms(m_start), _ms(m_mid))],
                                   [(_ms(m_mid), _ms(m_end))]))
        idx += 1
        y, m = y2, m2
    return blocks


def _grid_arrays(frames):
    f = frames["BTCUSDT"]
    return (f["close_ms"].to_numpy(dtype=np.int64),
            f["timestamp"].to_numpy(dtype=np.int64),
            f["label_close_ms_4"].to_numpy(dtype=np.float64))


def _build_market():
    return MarketData.from_frames(smc_data.load_all_features(use_cache=True))


def backtest(pred, conf, tau, windows, offline=None) -> dict:
    rounds, legs = [], []
    for s, e in windows:
        bt = runner.MLBacktester(_G["market"], _G["params"], pred, conf, tau)
        res = bt.run(s, e, offline=offline)
        rounds.extend(res["rounds"]); legs.extend(res["legs"])
    return {"rounds": rounds, "legs": legs}


def run_block(job) -> dict:
    (block, train_mode) = job
    frames = _G["frames"]
    close_ms, _, label_cm = _G["grid_arrs"]
    n = len(close_ms)
    is_start, is_end = block.is_windows[0]
    oos_start, oos_end = block.oos_windows[0]

    if train_mode == "block_is":
        tr = (close_ms >= is_start) & (close_ms < is_end) & (label_cm < is_end)
        n_est, max_train = 100, 40_000
    else:  # expanding-past: all data with label_close_ms < H2_start (= is_end)
        tr = (close_ms < is_end) & (label_cm < is_end)
        n_est, max_train = 100, 120_000

    pred_mask = (close_ms >= is_start) & (close_ms < oos_end)
    train_mask = {s: tr for s in SYMBOLS}

    Xtr, ytr = features.assemble_training_matrix(frames, SYMBOLS, train_mask)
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

    grid_rows = []
    for tau in THRESHOLD_GRID:
        m = M.round_metrics(backtest(pred, conf, tau, block.is_windows)["rounds"])
        grid_rows.append({"tau": tau, "metrics": m})
    tau, best = model.select_threshold(grid_rows, min_trades=20)

    is_r = backtest(pred, conf, tau, block.is_windows)
    is_metrics = M.round_metrics(is_r["rounds"])

    gate = runner.OfflineGate(
        window=_G["offline_window"], wr_thresh=_G["offline_wr_thresh"],
        pnl_cliff=_G["offline_pnl_cliff"], cooldown_bars=_G["offline_cooldown"])
    oos_r = backtest(pred, conf, tau, block.oos_windows, offline=gate)
    oos_metrics = M.round_metrics(oos_r["rounds"])
    oos_nohalt_r = backtest(pred, conf, tau, block.oos_windows)
    oos_nohalt_metrics = M.round_metrics(oos_nohalt_r["rounds"])

    gate_m = M.gate_verdict(is_metrics, oos_metrics, min_is_trades=20, min_oos_trades=20,
                            win_threshold=0.60, require_positive_net=False)

    lbl = block.to_dict()["label"]
    for rd in is_r["rounds"]:
        rd["split"], rd["variant"], rd["tau"], rd["block"] = "IS", train_mode, tau, lbl
    for rd in oos_r["rounds"]:
        rd["split"], rd["variant"], rd["tau"], rd["block"] = "OOS", train_mode, tau, lbl

    return {
        "block": lbl, "index": block.index, "train_mode": train_mode,
        "selected_tau": tau, "n_train_samples": int(Xtr.shape[0]),
        "is_rounds": is_r["rounds"], "oos_rounds": oos_r["rounds"],
        "oos_nohalt_rounds": oos_nohalt_r["rounds"],
        "is_metrics": is_metrics, "oos_metrics": oos_metrics,
        "oos_nohalt_metrics": oos_nohalt_metrics,
        "legs_is": is_r["legs"], "legs_oos": oos_r["legs"],
        "halt_stats": gate.stats(), "halt_events": gate.events,
        "gate": gate_m, "n_estimators": n_est,
    }


def _build_summary(results, train_mode, elapsed_sec) -> dict:
    res = sorted([r for r in results if r["train_mode"] == train_mode], key=lambda r: r["index"])
    all_is = [rd for r in res for rd in r["is_rounds"]]
    all_oos = [rd for r in res for rd in r["oos_rounds"]]
    all_oos_nh = [rd for r in res for rd in r["oos_nohalt_rounds"]]
    is_m, oos_m, oos_nh = M.round_metrics(all_is), M.round_metrics(all_oos), M.round_metrics(all_oos_nh)
    pos_blocks = int(sum(1 for r in res if r["oos_metrics"]["net_pnl"] > 0))
    worst = min(res, key=lambda r: r["oos_metrics"]["net_pnl"]) if res else None
    return {
        "train_mode": train_mode, "blocks": len(res),
        "overall_is": is_m, "overall_oos": oos_m, "overall_oos_nohalt": oos_nh,
        "blocks_gate_pass": int(sum(1 for r in res if r["gate"]["pass"])),
        "blocks_is_above_60": int(sum(1 for r in res if r["is_metrics"]["win_rate"] > 0.60)),
        "blocks_oos_above_60": int(sum(1 for r in res if r["oos_metrics"]["win_rate"] > 0.60)),
        "blocks_both_above_60": int(sum(1 for r in res if r["is_metrics"]["win_rate"] > 0.60
                                        and r["oos_metrics"]["win_rate"] > 0.60)),
        "oos_positive_block_share": pos_blocks / len(res) if res else 0.0,
        "worst_block": (worst["block"], worst["oos_metrics"]["net_pnl"]) if worst else None,
        "halt": {"n_events": sum(len(r["halt_events"]) for r in res),
                 "halted_bars": sum(r["halt_stats"]["halted_bars"] for r in res),
                 "suppressed_signals": sum(r["halt_stats"]["suppressed_signals"] for r in res),
                 "window": _G["offline_window"], "wr_thresh": _G["offline_wr_thresh"],
                 "pnl_cliff": _G["offline_pnl_cliff"], "cooldown_bars": _G["offline_cooldown"]},
        "elapsed_sec": elapsed_sec,
    }


def write_artifacts(results, elapsed_sec):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    is_rows, oos_rows, all_rows, all_rows_primary, legs_rows, legs_primary = [], [], [], [], [], []
    for r in results:
        blk, tau, mode = r["block"], r["selected_tau"], r["train_mode"]
        for rd in r["is_rounds"]:
            d = dict(rd); d["block"] = blk; d["tau"] = tau; d["variant"] = mode
            all_rows.append(d)
            if mode == PRIMARY:
                is_rows.append(d); all_rows_primary.append(dict(d, split="IS"))
        for rd in r["oos_rounds"]:
            d = dict(rd); d["block"] = blk; d["tau"] = tau; d["variant"] = mode
            all_rows.append(d)
            if mode == PRIMARY:
                oos_rows.append(d); all_rows_primary.append(dict(d, split="OOS"))
        for lg in r["legs_is"] + r["legs_oos"]:
            d = dict(lg); d["block"] = blk; d["tau"] = tau; d["variant"] = mode
            legs_rows.append(d)
            if mode == PRIMARY:
                legs_primary.append(d)

    pd.DataFrame(is_rows).to_csv(ARTIFACT_DIR / "is_trades.csv", index=False)
    pd.DataFrame(oos_rows).to_csv(ARTIFACT_DIR / "oos_trades.csv", index=False)
    pd.DataFrame(all_rows_primary).to_csv(ARTIFACT_DIR / "all_trades.csv", index=False)
    pd.DataFrame(all_rows).to_csv(ARTIFACT_DIR / "all_trades_all_variants.csv", index=False)
    pd.DataFrame(legs_primary).to_csv(ARTIFACT_DIR / "legs.csv", index=False)
    pd.DataFrame(legs_rows).to_csv(ARTIFACT_DIR / "legs_all_variants.csv", index=False)

    oos_sorted = sorted(oos_rows, key=lambda r: r["exit_ts_ms"])
    wins = [bool(r["win"]) for r in oos_sorted]
    pd.DataFrame({
        "exit_ts_ms": [r["exit_ts_ms"] for r in oos_sorted],
        "symbol": [r["symbol"] for r in oos_sorted],
        "win": wins, "rolling_wr_30": M.rolling_win_rate(wins, window=30),
        "cum_net_pnl": np.cumsum([r["net_pnl"] for r in oos_sorted]),
    }).to_csv(ARTIFACT_DIR / "rolling_winrate.csv", index=False)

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
        "blocks": 58, "primary_variant": PRIMARY,
        "protocol": {
            "win_threshold": 0.60,
            "label": "sign(close[t+4]-close[t]) (H=4 bars)",
            "train_rule": "monthly: block_is=H1(M) only; expanding=all data with label_close_ms < H2_start; labels require close_ms[t+4] <= H1_end (never any H2 bar)",
            "threshold_selection": "IS net_expectancy_wilson_lb, min 20 trades, grid=" + str(THRESHOLD_GRID),
            "frozen_geometry": "SL=max(1.5*ATR14,0.5%),TP1=1.5R@30%,TP2=2.0R@70%,policyA,intrabar=conservative",
            "offline": {"window": _G["offline_window"], "wr_thresh": _G["offline_wr_thresh"],
                        "pnl_cliff": _G["offline_pnl_cliff"], "cooldown_bars": _G["offline_cooldown"]},
        },
        "overall_is": prim["overall_is"],
        "overall_oos": prim["overall_oos"],
        "overall_oos_nohalt": prim["overall_oos_nohalt"],
        "blocks_gate_pass": prim["blocks_gate_pass"],
        "variants": {"block_is": prim,
                     "expanding": _build_summary(results, "expanding", elapsed_sec)},
        "elapsed_sec": elapsed_sec,
    }
    (ARTIFACT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


def main(variants=("block_is", "expanding"), processes=4):
    t0 = time.time()
    frames = features.build_feature_store()
    market = _build_market()
    blocks = generate_monthly_blocks()
    assert len(blocks) == 58, f"expected 58 monthly blocks, got {len(blocks)}"
    _G.update({"frames": frames, "market": market, "params": baseline_params(),
               "grid_arrs": _grid_arrays(frames)})
    _G["offline_window"] = 30
    _G["offline_wr_thresh"] = 0.50
    _G["offline_cooldown"] = 48
    _G["offline_pnl_cliff"] = -1000.0

    jobs = [(b, m) for b in blocks for m in variants]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(processes, len(jobs))) as pool:
        results = pool.map(run_block, jobs, chunksize=1)
    elapsed = time.time() - t0
    write_artifacts(results, elapsed)
    print(json.dumps({"blocks": 58, "jobs": len(jobs), "elapsed_sec": round(elapsed, 1)}))
    return results


if __name__ == "__main__":
    main()
