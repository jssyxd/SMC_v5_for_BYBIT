#!/usr/bin/env python3
"""Natural-year rolling WF + compounding + fees/slippage + Monte Carlo rework.

Owned code: branches/rework_year/ only. Does not modify smc/.
Artifacts: <shared artifacts>/rework/year_mc/.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc import causality, data, metrics as M, simulator, specs  # noqa: E402
from branches.rework_year import montecarlo as MC  # noqa: E402
from branches.rework_year import runner as R  # noqa: E402

OUT = specs.ARTIFACTS_DIR / "rework" / "year_mc"
BASELINE_SUMMARY = specs.ARTIFACTS_DIR / "baseline_monthly" / "summary.json"
MC_SIMS = 2000
MC_SEED = 20261222
CUTOFF_2026_OCT_MS = R.ms_utc(2026, 11, 1)


def jd(obj):
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)}")


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=jd), encoding="utf-8")


def rounds_df(rounds: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rounds)
    lead = ["trade_id", "split", "mode", "year", "symbol", "direction",
            "signal_ts_ms", "entry_ts_ms", "exit_ts_ms", "entry_px", "qty_total",
            "u_max", "c_max", "min_score", "params_hash", "selection_params_hash",
            "gross_pnl", "fees", "net_pnl", "win", "r_net", "outcome", "legs",
            "n_legs", "holding_bars", "equity_before", "ret_on_equity", "equity_after"]
    cols = [c for c in lead if c in df.columns] + [c for c in df.columns if c not in lead]
    return df[cols]


def legs_df(legs: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(legs)
    if df.empty:
        return df
    lead = ["trade_id", "round_id", "split", "mode", "year", "symbol", "direction",
            "entry_ts_ms", "exit_ts_ms", "bar_i", "exit_px", "qty", "reason", "maker",
            "gross_pnl", "fee", "net_pnl", "params_hash"]
    cols = [c for c in lead if c in df.columns] + [c for c in df.columns if c not in lead]
    return df[cols]


def year_gate(is_m: dict, oos_m: dict, min_is: int = R.MIN_IS_TRADES,
              min_oos: int = R.MIN_OOS_TRADES) -> dict:
    checks = {
        "is_min_trades_ok": bool(is_m["trades"] >= min_is),
        "oos_min_trades_ok": bool(oos_m["trades"] >= min_oos),
        "is_net_ev_lcb_gt_0": bool(is_m["net_expectancy_wilson_lb"] > 0),
        "oos_net_ev_lcb_gt_0": bool(oos_m["net_expectancy_wilson_lb"] > 0),
    }
    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "diagnostic_only_win_rate_gt_60": {
            "is": bool(is_m["trades"] > 0 and is_m["win_rate"] > 0.60),
            "oos": bool(oos_m["trades"] > 0 and oos_m["win_rate"] > 0.60),
            "note": "win rate is diagnostic only; not part of pass",
        },
        "diagnostic_oos_maxdd_le_20pct": bool(oos_m["max_drawdown_pct"] <= 0.20),
    }


def mc_gate(mc_series: dict) -> dict:
    iid = mc_series["methods"]["iid_bootstrap"]
    blk = mc_series["methods"]["block_day"]
    checks = {
        "iid_prob_net_le_0_le_0.05": bool(iid["prob_net_le_0"] <= 0.05),
        "iid_prob_maxdd_gt_20_le_0.05": bool(iid["prob_maxdd_gt_20pct"] <= 0.05),
        "iid_prob_maxdd_gt_50_le_0.01": bool(iid["prob_maxdd_gt_50pct"] <= 0.01),
        "block_day_prob_net_le_0_le_0.05": bool(blk["prob_net_le_0"] <= 0.05),
        "block_day_prob_maxdd_gt_20_le_0.05": bool(blk["prob_maxdd_gt_20pct"] <= 0.05),
        "block_day_prob_maxdd_gt_50_le_0.01": bool(blk["prob_maxdd_gt_50pct"] <= 0.01),
    }
    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "thresholds": {
            "max_prob_net_le_0": 0.05,
            "max_prob_maxdd_gt_20pct": 0.05,
            "max_prob_maxdd_gt_50pct": 0.01,
        },
        "basis": "IID and day-block bootstrap must both pass; order-shuffle/sign tests are diagnostic",
    }


def aggregate_gate(overall_is: dict, overall_oos: dict, mc_primary: dict | None,
                   win_threshold: float = 0.60) -> dict:
    checks = {
        "is_min_trades_ok": bool(overall_is["trades"] >= R.MIN_IS_TRADES),
        "oos_min_trades_ok": bool(overall_oos["trades"] >= R.MIN_OOS_TRADES),
        "is_net_ev_lcb_gt_0": bool(overall_is["net_expectancy_wilson_lb"] > 0),
        "oos_net_ev_lcb_gt_0": bool(overall_oos["net_expectancy_wilson_lb"] > 0),
    }
    out = {
        "checks": checks,
        "diagnostic_only": {
            "win_threshold": win_threshold,
            "is_win_rate_gt_60": bool(overall_is["win_rate"] > win_threshold),
            "oos_win_rate_gt_60": bool(overall_oos["win_rate"] > win_threshold),
            "note": "win rate (60%) is diagnostic only; acceptance uses net EV LCB + MC ruin + min samples",
        },
    }
    if mc_primary is not None:
        mg = mc_gate(mc_primary)
        out["mc_ruin_gate"] = mg
    out["pass"] = bool(all(checks.values()) and (mc_primary is None or out["mc_ruin_gate"]["pass"]))
    return out


def series_metrics(rounds: list[dict], start_ms: int, end_ms: int,
                   initial_equity: float = R.INITIAL_EQUITY) -> dict:
    return R.equity_summary(rounds, initial_equity, start_ms, end_ms)


def build_equity_curve(rounds: list[dict], mode: str = "expanding") -> pd.DataFrame:
    rows = []
    eq = R.INITIAL_EQUITY
    peak = eq
    if rounds:
        first_ts = int(rounds[0]["entry_ts_ms"])
    else:
        first_ts = R.year_start_ms(2022)
    rows.append({
        "seq": 0, "exit_ts_ms": first_ts - 1, "datetime_utc": R.iso_utc(first_ts - 1),
        "trade_id": "", "mode": mode, "year": None, "symbol": "",
        "gross_pnl": 0.0, "fees": 0.0, "net_pnl": 0.0,
        "equity": eq, "peak_equity": peak, "drawdown": 0.0,
        "drawdown_pct": 0.0, "cumulative_return_pct": 0.0,
    })
    for i, r in enumerate(rounds, start=1):
        eq += float(r["net_pnl"])
        peak = max(peak, eq)
        dd = peak - eq
        rows.append({
            "seq": i, "exit_ts_ms": int(r["exit_ts_ms"]),
            "datetime_utc": R.iso_utc(int(r["exit_ts_ms"])),
            "trade_id": r.get("trade_id", ""), "mode": mode, "year": r.get("year"),
            "symbol": r.get("symbol", ""),
            "gross_pnl": float(r["gross_pnl"]), "fees": float(r["fees"]),
            "net_pnl": float(r["net_pnl"]),
            "equity": eq, "peak_equity": peak, "drawdown": dd,
            "drawdown_pct": (dd / peak * 100.0) if peak > 0 else 0.0,
            "cumulative_return_pct": (eq / R.INITIAL_EQUITY - 1.0) * 100.0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    t_start = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"artifacts: {OUT}", flush=True)
    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    first_ms, last_ms = R.data_bounds(market)
    print(f"data: {len(market.close_ms)} bars per symbol, first close {R.iso_utc(first_ms)}, "
          f"last close {R.iso_utc(last_ms)}", flush=True)
    engine = R.Engine(market)
    grid = R.build_grid()
    print(f"grid: {len(grid)} configs; OOS years {R.OOS_YEARS}", flush=True)

    wf = R.walk_forward(engine, grid, first_ms, last_ms)
    print(f"WF done in {time.time() - t_start:.1f}s (sim runs={engine.n_runs}, "
          f"sim time={engine.elapsed:.1f}s)", flush=True)

    exp = wf["modes"]["expanding"]
    roll = wf["modes"]["rolling1y"]

    # Clean OOS 2023..2026 chain (2022 treated as initial IS, chain starts 100k at
    # 2023-01-01) using the same primary purge=4 selections for 2023..2026.
    clean_years = [y for y in R.OOS_YEARS if y >= 2023]
    grid_by_hash = {p.hash(): p for p in grid}
    for mode_name, mres in [("expanding", exp), ("rolling1y", roll)]:
        sel_clean = {y: grid_by_hash[mres["selections"]["purge4"][y]["selected_hash"]]
                     for y in clean_years}
        clean_chain = R.run_oos_chain(engine, mode_name, R.PRIMARY_PURGE_BARS,
                                      sel_clean, mres["windows"], years=clean_years)
        clean_slips = {}
        for slip in R.SLIPPAGE_BPS:
            sk = str(int(slip))
            if slip == 0.0:
                clean_slips[sk] = clean_chain
            else:
                print(f" running clean OOS chain {mode_name} 2023+ slippage={slip}bps ...", flush=True)
                clean_slips[sk] = R.run_oos_chain_slippage(
                    engine, mode_name, R.PRIMARY_PURGE_BARS, sel_clean,
                    mres["windows"], slip, years=clean_years)
        mres["clean_chain"] = clean_chain
        mres["clean_slippage"] = clean_slips
        print(f" clean OOS {mode_name} {clean_years}: net={clean_chain['overall']['net_pnl']:.2f} "
              f"return={clean_chain['overall']['total_return_pct']:.2f}%", flush=True)

    # ---------- primary Mode A (expanding, purge=4, slippage=0) ----------
    is_primary = exp["is_primary"]
    oos_chain = exp["variants"]["purge4"]
    is_rounds = [dict(r) for r in is_primary["rounds"]]
    oos_rounds = [dict(r) for r in oos_chain["rounds"]]
    for r in is_rounds:
        r["split"] = "IS"
    for r in oos_rounds:
        r["split"] = "OOS"

    # legs
    is_legs = []
    for y, d in is_primary["by_year"].items():
        for lg in d["legs"]:
            x = dict(lg); x["split"] = "IS"; x["mode"] = "expanding"; x["year"] = int(y)
            is_legs.append(x)
    oos_legs = []
    for y, d in oos_chain["by_year"].items():
        for lg in d["legs"]:
            x = dict(lg); x["split"] = "OOS"; x["mode"] = "expanding"; x["year"] = int(y)
            x["params_hash"] = None
            oos_legs.append(x)
    # map params_hash from rounds into legs via trade_id
    tid_to_hash = {r["trade_id"]: r.get("params_hash") for r in is_rounds + oos_rounds}
    for lg in is_legs + oos_legs:
        lg["params_hash"] = tid_to_hash.get(lg.get("trade_id"))

    # rolling legs/rounds for extra CSVs
    is_roll = roll["is_primary"]
    is_roll_rounds = [dict(r) for r in is_roll["rounds"]]
    oos_roll_rounds = [dict(r) for r in roll["variants"]["purge4"]["rounds"]]
    for r in is_roll_rounds:
        r["split"] = "IS"
    for r in oos_roll_rounds:
        r["split"] = "OOS"

    # write trade CSVs
    df_is = rounds_df(is_rounds)
    df_oos = rounds_df(oos_rounds)
    df_all = pd.concat([df_is, df_oos], ignore_index=True)
    df_is.to_csv(OUT / "is_trades.csv", index=False)
    df_oos.to_csv(OUT / "oos_trades.csv", index=False)
    df_all.to_csv(OUT / "all_trades.csv", index=False)
    rounds_df(is_roll_rounds).to_csv(OUT / "is_trades_rolling1y.csv", index=False)
    rounds_df(oos_roll_rounds).to_csv(OUT / "oos_trades_rolling1y.csv", index=False)
    clean_exp_rounds = [dict(r) for r in exp["clean_chain"]["rounds"]]
    clean_roll_rounds = [dict(r) for r in roll["clean_chain"]["rounds"]]
    for r in clean_exp_rounds:
        r["split"] = "OOS"
    for r in clean_roll_rounds:
        r["split"] = "OOS"
    rounds_df(clean_exp_rounds).to_csv(OUT / "oos_trades_clean_2023_2026.csv", index=False)
    rounds_df(clean_roll_rounds).to_csv(OUT / "oos_trades_rolling1y_clean_2023_2026.csv", index=False)
    legs_df(is_legs + oos_legs).to_csv(OUT / "legs.csv", index=False)

    # equity curve primary
    eq_df = build_equity_curve(oos_rounds, "expanding")
    eq_df.to_csv(OUT / "equity_curve.csv", index=False)
    # extra equity curves
    build_equity_curve(oos_roll_rounds, "rolling1y").to_csv(OUT / "equity_curve_rolling1y.csv", index=False)
    build_equity_curve(clean_exp_rounds, "expanding_clean_2023_2026").to_csv(
        OUT / "equity_curve_clean_2023_2026.csv", index=False)

    # selected params by block (plain params dict per label; evidence separate)
    selected_plain = {}
    selection_evidence = {}
    for mode_name, mres in [("expanding", exp), ("rolling1y", roll)]:
        for vname in ["purge4", "full", "purge300"]:
            for y in R.OOS_YEARS:
                sel = mres["selections"][vname][y]
                label = f"{mode_name}_{y}" + ("" if vname == "purge4" else f"_{vname}")
                selected_plain[label] = sel["selected_params"]
                selection_evidence[label] = {
                    "mode": mode_name, "year": int(y), "variant": vname,
                    "purge_bars": {"purge4": 4, "full": 0, "purge300": 300}[vname],
                    "selected_hash": sel["selected_hash"],
                    "selected_label": sel["selected_label"],
                    "selected_is_metrics": sel["selected_metrics"],
                    "n_grid": sel["n_grid"], "n_eligible": sel["n_eligible"],
                    "min_trades_required": sel["min_trades_required"],
                    "min_sample_fallback": sel["min_sample_fallback"],
                    "objective": sel["objective"],
                    "best_by_is_winrate": sel["best_by_is_winrate"],
                }
    dump_json(OUT / "selected_params_by_block.json", selected_plain)
    dump_json(OUT / "selection_evidence.json", selection_evidence)

    # ---------- year summary ----------
    year_summary = {"protocol": {
        "primary_mode": "expanding", "primary_purge_bars": R.PRIMARY_PURGE_BARS,
        "sensitivity_purge_bars": R.SENS_PURGE_BARS,
        "oos_years": R.OOS_YEARS, "initial_equity": R.INITIAL_EQUITY,
        "min_is_trades": R.MIN_IS_TRADES, "min_oos_trades": R.MIN_OOS_TRADES,
    }, "modes": {}}

    for mode_name, mres in [("expanding", exp), ("rolling1y", roll)]:
        mode_out = {"years": {}, "variants_overall": {}, "slippage_overall": {},
                    "aligned_2026_oct": {}, "primary_equity_chain": {}}
        for y in R.OOS_YEARS:
            yk = str(y)
            is_d = mres["is_primary"]["by_year"][y]
            oos_p = mres["variants"]["purge4"]["by_year"][y]
            sel = mres["selections"]["purge4"][y]
            slip_rows = {}
            for slip in R.SLIPPAGE_BPS:
                sk = str(int(slip))
                sm = mres["slippage"][sk]["by_year"][y]["metrics"]
                slip_rows[sk] = {
                    "trades": sm["trades"], "win_rate": sm["win_rate"],
                    "net_pnl": sm["net_pnl"], "fees": sm["fees"],
                    "net_expectancy_wilson_lb": sm["net_expectancy_wilson_lb"],
                    "max_drawdown_pct_points": sm["max_drawdown_pct_points"],
                    "total_return_pct": sm["total_return_pct"],
                }
            gate = year_gate(is_d["metrics_trimmed_primary"], oos_p["metrics"])
            mode_out["years"][yk] = {
                "windows": mres["windows"][y],
                "selected_params_hash": sel["selected_hash"],
                "selected_label": sel["selected_label"],
                "selected_u_max": sel["selected_params"]["u_max"],
                "selected_c_max": sel["selected_params"]["c_max"],
                "selected_min_score": float(sorted(set(sel["selected_params"]["min_score"].values()))[0]),
                "selection_min_sample_fallback": sel["min_sample_fallback"],
                "is_metrics_primary_purge4": is_d["metrics_trimmed_primary"],
                "is_metrics_full": is_d["metrics_full"],
                "is_metrics_purge300": is_d["metrics_trimmed_300"],
                "oos_metrics_primary_purge4": oos_p["metrics"],
                "oos_metrics_full": mres["variants"]["full"]["by_year"][y]["metrics"],
                "oos_metrics_purge300": mres["variants"]["purge300"]["by_year"][y]["metrics"],
                "slippage_metrics": slip_rows,
                "start_equity": oos_p["start_equity"],
                "end_equity": oos_p["end_equity"],
                "gates_primary": gate,
            }
        # variant overalls
        clean_chain = mres["clean_chain"]
        for vname in ["purge4", "full", "purge300"]:
            v_overall = mres["variants"][vname]["overall"]
            mode_out["variants_overall"][vname] = {"overall": v_overall}
        mode_out["variants_overall"]["purge4"]["clean_2023_2026"] = clean_chain["overall"]
        # clean 2023..2026 chain (starts fresh at 100k on Jan 1 2023)
        mode_out["clean_2023_2026"] = {
            "years": clean_years,
            "overall": clean_chain["overall"],
            "by_year": {str(y): clean_chain["by_year"][y]["metrics"] for y in clean_years},
            "slippage_overall": {},
            "slippage_by_year": {},
        }
        # slippage overall
        for slip in R.SLIPPAGE_BPS:
            sk = str(int(slip))
            sl = mres["slippage"][sk]
            sl_overall = sl["overall"]
            mode_out["slippage_overall"][sk] = {
                "overall": sl_overall,
                "by_year": {str(y): sl["by_year"][y]["metrics"] for y in R.OOS_YEARS},
            }
            clean_sl = mres["clean_slippage"][sk]
            mode_out["clean_2023_2026"]["slippage_overall"][sk] = clean_sl["overall"]
            mode_out["clean_2023_2026"]["slippage_by_year"][sk] = {
                str(y): clean_sl["by_year"][y]["metrics"] for y in clean_years}
        # aligned through 2026-10-31 (matches prior 58-month monthly range)
        prim_rounds = mres["variants"]["purge4"]["rounds"]
        aligned_rounds = R.filter_rounds_before(prim_rounds, CUTOFF_2026_OCT_MS)
        aligned_overall = series_metrics(aligned_rounds, R.year_start_ms(2022), CUTOFF_2026_OCT_MS)
        y2026_rounds = [r for r in aligned_rounds if int(r["year"]) == 2026]
        y2026_start_eq = mres["variants"]["purge4"]["by_year"][2026]["start_equity"]
        aligned_2026 = series_metrics(y2026_rounds, R.year_start_ms(2026), CUTOFF_2026_OCT_MS,
                                      initial_equity=y2026_start_eq)
        mode_out["aligned_2026_oct"] = {
            "cutoff_utc": R.iso_utc(CUTOFF_2026_OCT_MS),
            "overall_2022_2026_oct": aligned_overall,
            "year_2026_oct": aligned_2026,
        }
        chain = mres["variants"]["purge4"]
        mode_out["primary_equity_chain"] = {
            "start_equity": R.INITIAL_EQUITY,
            "end_equity": chain["overall"]["chain_end_equity"],
            "total_return_pct": chain["overall"]["total_return_pct"],
            "cagr": chain["overall"]["cagr"],
            "max_drawdown_pct_points": chain["overall"]["max_drawdown_pct_points"],
            "sharpe_annualized_daily": chain["overall"]["sharpe_annualized_daily"],
            "trades": chain["overall"]["trades"],
            "win_rate": chain["overall"]["win_rate"],
            "net_pnl": chain["overall"]["net_pnl"],
            "fees": chain["overall"]["fees"],
            "gross_pnl": chain["overall"]["gross_pnl"],
            "fee_drag_ratio": chain["overall"]["fee_drag_ratio"],
        }
        year_summary["modes"][mode_name] = mode_out

    dump_json(OUT / "year_summary.json", year_summary)

    # ---------- Monte Carlo ----------
    mc_series_defs = [
        ("expanding_2022_2026", oos_rounds),
        ("expanding_2023_2026", exp["clean_chain"]["rounds"]),
        ("rolling1y_2023_2026", roll["clean_chain"]["rounds"]),
    ]
    mc_results = {
        "seed": MC_SEED, "n_sims": MC_SIMS, "initial_equity": R.INITIAL_EQUITY,
        "model": "equity_{k+1} = equity_k * (1 + r_k), r_k = net_pnl_k / equity_before_k",
        "methods": ["iid_bootstrap", "block_day", "block_month", "order_shuffle",
                    "sign_permutation", "day_block_sign_permutation"],
        "series_results": {},
    }
    print("running Monte Carlo ...", flush=True)
    for name, rounds in mc_series_defs:
        t0 = time.time()
        res = MC.run_mc(name, rounds, E0=R.INITIAL_EQUITY, n_sims=MC_SIMS, seed=MC_SEED)
        mc_results["series_results"][name] = res
        print(f" MC {name}: n={res.get('n_trades')} in {time.time() - t0:.1f}s", flush=True)
    dump_json(OUT / "mc_results.json", mc_results)

    # ---------- summary.json (primary Mode A, purge=4, slippage=0) ----------
    # Recompute overall IS/OOS from the saved CSVs so audit_artifact_dir matches exactly.
    is_csv = pd.read_csv(OUT / "is_trades.csv")
    oos_csv = pd.read_csv(OUT / "oos_trades.csv")
    overall_is = M.round_metrics(is_csv.to_dict("records"), initial_equity=R.INITIAL_EQUITY)
    overall_oos = M.round_metrics(oos_csv.to_dict("records"), initial_equity=R.INITIAL_EQUITY)
    overall_is_extra = is_primary["overall"]
    overall_oos_extra = oos_chain["overall"]

    # clean OOS 2023..2026 metrics (fresh 100k chain starting 2023-01-01)
    clean_is_rounds = [r for r in is_rounds if int(r["year"]) >= 2023]
    overall_oos_clean = exp["clean_chain"]["overall"]
    overall_is_clean = series_metrics(
        clean_is_rounds,
        wf["modes"]["expanding"]["windows"][2023]["is_start_ms"],
        wf["modes"]["expanding"]["windows"][2026]["boundary_ms"])

    mc_primary = mc_results["series_results"]["expanding_2023_2026"]
    gates_primary = aggregate_gate(overall_is, overall_oos, mc_primary, win_threshold=0.60)
    gates_clean = aggregate_gate(
        {**overall_is_clean, "trades": overall_is_clean["trades"]},
        overall_oos_clean, mc_primary, win_threshold=0.60)

    year_rows = []
    for mode_name, mres in [("expanding", exp), ("rolling1y", roll)]:
        for y in R.OOS_YEARS:
            yd = year_summary["modes"][mode_name]["years"][str(y)]
            year_rows.append({
                "mode": mode_name, "year": int(y),
                "is_trades": yd["is_metrics_primary_purge4"]["trades"],
                "is_win_rate": yd["is_metrics_primary_purge4"]["win_rate"],
                "is_net_pnl": yd["is_metrics_primary_purge4"]["net_pnl"],
                "is_net_ev_lcb": yd["is_metrics_primary_purge4"]["net_expectancy_wilson_lb"],
                "oos_trades": yd["oos_metrics_primary_purge4"]["trades"],
                "oos_win_rate": yd["oos_metrics_primary_purge4"]["win_rate"],
                "oos_net_pnl": yd["oos_metrics_primary_purge4"]["net_pnl"],
                "oos_net_ev_lcb": yd["oos_metrics_primary_purge4"]["net_expectancy_wilson_lb"],
                "oos_maxdd_pct": yd["oos_metrics_primary_purge4"]["max_drawdown_pct_points"],
                "oos_cagr": yd["oos_metrics_primary_purge4"]["cagr"],
                "oos_sharpe": yd["oos_metrics_primary_purge4"]["sharpe_annualized_daily"],
                "oos_profit_factor": yd["oos_metrics_primary_purge4"]["profit_factor"],
                "u_max": yd["selected_u_max"], "c_max": yd["selected_c_max"],
                "min_score": yd["selected_min_score"],
                "gate_pass": yd["gates_primary"]["pass"],
                "is_min_trades_fail": not yd["gates_primary"]["checks"]["is_min_trades_ok"],
                "oos_min_trades_fail": not yd["gates_primary"]["checks"]["oos_min_trades_ok"],
            })

    baseline_cmp = {}
    if BASELINE_SUMMARY.exists():
        bs = json.loads(BASELINE_SUMMARY.read_text())
        baseline_cmp = {
            "source": str(BASELINE_SUMMARY),
            "protocol": bs.get("protocol"),
            "overall_is": bs.get("overall_is"),
            "overall_oos": bs.get("overall_oos"),
            "blocks_gate_pass": bs.get("blocks_gate_pass"),
        }

    summary = {
        "protocol": {
            "name": "natural_year_rolling_wf_compounding_mc",
            "primary_mode": "expanding",
            "oos_years": R.OOS_YEARS,
            "mode_expanding": "IS = all bars strictly before Jan 1 of OOS year (data starts 2021-12-21; 2022 IS ~11 days)",
            "mode_rolling1y": "IS = prior natural calendar year (2022 IS only 2021-12-21..2022-01-01, ~11 days)",
            "windows": wf["windows"],
            "grid": {
                "u_max": R.GRID_U, "c_max": R.GRID_C, "min_score": R.GRID_MS,
                "n_configs": len(grid),
                "selection": "max net_expectancy_wilson_lb (mean - 1.96*SE) on IS only, min 200 IS trades; fallback to all + flag if none eligible",
                "geometry": "frozen v5 Bybit geometry (smc/params.py)",
            },
            "purge_bars_primary": R.PRIMARY_PURGE_BARS,
            "purge_bars_sensitivity": R.SENS_PURGE_BARS,
            "purge_semantics": "IS selection keeps trades with exit_ts <= boundary - purge_bars*bar_ms; OOS run starts at boundary + purge_bars*bar_ms (smc.purge.boundary_trim_trades / simulator window)",
            "bar_ms": R.BAR_MS,
            "min_is_trades": R.MIN_IS_TRADES,
            "min_oos_trades": R.MIN_OOS_TRADES,
            "win_threshold": 0.60,
            "win_threshold_usage": "kept in protocol for audit_artifact_dir compatibility; win rate is diagnostic only, not an acceptance gate",
            "initial_equity": R.INITIAL_EQUITY,
            "risk_pct": 0.01,
            "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4,
                     "taker_bps": specs.TAKER_FEE_RATE * 1e4, "per_leg": True},
            "slippage_bps_sensitivity": R.SLIPPAGE_BPS,
            "slippage_method": "StrategyParams.taker_slippage_bps applied by simulator only to taker/market exits (STOP_LOSS, TP1_FALLBACK); limit entries/TP1/TP2 fill at limit price with maker fee",
            "funding": "not modeled (governed lake has no historical funding feed)",
            "compounding": "single OOS equity chain from 100,000 USDT; each year run with initial_equity=current equity; simulator sizes risk=1% of current free equity (compounds); equity_curve.csv reconstructs closed-round equity",
            "monte_carlo": {
                "n_sims": MC_SIMS, "seed": MC_SEED,
                "primary_series": "expanding_2023_2026",
                "return_model": "equity_{k+1} = equity_k * (1 + r_k), r_k = net_pnl_k / equity_before_k",
                "methods": mc_results["methods"],
            },
            "gates": {
                "min_samples": "IS trades >= 200 and OOS trades >= 50",
                "net_ev_lcb": "IS and OOS net_expectancy_wilson_lb (mean - 1.96*SE) > 0",
                "mc_ruin": "IID and day-block bootstrap: P(net<=0)<=0.05, P(maxDD>20%)<=0.05, P(maxDD>50%)<=0.01",
                "win_rate": "diagnostic only (>60% reported, not in pass)",
            },
        },
        "data": {
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "symbols": specs.SYMBOLS,
            "bars_per_symbol": int(len(market.close_ms)),
            "first_close_utc": R.iso_utc(first_ms),
            "last_close_utc": R.iso_utc(last_ms),
            "partial_2026": "2026 OOS window is partial: 2026-01-01 .. last available close (2026-12-21); aligned 2022..2026-10-31 comparison also reported",
            "funding_feed": "absent",
        },
        "overall_is": overall_is,
        "overall_oos": overall_oos,
        "overall_is_extra": overall_is_extra,
        "overall_oos_extra": overall_oos_extra,
        "overall_is_clean_2023_2026": overall_is_clean,
        "overall_oos_clean_2023_2026": overall_oos_clean,
        "overall_oos_aligned_2022_2026_oct": year_summary["modes"]["expanding"]["aligned_2026_oct"]["overall_2022_2026_oct"],
        "blocks_gate_pass": int(sum(1 for r in year_rows if r["mode"] == "expanding" and r["gate_pass"])),
        "blocks_gate_pass_2023_2026": int(sum(1 for r in year_rows
                                              if r["mode"] == "expanding" and r["year"] >= 2023 and r["gate_pass"])),
        "gates_primary_all_2022_2026": gates_primary,
        "gates_primary_clean_2023_2026": gates_clean,
        "mc_primary_series": "expanding_2023_2026",
        "mc_summary": {
            name: {
                mname: {
                    "prob_net_gt_0": m["prob_net_gt_0"],
                    "prob_net_le_0": m["prob_net_le_0"],
                    "prob_maxdd_gt_20pct": m["prob_maxdd_gt_20pct"],
                    "prob_maxdd_gt_50pct": m["prob_maxdd_gt_50pct"],
                    "prob_equity_le_0": m["prob_equity_le_0"],
                    "final_pnl_p5": m["final_pnl"]["p5"],
                    "final_pnl_p50": m["final_pnl"]["p50"],
                    "final_pnl_p95": m["final_pnl"]["p95"],
                    "final_return_pct_p5": m["final_return_pct"]["p5"],
                    "final_return_pct_p50": m["final_return_pct"]["p50"],
                    "final_return_pct_p95": m["final_return_pct"]["p95"],
                    "max_drawdown_pct_p5": m["max_drawdown_pct"]["p5"],
                    "max_drawdown_pct_p50": m["max_drawdown_pct"]["p50"],
                    "max_drawdown_pct_p95": m["max_drawdown_pct"]["p95"],
                }
                for mname, m in sres["methods"].items()
            } for name, sres in mc_results["series_results"].items()
        },
        "mc_ruin_gate_primary": mc_gate(mc_primary),
        "net_ev_distinguishable_from_zero": {
            name: sres["net_ev_distinguishable_from_zero"] for name, sres in mc_results["series_results"].items()
        },
        "year_rows": year_rows,
        "equity_chain_primary": year_summary["modes"]["expanding"]["primary_equity_chain"],
        "baseline_monthly_58m_comparison": baseline_cmp,
        "runtime": {
            "elapsed_sec_total": None,
            "sim_runs": engine.n_runs,
            "sim_wall_sec": round(engine.elapsed, 2),
            "grid_note": "bounded 16-config grid; IS grid results cached in /tmp/year_mc_grid_cache_v1.json across reruns",
        },
        "conclusion": "NO-GO: see gates and report",
        "artifacts": {
            "dir": str(OUT),
            "files": ["summary.json", "year_summary.json", "is_trades.csv", "oos_trades.csv",
                      "all_trades.csv", "legs.csv", "selected_params_by_block.json",
                      "selection_evidence.json", "mc_results.json", "equity_curve.csv",
                      "causality.json", "REPORT.md", "is_trades_rolling1y.csv",
                      "oos_trades_rolling1y.csv", "equity_curve_rolling1y.csv",
                      "oos_trades_clean_2023_2026.csv",
                      "oos_trades_rolling1y_clean_2023_2026.csv",
                      "equity_curve_clean_2023_2026.csv"],
        },
    }
    dump_json(OUT / "summary.json", summary)

    # ---------- causality + audit ----------
    print("running causality / audit checks ...", flush=True)
    causality_out = {
        "feature_causality": causality.check_feature_causality("BTCUSDT", n_probe=4),
        "incremental_parity": causality.check_incremental_parity("BTCUSDT", start=50000, length=300),
        "artifact_audit": causality.audit_artifact_dir(OUT),
        "trade_causality_all": causality.check_trade_causality(
            df_all.to_dict("records")),
        "boundary_checks": {},
        "window_checks": {},
        "purging": {
            "bar_ms": R.BAR_MS,
            "primary_purge_bars": R.PRIMARY_PURGE_BARS,
            "sensitivity_purge_bars": R.SENS_PURGE_BARS,
            "primary_purge_ms": R.PRIMARY_PURGE_BARS * R.BAR_MS,
            "sensitivity_purge_ms": R.SENS_PURGE_BARS * R.BAR_MS,
        },
    }
    boundary_ok = True
    window_ok = True
    for mode_name, mres in [("expanding", exp), ("rolling1y", roll)]:
        causality_out["boundary_checks"][mode_name] = {}
        causality_out["window_checks"][mode_name] = {}
        is_by_year = mres["is_primary"]["by_year"]
        oos_by_year = mres["variants"]["purge4"]["by_year"]
        for y in R.OOS_YEARS:
            w = mres["windows"][y]
            isr = is_by_year[y]["rounds"]
            oosr = oos_by_year[y]["rounds"]
            ck_is = causality.check_trade_causality(
                isr, split="IS", boundary_ms=w["boundary_ms"], purge_bars=R.PRIMARY_PURGE_BARS)
            ck_oos = causality.check_trade_causality(
                oosr, split="OOS", boundary_ms=w["boundary_ms"], purge_bars=R.PRIMARY_PURGE_BARS)
            causality_out["boundary_checks"][mode_name][str(y)] = {"is": ck_is, "oos": ck_oos}
            boundary_ok = boundary_ok and ck_is["pass"] and ck_oos["pass"]
            win_chk = {
                "is_min_entry_ge_is_start": bool(all(int(r["entry_ts_ms"]) >= w["is_start_ms"] for r in isr)),
                "is_max_exit_le_boundary": bool(all(int(r["exit_ts_ms"]) <= w["boundary_ms"] for r in isr)),
                "is_max_exit_le_boundary_minus_purge": bool(all(
                    int(r["exit_ts_ms"]) <= w["boundary_ms"] - R.PRIMARY_PURGE_BARS * R.BAR_MS for r in isr)),
                "oos_min_entry_ge_boundary_plus_purge": bool(all(
                    int(r["entry_ts_ms"]) >= w["boundary_ms"] + R.PRIMARY_PURGE_BARS * R.BAR_MS for r in oosr)),
                "oos_max_exit_le_oos_end": bool(all(int(r["exit_ts_ms"]) <= w["oos_end_ms"] for r in oosr)),
            }
            ok = all(win_chk.values())
            window_ok = window_ok and ok
            causality_out["window_checks"][mode_name][str(y)] = {"pass": ok, "checks": win_chk}

    # Clean 2023..2026 chain boundary/window checks
    for mode_name, mres in [("expanding", exp), ("rolling1y", roll)]:
        cc = mres["clean_chain"]
        causality_out["boundary_checks"][f"{mode_name}_clean_2023_2026"] = {}
        causality_out["window_checks"][f"{mode_name}_clean_2023_2026"] = {}
        for y in clean_years:
            w = mres["windows"][y]
            oosr = cc["by_year"][y]["rounds"]
            ck = causality.check_trade_causality(
                oosr, split="OOS", boundary_ms=w["boundary_ms"], purge_bars=R.PRIMARY_PURGE_BARS)
            causality_out["boundary_checks"][f"{mode_name}_clean_2023_2026"][str(y)] = ck
            boundary_ok = boundary_ok and ck["pass"]
            wc = {
                "oos_min_entry_ge_boundary_plus_purge": bool(all(
                    int(r["entry_ts_ms"]) >= w["boundary_ms"] + R.PRIMARY_PURGE_BARS * R.BAR_MS for r in oosr)),
                "oos_max_exit_le_oos_end": bool(all(int(r["exit_ts_ms"]) <= w["oos_end_ms"] for r in oosr)),
            }
            ok = all(wc.values())
            window_ok = window_ok and ok
            causality_out["window_checks"][f"{mode_name}_clean_2023_2026"][str(y)] = {"pass": ok, "checks": wc}

    # Compounding scaling check: same params/window at initial equity 100k vs 200k.
    try:
        y_chk = 2024 if 2024 in R.OOS_YEARS else R.OOS_YEARS[-1]
        w = exp["windows"][y_chk]
        sel_hash = exp["selections"]["purge4"][y_chk]["selected_hash"]
        cfg = next(p for p in grid if p.hash() == sel_hash)
        start = w["boundary_ms"] + R.PRIMARY_PURGE_BARS * R.BAR_MS
        p100 = replace(cfg, initial_equity=100000.0, taker_slippage_bps=0.0)
        p200 = replace(cfg, initial_equity=200000.0, taker_slippage_bps=0.0)
        r100 = engine.run(p100, start, w["oos_end_ms"])["rounds"]
        r200 = engine.run(p200, start, w["oos_end_ms"])["rounds"]
        net100 = float(sum(r["net_pnl"] for r in r100))
        net200 = float(sum(r["net_pnl"] for r in r200))
        q100 = float(np.mean([r["qty_total"] for r in r100])) if r100 else 0.0
        q200 = float(np.mean([r["qty_total"] for r in r200])) if r200 else 0.0
        ratio = net200 / net100 if abs(net100) > 1e-9 else None
        q_ratio = q200 / q100 if q100 > 0 else None
        comp_chk = {
            "year": y_chk, "mode": "expanding", "params_hash": cfg.hash(),
            "window_start_utc": R.iso_utc(start), "window_end_utc": R.iso_utc(w["oos_end_ms"]),
            "trades_100k": len(r100), "trades_200k": len(r200),
            "net_pnl_100k": net100, "net_pnl_200k": net200,
            "net_pnl_ratio_200k_over_100k": ratio,
            "avg_qty_ratio_200k_over_100k": q_ratio,
            "pass": bool(len(r100) > 0 and ratio is not None and 1.8 <= ratio <= 2.2
                         and q_ratio is not None and 1.8 <= q_ratio <= 2.2),
            "note": "risk budget = free_equity * risk_pct * batch_weight; doubling initial equity should ~double net PnL and qty (discrete qty/min-notional may change a few trades)",
        }
    except Exception as e:  # pragma: no cover
        comp_chk = {"pass": False, "error": repr(e)}
    causality_out["compounding_scaling_check"] = comp_chk
    causality_out["boundary_checks_pass"] = bool(boundary_ok)
    causality_out["window_checks_pass"] = bool(window_ok)
    causality_out["pass"] = bool(
        causality_out["feature_causality"]["pass"]
        and causality_out["incremental_parity"]["pass"]
        and causality_out["artifact_audit"]["pass"]
        and causality_out["trade_causality_all"]["pass"]
        and boundary_ok and window_ok
        and comp_chk.get("pass", False)
    )
    dump_json(OUT / "causality.json", causality_out)

    # update summary with causality/runtime/conclusion
    summary["causality"] = {
        "path": str(OUT / "causality.json"),
        "pass": causality_out["pass"],
        "feature_causality_pass": causality_out["feature_causality"]["pass"],
        "incremental_parity_pass": causality_out["incremental_parity"]["pass"],
        "artifact_audit_pass": causality_out["artifact_audit"]["pass"],
        "trade_causality_all_pass": causality_out["trade_causality_all"]["pass"],
        "boundary_checks_pass": causality_out["boundary_checks_pass"],
        "window_checks_pass": causality_out["window_checks_pass"],
        "compounding_scaling_check_pass": causality_out["compounding_scaling_check"].get("pass"),
    }
    summary["runtime"]["elapsed_sec_total"] = round(time.time() - t_start, 2)
    gates_ok = bool(gates_primary["pass"] and gates_clean["pass"]
                    and summary["blocks_gate_pass_2023_2026"] == len(clean_years))
    summary["conclusion"] = {
        "verdict": "GO" if gates_ok else "NO-GO",
        "reason": ("passes net EV LCB + MC ruin + min-sample gates and all 2023-2026 years"
                   if gates_ok else
                   "fails acceptance (net EV LCB / MC ruin / min samples); win rate also diagnostic-only"),
        "blocks_gate_pass_all_5_years": summary["blocks_gate_pass"],
        "blocks_gate_pass_2023_2026": summary["blocks_gate_pass_2023_2026"],
        "gates_primary_all_pass": gates_primary["pass"],
        "gates_primary_clean_2023_2026_pass": gates_clean["pass"],
        "mc_ruin_gate_pass": mc_gate(mc_primary)["pass"],
    }
    dump_json(OUT / "summary.json", summary)

    # ---------- REPORT.md ----------
    write_report(OUT, summary, year_summary, mc_results, causality_out)
    print(f"done in {time.time() - t_start:.1f}s; artifacts in {OUT}", flush=True)


# ============================ REPORT ============================

def _pct(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x * 100:.{nd}f}%"


def _f(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:,.{nd}f}"


def _money(x):
    return f"{x:,.0f}" if x is not None else "n/a"


def write_report(out: Path, summary: dict, year_summary: dict, mc: dict,
                 caus: dict) -> None:
    L = []
    A = L.append
    A("# Natural-Year Rolling WF + Compounding + Monte Carlo (SMC v5 Bybit baseline)")
    A("")
    A(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ")
    A(f"Code: `branches/rework_year/` (worktree branch `herd/year-mc`, based on master with `smc/purge.py`)  ")
    A(f"Artifacts: `{out}`  ")
    A(f"Data: `{summary['data']['data_root']}` — {summary['data']['bars_per_symbol']} 15m bars/symbol, "
      f"{summary['data']['first_close_utc']} .. {summary['data']['last_close_utc']}, OHLCV only (no funding/L2)")
    A("")
    A("## Verdict")
    A("")
    A(f"**{summary['conclusion']['verdict']}** — {summary['conclusion']['reason']}.")
    A("")
    A(f"- Primary mode A (expanding IS, purge={R.PRIMARY_PURGE_BARS} bars): "
      f"OOS {summary['overall_oos']['trades']} rounds, WR {_pct(summary['overall_oos']['win_rate'])}, "
      f"net {_money(summary['overall_oos']['net_pnl'])} USDT (100k start, chain end "
      f"{_money(summary['overall_oos_extra']['chain_end_equity'])} USDT, "
      f"total return {_f(summary['overall_oos_extra']['total_return_pct'])}%, "
      f"maxDD {_f(summary['overall_oos_extra']['max_drawdown_pct_points'])}%).")
    A(f"- Clean OOS 2023..2026 (2022 treated as initial IS due to 11-day IS): "
      f"{summary['overall_oos_clean_2023_2026']['trades']} rounds, WR "
      f"{_pct(summary['overall_oos_clean_2023_2026']['win_rate'])}, net "
      f"{_money(summary['overall_oos_clean_2023_2026']['net_pnl'])} USDT, "
      f"net EV LCB {_f(summary['overall_oos_clean_2023_2026']['net_expectancy_wilson_lb'], 4)} USDT/trade.")
    A(f"- Year gate pass: {summary['blocks_gate_pass']}/{len(R.OOS_YEARS)} (all years), "
      f"{summary['blocks_gate_pass_2023_2026']}/{len([y for y in R.OOS_YEARS if y >= 2023])} (2023..2026).")
    A(f"- MC primary series `{summary['mc_primary_series']}`: IID P(net<=0)="
      f"{_pct(mc['series_results'][summary['mc_primary_series']]['methods']['iid_bootstrap']['prob_net_le_0'])}, "
      f"P(maxDD>20%)={_pct(mc['series_results'][summary['mc_primary_series']]['methods']['iid_bootstrap']['prob_maxdd_gt_20pct'])}; "
      f"day-block P(net<=0)="
      f"{_pct(mc['series_results'][summary['mc_primary_series']]['methods']['block_day']['prob_net_le_0'])}.")
    A(f"- Causality/audit pass: **{caus['pass']}** "
      f"(feature={caus['feature_causality']['pass']}, incremental={caus['incremental_parity']['pass']}, "
      f"artifact={caus['artifact_audit']['pass']}, trade={caus['trade_causality_all']['pass']}, "
      f"boundary={caus['boundary_checks_pass']}, windows={caus['window_checks_pass']}, "
      f"compounding scaling={caus['compounding_scaling_check'].get('pass')}).")
    A("")
    A("## Protocol and definitions")
    A("")
    A("- **OOS years**: 2022..2026. 2026 is partial through the last available close "
      f"({summary['data']['last_close_utc']}); a 2022-01-01..2026-10-31 aligned comparison is also reported.")
    A("- **Mode A `expanding` IS**: all bars strictly before Jan 1 of the OOS year `[first_close, Jan1(y))`. "
      "2022 has only ~11 days of IS (2021-12-21..2022-01-01), so 2022 fails the IS>=200 min-sample rule; "
      "both the all-years 2022..2026 and the clean OOS 2023..2026 results are reported.")
    A("- **Mode B `rolling1y` IS**: prior natural calendar year `[Jan1(y-1), Jan1(y))`. "
      "2022 again has only ~11 days (2021-12-21..2022-01-01) and fails min samples; clean OOS is 2023..2026.")
    A("- **Grid (bounded, 16 configs, scalar min_score for all 4 symbols)**: "
      f"u_max ∈ {R.GRID_U}, c_max ∈ {R.GRID_C}, min_score ∈ {R.GRID_MS}. "
      "Geometry is frozen v5 Bybit; only gate params are retrained.")
    A("- **Selection**: on IS only, max `net_expectancy_wilson_lb` = mean(net PnL) - 1.96*SE, "
      "with >=200 IS trades (fallback to all configs + `min_sample_fallback=true` if none).")
    A(f"- **Purge/embargo**: primary {R.PRIMARY_PURGE_BARS} bars (={R.PRIMARY_PURGE_BARS * 15} min = H, "
      "label horizon). IS selection drops trades with exit_ts > boundary - purge_bars*900000 ms; "
      f"OOS simulation starts at boundary + purge_bars*900000 ms. Sensitivity {R.SENS_PURGE_BARS} bars "
      f"({R.SENS_PURGE_BARS * 15 / 60:.1f} h) for slow-feature margin; variant `full` uses purge=0 for both. "
      "Boundary-trimmed results are primary; full and 300-bar variants reported side by side.")
    A("- **Fees/costs**: maker 2.0 bps and taker 5.5 bps per leg (simulator contract). "
      "Slippage sensitivity via `StrategyParams.taker_slippage_bps` ∈ {0, 2, 5} bps; "
      "the simulator applies slippage only to taker/market exits (`STOP_LOSS`, `TP1_FALLBACK`), "
      "while limit entries/TP1/TP2 fill at limit price with maker fee. "
      "No funding cost is available (disclosed). All PnL is net of fees/slippage.")
    A("- **Compounding**: OOS equity chain starts at 100,000 USDT; each calendar year simulates with "
      "`initial_equity = current equity`. The simulator sizes risk from `free = balance - used_margin` "
      "(risk_budget = free * 1% * batch weight), so risk is 1% of current free equity per trade and "
      "compounds across trades and years. `equity_curve.csv` reconstructs closed-round equity "
      "(trades sorted by exit; open positions at year boundaries are not carried).")
    A("- **Metrics**: `net_expectancy_wilson_lb` = mean net PnL/trade - 1.96*SE (net EV LCB); "
      "maxDD% and CAGR are computed on the closed-round compounded equity curve; "
      "Sharpe is annualized (sqrt(365)) from daily closed-equity returns; "
      "fee drag ratio = fees / |gross PnL|; PF = gross profit / gross loss on net PnL.")
    A("- **Gates**: year pass = IS>=200 trades AND OOS>=50 trades AND IS net-EV LCB>0 AND OOS net-EV LCB>0. "
      "Aggregate adds MC ruin: IID and day-block bootstrap P(net<=0)<=0.05, P(maxDD>20%)<=0.05, "
      "P(maxDD>50%)<=0.01. Win rate >60% is kept only as a diagnostic "
      "(`protocol.win_threshold=0.60` retained for `audit_artifact_dir` compatibility).")
    A("- **Monte Carlo**: seed 20261222, 2000 sims per method. Trade return `r_k = net_pnl_k / equity_before_k`; "
      "paths compound `equity_{k+1} = equity_k * (1 + r_k)` from 100,000 USDT. "
      "Methods: IID bootstrap; day-block bootstrap (entry UTC day clusters, keeps 4 correlated symbols together); "
      "month-block bootstrap (entry month); order shuffle (same returns permuted); "
      "sign permutation (per-trade random ± sign, zero-mean null); day-block sign permutation "
      "(one random sign per day block, preserves cross-symbol correlation). "
      "Order-shuffle final level is invariant; its maxDD distribution is the informative part.")
    A("")
    A("## Exact commands")
    A("")
    A("```bash")
    A("cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/year-mc")
    A("OMP_NUM_THREADS=1 python3 branches/rework_year/run_year_mc.py")
    A("```")
    A("")
    A("Runtime: single process, threads=1, cached features from shared `.cache`; "
      f"total {summary['runtime']['elapsed_sec_total']}s, simulator runs {summary['runtime']['sim_runs']}, "
      f"sim wall {summary['runtime']['sim_wall_sec']}s. Grid IS results are cached in "
      "`/tmp/year_mc_grid_cache_v1.json` across reruns; cache is safe to delete (recomputed deterministically).")
    A("")
    A("## Windows")
    A("")
    A("| Mode | Year | IS window (UTC) | IS days | OOS boundary (UTC) | OOS end (UTC) | OOS days |")
    A("|---|---|---:|---:|---|---|---:|")
    for mode_name in ["expanding", "rolling1y"]:
        for y in R.OOS_YEARS:
            w = year_summary["modes"][mode_name]["years"][str(y)]["windows"]
            A(f"| {mode_name} | {y} | {w['is_start_utc']} .. {w['boundary_utc']} | {w['is_days']:.2f} | "
              f"{w['boundary_utc']} | {w['oos_end_utc']} | {w['oos_days']:.2f} |")
    A("")
    A("## Year-by-year results (primary: purge=4 bars, slippage=0 bps, compounding chain)")
    A("")
    for mode_name, title in [("expanding", "Mode A — expanding IS"),
                             ("rolling1y", "Mode B — rolling 1-natural-year IS")]:
        A(f"### {title}")
        A("")
        A("| Year | Selected u/c/ms | IS trades | IS WR | IS net (USDT) | IS netEV LCB | "
          "OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | OOS maxDD% | CAGR% | Sharpe | PF | Fee drag | Gate |")
        A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for y in R.OOS_YEARS:
            yd = year_summary["modes"][mode_name]["years"][str(y)]
            im = yd["is_metrics_primary_purge4"]
            om = yd["oos_metrics_primary_purge4"]
            g = yd["gates_primary"]
            flag = "PASS" if g["pass"] else "fail"
            if not g["checks"]["is_min_trades_ok"]:
                flag += " (IS<200)"
            if not g["checks"]["oos_min_trades_ok"]:
                flag += " (OOS<50)"
            A(f"| {y} | {yd['selected_u_max']:.2f}/{yd['selected_c_max']:.2f}/{yd['selected_min_score']:.0f} | "
              f"{im['trades']} | {_pct(im['win_rate'])} | {_money(im['net_pnl'])} | {_f(im['net_expectancy_wilson_lb'], 4)} | "
              f"{om['trades']} | {_pct(om['win_rate'])} | {_money(om['net_pnl'])} | {_f(om['net_expectancy_wilson_lb'], 4)} | "
              f"{_f(om['max_drawdown_pct_points'])} | {_f(om['cagr'] * 100)} | {_f(om['sharpe_annualized_daily'], 2)} | "
              f"{_f(om['profit_factor'], 2)} | {_f(om['fee_drag_ratio'], 2)} | {flag} |")
        pc = year_summary["modes"][mode_name]["primary_equity_chain"]
        A("")
        A(f"- Compounded OOS chain: start {_money(pc['start_equity'])} → end {_money(pc['end_equity'])} USDT; "
          f"total return {_f(pc['total_return_pct'])}%; CAGR {_f(pc['cagr'] * 100)}%; "
          f"maxDD {_f(pc['max_drawdown_pct_points'])}%; Sharpe {_f(pc['sharpe_annualized_daily'], 2)}; "
          f"trades {pc['trades']}, WR {_pct(pc['win_rate'])}, net {_money(pc['net_pnl'])}, "
          f"fees {_money(pc['fees'])}, fee drag {_f(pc['fee_drag_ratio'], 2)}.")
        ov = year_summary["modes"][mode_name]["clean_2023_2026"]["overall"]
        A(f"- Clean OOS 2023..2026 (fresh 100k chain starting 2023-01-01): trades {ov['trades']}, "
          f"WR {_pct(ov['win_rate'])}, net {_money(ov['net_pnl'])}, "
          f"netEV LCB {_f(ov['net_expectancy_wilson_lb'], 4)}, "
          f"maxDD {_f(ov['max_drawdown_pct_points'])}%, total return {_f(ov['total_return_pct'])}%, "
          f"chain end {_money(ov['chain_end_equity'])}.")
        A("")
    A("## Purge/embargo sensitivity (full vs 4 bars vs 300 bars)")
    A("")
    A("| Mode | Variant | OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | Chain end equity | Chain return% | Chain maxDD% |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for mode_name in ["expanding", "rolling1y"]:
        for vname, vlabel in [("full", "full (purge=0)"), ("purge4", "primary (purge=4)"),
                              ("purge300", "sensitivity (purge=300)")]:
            ov = year_summary["modes"][mode_name]["variants_overall"][vname]["overall"]
            A(f"| {mode_name} | {vlabel} | {ov['trades']} | {_pct(ov['win_rate'])} | {_money(ov['net_pnl'])} | "
              f"{_f(ov['net_expectancy_wilson_lb'], 4)} | {_money(ov['chain_end_equity'])} | "
              f"{_f(ov['total_return_pct'])} | {_f(ov['max_drawdown_pct_points'])} |")
    A("")
    A("## Slippage sensitivity (primary purge=4 selection, compounded chain)")
    A("")
    A("| Mode | Slippage (bps) | OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | Chain end equity | Chain return% | Chain maxDD% | Fees (USDT) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode_name in ["expanding", "rolling1y"]:
        for sk in ["0", "2", "5"]:
            ov = year_summary["modes"][mode_name]["slippage_overall"][sk]["overall"]
            A(f"| {mode_name} | {sk} | {ov['trades']} | {_pct(ov['win_rate'])} | {_money(ov['net_pnl'])} | "
              f"{_f(ov['net_expectancy_wilson_lb'], 4)} | {_money(ov['chain_end_equity'])} | "
              f"{_f(ov['total_return_pct'])} | {_f(ov['max_drawdown_pct_points'])} | {_money(ov['fees'])} |")
    A("")
    A("## Monte Carlo results (2000 sims, seed 20261222, compounding from 100,000 USDT)")
    A("")
    A("| Series | Method | P(net>0) | P(net<=0) | P(maxDD>20%) | P(maxDD>50%) | P(equity<=0) | PnL p5 / p50 / p95 | Return% p5 / p50 / p95 | maxDD% p5 / p50 / p95 |")
    A("|---|---|---:|---:|---:|---:|---:|---|---|---|")
    for name, sres in mc["series_results"].items():
        for mname in ["iid_bootstrap", "block_day", "block_month", "order_shuffle",
                      "sign_permutation", "day_block_sign_permutation"]:
            m = sres["methods"][mname]
            A(f"| {name} | {mname} | {_pct(m['prob_net_gt_0'])} | {_pct(m['prob_net_le_0'])} | "
              f"{_pct(m['prob_maxdd_gt_20pct'])} | {_pct(m['prob_maxdd_gt_50pct'])} | {_pct(m['prob_equity_le_0'])} | "
              f"{_money(m['final_pnl']['p5'])} / {_money(m['final_pnl']['p50'])} / {_money(m['final_pnl']['p95'])} | "
              f"{_f(m['final_return_pct']['p5'])} / {_f(m['final_return_pct']['p50'])} / {_f(m['final_return_pct']['p95'])} | "
              f"{_f(m['max_drawdown_pct']['p5'])} / {_f(m['max_drawdown_pct']['p50'])} / {_f(m['max_drawdown_pct']['p95'])} |")
    A("")
    A("### Is net EV distinguishable from zero?")
    A("")
    A("| Series | Trades | Mean r/trade | t-stat | Normal two-sided p | Sign-perm two-sided p | Day-block sign-perm p | Verdict |")
    A("|---|---:|---:|---:|---:|---:|---:|---|")
    for name, sres in mc["series_results"].items():
        o = sres["observed"]
        ev = sres["net_ev_distinguishable_from_zero"]
        A(f"| {name} | {o['n_trades']} | {o['mean_return_per_trade']:.6f} | {o['t_stat']:.3f} | "
          f"{o['p_value_normal_two_sided']:.4g} | {ev['sign_permutation_p_two_sided']:.4g} | "
          f"{ev['day_block_sign_permutation_p_two_sided']:.4g} | {ev['verdict']} |")
    A("")
    A("Observed compounded metrics for each MC series:")
    A("")
    A("| Series | Trades | Sum net PnL (USDT) | Compounded PnL on 100k | Compounded return% | Compounded maxDD% |")
    A("|---|---:|---:|---:|---:|---:|")
    for name, sres in mc["series_results"].items():
        o = sres["observed"]
        A(f"| {name} | {o['n_trades']} | {_money(o['observed_sum_net_pnl'])} | "
          f"{_money(o['observed_compounded_final_pnl_on_E0'])} | {_f(o['observed_compounded_return_pct'])} | "
          f"{_f(o['observed_compounded_max_dd_pct'])} |")
    A("")
    A("Interpretation: the sign-permutation / day-block null p-values test whether the OOS net EV differs "
      "from zero (two-sided against a symmetric ± null); the normal p-value uses mean/SE. "
      "Order shuffle preserves total net PnL and only varies path/drawdown; block bootstraps preserve "
      "intra-day/intra-month cross-symbol clustering.")
    A("")
    A("## Comparison with prior 58-month monthly baseline (2022-01..2026-10)")
    A("")
    b = summary.get("baseline_monthly_58m_comparison") or {}
    boos = b.get("overall_oos") or {}
    bis = b.get("overall_is") or {}
    al = year_summary["modes"]["expanding"]["aligned_2026_oct"]
    al_o = al["overall_2022_2026_oct"]
    A("| Protocol | OOS trades | OOS WR | OOS net PnL (USDT) | OOS netEV LCB | OOS maxDD | Notes |")
    A("|---|---:|---:|---:|---:|---:|---|")
    if boos:
        A(f"| Prior 58-month monthly baseline (H1 IS / H2 OOS, additive 100k) | {boos.get('trades')} | "
          f"{_pct(boos.get('win_rate'))} | {_money(boos.get('net_pnl'))} | "
          f"{_f(boos.get('net_expectancy_wilson_lb'), 4)} | {_money(boos.get('max_drawdown'))} | "
          f"IS {_pct(bis.get('win_rate'))} (0/58 gate pass) |")
    A(f"| This work: Mode A natural-year, aligned 2022-01..2026-10-31, purge=4 | {al_o['trades']} | "
      f"{_pct(al_o['win_rate'])} | {_money(al_o['net_pnl'])} | {_f(al_o['net_expectancy_wilson_lb'], 4)} | "
      f"{_money(al_o['max_drawdown'])} | compounded chain, annual IS selected params; "
      f"fees {_money(al_o['fees'])} vs gross {_money(al_o['gross_pnl'])} |")
    A(f"| This work: Mode A natural-year full available 2022..2026-12-21, purge=4 | "
      f"{summary['overall_oos']['trades']} | {_pct(summary['overall_oos']['win_rate'])} | "
      f"{_money(summary['overall_oos']['net_pnl'])} | {_f(summary['overall_oos']['net_expectancy_wilson_lb'], 4)} | "
      f"{_money(summary['overall_oos']['max_drawdown'])} | 2026 partial |")
    A("")
    A("Protocol difference: the prior baseline retrains monthly on H1 and evaluates H2 with additive 100k "
      "restarts; here params are frozen per natural year (selected on expanding/rolling yearly IS) and the OOS "
      "equity chain compounds 1%-of-free-equity risk. Totals therefore are not expected to match exactly; "
      "both show negative OOS net EV and ~39-40% OOS win rate.")
    A("")
    A("## Surprises / honesty notes / limitations")
    A("")
    first_year = str(R.OOS_YEARS[0])
    A("- **2022 IS minimum-sample failure**: both modes have only ~11 days of IS before 2022-01-01 "
      f"({year_summary['modes']['expanding']['years'][first_year]['windows']['is_days']:.2f} days). "
      "2022 IS trades fail IS>=200; 2022 results are reported and flagged, and clean OOS 2023..2026 is reported separately.")
    A("- **2026 is partial**: data ends 2026-12-21, so the 2026 OOS window is ~355/365 days; "
      "CAGR annualizes over actual days. The aligned 2026-through-Oct-31 comparison with the 58-month baseline "
      f"uses trades with exit < 2026-11-01 (2026-Oct metrics: trades {al['year_2026_oct']['trades']}, "
      f"WR {_pct(al['year_2026_oct']['win_rate'])}, net {_money(al['year_2026_oct']['net_pnl'])}).")
    A("- **Compounding shrinks dollar risk in losses**: with 1% risk of *current* free equity, negative-EV years "
      "reduce position sizes, so additive-trade USD sums differ from a flat-stake simulation; return%/maxDD% are "
      "computed on the compounded chain. This is why the 2024-2026 OOS dollar nets ("
      f"{_money(year_summary['modes']['expanding']['years']['2024']['oos_metrics_primary_purge4']['net_pnl'])} / "
      f"{_money(year_summary['modes']['expanding']['years']['2025']['oos_metrics_primary_purge4']['net_pnl'])} / "
      f"{_money(year_summary['modes']['expanding']['years']['2026']['oos_metrics_primary_purge4']['net_pnl'])} USDT) "
      "look small while their return% remain negative: equity started those years at "
      f"{_money(year_summary['modes']['expanding']['years']['2024']['start_equity'])} / "
      f"{_money(year_summary['modes']['expanding']['years']['2025']['start_equity'])} / "
      f"{_money(year_summary['modes']['expanding']['years']['2026']['start_equity'])} USDT after the 2022-2023 losses. "
      "The simulator's compounding was verified empirically by doubling "
      f"initial equity on 2024: net PnL ratio 200k/100k = "
      f"{_f(caus['compounding_scaling_check'].get('net_pnl_ratio_200k_over_100k'), 3)}, "
      f"avg qty ratio = {_f(caus['compounding_scaling_check'].get('avg_qty_ratio_200k_over_100k'), 3)}.")
    A("- **IS aggregate rows overlap**: expanding IS windows are nested, so `is_trades.csv` "
      f"({summary['overall_is']['trades']} rows) repeats earlier IS trades across later blocks; it is a per-year "
      "selection log, not a count of unique IS trades. Per-year IS metrics are the selection evidence.")
    A("- **Sharpe definition caveat**: daily Sharpe is from daily closed-equity returns (realized only, open "
      "positions unrealized, zero-return days forward-filled). It can be positive in a negative-return year "
      "(e.g. 2024) when one large loss day offsets many small positive days; treat it as path-dependent and "
      "secondary to net PnL/maxDD.")
    A("- **legs.csv convention**: matches the existing simulator/branch contract (one row per exit fill leg; "
      "entry fee is recorded in the trade row's `fees`, not as a separate leg), so summing leg net PnL omits the "
      "entry fee component of each round.")
    A("- **Purge trade-level trimming**: for IS selection, trades exiting within the purge window are removed "
      "from IS metrics after the full IS simulation (their small effect on remaining IS-trade sizing/cooldowns "
      "is not re-simulated). OOS simulations start after the embargo, so no OOS trade enters inside the embargo. "
      "The `full` variant is untrimmed selection + OOS from boundary; the 300-bar variant uses the 300-bar trimmed "
      "IS selection and OOS starting 300 bars after boundary.")
    A("- **Slippage method**: `taker_slippage_bps` only penalizes taker/market exits (stops and TP1 fallback). "
      "Limit entries and TP1/TP2 fills are modelled as maker at the limit price with no additional slippage. "
      "No funding cost (data unavailable). 15m OHLC uses conservative intrabar convention (SL wins ties). "
      "Higher slippage shrinks the equity chain faster (and changes trade counts via margin/qty), so total "
      "fees in the 2/5 bps rows are lower even though per-trade costs are higher.")
    A("- **Year boundaries**: each OOS year starts flat; positions still open at a year boundary are truncated "
      "(not carried into the next year) and their entry fee is excluded from the trade-based equity chain. "
      "IS windows likewise start flat with causal precomputed features.")
    A("- **MC model**: assumes trade returns scale proportionally with current equity (consistent with fixed "
      "fractional 1% risk; verified by scaling check) and ignores cross-year parameter re-selection uncertainty. "
      "Day/month blocks group by entry timestamp (UTC); sign permutation flips signs of returns, not entry "
      "timestamps, and day-block sign preserves intra-day cross-symbol correlation. Order shuffle cannot change "
      "final net PnL (product invariant) and tests drawdown/path only.")
    A("- **Grid scope**: bounded 16-config grid covering all configs selected in the prior 58-month baseline plus "
      "the legacy defaults; frozen geometry and scalar min_score across symbols, no exhaustive 150-config search.")
    A("- **No cherry-picking**: primary mode/selection/purge/slippage were fixed in protocol before results; "
      "full and 300-bar purge variants and 2022-inclusive results are disclosed alongside the primary numbers.")
    A("")
    A("## Artifacts")
    A("")
    for fname in summary["artifacts"]["files"]:
        p = out / fname
        A(f"- `{p}`" + ("" if p.exists() else " (missing)"))
    A("")
    A("## Causality / audit checks")
    A("")
    A(f"- Feature future-mutation test (BTCUSDT, 4 probes): {caus['feature_causality']['pass']}")
    A(f"- Incremental vs vectorized feature parity: {caus['incremental_parity']['pass']}")
    A(f"- Artifact audit (recompute IS/OOS metrics from CSVs vs summary.json): {caus['artifact_audit']['pass']}")
    A(f"- Trade causality structural (all_trades): {caus['trade_causality_all']['pass']} "
      f"({caus['trade_causality_all']['n_failures']} failures)")
    A(f"- IS/OOS boundary purge checks (purge={R.PRIMARY_PURGE_BARS}, both modes, all years): "
      f"{caus['boundary_checks_pass']}")
    A(f"- Window membership checks: {caus['window_checks_pass']}")
    A(f"- Compounding scaling check: {caus['compounding_scaling_check'].get('pass')} "
      f"({caus['compounding_scaling_check']})")
    A("")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
