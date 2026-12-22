"""Natural-year walk-forward, purge/embargo, compounding equity, and per-year metrics.

Protocol (frozen geometry from smc/params.py, no smc/ edits):
  * OOS years 2022..2026 (2026 is partial: data ends 2026-12-21).
  * Mode A (expanding IS): IS = all bars strictly before calendar year start
    (first available bar starts 2021-12-21, so 2022 has only ~11 days IS).
  * Mode B (rolling 1-natural-year IS): IS = prior calendar year (2022 only has
    the ~11 days of 2021 available, so 2022 fails the min-sample rule).
  * Params grid (bounded, 16 configs, scalar min_score for all 4 symbols):
        u_max in {0.20, 0.25, 0.30, 0.35}
        c_max in {0.30, 0.35}
        min_score in {50, 60}
    Selection objective on IS only: max `net_expectancy_wilson_lb` (mean - 1.96*SE)
    with >=200 IS trades (fallback to all configs + explicit failure flag).
  * Purge/embargo at the IS/OOS boundary: primary 4 bars (= 1h = H); sensitivity
    300 bars (slow-feature margin). IS selection drops trades exiting after
    boundary - purge_bars*bar_ms (smc.purge.boundary_trim_trades); OOS simulation
    starts at boundary + purge_bars*bar_ms, so no OOS trade enters in the embargo
    head. Variant "full" uses purge=0 for both selection and OOS.
  * Costs: maker 2.0 bps / taker 5.5 bps per leg (simulator), slippage sensitivity
    via StrategyParams.taker_slippage_bps in {0, 2, 5} bps. Simulator applies
    taker_slippage_bps only to taker/market exits (SL and TP1_FALLBACK); limit
    entries/TP1/TP2 fill at limit price with maker fee. Funding is not modelled
    (no historical funding feed in the governed lake).
  * Compounding: OOS equity chain starts at 100,000 USDT; each calendar year is
    simulated with StrategyParams.initial_equity = current equity. The simulator
    sizes risk from current free equity (free = balance - used margin), so risk is
    1% of current free equity per trade and compounds across trades/years.
    Each year's OOS run starts flat; positions still open at a year boundary are
    not carried (their entry fee is excluded from the trade-based equity chain by
    reconstructing equity from closed rounds).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from smc import metrics as M, params as P, purge, simulator, specs

BAR_MS = int(specs.BAR_MS)
DAY_MS = 86400000
INITIAL_EQUITY = 100000.0
PRIMARY_PURGE_BARS = 4
SENS_PURGE_BARS = 300
MIN_IS_TRADES = 200
MIN_OOS_TRADES = 50
OOS_YEARS = [2022, 2023, 2024, 2025, 2026]
MODES = ["expanding", "rolling1y"]
SLIPPAGE_BPS = [0.0, 2.0, 5.0]
GRID_U = [0.20, 0.25, 0.30, 0.35]
GRID_C = [0.30, 0.35]
GRID_MS = [50.0, 60.0]

PROTOCOL_VERSION = "year_mc_v1"
SELECT_KEYS = [
    "trades", "wins", "win_rate", "win_rate_wilson_lb", "gross_pnl", "fees",
    "net_pnl", "net_expectancy", "net_expectancy_wilson_lb", "profit_factor",
    "max_drawdown", "max_drawdown_pct", "total_return_pct", "final_equity",
]


def ms_utc(year: int, month: int = 1, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


def year_start_ms(year: int) -> int:
    return ms_utc(year, 1, 1)


def iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()


def build_grid() -> list[P.StrategyParams]:
    grid = []
    for u in GRID_U:
        for c in GRID_C:
            for ms in GRID_MS:
                grid.append(P.StrategyParams(
                    u_max=float(u), c_max=float(c),
                    min_score={s: float(ms) for s in specs.SYMBOLS},
                ))
    return grid


def grid_label(p: P.StrategyParams) -> str:
    ms = sorted(set(float(v) for v in p.min_score.values()))[0]
    return f"u{p.u_max:.2f}_c{p.c_max:.2f}_ms{ms:.0f}"


def data_bounds(market: simulator.MarketData) -> tuple[int, int]:
    return int(market.close_ms[0]), int(market.close_ms[-1])


def windows_for_mode(mode: str, year: int, first_ms: int, last_ms: int) -> dict:
    y0 = year_start_ms(year)
    y1 = year_start_ms(year + 1)
    oos_end = min(y1, last_ms + 1)
    if mode == "expanding":
        is_start = first_ms
    elif mode == "rolling1y":
        is_start = max(year_start_ms(year - 1), first_ms)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return {
        "is_start_ms": int(is_start),
        "boundary_ms": int(y0),
        "oos_end_ms": int(oos_end),
        "is_start_utc": iso_utc(is_start),
        "boundary_utc": iso_utc(y0),
        "oos_end_utc": iso_utc(oos_end),
        "is_days": round((y0 - is_start) / DAY_MS, 3),
        "oos_days": round((oos_end - y0) / DAY_MS, 3),
    }


class Engine:
    def __init__(self, market: simulator.MarketData):
        self.market = market
        self.bt = simulator.SMCBacktester(market, P.baseline_params(), swing_cache={})
        self.n_runs = 0
        self.elapsed = 0.0

    def run(self, params: P.StrategyParams, start_ms: int, end_ms: int) -> dict:
        t0 = time.time()
        self.bt.p = params
        res = self.bt.run(int(start_ms), int(end_ms), collect_signals=False)
        self.elapsed += time.time() - t0
        self.n_runs += 1
        return res


def annotate_equity(rounds: list[dict], initial_equity: float) -> tuple[list[dict], float]:
    """Copy rounds, add equity_before/equity_after/ret_on_equity (additive chain)."""
    eq = float(initial_equity)
    out = []
    for r in rounds:
        rr = dict(r)
        rr["equity_before"] = eq
        rr["ret_on_equity"] = (float(rr["net_pnl"]) / eq) if eq > 0 else 0.0
        eq += float(rr["net_pnl"])
        rr["equity_after"] = eq
        out.append(rr)
    return out, eq


def _daily_sharpe(rounds: list[dict], start_ms: int, end_ms: int, initial_equity: float) -> float:
    if not rounds or end_ms <= start_ms:
        return 0.0
    start_day = int(start_ms // DAY_MS)
    end_day = int((end_ms - 1) // DAY_MS)
    if end_day <= start_day:
        return 0.0
    by_day: dict[int, float] = {}
    eq = float(initial_equity)
    for r in rounds:
        eq += float(r["net_pnl"])
        by_day[int(int(r["exit_ts_ms"]) // DAY_MS)] = eq
    eqs = np.empty(end_day - start_day + 1, dtype=float)
    cur = float(initial_equity)
    for k in range(start_day, end_day + 1):
        if k in by_day:
            cur = by_day[k]
        eqs[k - start_day] = cur
    rets = np.diff(eqs) / np.maximum(eqs[:-1], 1e-9)
    if len(rets) < 2:
        return 0.0
    sd = float(rets.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(rets.mean() / sd * math.sqrt(365.0))


def equity_summary(rounds: list[dict], initial_equity: float, start_ms: int, end_ms: int) -> dict:
    out = dict(M.round_metrics(rounds, initial_equity=float(initial_equity)))
    end_eq = float(initial_equity) + out["net_pnl"]
    days = max((end_ms - start_ms) / DAY_MS, 1e-9)
    if end_eq > 0 and initial_equity > 0:
        cagr = (end_eq / float(initial_equity)) ** (365.0 / days) - 1.0
    else:
        cagr = -1.0
    out.update({
        "start_equity": float(initial_equity),
        "end_equity": end_eq,
        "days": round(days, 6),
        "cagr": float(cagr),
        "sharpe_annualized_daily": _daily_sharpe(rounds, start_ms, end_ms, initial_equity),
        "max_drawdown_pct_points": float(out["max_drawdown_pct"] * 100.0),
        "fees_per_trade": float(out["fees"] / out["trades"]) if out["trades"] else 0.0,
        "fee_drag_ratio": float(out["fees"] / abs(out["gross_pnl"])) if abs(out["gross_pnl"]) > 1e-12 else 0.0,
    })
    return out


def attach_legs(rounds: list[dict], legs: list[dict], id_prefix: str) -> list[dict]:
    key_to_id = {}
    for idx, r in enumerate(rounds):
        tid = f"{id_prefix}{idx:06d}"
        r["trade_id"] = tid
        key_to_id[(r["symbol"], int(r["entry_ts_ms"]))] = tid
    out = []
    for lg in legs:
        k = (lg["symbol"], int(lg["entry_ts_ms"]))
        if k not in key_to_id:
            continue
        d = dict(lg)
        d["trade_id"] = key_to_id[k]
        d["round_id"] = key_to_id[k]
        out.append(d)
    return out


def _grid_cache_path() -> Path:
    return Path("/tmp/year_mc_grid_cache_v1.json")


def _load_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def _save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def _compact(m: dict) -> dict:
    return {k: m[k] for k in SELECT_KEYS}


def _window_key(mode: str, year: int, w: dict, grid: list[P.StrategyParams]) -> str:
    payload = {
        "v": PROTOCOL_VERSION,
        "mode": mode, "year": year,
        "is_start_ms": w["is_start_ms"], "boundary_ms": w["boundary_ms"],
        "grid": [p.hash() for p in grid],
        "fees": [specs.MAKER_FEE_RATE, specs.TAKER_FEE_RATE],
        "purges": [0, PRIMARY_PURGE_BARS, SENS_PURGE_BARS],
        "bar_ms": BAR_MS,
        "geometry": P.baseline_params().to_dict(),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def evaluate_is_grid(engine: Engine, mode: str, year: int, w: dict,
                     grid: list[P.StrategyParams], cache: dict) -> dict:
    """Run all grid configs on IS window; return {cfg_hash: {full, purge4, purge300}}."""
    key = _window_key(mode, year, w, grid)
    if key in cache:
        return cache[key]
    out: dict = {}
    t0 = time.time()
    for gi, cfg in enumerate(grid):
        res = engine.run(cfg, w["is_start_ms"], w["boundary_ms"])
        rounds = res["rounds"]
        row = {}
        # full (purge 0)
        row["full"] = _compact(M.round_metrics(rounds, initial_equity=INITIAL_EQUITY))
        row["purge4"] = _compact(M.round_metrics(
            purge.boundary_trim_trades(rounds, w["is_start_ms"], w["boundary_ms"], "is",
                                       PRIMARY_PURGE_BARS, bar_ms=BAR_MS)[0],
            initial_equity=INITIAL_EQUITY))
        row["purge300"] = _compact(M.round_metrics(
            purge.boundary_trim_trades(rounds, w["is_start_ms"], w["boundary_ms"], "is",
                                       SENS_PURGE_BARS, bar_ms=BAR_MS)[0],
            initial_equity=INITIAL_EQUITY))
        out[cfg.hash()] = row
        if (gi + 1) % 4 == 0 or gi == len(grid) - 1:
            print(f"    IS {mode} {year} grid {gi + 1}/{len(grid)} "
                  f"({grid_label(cfg)}) elapsed {time.time() - t0:.1f}s", flush=True)
    cache[key] = out
    _save_json(_grid_cache_path(), cache)
    return out


def select_config(metrics_by_hash: dict, grid: list[P.StrategyParams], purge_label: str,
                  min_trades: int = MIN_IS_TRADES) -> dict:
    cfg_by_hash = {p.hash(): p for p in grid}
    all_rows = [(p.hash(), metrics_by_hash[p.hash()][purge_label]) for p in grid if p.hash() in metrics_by_hash]
    eligible = [(h, m) for h, m in all_rows if m["trades"] >= min_trades]
    fallback = not eligible
    if fallback:
        eligible = list(all_rows)
    # objective: max net EV LCB, then net_pnl, then win_rate; stable order keeps first on tie
    best_hash, best_m = max(
        eligible,
        key=lambda kv: (kv[1]["net_expectancy_wilson_lb"], kv[1]["net_pnl"], kv[1]["win_rate"]),
    )
    wr_hash, wr_m = max(eligible, key=lambda kv: (kv[1]["win_rate"], kv[1]["net_pnl"]))
    p_best = cfg_by_hash[best_hash]
    return {
        "selected_hash": best_hash,
        "selected_params": p_best.to_dict(),
        "selected_label": grid_label(p_best),
        "selected_metrics": best_m,
        "n_grid": len(all_rows),
        "n_eligible": int(sum(1 for _, m in all_rows if m["trades"] >= min_trades)),
        "min_trades_required": int(min_trades),
        "min_sample_fallback": bool(fallback),
        "objective": "max net_expectancy_wilson_lb (mean - 1.96*SE) on IS only",
        "best_by_is_winrate": {
            "hash": wr_hash, "label": grid_label(cfg_by_hash[wr_hash]),
            "metrics": wr_m,
        },
    }


def run_oos_chain(engine: Engine, mode: str, purge_bars: int,
                  selected_by_year: dict[int, P.StrategyParams],
                  windows_by_year: dict[int, dict],
                  years: list[int] | None = None) -> dict:
    """Compound across OOS years with frozen per-year IS-selected params."""
    years = list(OOS_YEARS if years is None else years)
    equity = INITIAL_EQUITY
    by_year: dict[int, dict] = {}
    all_rounds: list[dict] = []
    all_legs: list[dict] = []
    for y in years:
        w = windows_by_year[y]
        p_sel = selected_by_year[y]
        p_run = replace(p_sel, initial_equity=float(equity), taker_slippage_bps=0.0)
        start = w["boundary_ms"] + int(purge_bars) * BAR_MS
        res = engine.run(p_run, start, w["oos_end_ms"])
        rounds = res["rounds"]
        rounds_sorted = list(rounds)
        annotated, end_eq = annotate_equity(rounds_sorted, equity)
        for r in annotated:
            r["year"] = int(y)
            r["mode"] = mode
            r["purge_bars"] = int(purge_bars)
            r["slippage_bps"] = 0.0
            r["selection_params_hash"] = p_sel.hash()
            r["params_hash"] = p_run.hash()
        legs = attach_legs(annotated, res["legs"], f"OOS-{mode}-{y}-")
        metrics = equity_summary(annotated, equity, w["boundary_ms"], w["oos_end_ms"])
        metrics["year"] = int(y)
        by_year[int(y)] = {
            "window": dict(w, oos_sim_start_ms=int(start), oos_sim_start_utc=iso_utc(start)),
            "start_equity": float(equity),
            "end_equity": float(end_eq),
            "metrics": metrics,
            "rounds": annotated,
            "legs": legs,
        }
        all_rounds.extend(annotated)
        all_legs.extend(legs)
        equity = end_eq
    overall_start = year_start_ms(years[0])
    overall_end = windows_by_year[years[-1]]["oos_end_ms"]
    overall = equity_summary(all_rounds, INITIAL_EQUITY, overall_start, overall_end)
    overall["chain_start_equity"] = INITIAL_EQUITY
    overall["chain_end_equity"] = float(equity)
    return {"by_year": by_year, "rounds": all_rounds, "legs": all_legs, "overall": overall}



def run_oos_chain_slippage(engine: Engine, mode: str, purge_bars: int,
                           selected_by_year: dict[int, P.StrategyParams],
                           windows_by_year: dict[int, dict],
                           slippage_bps: float,
                           years: list[int] | None = None) -> dict:
    years = list(OOS_YEARS if years is None else years)
    equity = INITIAL_EQUITY
    by_year = {}
    all_rounds = []
    for y in years:
        w = windows_by_year[y]
        p_sel = selected_by_year[y]
        p_run = replace(p_sel, initial_equity=float(equity), taker_slippage_bps=float(slippage_bps))
        start = w["boundary_ms"] + int(purge_bars) * BAR_MS
        res = engine.run(p_run, start, w["oos_end_ms"])
        annotated, end_eq = annotate_equity(list(res["rounds"]), equity)
        for r in annotated:
            r["year"] = int(y)
            r["mode"] = mode
            r["purge_bars"] = int(purge_bars)
            r["slippage_bps"] = float(slippage_bps)
            r["selection_params_hash"] = p_sel.hash()
            r["params_hash"] = p_run.hash()
        metrics = equity_summary(annotated, equity, w["boundary_ms"], w["oos_end_ms"])
        metrics["year"] = int(y)
        by_year[int(y)] = {
            "window": dict(w, oos_sim_start_ms=int(start), oos_sim_start_utc=iso_utc(start)),
            "start_equity": float(equity), "end_equity": float(end_eq),
            "metrics": metrics,
        }
        all_rounds.extend(annotated)
        equity = end_eq
    overall = equity_summary(all_rounds, INITIAL_EQUITY,
                             year_start_ms(years[0]),
                             windows_by_year[years[-1]]["oos_end_ms"])
    overall["chain_end_equity"] = float(equity)
    return {"by_year": by_year, "rounds": all_rounds, "overall": overall}


def build_is_primary(engine: Engine, mode: str, selected_by_year: dict[int, P.StrategyParams],
                     windows_by_year: dict[int, dict], purge_bars: int = PRIMARY_PURGE_BARS) -> dict:
    """Re-run selected IS configs to materialize trimmed IS trades/legs for CSV."""
    by_year = {}
    all_rounds = []
    all_legs = []
    for y in OOS_YEARS:
        w = windows_by_year[y]
        p_sel = selected_by_year[y]
        p_run = replace(p_sel, initial_equity=INITIAL_EQUITY, taker_slippage_bps=0.0)
        res = engine.run(p_run, w["is_start_ms"], w["boundary_ms"])
        rounds_full = list(res["rounds"])
        kept, dropped = purge.boundary_trim_trades(
            rounds_full, w["is_start_ms"], w["boundary_ms"], "is", purge_bars, bar_ms=BAR_MS)
        kept300, _ = purge.boundary_trim_trades(
            rounds_full, w["is_start_ms"], w["boundary_ms"], "is", SENS_PURGE_BARS, bar_ms=BAR_MS)
        annotated, end_eq = annotate_equity(kept, INITIAL_EQUITY)
        for r in annotated:
            r["year"] = int(y)
            r["mode"] = mode
            r["purge_bars"] = int(purge_bars)
            r["selection_params_hash"] = p_sel.hash()
            r["params_hash"] = p_run.hash()
        legs = attach_legs(annotated, res["legs"], f"IS-{mode}-{y}-")
        metrics = equity_summary(annotated, INITIAL_EQUITY, w["is_start_ms"], w["boundary_ms"])
        metrics_full = equity_summary(rounds_full, INITIAL_EQUITY, w["is_start_ms"], w["boundary_ms"])
        metrics_300 = equity_summary(kept300, INITIAL_EQUITY, w["is_start_ms"], w["boundary_ms"])
        by_year[int(y)] = {
            "window": dict(w),
            "metrics_trimmed_primary": metrics,
            "metrics_full": metrics_full,
            "metrics_trimmed_300": metrics_300,
            "n_dropped_primary": len(dropped),
            "n_dropped_300": len(rounds_full) - len(kept300),
            "rounds": annotated,
            "legs": legs,
        }
        all_rounds.extend(annotated)
        all_legs.extend(legs)
    overall = equity_summary(all_rounds, INITIAL_EQUITY,
                             windows_by_year[OOS_YEARS[0]]["is_start_ms"],
                             windows_by_year[OOS_YEARS[-1]]["boundary_ms"])
    return {"by_year": by_year, "rounds": all_rounds, "legs": all_legs, "overall": overall}


def filter_rounds_before(rounds: list[dict], cutoff_ms: int) -> list[dict]:
    return [r for r in rounds if int(r["exit_ts_ms"]) < int(cutoff_ms)]


def walk_forward(engine: Engine, grid: list[P.StrategyParams], first_ms: int, last_ms: int) -> dict:
    """Full natural-year WF for both modes, three purge variants, and slippage."""
    cache = _load_json(_grid_cache_path())
    windows = {
        mode: {y: windows_for_mode(mode, y, first_ms, last_ms) for y in OOS_YEARS}
        for mode in MODES
    }
    results: dict = {"modes": {}, "windows": windows}

    for mode in MODES:
        print(f"== mode {mode}: IS grid ==", flush=True)
        grid_metrics: dict[int, dict] = {}
        for y in OOS_YEARS:
            t0 = time.time()
            print(f" IS grid {mode} {y} window {windows[mode][y]['is_start_utc']} .. "
                  f"{windows[mode][y]['boundary_utc']} ({windows[mode][y]['is_days']}d)", flush=True)
            gm = evaluate_is_grid(engine, mode, y, windows[mode][y], grid, cache)
            grid_metrics[y] = gm
            print(f"  done in {time.time() - t0:.1f}s", flush=True)

        result_mode = {"years": {}, "variants": {}, "selections": {}}
        # variants: primary purge4, full purge0, sensitivity purge300
        variants = [
            ("purge4", PRIMARY_PURGE_BARS),
            ("full", 0),
            ("purge300", SENS_PURGE_BARS),
        ]
        for vname, pbars in variants:
            label = "purge4" if pbars == PRIMARY_PURGE_BARS else ("full" if pbars == 0 else "purge300")
            selected_by_year = {}
            selections = {}
            for y in OOS_YEARS:
                sel = select_config(grid_metrics[y], grid, label, MIN_IS_TRADES)
                cfg = next(p for p in grid if p.hash() == sel["selected_hash"])
                selected_by_year[y] = cfg
                selections[y] = sel
            print(f" running OOS chain {mode} {vname} (purge={pbars}) ...", flush=True)
            chain = run_oos_chain(engine, mode, pbars, selected_by_year, windows[mode])
            result_mode["variants"][vname] = chain
            result_mode["selections"][vname] = selections
            if vname == "purge4":
                # slippage sensitivity on the primary selection (purge=4)
                result_mode["slippage"] = {}
                for slip in SLIPPAGE_BPS:
                    if slip == 0.0:
                        sl_res = {
                            "by_year": chain["by_year"],
                            "rounds": chain["rounds"],
                            "overall": chain["overall"],
                        }
                    else:
                        print(f" running OOS chain {mode} purge4 slippage={slip}bps ...", flush=True)
                        sl_res = run_oos_chain_slippage(
                            engine, mode, pbars, selected_by_year, windows[mode], slip)
                    result_mode["slippage"][str(int(slip))] = sl_res

        # materialize primary IS trades/legs (trimmed purge4) and full diagnostics
        print(f" materializing primary IS trades {mode} ...", flush=True)
        is_primary = build_is_primary(
            engine, mode, {y: next(p for p in grid if p.hash() == result_mode["selections"]["purge4"][y]["selected_hash"])
                           for y in OOS_YEARS},
            windows[mode], PRIMARY_PURGE_BARS)
        result_mode["is_primary"] = is_primary
        result_mode["grid_metrics"] = grid_metrics
        result_mode["windows"] = windows[mode]
        results["modes"][mode] = result_mode

    results["runtime_runs"] = engine.n_runs
    results["runtime_sim_sec"] = round(engine.elapsed, 2)
    results["grid"] = [
        {"hash": p.hash(), "label": grid_label(p), "u_max": p.u_max, "c_max": p.c_max,
         "min_score": float(sorted(set(p.min_score.values()))[0])}
        for p in grid
    ]
    return results
