#!/usr/bin/env python3
"""Deterministic recent-slice benchmark for the Bybit SMC port.

Contract (from 4.backtest-slices.txt / 5.research-design.txt):
  * Slice 1: 2026-11-20 .. 2026-12-20, IS = Nov20..Dec05, OOS = Dec05..Dec20.
  * Slice 2: 2026-10-20 .. 2026-11-20, IS = Oct20..Nov05, OOS = Nov05..Nov20.
  * Bybit BTCUSDT/ETHUSDT/BNBUSDT 15m linear perpetuals only.
  * Benchmark comparison against the current Champion summary is fail-closed:
    a missing, unreadable or zero-trade benchmark is INVALID_BENCHMARK, never
    zero metrics, so a candidate can never beat an absent benchmark.
  * Fees maker 2.0 bps / taker 5.5 bps per side; taker slippage/spread primary
    2.0 bps (0/5 bps sensitivity); funding overlay from the Bybit funding lake
    where available.
  * Purge/embargo: 4 bars (1h) removed at every IS/OOS boundary on both sides.
  * Continuous equity: starts at 100,000 USDT, sizes compound across segments.
  * Primary metric: pooled OOS net expectancy 95% CI lower bound (5-day block
    bootstrap; monthly-cluster LCB also reported) in USDT per closed round.
  * Win rate is emitted as a diagnostic only; no gate uses it.

Emits one ``METRIC name=value`` line per metric on stdout and writes JSON/CSV
artifacts under ``bench_artifacts/`` next to this file. Deterministic: fixed
data, fixed seeds, no network, no wall-clock-dependent behaviour.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("BYBIT_LAB_ROOT", r"W:/SMC_Bybit/bybit_lab"))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(WORKSPACE))

from smc import data, purge, simulator, specs  # type: ignore  # noqa: E402
import port_strategy  # noqa: E402

BAR_MS = 900_000
PURGE_BARS = 4
PURGE_MS = PURGE_BARS * BAR_MS
INITIAL_EQUITY = 100_000.0
PRIMARY_SLIPPAGE_BPS = 2.0
SLIPPAGE_SENSITIVITIES = (0.0, 2.0, 5.0)
MIN_OOS_TRADES = 40
PF_GATE = 1.2
MAX_DD_GATE_PCT = 20.0
SHARPE_GATE = 0.0
DAY_MS = 86_400_000
BOOT_SEED = 20261222
N_BOOT = 2000
FUNDING_ROOT = Path(os.environ.get(
    "BYBIT_FUNDING_ROOT",
    r"W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate",
))
CHAMPION_SUMMARY_JSON = Path(os.environ.get(
    "BYBIT_CHAMPION_SUMMARY",
    str(WORKSPACE / "champion_summary.json"),
))
OUT_DIR = WORKSPACE / "bench_artifacts"


def ts_ms(s: str) -> int:
    t = pd.Timestamp(s)
    if t.tz is None:
        t = t.tz_localize("UTC")
    return int(t.value // 10**6)


SLICES = {
    # Chronological order: slice2 (Oct20-Nov20) then slice1 (Nov20-Dec20).
    "slice2": {
        "start_ms": ts_ms("2026-10-20T00:00:00Z"),
        "boundary_ms": ts_ms("2026-11-05T00:00:00Z"),
        "end_ms": ts_ms("2026-11-20T00:00:00Z"),
    },
    "slice1": {
        "start_ms": ts_ms("2026-11-20T00:00:00Z"),
        "boundary_ms": ts_ms("2026-12-05T00:00:00Z"),
        "end_ms": ts_ms("2026-12-20T00:00:00Z"),
    },
}
CHRONO = ("slice2", "slice1")


def load_funding() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in specs.SYMBOLS:
        p = FUNDING_ROOT / s / f"{s}_funding_rate.parquet"
        if p.exists():
            df = pd.read_parquet(p).sort_values("ts_event").reset_index(drop=True)
            out[s] = df
    return out


def funding_cost(row: dict, funding: dict[str, pd.DataFrame]) -> float:
    df = funding.get(row["symbol"])
    if df is None or len(df) == 0:
        return 0.0
    t0, t1 = int(row["entry_ts_ms"]), int(row["exit_ts_ms"])
    ts = df["ts_event"].to_numpy(dtype=np.float64)
    rates = df["funding_rate"].to_numpy(dtype=np.float64)
    i0 = int(np.searchsorted(ts, t0, side="right"))
    i1 = int(np.searchsorted(ts, t1, side="right"))
    if i1 <= i0:
        return 0.0
    rate_sum = float(rates[i0:i1].sum())
    notional = float(row["qty_total"]) * float(row["entry_px"])
    sign = 1.0 if row["direction"] == "long" else -1.0
    # Perpetual convention: longs pay positive funding, shorts receive it.
    return float(sign * notional * rate_sum)


def augment_rounds(rows: list[dict], slice_name: str, split: str,
                   funding: dict[str, pd.DataFrame]) -> list[dict]:
    out = []
    for r in rows:
        rr = dict(r)
        rr["slice"] = slice_name
        rr["split"] = split
        f = funding_cost(rr, funding)
        rr["funding_cost"] = f
        rr["net_pnl_adj"] = float(rr["net_pnl"]) - f
        notional = float(rr["qty_total"]) * float(rr["entry_px"])
        rr["entry_notional_usdt"] = notional
        rr["r_net_adj"] = (rr["net_pnl_adj"] / (float(rr["sl_dist"]) * float(rr["qty_total"]))
                           if float(rr["sl_dist"]) * float(rr["qty_total"]) > 0 else 0.0)
        out.append(rr)
    return out


def _equity_path(rows: list[dict], equity_start: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (equity, daily_returns) from chronological closed rounds."""
    eq = float(equity_start)
    peak = eq
    max_dd_pct = 0.0
    curve = []
    day_pnl: dict[int, float] = defaultdict(float)
    day_equity: dict[int, float] = {}
    for r in sorted(rows, key=lambda x: (int(x["exit_ts_ms"]), int(x["entry_ts_ms"]), x["symbol"])):
        d = int(r["exit_ts_ms"]) // DAY_MS
        if d not in day_equity:
            day_equity[d] = eq
        eq_before = eq
        eq += float(r["net_pnl_adj"])
        peak = max(peak, eq)
        dd = (peak - eq) / peak if peak > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd)
        day_pnl[d] += float(r["net_pnl_adj"])
        curve.append(eq)
    daily_ret = []
    for d in sorted(day_pnl):
        base = day_equity[d]
        if base > 0:
            daily_ret.append(day_pnl[d] / base)
    return np.array(curve, dtype=float), np.array(daily_ret, dtype=float)


def summarize(rows: list[dict], equity_start: float | None = None) -> dict:
    n = len(rows)
    empty = {
        "trades": 0, "wins": 0, "win_rate": 0.0, "gross_pnl": 0.0, "fees": 0.0,
        "funding_cost": 0.0, "net_pnl": 0.0, "net_expectancy": 0.0,
        "net_expectancy_wilson_lb": 0.0, "profit_factor": 0.0,
        "max_drawdown_pct": 0.0, "sharpe": 0.0, "calmar": 0.0,
        "total_return_pct": 0.0, "avg_r": 0.0, "turnover_return_pct": 0.0,
        "total_entry_notional_usdt": 0.0, "avg_holding_bars": 0.0,
    }
    if n == 0:
        return empty
    net = np.array([r["net_pnl_adj"] for r in rows], dtype=float)
    gross = np.array([r["gross_pnl"] for r in rows], dtype=float)
    fees = np.array([r["fees"] for r in rows], dtype=float)
    funding = np.array([r["funding_cost"] for r in rows], dtype=float)
    wins = net > 0
    pos = float(net[net > 0].sum())
    neg = float(-net[net < 0].sum())
    pf = pos / neg if neg > 0 else (math.inf if pos > 0 else 0.0)
    mean = float(net.mean())
    sd = float(net.std(ddof=1)) if n > 1 else 0.0
    lcb_t = mean - 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    eq0 = float(equity_start) if equity_start is not None else INITIAL_EQUITY
    eq_curve, daily_ret = _equity_path(rows, eq0)
    eq_end = float(eq_curve[-1]) if len(eq_curve) else eq0
    peak = eq0
    max_dd_pct = 0.0
    for v in eq_curve:
        peak = max(peak, v)
        max_dd_pct = max(max_dd_pct, (peak - v) / peak if peak > 0 else 0.0)
    total_ret = eq_end / eq0 - 1.0
    if len(daily_ret) > 1 and float(daily_ret.std(ddof=1)) > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std(ddof=1) * math.sqrt(365.0))
    else:
        sharpe = 0.0
    span_days = max(1.0, (max(int(r["exit_ts_ms"]) for r in rows) -
                          min(int(r["entry_ts_ms"]) for r in rows)) / DAY_MS)
    cagr = (1.0 + total_ret) ** (365.0 / span_days) - 1.0 if total_ret > -1 else -1.0
    calmar = cagr / max_dd_pct if max_dd_pct > 1e-12 else 0.0
    notional = float(sum(r["entry_notional_usdt"] for r in rows))
    return {
        "trades": n,
        "wins": int(wins.sum()),
        "win_rate": float(wins.mean()),
        "gross_pnl": float(gross.sum()),
        "fees": float(fees.sum()),
        "funding_cost": float(funding.sum()),
        "net_pnl": float(net.sum()),
        "net_expectancy": mean,
        "net_expectancy_wilson_lb": float(lcb_t),
        "profit_factor": float(pf),
        "max_drawdown_pct": float(max_dd_pct * 100.0),
        "sharpe": float(sharpe),
        "calmar": float(calmar),
        "total_return_pct": float(total_ret * 100.0),
        "avg_r": float(np.mean([r["r_net_adj"] for r in rows])),
        "turnover_return_pct": float(float(net.sum()) / notional * 100.0) if notional > 0 else 0.0,
        "total_entry_notional_usdt": notional,
        "avg_holding_bars": float(np.mean([r["holding_bars"] for r in rows])),
    }


def bootstrap_ev_lcb(rows: list[dict], mode: str = "block5d") -> float:
    """95% CI lower bound of mean net expectancy via cluster bootstrap."""
    if not rows:
        return 0.0
    if mode == "month":
        key_fn = lambda r: pd.Timestamp(int(r["entry_ts_ms"]), unit="ms", tz="UTC").strftime("%Y-%m")
    else:
        key_fn = lambda r: int(r["entry_ts_ms"]) // (5 * DAY_MS)
    clusters: dict = defaultdict(list)
    for r in rows:
        clusters[key_fn(r)].append(float(r["net_pnl_adj"]))
    keys = sorted(clusters)
    k = len(keys)
    if k < 2:
        net = np.array([r["net_pnl_adj"] for r in rows], dtype=float)
        sd = float(net.std(ddof=1)) if len(net) > 1 else 0.0
        return float(net.mean() - 1.96 * sd / math.sqrt(len(net))) if len(net) > 1 else float(net.mean())
    arrs = [np.array(clusters[key], dtype=float) for key in keys]
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        idx = rng.integers(0, k, size=k)
        total = sum(float(arrs[j].sum()) for j in idx)
        count = sum(int(len(arrs[j])) for j in idx)
        means[b] = total / count
    return float(np.quantile(means, 0.025))


def benchmark_metrics(path: Path) -> dict:
    """Fail-closed Champion benchmark loader.

    Accepts either a full summary document (``overall_oos`` block) or a flat
    metrics object.  A missing file, unreadable JSON, missing fields or zero
    trades is INVALID_BENCHMARK; metrics are never defaulted to zero.
    """
    invalid = {"status": "INVALID_BENCHMARK", "path": str(path), "trades": None,
               "net_pnl": None, "turnover_return_pct": None}
    if not path.exists():
        return {**invalid, "reason": "missing_file"}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {**invalid, "reason": f"unreadable: {exc}"}
    if not isinstance(doc, dict):
        return {**invalid, "reason": "not_an_object"}
    m = doc.get("overall_oos") if isinstance(doc.get("overall_oos"), dict) else doc
    trades = m.get("trades")
    turn = m.get("turnover_return_pct")
    net = m.get("net_pnl")
    if (not isinstance(trades, (int, float)) or isinstance(trades, bool) or trades <= 0
            or not isinstance(turn, (int, float)) or isinstance(turn, bool)):
        return {**invalid, "reason": "no_trades_or_missing_fields"}
    return {
        "status": "OK",
        "path": str(path),
        "trades": int(trades),
        "net_pnl": float(net) if isinstance(net, (int, float)) else None,
        "turnover_return_pct": float(turn),
    }


def compare_to_benchmark(oos_m: dict) -> dict:
    """Compare candidate OOS metrics to the Champion benchmark, fail-closed."""
    bench = benchmark_metrics(CHAMPION_SUMMARY_JSON)
    if bench["status"] != "OK":
        return {"benchmark": bench, "beats_champion": None,
                "benchmark_valid": False}
    beats = bool(oos_m["turnover_return_pct"] >= bench["turnover_return_pct"]
                 and oos_m["net_pnl"] > 0.0)
    return {"benchmark": bench, "beats_champion": beats, "benchmark_valid": True}


def evaluate(market, frames, funding, slippage_bps: float) -> dict:
    all_rows: list[dict] = []
    seg_summaries = []
    eq = INITIAL_EQUITY
    for sl_name in CHRONO:
        sl = SLICES[sl_name]
        for split in ("IS", "OOS"):
            if split == "IS":
                run_start, run_end = sl["start_ms"], sl["boundary_ms"] - PURGE_MS
            else:
                run_start, run_end = sl["boundary_ms"] + PURGE_MS, sl["end_ms"]
            signal_fn = port_strategy.build_signal_fn(
                market=market, slice_name=sl_name, split=split,
                slice_start_ms=sl["start_ms"], boundary_ms=sl["boundary_ms"], end_ms=sl["end_ms"],
                eval_start_ms=run_start, eval_end_ms=run_end,
            )
            p = port_strategy.candidate_params(slippage_bps)
            p.initial_equity = eq
            bt = simulator.SMCBacktester(market, p)
            res = bt.run(run_start, run_end, signal_fn=signal_fn, collect_signals=False)
            rows = augment_rounds(res["rounds"], sl_name, split, funding)
            seg_start_eq = eq
            seg_m = summarize(rows, equity_start=eq)
            seg_summaries.append({
                "slice": sl_name, "split": split, "start_ms": run_start, "end_ms": run_end,
                "purge_bars": PURGE_BARS, "equity_start": seg_start_eq, **seg_m,
                "ev_lcb_block5d": bootstrap_ev_lcb(rows, "block5d"),
                "ev_lcb_month": bootstrap_ev_lcb(rows, "month"),
            })
            all_rows.extend(rows)
            eq = seg_start_eq + sum(float(r["net_pnl_adj"]) for r in rows)
    return {"rows": all_rows, "segments": seg_summaries, "final_equity": eq}


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)
    port_strategy.configure_pack_windows(int(market.close_ms[-1]))
    funding = load_funding()

    # Primary run + slippage sensitivity (only the trade PnL differs).
    primary = evaluate(market, frames, funding, PRIMARY_SLIPPAGE_BPS)
    rows = primary["rows"]
    is_rows = [r for r in rows if r["split"] == "IS"]
    oos_rows = [r for r in rows if r["split"] == "OOS"]
    oos_start_equity = min(
        (s["equity_start"] for s in primary["segments"] if s["split"] == "OOS"),
        default=INITIAL_EQUITY,
    )
    is_m = summarize(is_rows)
    oos_m = summarize(oos_rows, equity_start=oos_start_equity)
    oos_ev_lcb_block = bootstrap_ev_lcb(oos_rows, "block5d")
    oos_ev_lcb_month = bootstrap_ev_lcb(oos_rows, "month")
    per_slice_oos = {
        sl: summarize([r for r in oos_rows if r["slice"] == sl])
        for sl in ("slice1", "slice2")
    }
    per_slice_metrics = {
        f"{s['slice']}_{s['split'].lower()}": s for s in primary["segments"]
    }

    # Slippage sensitivity: 0 / 2 / 5 bps taker slippage.
    slip_sens = {}
    for bps in SLIPPAGE_SENSITIVITIES:
        if bps == PRIMARY_SLIPPAGE_BPS:
            res = primary
        else:
            res = evaluate(market, frames, funding, bps)
        oo = [r for r in res["rows"] if r["split"] == "OOS"]
        slip_sens[f"{bps:g}bps"] = {
            "net_pnl": float(sum(r["net_pnl_adj"] for r in oo)),
            "net_expectancy": float(np.mean([r["net_pnl_adj"] for r in oo])) if oo else 0.0,
            "trades": len(oo),
        }

    benchmark_cmp = compare_to_benchmark(oos_m)

    checks = {
        "oos_min_trades": bool(oos_m["trades"] >= MIN_OOS_TRADES),
        "oos_ev_lcb_gt_0": bool(oos_ev_lcb_block > 0.0),
        "oos_pf_gt_1_2": bool(oos_m["profit_factor"] > PF_GATE),
        "oos_maxdd_le_20pct": bool(oos_m["max_drawdown_pct"] <= MAX_DD_GATE_PCT),
        "oos_sharpe_gt_0": bool(oos_m["sharpe"] > SHARPE_GATE),
        "both_slices_oos_ev_gt_0": bool(
            per_slice_oos["slice1"]["net_expectancy"] > 0.0
            and per_slice_oos["slice2"]["net_expectancy"] > 0.0
        ),
        "benchmark_valid": bool(benchmark_cmp["benchmark_valid"]),
        "beats_champion": bool(benchmark_cmp["beats_champion"] is True),
    }
    gate_pass = bool(all(checks.values()))
    beats_champion = benchmark_cmp["beats_champion"]

    def _ratio_pct(oos_val: float, is_val: float) -> float:
        if is_val > 0.0:
            return float(oos_val / is_val * 100.0)
        return 0.0

    oos_is_ret_ratio = _ratio_pct(oos_m["total_return_pct"], is_m["total_return_pct"])
    oos_is_ev_ratio = _ratio_pct(oos_m["net_expectancy"], is_m["net_expectancy"])
    slice_oos_ev_ratio = {}
    for sl in ("slice1", "slice2"):
        is_s = per_slice_metrics[f"{sl}_is"]
        oos_s = per_slice_oos[sl]
        slice_oos_ev_ratio[sl] = {
            "is_ev": float(is_s["net_expectancy"]),
            "oos_ev": float(oos_s["net_expectancy"]),
            "ratio_pct": _ratio_pct(oos_s["net_expectancy"], is_s["net_expectancy"]),
            "is_positive_ev": bool(is_s["net_expectancy"] > 0.0),
            "oos_positive_ev": bool(oos_s["net_expectancy"] > 0.0),
        }
    stable_positive = bool(is_m["net_expectancy"] > 0.0 and oos_m["net_expectancy"] > 0.0)
    oos_ge_80_is = bool(is_m["net_expectancy"] > 0.0
                        and oos_m["net_expectancy"] >= 0.8 * is_m["net_expectancy"])

    summary = {
        "protocol": {
            "name": "recent_two_slice_bybit_port_benchmark_v1",
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "symbols": list(specs.SYMBOLS),
            "bars": int(len(market.close_ms)),
            "slices": {k: {kk: vv for kk, vv in v.items()} for k, v in SLICES.items()},
            "purge_bars": PURGE_BARS,
            "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4,
                     "taker_bps": specs.TAKER_FEE_RATE * 1e4},
            "primary_slippage_bps": PRIMARY_SLIPPAGE_BPS,
            "slippage_sensitivity_bps": list(SLIPPAGE_SENSITIVITIES),
            "funding_overlay": "applied from Bybit funding lake where ts_event in holding window",
            "initial_equity": INITIAL_EQUITY,
            "continuous_equity": True,
            "bootstrap": {"method": "cluster bootstrap 5-day blocks (primary); month clusters also reported",
                          "n_boot": N_BOOT, "seed": BOOT_SEED, "quantile": 0.025},
            "candidate": getattr(port_strategy, "DESCRIPTION", "baseline SMC v5 Bybit port"),
            "candidate_diagnostics": port_strategy.diagnostics()
            if hasattr(port_strategy, "diagnostics") else {},
        },
        "overall_is": is_m,
        "overall_oos": oos_m,
        "overall_oos_ev_lcb_block5d_usdt": oos_ev_lcb_block,
        "overall_oos_ev_lcb_month_cluster_usdt": oos_ev_lcb_month,
        "per_slice": per_slice_metrics,
        "per_slice_oos": per_slice_oos,
        "slippage_sensitivity": slip_sens,
        "gate": {"checks": checks, "pass": gate_pass},
        "benchmark": benchmark_cmp["benchmark"],
        "benchmark_valid": benchmark_cmp["benchmark_valid"],
        "beats_champion": benchmark_cmp["beats_champion"],
        "new_target": {
            "stable_positive_ev": stable_positive,
            "oos_ge_80pct_is_ev": oos_ge_80_is,
            "oos_to_is_return_ratio_pct": oos_is_ret_ratio,
            "oos_to_is_ev_ratio_pct": oos_is_ev_ratio,
            "per_slice": slice_oos_ev_ratio,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "all_trades.csv", index=False)
    pd.DataFrame(oos_rows).to_csv(OUT_DIR / "oos_trades.csv", index=False)
    pd.DataFrame(is_rows).to_csv(OUT_DIR / "is_trades.csv", index=False)

    def f(x: float, nd: int = 4) -> str:
        if not math.isfinite(float(x)):
            return "inf"
        return f"{float(x):.{nd}f}"

    metrics = {
        "recent_oos_ev_lcb_usdt": oos_ev_lcb_block,
        "recent_oos_net_ev_usdt": oos_m["net_expectancy"],
        "recent_oos_net_pnl_usdt": oos_m["net_pnl"],
        "recent_oos_return_pct": oos_m["total_return_pct"],
        "recent_oos_pf": oos_m["profit_factor"],
        "recent_oos_sharpe": oos_m["sharpe"],
        "recent_oos_calmar": oos_m["calmar"],
        "recent_oos_maxdd_pct": oos_m["max_drawdown_pct"],
        "recent_oos_trades": oos_m["trades"],
        "recent_oos_win_rate": oos_m["win_rate"],
        "recent_oos_avg_r": oos_m["avg_r"],
        "recent_oos_turnover_return_pct": oos_m["turnover_return_pct"],
        "recent_oos_ev_lcb_monthly_usdt": oos_ev_lcb_month,
        "recent_is_net_ev_usdt": is_m["net_expectancy"],
        "recent_is_net_pnl_usdt": is_m["net_pnl"],
        "recent_slice1_oos_net_ev_usdt": per_slice_oos["slice1"]["net_expectancy"],
        "recent_slice2_oos_net_ev_usdt": per_slice_oos["slice2"]["net_expectancy"],
        "gate_pass": int(gate_pass),
        "benchmark_valid": int(bool(benchmark_cmp["benchmark_valid"])),
        "beats_champion": int(bool(beats_champion)) if beats_champion is not None else -1,
        "recent_is_return_pct": is_m["total_return_pct"],
        "recent_oos_to_is_return_ratio_pct": oos_is_ret_ratio,
        "recent_oos_to_is_ev_ratio_pct": oos_is_ev_ratio,
        "recent_stable_positive_ev": int(stable_positive),
        "recent_oos_ge_80pct_is": int(oos_ge_80_is),
        "recent_slice1_oos_to_is_ev_ratio_pct": slice_oos_ev_ratio["slice1"]["ratio_pct"],
        "recent_slice2_oos_to_is_ev_ratio_pct": slice_oos_ev_ratio["slice2"]["ratio_pct"],
        "slippage_0bps_oos_net_ev_usdt": slip_sens["0bps"]["net_expectancy"],
        "slippage_5bps_oos_net_ev_usdt": slip_sens["5bps"]["net_expectancy"],
    }
    for k, v in metrics.items():
        if isinstance(v, bool):
            v = int(v)
        if isinstance(v, int):
            print(f"METRIC {k}={v}")
        else:
            print(f"METRIC {k}={f(v, 6)}")
    print(f"bench_elapsed_sec={summary['elapsed_sec']}", file=sys.stderr)
    print(json.dumps({"gate": summary["gate"], "overall_oos": oos_m,
                      "benchmark": benchmark_cmp["benchmark"],
                      "beats_champion": benchmark_cmp["beats_champion"]},
                     indent=2, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
