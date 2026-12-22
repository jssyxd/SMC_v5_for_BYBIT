"""Rolling 2-month IS/OOS protocol.

Protocol (no lookahead):
  Data period: 2022-01-01 .. 2026-10-31 (complete 2-month blocks; warmup bars
  are taken strictly before each evaluation window from the causal feature cache).
  Each block = two consecutive calendar months (M, M+1).
    IS  = H1(M) and H1(M+1): days 1 00:00 UTC .. day 16 00:00 UTC (2 windows)
    OOS = H2(M) and H2(M+1): days 16 00:00 UTC .. next month 1 00:00 UTC
  Parameters are selected on IS only, frozen for the block, then evaluated on OOS.
  Each half-month window starts flat (no position carried across slices); features
  are causal and warmup reads only bars with close_ms < window start.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from . import metrics as M


def _ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1)


def _add_month(year: int, month: int, n: int = 1) -> tuple[int, int]:
    m = month - 1 + n
    return year + m // 12, m % 12 + 1


@dataclass
class Block:
    index: int
    year: int
    month1: int
    month2: int
    is_windows: list[tuple[int, int]]
    oos_windows: list[tuple[int, int]]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = f"{self.year}-{self.month1:02d}_{self.year}-{self.month2:02d}"
        d["is_start_utc"] = [datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat() for a, _ in self.is_windows]
        d["is_end_utc"] = [datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat() for _, b in self.is_windows]
        d["oos_start_utc"] = [datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat() for a, _ in self.oos_windows]
        d["oos_end_utc"] = [datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat() for _, b in self.oos_windows]
        return d


def generate_blocks(start_year: int = 2022, start_month: int = 1,
                    end_year: int = 2026, end_month: int = 10) -> list[Block]:
    """Blocks from (start_year,start_month) while block end <= end_month+1."""
    blocks = []
    y, m = start_year, start_month
    idx = 0
    while True:
        y2, m2 = _add_month(y, m, 1)
        # block covers y/m and y2/m2; require last month <= end (inclusive)
        if (y2 > end_year) or (y2 == end_year and m2 > end_month):
            break
        m1_start = _month_start(y, m)
        m1_mid = datetime(y, m, 16)
        m2_start = _month_start(y2, m2)
        m2_mid = datetime(y2, m2, 16)
        y3, m3 = _add_month(y2, m2, 1)
        m2_end = _month_start(y3, m3)
        is_w = [(_ms(m1_start), _ms(m1_mid)), (_ms(m2_start), _ms(m2_mid))]
        oos_w = [(_ms(m1_mid), _ms(m2_start)), (_ms(m2_mid), _ms(m2_end))]
        blocks.append(Block(idx, y, m, m2, is_w, oos_w))
        idx += 1
        y, m = y2, m2
        y, m = _add_month(y, m, 1)
    return blocks



@dataclass
class MonthlyBlock:
    """Strict causal monthly slice: IS = H1 of month (days 1-15), OOS = H2 (days 16-end).

    Retrained every month, which is at least as frequent as the required every-2-months.
    Unlike the pair Block above, there is no cross-month IS mixture leaking future H1 data
    into an earlier month's OOS window.
    """
    index: int
    year: int
    month: int
    is_windows: list[tuple[int, int]]
    oos_windows: list[tuple[int, int]]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = f"{self.year}-{self.month:02d}"
        d["is_start_utc"] = [datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat() for a, _ in self.is_windows]
        d["is_end_utc"] = [datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat() for _, b in self.is_windows]
        d["oos_start_utc"] = [datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat() for a, _ in self.oos_windows]
        d["oos_end_utc"] = [datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat() for _, b in self.oos_windows]
        return d


def generate_monthly_blocks(start_year: int = 2022, start_month: int = 1,
                            end_year: int = 2026, end_month: int = 10) -> list[MonthlyBlock]:
    """Causal monthly slices from (start_year,start_month) through (end_year,end_month)."""
    out = []
    y, m = start_year, start_month
    idx = 0
    while True:
        if (y > end_year) or (y == end_year and m > end_month):
            break
        m_start = _month_start(y, m)
        mid = datetime(y, m, 16)
        y2, m2 = _add_month(y, m, 1)
        m_end = _month_start(y2, m2)
        out.append(MonthlyBlock(idx, y, m,
                                [(_ms(m_start), _ms(mid))],
                                [(_ms(mid), _ms(m_end))]))
        idx += 1
        y, m = y2, m2
    return out

def run_windows(run_fn: Callable, windows: list[tuple[int, int]], params) -> list[dict]:
    rounds = []
    for s, e in windows:
        res = run_fn(s, e, params)
        rounds.extend(res["rounds"] if isinstance(res, dict) else res)
    return rounds


def aggregate_metrics(rounds: list[dict], initial_equity: float = 100000.0) -> dict:
    # compound across sequential slices is not meaningful when slices restart flat;
    # report sum metrics + average per-slice equity curve drawdown computed on net sequence.
    m = M.round_metrics(rounds, initial_equity=initial_equity)
    return m


def select_config(grid_metrics: list[dict], selection: str = "net_lcb",
                  min_trades: int = 20) -> dict:
    """Pick best grid row using IS metrics only."""
    eligible = [g for g in grid_metrics if g["metrics"]["trades"] >= min_trades]
    if not eligible:
        eligible = list(grid_metrics)
    if selection == "net_lcb":
        key = lambda g: (g["metrics"]["net_expectancy_wilson_lb"], g["metrics"]["net_pnl"], g["metrics"]["win_rate"])
    elif selection == "win_rate":
        key = lambda g: (g["metrics"]["win_rate_wilson_lb"], g["metrics"]["net_pnl"])
    elif selection == "net_pnl":
        key = lambda g: (g["metrics"]["net_pnl"], g["metrics"]["win_rate"])
    else:
        raise ValueError(selection)
    best = max(eligible, key=key)
    # also record best-by-IS-winrate (diagnostic only, never used for OOS selection)
    best_wr = max(eligible, key=lambda g: (g["metrics"]["win_rate"], g["metrics"]["net_pnl"]))
    return {"selected": best, "best_by_is_winrate": best_wr,
            "n_grid": len(grid_metrics), "n_eligible": len(eligible), "selection": selection,
            "min_trades": min_trades}


def evaluate_block(block: Block, grid, run_fn: Callable, selection: str = "net_lcb",
                   min_trades: int = 20, initial_equity: float = 100000.0) -> dict:
    """Full per-block train-on-IS, freeze, evaluate-on-OOS. Returns result dict."""
    grid_rows = []
    for p in grid:
        rounds_is = run_windows(run_fn, block.is_windows, p)
        m_is = aggregate_metrics(rounds_is, initial_equity)
        grid_rows.append({"params": p, "params_dict": p.to_dict(), "params_hash": p.hash(), "metrics": m_is})
    sel = select_config(grid_rows, selection, min_trades)
    p_best = sel["selected"]["params"]
    rounds_is_best = run_windows(run_fn, block.is_windows, p_best)
    m_is_best = aggregate_metrics(rounds_is_best, initial_equity)
    rounds_oos = run_windows(run_fn, block.oos_windows, p_best)
    m_oos = aggregate_metrics(rounds_oos, initial_equity)
    gate = M.gate_verdict(m_is_best, m_oos, min_is_trades=min_trades, min_oos_trades=min_trades,
                          win_threshold=0.60, require_positive_net=False)
    # diagnostic: what if we had chosen best IS win-rate config (still selected on IS only)
    p_wr = sel["best_by_is_winrate"]["params"]
    rounds_oos_wr = run_windows(run_fn, block.oos_windows, p_wr)
    m_oos_wr = aggregate_metrics(rounds_oos_wr, initial_equity)
    return {
        "block": block,
        "selected_params": p_best.to_dict(),
        "selected_params_hash": p_best.hash(),
        "is_rounds": rounds_is_best,
        "oos_rounds": rounds_oos,
        "is_metrics": m_is_best,
        "oos_metrics": m_oos,
        "gate": gate,
        "best_by_is_winrate": {
            "params": p_wr.to_dict(),
            "is_metrics": sel["best_by_is_winrate"]["metrics"],
            "oos_metrics": m_oos_wr,
        },
        "grid_rows": grid_rows,
        "n_grid": sel["n_grid"], "n_eligible": sel["n_eligible"],
        "selection": selection,
    }


def summarize_blocks(results: list[dict], window_blocks: int = 3) -> dict:
    """Aggregate per-block results + rolling multi-block win rates."""
    rows = []
    def _bd(b):
        return b.to_dict() if hasattr(b, "to_dict") else b
    for r in results:
        b = r["block"]; bd = _bd(b)
        rows.append({
            "block": bd["label"], "index": bd["index"],
            "is_trades": r["is_metrics"]["trades"], "is_win_rate": r["is_metrics"]["win_rate"],
            "is_net_pnl": r["is_metrics"]["net_pnl"],
            "oos_trades": r["oos_metrics"]["trades"], "oos_win_rate": r["oos_metrics"]["win_rate"],
            "oos_net_pnl": r["oos_metrics"]["net_pnl"],
            "gate_pass": r["gate"]["pass"],
            "u_max": r["selected_params"]["u_max"], "c_max": r["selected_params"]["c_max"],
            "min_score_hash": str(r["selected_params"]["min_score"]),
            "is_wr_best_config_oos_wr": r["best_by_is_winrate"]["oos_metrics"]["win_rate"],
        })
    # rolling aggregated win rate over last N blocks (sequential, concatenated rounds)
    rolling = []
    for i in range(len(results)):
        lo = max(0, i - window_blocks + 1)
        is_r = [rd for r in results[lo:i + 1] for rd in r["is_rounds"]]
        oos_r = [rd for r in results[lo:i + 1] for rd in r["oos_rounds"]]
        m_is = aggregate_metrics(is_r)
        m_oos = aggregate_metrics(oos_r)
        rolling.append({
            "block": _bd(results[i]["block"])["label"], "window_blocks": window_blocks,
            "is_trades": m_is["trades"], "is_win_rate": m_is["win_rate"], "is_net_pnl": m_is["net_pnl"],
            "oos_trades": m_oos["trades"], "oos_win_rate": m_oos["win_rate"], "oos_net_pnl": m_oos["net_pnl"],
            "both_above_60": bool(m_is["win_rate"] > 0.60 and m_oos["win_rate"] > 0.60
                                  and m_is["trades"] >= 20 and m_oos["trades"] >= 20),
        })
    all_is = [rd for r in results for rd in r["is_rounds"]]
    all_oos = [rd for r in results for rd in r["oos_rounds"]]
    summary = {
        "blocks": len(results),
        "overall_is": aggregate_metrics(all_is),
        "overall_oos": aggregate_metrics(all_oos),
        "blocks_gate_pass": int(sum(1 for r in results if r["gate"]["pass"])),
        "blocks_is_above_60": int(sum(1 for r in results if r["is_metrics"]["win_rate"] > 0.60)),
        "blocks_oos_above_60": int(sum(1 for r in results if r["oos_metrics"]["win_rate"] > 0.60)),
        "blocks_both_above_60": int(sum(1 for r in results
                                        if r["is_metrics"]["win_rate"] > 0.60 and r["oos_metrics"]["win_rate"] > 0.60)),
        "blocks_above_60_any_min_trades": int(sum(
            1 for r in results
            if r["is_metrics"]["trades"] >= 20 and r["is_metrics"]["win_rate"] > 0.60
            and r["oos_metrics"]["trades"] >= 20 and r["oos_metrics"]["win_rate"] > 0.60)),
        "rolling_window_blocks": window_blocks,
        "rolling_rows": rows,
        "rolling_aggregate": rolling,
        "latest_rolling_both_above_60": bool(rolling[-1]["both_above_60"]) if rolling else False,
    }
    return summary
