"""Round-level trading metrics and rolling gate checks."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    phat = wins / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return max(0.0, (centre - margin) / denom)


def round_metrics(rounds: list[dict], initial_equity: float = 100000.0) -> dict:
    n = len(rounds)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "win_rate": 0.0, "win_rate_wilson_lb": 0.0,
            "gross_pnl": 0.0, "fees": 0.0, "net_pnl": 0.0, "net_expectancy": 0.0,
            "net_expectancy_wilson_lb": 0.0, "profit_factor": 0.0, "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
            "right_tail_share": 0.0, "avg_r": 0.0, "total_return_pct": 0.0,
            "final_equity": initial_equity, "max_consec_losses": 0,
        }
    net = np.array([r["net_pnl"] for r in rounds], dtype=float)
    gross = np.array([r["gross_pnl"] for r in rounds], dtype=float)
    fees = np.array([r["fees"] for r in rounds], dtype=float)
    wins = net > 0
    nw = int(wins.sum())
    wr = nw / n
    eq = initial_equity + np.cumsum(net)
    peak = np.maximum.accumulate(np.concatenate([[initial_equity], eq]))
    dd = peak - np.concatenate([[initial_equity], eq])
    max_dd = float(dd.max())
    max_dd_pct = float((dd / np.maximum(peak, 1e-9)).max())
    pos_sum = float(net[net > 0].sum())
    neg_sum = float(-net[net < 0].sum())
    pf = pos_sum / neg_sum if neg_sum > 0 else float("inf") if pos_sum > 0 else 0.0
    # right tail: share of total positive net PnL coming from top 10% winning trades
    pos_vals = np.sort(net[net > 0])[::-1]
    k = max(1, int(math.ceil(0.1 * len(pos_vals)))) if len(pos_vals) else 0
    right_tail_share = float(pos_vals[:k].sum() / pos_vals.sum()) if len(pos_vals) and pos_vals.sum() > 0 else 0.0
    # max consecutive losses
    mcl = cur = 0
    for w in wins:
        if not w:
            cur += 1
            mcl = max(mcl, cur)
        else:
            cur = 0
    avg_net = float(net.mean())
    se = float(net.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "trades": n, "wins": nw, "win_rate": wr, "win_rate_wilson_lb": wilson_lower(nw, n),
        "gross_pnl": float(gross.sum()), "fees": float(fees.sum()), "net_pnl": float(net.sum()),
        "net_expectancy": avg_net, "net_expectancy_wilson_lb": avg_net - 1.96 * se,
        "profit_factor": pf, "max_drawdown": max_dd, "max_drawdown_pct": max_dd_pct,
        "avg_win": float(net[wins].mean()) if nw else 0.0,
        "avg_loss": float(net[~wins].mean()) if n - nw else 0.0,
        "right_tail_share": right_tail_share,
        "avg_r": float(np.mean([r.get("r_net", 0.0) for r in rounds])),
        "total_return_pct": float((eq[-1] / initial_equity - 1.0) * 100.0),
        "final_equity": float(eq[-1]), "max_consec_losses": int(mcl),
    }


def gate_verdict(is_metrics: dict, oos_metrics: dict, min_is_trades: int = 30,
                 min_oos_trades: int = 30, win_threshold: float = 0.60,
                 require_positive_net: bool = True,
                 require_wilson_lb: bool = False) -> dict:
    """Go-live gate: IS and OOS win rate must both exceed `win_threshold`."""
    checks = {
        "is_win_rate_ok": is_metrics["trades"] > 0 and is_metrics["win_rate"] > win_threshold,
        "oos_win_rate_ok": oos_metrics["trades"] > 0 and oos_metrics["win_rate"] > win_threshold,
        "is_min_trades_ok": is_metrics["trades"] >= min_is_trades,
        "oos_min_trades_ok": oos_metrics["trades"] >= min_oos_trades,
        "is_net_ok": (is_metrics["net_pnl"] > 0) if require_positive_net else True,
        "oos_net_ok": (oos_metrics["net_pnl"] > 0) if require_positive_net else True,
    }
    if require_wilson_lb:
        checks["is_wilson_lb_ok"] = is_metrics["win_rate_wilson_lb"] > win_threshold
        checks["oos_wilson_lb_ok"] = oos_metrics["win_rate_wilson_lb"] > win_threshold
    return {"pass": all(checks.values()), "checks": checks, "win_threshold": win_threshold}


def rolling_win_rate(sequential_wins: Iterable[bool], window: int = 30) -> list[float]:
    vals = list(sequential_wins)
    out = []
    for i in range(len(vals)):
        s = vals[max(0, i - window + 1):i + 1]
        out.append(sum(s) / len(s) if s else 0.0)
    return out
