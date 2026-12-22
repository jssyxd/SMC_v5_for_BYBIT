"""Purged monthly walk-forward protocol, label maturity probe and acceptance gate."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from smc import specs
from smc.purge import eligible_indices

BAR_MS = specs.BAR_MS
LABEL_H = 4
PURGE_BARS = LABEL_H  # training rows must have close_ms[j+H] <= IS end (= OOS start)

# Threshold selected on IS only; frozen for OOS. Includes 0 for heavily regularized
# linear models whose predicted probabilities stay close to 0.5.
THRESHOLD_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]
MIN_IS_TRADES = 200
MIN_OOS_TRADES = 50


def ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def add_month(y: int, m: int, n: int = 1) -> tuple[int, int]:
    mm = m - 1 + n
    return y + mm // 12, mm % 12 + 1


@dataclass
class MonthlyBlock:
    index: int
    year: int
    month: int
    is_windows: list[tuple[int, int]]
    oos_windows: list[tuple[int, int]]

    @property
    def label(self) -> str:
        return f"{self.year}-{self.month:02d}"

    def to_dict(self) -> dict:
        return {"label": self.label, "index": self.index}


def generate_monthly_blocks(sy: int = 2022, sm: int = 1, ey: int = 2026,
                            em: int = 10) -> list[MonthlyBlock]:
    blocks, idx = [], 0
    y, m = sy, sm
    while True:
        if y > ey or (y == ey and m > em):
            break
        m_start = datetime(y, m, 1)
        m_mid = datetime(y, m, 16)
        y2, m2 = add_month(y, m, 1)
        m_end = datetime(y2, m2, 1)
        blocks.append(MonthlyBlock(
            idx, y, m,
            [(ms(m_start), ms(m_mid))],
            [(ms(m_mid), ms(m_end))],
        ))
        idx += 1
        y, m = y2, m2
    return blocks


def build_train_mask(close_ms: np.ndarray, label_close_ms: np.ndarray,
                     is_start: int, is_end: int, h: int = LABEL_H) -> np.ndarray:
    """Causal IS training mask: close_ms[j+H] <= IS end (purge >= H bars).

    Uses the shared ``smc.purge.eligible_indices`` grid rule (matured label
    ``close_ms[j+h] <= cutoff``) so the E2E runner and master purge contract
    cannot drift, then restricts to the IS half-open window and finite labels.
    """
    cm = np.asarray(close_ms, dtype=np.int64)
    lcm = np.asarray(label_close_ms, dtype=np.float64)
    cutoff = int(is_end)
    mask = np.zeros(len(cm), dtype=bool)
    eligible = eligible_indices(cm, cutoff, int(h))
    if len(eligible):
        with np.errstate(invalid="ignore"):
            ok = (
                (cm[eligible] >= int(is_start))
                & (cm[eligible] < cutoff)
                & np.isfinite(lcm[eligible])
                & (lcm[eligible] <= float(cutoff))
            )
        mask[eligible[ok]] = True
    return mask


def build_outcome_train_mask(close_ms: np.ndarray, resolved: np.ndarray,
                             maturity_close_ms: np.ndarray, is_start: int,
                             is_end: int, h: int = LABEL_H) -> np.ndarray:
    """Causal outcome-label mask: outcome matured by IS end and purge >= H bars."""
    cm = np.asarray(close_ms, dtype=np.int64)
    mat = np.asarray(maturity_close_ms, dtype=np.float64)
    cutoff = int(is_end)
    with np.errstate(invalid="ignore"):
        return (
            (cm >= int(is_start))
            & (cm < cutoff)
            & np.asarray(resolved, dtype=bool)
            & np.isfinite(mat)
            & (mat <= float(cutoff))
            & (cm <= cutoff - int(h) * BAR_MS)
        )


def select_threshold(grid_rows: list[dict], min_trades: int = MIN_IS_TRADES) -> tuple[float, dict]:
    """Select confidence threshold on IS only by net_expectancy_wilson_lb."""
    eligible = [g for g in grid_rows if g["metrics"]["trades"] >= min_trades]
    used_fallback = False
    if not eligible:
        eligible = list(grid_rows)
        used_fallback = True
    best = max(eligible, key=lambda g: (
        g["metrics"]["net_expectancy_wilson_lb"],
        g["metrics"]["net_pnl"],
        g["metrics"]["win_rate"],
    ))
    return best["tau"], {
        "selected_tau": best["tau"],
        "selection_metric": "net_expectancy_wilson_lb",
        "min_is_trades_required": int(min_trades),
        "fallback_used": bool(used_fallback),
        "n_grid": len(grid_rows),
        "n_eligible": len(eligible),
        "grid": [{
            "tau": g["tau"], "trades": g["metrics"]["trades"],
            "win_rate": g["metrics"]["win_rate"],
            "net_pnl": g["metrics"]["net_pnl"],
            "net_expectancy": g["metrics"]["net_expectancy"],
            "net_expectancy_wilson_lb": g["metrics"]["net_expectancy_wilson_lb"],
        } for g in grid_rows],
    }


def acceptance_gate(is_metrics: dict, oos_metrics: dict,
                    min_is_trades: int = MIN_IS_TRADES,
                    min_oos_trades: int = MIN_OOS_TRADES) -> dict:
    """Acceptance uses net EV lower bound + sample minima (not WR > 60%)."""
    checks = {
        "is_min_trades_ok": bool(is_metrics["trades"] >= min_is_trades),
        "oos_min_trades_ok": bool(oos_metrics["trades"] >= min_oos_trades),
        "is_net_ev_lcb_ok": bool(is_metrics["net_expectancy_wilson_lb"] > 0.0),
        "oos_net_ev_lcb_ok": bool(oos_metrics["net_expectancy_wilson_lb"] > 0.0),
    }
    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "metric": "net_expectancy_wilson_lb",
        "min_is_trades": int(min_is_trades),
        "min_oos_trades": int(min_oos_trades),
        "is_trades": int(is_metrics["trades"]),
        "oos_trades": int(oos_metrics["trades"]),
        "is_net_ev_lcb": float(is_metrics["net_expectancy_wilson_lb"]),
        "oos_net_ev_lcb": float(oos_metrics["net_expectancy_wilson_lb"]),
        "legacy_win_threshold": 0.60,
        "legacy_wr_pass": bool(is_metrics["trades"] > 0 and oos_metrics["trades"] > 0
                               and is_metrics["win_rate"] > 0.60
                               and oos_metrics["win_rate"] > 0.60),
    }


def label_maturity_probe(frames: dict, symbols: list[str], blocks: list[MonthlyBlock],
                         h: int = LABEL_H) -> dict:
    """Verify close_ms[j+H] <= t (max_lead_bars <= 0) for every training ingest."""
    n_checked = 0
    failures: list[dict] = []
    max_lead_bars = -float("inf")
    min_purge_bars = float("inf")
    oos_rows_ingested = 0
    per_block = []
    for b in blocks:
        is_start, is_end = b.is_windows[0]
        oos_start, _ = b.oos_windows[0]
        block_checked = 0
        block_max_lead = -float("inf")
        block_min_purge = float("inf")
        block_failures = 0
        for s in symbols:
            f = frames[s]
            cm = f["close_ms"].to_numpy(dtype=np.int64)
            lcm = f["label_close_ms_4"].to_numpy(dtype=np.float64)
            mask = build_train_mask(cm, lcm, is_start, is_end, h=h)
            idx = np.where(mask)[0]
            n = len(cm)
            if len(idx) == 0:
                continue
            valid_idx = idx[idx + h < n]
            if len(valid_idx) < len(idx):
                block_failures += len(idx) - len(valid_idx)
                failures.append({"block": b.label, "symbol": s, "type": "index_oob",
                                 "n": len(idx) - len(valid_idx)})
            actual = cm[valid_idx + h].astype(np.float64)
            declared = lcm[valid_idx]
            if not np.allclose(actual, declared, rtol=0, atol=1e-6):
                bad = int((~np.isclose(actual, declared, rtol=0, atol=1e-6)).sum())
                block_failures += bad
                failures.append({"block": b.label, "symbol": s, "type": "label_mismatch",
                                 "n": bad})
            lead = (actual - float(is_end)) / BAR_MS
            if len(lead):
                mx = float(lead.max())
                block_max_lead = max(block_max_lead, mx)
                max_lead_bars = max(max_lead_bars, mx)
            bad_lead = int((actual > float(is_end)).sum())
            if bad_lead:
                block_failures += bad_lead
                failures.append({"block": b.label, "symbol": s,
                                 "type": "label_after_cutoff", "n": bad_lead,
                                 "max_lead_bars": float(lead.max())})
            purge_bars_actual = (float(is_end) - cm[valid_idx].astype(np.float64)) / BAR_MS
            if len(purge_bars_actual):
                pmin = float(purge_bars_actual.min())
                block_min_purge = min(block_min_purge, pmin)
                min_purge_bars = min(min_purge_bars, pmin)
                bad_purge = int((purge_bars_actual < float(h) - 1e-9).sum())
                if bad_purge:
                    block_failures += bad_purge
                    failures.append({"block": b.label, "symbol": s,
                                     "type": "insufficient_purge", "n": bad_purge,
                                     "min_purge_bars": pmin})
            oos_bad = int((cm[valid_idx] >= int(oos_start)).sum())
            if oos_bad:
                block_failures += oos_bad
                oos_rows_ingested += oos_bad
                failures.append({"block": b.label, "symbol": s,
                                 "type": "oos_row_ingested", "n": oos_bad})
            block_checked += len(valid_idx)
            n_checked += len(valid_idx)
        per_block.append({
            "block": b.label, "n_train_rows": int(block_checked),
            "failures": int(block_failures),
            "max_lead_bars": (0.0 if block_max_lead == -float("inf")
                              else round(float(block_max_lead), 6)),
            "min_purge_bars": (0.0 if block_min_purge == float("inf")
                               else round(float(block_min_purge), 6)),
            "cutoff_ms": int(is_end), "oos_start_ms": int(oos_start),
            "purge_bars": int(h),
        })
    if max_lead_bars == -float("inf"):
        max_lead_bars = 0.0
    if min_purge_bars == float("inf"):
        min_purge_bars = 0.0
    n_failures = int(sum(p["failures"] for p in per_block))
    out = {
        "n_checked_rows": int(n_checked),
        "blocks_checked": len(blocks),
        "cutoff_rule": "close_ms[j+H] <= IS end (= OOS start); label_close_ms[j] == close_ms[j+H]",
        "horizon_bars": int(h),
        "purge_bars": int(h),
        "failures": int(n_failures),
        "n_failures": int(n_failures),
        "failure_examples": failures[:20],
        "max_lead_bars": float(max_lead_bars),
        "min_purge_bars": float(min_purge_bars),
        "oos_rows_ingested": int(oos_rows_ingested),
        "per_block": per_block,
    }
    out["pass"] = bool(n_failures == 0 and out["oos_rows_ingested"] == 0
                       and out["max_lead_bars"] <= 0.0
                       and out["min_purge_bars"] >= float(h) - 1e-9)
    return out
