"""Branch 丁 — causal 1h/4h EMA multi-timeframe direction filters (veto on SMC v5).

All filter values are computed from 1h/4h bars whose close_ms <= the 15m decision
time t (a higher-tf bar closing exactly at t is allowed; a bar closing after t is
forbidden). EMAs are recursive (causal), computed from higher-tf closes only.

Variants (veto semantics: an SMC direction is allowed only if the filter agrees):
  V0: no filter (reference for trade-count reduction).
  V1: 1h trend  close_1h > EMA20_1h > EMA50_1h (long) / inverse (short).
  V2: 4h trend  close_4h > EMA20_4h > EMA50_4h (long) / inverse (short).
  V3: 1h AND 4h full trend aligned with SMC direction.
  V4: 4h regime close_4h > EMA96_4h (bull) / < (bear)  AND  1h EMA20_1h > EMA50_1h / <.
  V5: 1h EMA20/50 cross only (lighter): EMA20_1h > EMA50_1h (long) / < (short).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from smc import data, specs


# ---- strict-causal MONTHLY block generator (replicates smc.rolling.generate_monthly_blocks,
# ---- which is not yet present in this worktree's committed smc/; we must not edit shared smc/).

def _ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _add_month(y: int, m: int, n: int = 1) -> tuple[int, int]:
    mm = m - 1 + n
    return y + mm // 12, mm % 12 + 1


@dataclass
class MonthlyBlock:
    """Strict causal monthly slice: IS = H1 (days 1-15), OOS = H2 (days 16-end)."""
    index: int
    year: int
    month: int
    is_windows: list[tuple[int, int]]
    oos_windows: list[tuple[int, int]]

    def to_dict(self) -> dict:
        return {"index": self.index, "year": self.year, "month": self.month,
                "label": f"{self.year}-{self.month:02d}"}


def generate_monthly_blocks(start_year: int = 2022, start_month: int = 1,
                            end_year: int = 2026, end_month: int = 10) -> list[MonthlyBlock]:
    out = []
    y, m = start_year, start_month
    idx = 0
    while True:
        if (y > end_year) or (y == end_year and m > end_month):
            break
        m_start = datetime(y, m, 1)
        mid = datetime(y, m, 16)
        y2, m2 = _add_month(y, m, 1)
        m_end = datetime(y2, m2, 1)
        out.append(MonthlyBlock(idx, y, m,
                                [(_ms(m_start), _ms(mid))],
                                [(_ms(mid), _ms(m_end))]))
        idx += 1
        y, m = y2, m2
    return out

VARIANTS = ["V0", "V1", "V2", "V3", "V4", "V5"]
SELECTABLE = ["V1", "V2", "V3", "V4", "V5"]

VARIANT_DESC = {
    "V0": "no MTF filter (reference)",
    "V1": "1h trend: close_1h > EMA20_1h > EMA50_1h (long) / inverse (short)",
    "V2": "4h trend: close_4h > EMA20_4h > EMA50_4h (long) / inverse (short)",
    "V3": "1h AND 4h full trend aligned with SMC direction",
    "V4": "4h regime close_4h >< EMA96_4h AND 1h EMA20_1h >< EMA50_1h",
    "V5": "1h EMA20/50 cross only (lighter)",
}


def merge_hf_to_15m(frames_15m: dict[str, pd.DataFrame],
                    hf1: dict[str, pd.DataFrame],
                    hf4: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Backward merge_asof of 1h/4h EMA features onto the 15m decision-time grid.

    For each 15m bar i the decision time t = close_ms[i]. The merged higher-tf row is
    the latest bar with close_ms <= t (exact match allowed, future bars forbidden).
    Source close_ms columns are kept so the causality test can assert alignment.
    """
    merged = {}
    for s in specs.SYMBOLS:
        left = pd.DataFrame({"close_ms": frames_15m[s]["close_ms"].to_numpy(dtype=np.int64)})
        r1 = hf1[s][["close_ms", "close", "ema20", "ema50", "ema96"]].rename(columns={
            "close_ms": "src1h_ms", "close": "c1h",
            "ema20": "e20_1h", "ema50": "e50_1h", "ema96": "e96_1h"})
        r4 = hf4[s][["close_ms", "close", "ema20", "ema50", "ema96"]].rename(columns={
            "close_ms": "src4h_ms", "close": "c4h",
            "ema20": "e20_4h", "ema50": "e50_4h", "ema96": "e96_4h"})
        m1 = pd.merge_asof(left, r1, left_on="close_ms", right_on="src1h_ms",
                           direction="backward", allow_exact_matches=True)
        m4 = pd.merge_asof(left, r4, left_on="close_ms", right_on="src4h_ms",
                           direction="backward", allow_exact_matches=True)
        merged[s] = pd.concat([m1, m4.drop(columns=["close_ms"])], axis=1)
    return merged


def build_filters(merged: dict[str, pd.DataFrame]) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Return filters[variant][symbol] = (long_ok, short_ok) boolean arrays on the 15m grid.

    NaN (no higher-tf bar closed yet) or "neither aligned" => both False => veto both
    directions (conservative).
    """
    filters: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {v: {} for v in VARIANTS}
    for s, m in merged.items():
        c1 = m["c1h"].to_numpy(dtype=float)
        e20_1 = m["e20_1h"].to_numpy(dtype=float)
        e50_1 = m["e50_1h"].to_numpy(dtype=float)
        c4 = m["c4h"].to_numpy(dtype=float)
        e20_4 = m["e20_4h"].to_numpy(dtype=float)
        e50_4 = m["e50_4h"].to_numpy(dtype=float)
        e96_4 = m["e96_4h"].to_numpy(dtype=float)

        long_v1 = (c1 > e20_1) & (e20_1 > e50_1)
        short_v1 = (c1 < e20_1) & (e20_1 < e50_1)
        long_v2 = (c4 > e20_4) & (e20_4 > e50_4)
        short_v2 = (c4 < e20_4) & (e20_4 < e50_4)
        long_v3 = long_v1 & long_v2
        short_v3 = short_v1 & short_v2
        long_v4 = (c4 > e96_4) & (e20_1 > e50_1)
        short_v4 = (c4 < e96_4) & (e20_1 < e50_1)
        long_v5 = e20_1 > e50_1
        short_v5 = e20_1 < e50_1

        filters["V0"][s] = (np.ones(len(m), dtype=bool), np.ones(len(m), dtype=bool))
        filters["V1"][s] = (long_v1, short_v1)
        filters["V2"][s] = (long_v2, short_v2)
        filters["V3"][s] = (long_v3, short_v3)
        filters["V4"][s] = (long_v4, short_v4)
        filters["V5"][s] = (long_v5, short_v5)
    return filters


def make_signal_fn(long_ok: dict[str, np.ndarray],
                   short_ok: dict[str, np.ndarray]) -> Callable:
    """Reproduce the simulator's SMC gate exactly, then apply the MTF direction veto.

    Mirrors SMCBacktester.run() default branch (score_long/score_short -> min_score ->
    u/c/belief gate -> sl_dist), and additionally requires the MTF filter to agree with
    the chosen direction. Returns (direction, score, sl_dist, atr_sig) or None.
    """
    def signal_fn(s, i, ts_ms, bt):
        p = bt.p
        cols = bt.c
        sl_s = float(cols[s]["score_long"][i])
        ss_s = float(cols[s]["score_short"][i])
        min_sc = p.min_score_for(s)
        if sl_s >= min_sc and sl_s > ss_s:
            direction, score = 1, sl_s
        elif ss_s >= min_sc and ss_s > sl_s:
            direction, score = -1, ss_s
        else:
            return None
        u_val = float(cols[s]["u"][i])
        c_val = float(cols[s]["C"][i])
        if not (u_val <= p.u_max and c_val < p.c_max
                and max(float(cols[s]["b_bull"][i]), float(cols[s]["b_bear"][i])) >= p.max_belief_min):
            return None
        if direction == 1 and not bool(long_ok[s][i]):
            return None
        if direction == -1 and not bool(short_ok[s][i]):
            return None
        atr_sig = float(cols[s]["atr14"][i])
        c_close = float(cols[s]["close"][i])
        sl_dist = max(atr_sig * p.sl_atr_mult, c_close * p.sl_floor_pct)
        return direction, score, sl_dist, atr_sig

    return signal_fn


def mtf_causality_test(frames_15m: dict[str, pd.DataFrame],
                       hf1: dict[str, pd.DataFrame],
                       hf4: dict[str, pd.DataFrame],
                       n_probe: int = 6, seed: int = 7) -> dict:
    """Mutate all 1h/4h bars closing strictly after a probe; filters at/before the probe
    must be unchanged. Also assert no merged higher-tf bar has close_ms > decision time.
    """
    rng = np.random.default_rng(seed)
    cm = frames_15m["BTCUSDT"]["close_ms"].to_numpy(dtype=np.int64)
    n = len(cm)
    probes = sorted(rng.choice(np.arange(2000, n - 500), size=n_probe, replace=False).tolist())

    merged_base = merge_hf_to_15m(frames_15m, hf1, hf4)
    base_filters = build_filters(merged_base)

    # 1) alignment: merged source close_ms must be <= decision time (no future bars),
    #    and must be the *latest* eligible bar (no skipped eligible bar; NaN = no bar yet).
    alignment_failures = []
    for s in specs.SYMBOLS:
        m = merged_base[s]
        decision = m["close_ms"].to_numpy(dtype=np.int64)
        src1f = m["src1h_ms"].to_numpy(dtype=float)
        src4f = m["src4h_ms"].to_numpy(dtype=float)
        future = (src1f > decision.astype(float)) | (src4f > decision.astype(float))
        hf_ms1 = hf1[s]["close_ms"].to_numpy(dtype=np.int64)
        hf_ms4 = hf4[s]["close_ms"].to_numpy(dtype=np.int64)
        ei1 = np.searchsorted(hf_ms1, decision, side="right") - 1
        ei4 = np.searchsorted(hf_ms4, decision, side="right") - 1
        exp1 = np.where(ei1 >= 0, hf_ms1[np.clip(ei1, 0, len(hf_ms1) - 1)].astype(float), np.nan)
        exp4 = np.where(ei4 >= 0, hf_ms4[np.clip(ei4, 0, len(hf_ms4) - 1)].astype(float), np.nan)
        skipped = (~np.isclose(src1f, exp1, equal_nan=True)) | (~np.isclose(src4f, exp4, equal_nan=True))
        nf, ns = int(future.sum()), int(skipped.sum())
        if nf or ns:
            alignment_failures.append({"symbol": s, "future_bars": nf, "skipped_eligible": ns})

    # 2) mutation probe: bars with close_ms > probe must not affect filters <= probe.
    probe_failures = []
    for p in probes:
        t_p = int(cm[p])
        hf1m = {s: _mutate_after(df, t_p) for s, df in hf1.items()}
        hf4m = {s: _mutate_after(df, t_p) for s, df in hf4.items()}
        merged_mut = merge_hf_to_15m(frames_15m, hf1m, hf4m)
        mut_filters = build_filters(merged_mut)
        for v in VARIANTS:
            for s in specs.SYMBOLS:
                lo_base, so_base = base_filters[v][s]
                lo_mut, so_mut = mut_filters[v][s]
                if not (np.array_equal(lo_base[:p + 1], lo_mut[:p + 1])
                        and np.array_equal(so_base[:p + 1], so_mut[:p + 1])):
                    probe_failures.append({"probe": p, "t_probe_ms": t_p, "variant": v, "symbol": s})

    return {
        "test": "mtf_alignment_causality",
        "n_probe": len(probes),
        "alignment_failures": alignment_failures,
        "probe_failures": probe_failures,
        "pass": not alignment_failures and not probe_failures,
    }


def _mutate_after(df: pd.DataFrame, t_ms: int) -> pd.DataFrame:
    """Copy of a higher-tf frame with closes after t_ms perturbed; EMAs recomputed."""
    d2 = df.copy()
    mask = d2["close_ms"].to_numpy(dtype=np.int64) > t_ms
    if mask.any():
        d2.loc[mask, "close"] = d2.loc[mask, "close"].to_numpy(dtype=float) * 1.5 + 1000.0
        c = d2["close"].to_numpy(dtype=float)
        d2["ema20"] = data._ewm_recursive(c, 2.0 / 21.0)
        d2["ema50"] = data._ewm_recursive(c, 2.0 / 51.0)
        d2["ema96"] = data._ewm_recursive(c, 2.0 / 97.0)
    return d2
