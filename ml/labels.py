"""Per-bar, per-direction triple-barrier trade labels (spec section 4 / Agent A).

For every causal bar ``i``, symbol and both directions, simulate the frozen v5
trade geometry mirroring ``SMCBacktester``:

* limit entry at ``close -/+ 0.20*ATR14`` valid ``i+1..i+3`` (no same-bar entry),
* ``sl_dist = max(1.5*ATR14, 0.005*close)`` (signal-bar values),
* SL conservative (SL-first on same-bar SL+TP touches) with the simulator's
  conservative gap-open fill, TP1 ``1.5R`` 30% maker,
* TP2 ``2.0R`` 70%: maker when ``tp2_fill_mode='limit'``, else market taker
  with slippage.  A TP2 hit in the *same bar* as TP1 fills as maker, exactly
  like ``SMCBacktester`` (which closes the residual TP2 leg at the resting
  limit price); the fill mode only applies to a later-bar TP2.  This is the
  deliberate "TP2 market matches live" fix of the E2E path,
* TP1 fallback policy A,
* ``max_hold_bars=0`` means no timeout: the position is followed to the end of
  data and marked invalid if not closed (matching ``SMCBacktester``).

Funding cost accrues over the half-open interval ``(entry_close_ms,
outcome_close_ms]`` (longs pay positive rates); ``funding_complete`` is False
when the holding interval lacks the expected number of settlements (fail-closed
against truncated funding data).

Labels are only computed for rows where the panel features are valid and there
is enough future data to attempt an entry.
"""
from __future__ import annotations

import heapq
import sys
from pathlib import Path

import numpy as np

from .contracts import (
    ENTRY_OFFSET_ATR,
    HOUR_MS,
    LABEL_SCHEMA_VERSION,
    MAKER_FEE_RATE,
    MAX_PENDING_BARS,
    SLIPPAGE_BPS,
    SL_ATR_MULT,
    SL_FLOOR_PCT,
    TAKER_FEE_RATE,
    TP1_FRACTION,
    TP1_R,
    TP2_R,
    FeaturePanel,
    LabelSet,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LAB = _REPO_ROOT / "bybit_lab"
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

from smc.simulator import round_price  # noqa: E402
from smc.specs import INSTRUMENT_SPECS  # noqa: E402

FUNDING_INTERVAL_MS = 8 * HOUR_MS

_DEFAULT_GEOMETRY = {
    "entry_offset_atr": ENTRY_OFFSET_ATR,
    "sl_atr_mult": SL_ATR_MULT,
    "sl_floor_pct": SL_FLOOR_PCT,
    "tp1_r": TP1_R,
    "tp2_r": TP2_R,
    "tp1_fraction": TP1_FRACTION,
    "maker_fee_rate": MAKER_FEE_RATE,
    "taker_fee_rate": TAKER_FEE_RATE,
    "taker_slippage_bps": SLIPPAGE_BPS,
    "max_pending_bars": MAX_PENDING_BARS,
}

_DEFAULT_INSTRUMENT = {
    "price_precision": 2,
    "price_increment": 0.01,
    "size_precision": 3,
    "size_increment": 0.001,
    "min_qty": 0.01,
}


def _resolve_geometry(spec: dict | None) -> dict:
    g = dict(_DEFAULT_GEOMETRY)
    if spec:
        for k, v in spec.items():
            if k not in g:
                raise ValueError(f"unknown geometry override: {k}")
            g[k] = v
    return g


def _simulate_one(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr14: np.ndarray,
    close_ms: np.ndarray,
    instr: dict,
    i: int,
    d: int,
    g: dict,
    tp2_market: bool,
    max_hold_bars: int,
    include_funding: bool,
    fund_ts: np.ndarray | None,
    fund_rate: np.ndarray | None,
) -> dict | None:
    n = len(close)
    atr = float(atr14[i])
    close_i = float(close[i])
    if not (np.isfinite(atr) and np.isfinite(close_i)):
        return None
    sl_dist = max(g["sl_atr_mult"] * atr, g["sl_floor_pct"] * close_i)
    if not (sl_dist > 0) or i + 1 >= n:
        return None

    px_limit = round_price(close_i - d * g["entry_offset_atr"] * atr, instr)
    fill_j = None
    for j in range(i + 1, min(i + 1 + int(g["max_pending_bars"]), n)):
        if (d == 1 and low[j] <= px_limit) or (d == -1 and high[j] >= px_limit):
            fill_j = j
            break
    if fill_j is None:
        return None

    entry_px = px_limit
    entry_close_ms = int(close_ms[fill_j])
    sl = round_price(entry_px - d * sl_dist, instr)
    tp1 = round_price(entry_px + d * g["tp1_r"] * sl_dist, instr)
    tp2 = round_price(entry_px + d * g["tp2_r"] * sl_dist, instr)
    tp1_frac = float(g["tp1_fraction"])
    tp2_frac = 1.0 - tp1_frac
    maker_rate = float(g["maker_fee_rate"])
    taker_rate = float(g["taker_fee_rate"])
    slip = float(g["taker_slippage_bps"]) / 1e4

    def leg(trigger: float, qty: float, is_maker: bool, bar_i: int | None = None) -> tuple[float, float]:
        if is_maker:
            px = trigger
            fee = px * qty * maker_rate
        else:
            px = trigger * (1.0 - d * slip)
            if bar_i is not None:
                # conservative gap fill (mirrors SMCBacktester.close_leg):
                # a market exit that gaps beyond the trigger fills at the open.
                o = float(open_[bar_i])
                if d == 1 and o < trigger:
                    px = o * (1.0 - slip)
                elif d == -1 and o > trigger:
                    px = o * (1.0 + slip)
            fee = px * qty * taker_rate
        return (px - entry_px) * d * qty, fee

    entry_fee = entry_px * maker_rate  # per 1 unit
    gross_total = 0.0
    exit_fees = 0.0
    tp1_filled = False
    armed = False
    done = False
    exit_bar = None
    max_k = min(fill_j + max_hold_bars, n) if max_hold_bars > 0 else n

    for k in range(fill_j + 1, max_k):
        h = float(high[k])
        l = float(low[k])
        hit_sl = (l <= sl) if d == 1 else (h >= sl)
        hit_tp1 = (h >= tp1) if d == 1 else (l <= tp1)
        hit_tp2 = (h >= tp2) if d == 1 else (l <= tp2)
        if not tp1_filled:
            if hit_sl and (hit_tp1 or hit_tp2):
                # conservative intrabar: the stop wins the bar.
                gr, fe = leg(sl, 1.0, False, k)
                gross_total += gr; exit_fees += fe
                exit_bar = k; done = True; break
            if hit_tp1:
                gr, fe = leg(tp1, tp1_frac, True)
                gross_total += gr; exit_fees += fe
                tp1_filled = True
                if hit_tp2:
                    gr, fe = leg(tp2, tp2_frac, not tp2_market)
                    gross_total += gr; exit_fees += fe
                    exit_bar = k; done = True; break
                armed = (h > tp1) if d == 1 else (l < tp1)
                continue
            if hit_sl:
                gr, fe = leg(sl, 1.0, False, k)
                gross_total += gr; exit_fees += fe
                exit_bar = k; done = True; break
        else:
            fb = armed and ((l <= tp1) if d == 1 else (h >= tp1))
            if hit_sl and (hit_tp2 or fb):
                gr, fe = leg(sl, tp2_frac, False, k)
                gross_total += gr; exit_fees += fe
                exit_bar = k; done = True; break
            if hit_tp2:
                gr, fe = leg(tp2, tp2_frac, not tp2_market)
                gross_total += gr; exit_fees += fe
                exit_bar = k; done = True; break
            if fb:
                gr, fe = leg(tp1, tp2_frac, False)
                gross_total += gr; exit_fees += fe
                exit_bar = k; done = True; break
            if hit_sl:
                gr, fe = leg(sl, tp2_frac, False, k)
                gross_total += gr; exit_fees += fe
                exit_bar = k; done = True; break
            if (h > tp1) if d == 1 else (l < tp1):
                armed = True

    if not done:
        if max_hold_bars > 0:
            k = max_k - 1
            if k <= fill_j:
                return None
            rem_qty = 1.0 if not tp1_filled else tp2_frac
            px = float(close[k]) * (1.0 - d * slip)
            gross_total += (px - entry_px) * d * rem_qty
            exit_fees += px * rem_qty * taker_rate
            exit_bar = k
        else:
            return None  # unbounded and not closed by end of data -> invalid

    outcome_close_ms = int(close_ms[exit_bar])

    funding_cost = 0.0
    funding_complete = True
    if fund_ts is not None and len(fund_ts) > 0:
        i0 = int(np.searchsorted(fund_ts, entry_close_ms, side="right"))
        i1 = int(np.searchsorted(fund_ts, outcome_close_ms, side="right"))
        present = i1 - i0
        expected = max(0, (outcome_close_ms - entry_close_ms) // FUNDING_INTERVAL_MS)
        funding_complete = present >= expected
        if include_funding and present > 0:
            rate_sum = float(fund_rate[i0:i1].sum())
            funding_cost = (1.0 if d == 1 else -1.0) * entry_px * rate_sum
    else:
        funding_complete = False

    net_total = gross_total - entry_fee - exit_fees - funding_cost
    net_r = net_total / sl_dist
    return {
        "net_r": float(net_r),
        "win": bool(net_r > 0),
        "entry_close_ms": entry_close_ms,
        "outcome_close_ms": outcome_close_ms,
        "funding_complete": bool(funding_complete),
        "funding_cost": float(funding_cost),
    }


def _funding_events(
    panel: FeaturePanel,
    symbol: str,
    close_ms: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Raw funding settlement series (ts_event, rate) for one symbol.

    Prefers the exact event series carried by ``panel.manifest``; falls back to
    reconstructing settlements from the panel's as-of funding rate (a settlement
    is detected whenever the as-of rate or availability changes).
    """
    events = panel.manifest.get("funding_events") or {}
    ev = events.get(symbol)
    if ev is not None and len(ev.get("ts_event", ())):
        ts = np.asarray(ev["ts_event"], dtype=np.int64)
        rate = np.asarray(ev["funding_rate"], dtype=np.float64)
        order = np.argsort(ts, kind="stable")
        return ts[order], rate[order]

    si = panel.symbols.index(symbol) if symbol in panel.symbols else None
    if si is None:
        return None, None
    fr = np.asarray(panel.funding_rate[:, si], dtype=np.float64)
    av = np.asarray(panel.funding_available[:, si], dtype=bool)
    if not av.any():
        return None, None
    changed = np.zeros(len(fr), dtype=bool)
    prev_r = 0.0
    prev_a = False
    for t in range(len(fr)):
        if av[t] and (t == 0 or not prev_a or fr[t] != prev_r):
            changed[t] = True
        prev_r = fr[t]
        prev_a = bool(av[t])
    idx = np.flatnonzero(changed)
    if idx.size == 0:
        return None, None
    return close_ms[idx], fr[idx]


def build_trade_labels(
    panel: FeaturePanel,
    spec: dict | None = None,
    tp2_fill_mode: str = "market",
    include_funding: bool = True,
    max_hold_bars: int = 0,
) -> LabelSet:
    """Build per-bar, per-direction triple-barrier labels for a feature panel."""
    if tp2_fill_mode not in ("market", "limit"):
        raise ValueError("tp2_fill_mode must be 'market' or 'limit'")
    if max_hold_bars < 0:
        raise ValueError("max_hold_bars must be >= 0")

    symbols = tuple(panel.symbols)
    close_ms = np.asarray(panel.close_ms, dtype=np.int64)
    T = len(close_ms)
    S = len(symbols)
    g = _resolve_geometry(spec)
    tp2_market = tp2_fill_mode == "market"

    net_r = np.zeros((T, S, 2), dtype=np.float32)
    win = np.zeros((T, S, 2), dtype=bool)
    entry_cms = np.zeros((T, S, 2), dtype=np.int64)
    outcome_cms = np.zeros((T, S, 2), dtype=np.int64)
    valid = np.zeros((T, S, 2), dtype=bool)
    funding_complete = np.zeros((T, S, 2), dtype=bool)
    funding_cost = np.zeros((T, S, 2), dtype=np.float64)

    panel_valid = np.asarray(panel.valid, dtype=bool)
    for si, s in enumerate(symbols):
        instr = INSTRUMENT_SPECS.get(s, _DEFAULT_INSTRUMENT)
        open_ = panel.open[:, si]
        high = panel.high[:, si]
        low = panel.low[:, si]
        atr14 = panel.atr14[:, si]
        close = panel.close[:, si]
        fund_ts, fund_rate = _funding_events(panel, s, close_ms)
        for di, d in enumerate((1, -1)):
            for i in range(T):
                if not panel_valid[i]:
                    continue
                out = _simulate_one(
                    open_, high, low, close, atr14, close_ms, instr, i, d, g,
                    tp2_market, max_hold_bars, include_funding, fund_ts, fund_rate,
                )
                if out is None:
                    continue
                valid[i, si, di] = True
                net_r[i, si, di] = out["net_r"]
                # win is derived from the stored float32 net_r so that the
                # invariant win == (net_r > 0) always holds for consumers.
                win[i, si, di] = net_r[i, si, di] > 0
                entry_cms[i, si, di] = out["entry_close_ms"]
                outcome_cms[i, si, di] = out["outcome_close_ms"]
                funding_complete[i, si, di] = out["funding_complete"]
                funding_cost[i, si, di] = out["funding_cost"]

    frequency = _label_frequency(valid, entry_cms, outcome_cms, symbols)

    manifest = {
        "schema_version": LABEL_SCHEMA_VERSION,
        "tp2_fill_mode": tp2_fill_mode,
        "include_funding": bool(include_funding),
        "max_hold_bars": int(max_hold_bars),
        "symbols": list(symbols),
        "n_bars": int(T),
        "n_valid": int(valid.sum()),
        "geometry": g,
        "panel_feature_schema_hash": panel.feature_schema_hash,
        "panel_dataset_sha256": panel.dataset_sha256,
    }

    return LabelSet(
        symbols=symbols,
        close_ms=close_ms,
        net_r=net_r,
        win=win,
        entry_close_ms=entry_cms,
        outcome_close_ms=outcome_cms,
        frequency=frequency,
        valid=valid,
        funding_complete=funding_complete,
        funding_cost=funding_cost,
        manifest=manifest,
        schema_version=LABEL_SCHEMA_VERSION,
    )


def _label_frequency(
    valid: np.ndarray,
    entry_cms: np.ndarray,
    outcome_cms: np.ndarray,
    symbols: tuple[str, ...],
) -> np.ndarray:
    """Uniqueness = 1 / concurrency over overlapping [entry, outcome] intervals.

    Computed per symbol over both directions jointly, mirroring
    ``autoresearch.port_strategy._build_dataset``.
    """
    T, S, D = valid.shape
    frequency = np.zeros((T, S, D), dtype=np.float32)
    for si in range(S):
        entries: list[tuple[int, int, int, int]] = []
        for di in range(D):
            for t in np.flatnonzero(valid[:, si, di]):
                entries.append((int(entry_cms[t, si, di]), int(outcome_cms[t, si, di]), int(t), di))
        entries.sort(key=lambda x: (x[0], x[1]))
        heap: list[int] = []
        for e0, e1, t, di in entries:
            while heap and heap[0] <= e0:
                heapq.heappop(heap)
            heapq.heappush(heap, e1)
            frequency[t, si, di] = 1.0 / max(1, len(heap))
    return frequency
