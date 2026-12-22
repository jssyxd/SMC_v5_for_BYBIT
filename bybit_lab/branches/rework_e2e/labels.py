"""Label definitions for the reworked E2E model (never mixed silently).

Label A (forward-return sign, primary):
    y_A(t) = sign(close[t+H] - close[t]), H = 4 bars (1 hour).
    Outcome/maturity time: close_ms[t] + H*BAR_MS == close_ms[t+H].
    Used for the primary directional model P(up).

Label B (simulator outcome, alignment / ablation only):
    For each signal bar t and direction d in {+1,-1}, simulate the frozen
    geometry round exactly as the portfolio runner does:
      - limit entry at round_price(close[t] - d*0.20*ATR[t]), valid on bars
        t+1..t+3;
      - SL = max(1.5*ATR, 0.5%*close), TP1 = 1.5R (30%), TP2 = 2.0R (70%),
        policy A fallback, conservative intrabar, taker gap fills;
      - exits begin on the bar after the fill bar (same as MLBacktester).
    y_B = 1 iff the closed round net PnL after Bybit fees > 0.
    Maturity time = close_ms of the exit bar (NaN if unresolved within
    MAX_HOLD_BARS or pending order never fills).
"""
from __future__ import annotations

import numpy as np

from smc import specs
from smc.params import StrategyParams

BAR_MS = specs.BAR_MS
LABEL_H = 4
MAX_HOLD_BARS = 96

LABEL_A_NAME = "A_forward_return_sign"
LABEL_B_NAME = "B_simulator_outcome"

OUTCOME_NAMES = {0: "UNRESOLVED", 1: "STOP_LOSS", 2: "TP2", 3: "TP1_FALLBACK"}
OUTCOME_CODES = {v: k for k, v in OUTCOME_NAMES.items()}


def _round_price_vec(px: np.ndarray, spec: dict) -> np.ndarray:
    inc = float(spec["price_increment"])
    prec = int(spec["price_precision"])
    return np.round(np.round(px / inc) * inc, prec)


def _simulate_direction(frame, symbol: str, direction: int, params: StrategyParams,
                        max_hold_bars: int = MAX_HOLD_BARS) -> dict:
    spec = specs.INSTRUMENT_SPECS[symbol]
    o = frame["open"].to_numpy(dtype=float)
    h = frame["high"].to_numpy(dtype=float)
    l = frame["low"].to_numpy(dtype=float)
    c = frame["close"].to_numpy(dtype=float)
    atr = frame["atr14"].to_numpy(dtype=float)
    close_ms = frame["close_ms"].to_numpy(dtype=np.int64)
    n = len(c)
    d = int(direction)

    valid_sig = (np.isfinite(atr) & (atr > 0) & np.isfinite(c)
                 & np.isfinite(o) & np.isfinite(h) & np.isfinite(l))
    sl_dist = np.maximum(atr * params.sl_atr_mult, c * params.sl_floor_pct)
    entry = _round_price_vec(c - d * params.entry_offset_atr * atr, spec)
    sl = _round_price_vec(entry - d * sl_dist, spec)
    tp1 = _round_price_vec(entry + d * params.tp1_r * sl_dist, spec)
    tp2 = _round_price_vec(entry + d * params.tp2_r * sl_dist, spec)

    idx = np.arange(n, dtype=np.int64)
    f_idx = np.full(n, -1, dtype=np.int64)
    for k in range(1, int(params.max_pending_bars) + 1):
        j = idx + k
        ok = valid_sig & (j < n) & (f_idx < 0)
        jc = np.clip(j, 0, max(n - 1, 0))
        hit = (l[jc] <= entry) if d == 1 else (h[jc] >= entry)
        m = ok & hit
        f_idx[m] = j[m]

    active = f_idx >= 0
    stage = np.zeros(n, dtype=np.int8)       # 0 pre_tp1, 1 post_tp1, 2 done
    qty = np.where(active, 1.0, 0.0)
    gross = np.zeros(n, dtype=float)
    fees = np.where(active, entry * params.maker_fee_rate, 0.0)
    armed = np.zeros(n, dtype=bool)
    outcome = np.zeros(n, dtype=np.int8)
    exit_bar = np.full(n, -1, dtype=np.int64)

    maker_rate = params.maker_fee_rate
    taker_rate = params.taker_fee_rate
    q1 = float(params.tp1_fraction)

    def finalize(mask: np.ndarray, fill_px: np.ndarray, maker: bool,
                 code: int, bar_arr: np.ndarray) -> None:
        if not mask.any():
            return
        rem = qty[mask]
        gross[mask] += (fill_px[mask] - entry[mask]) * d * rem
        fees[mask] += fill_px[mask] * (maker_rate if maker else taker_rate) * rem
        qty[mask] = 0.0
        stage[mask] = 2
        outcome[mask] = code
        exit_bar[mask] = bar_arr[mask]

    def sl_fill(o_b: np.ndarray) -> np.ndarray:
        trig = sl
        slip = params.taker_slippage_bps / 1e4
        base = trig * (1.0 - d * slip)
        if d == 1:
            return np.where(o_b < trig, o_b * (1.0 - slip), base)
        return np.where(o_b > trig, o_b * (1.0 + slip), base)

    if n == 0 or not active.any():
        return _pack_result(close_ms, active, np.zeros(n, dtype=bool), outcome,
                            exit_bar, f_idx)

    for k in range(1, max_hold_bars + 1):
        bar = f_idx + k
        live = active & (stage < 2) & (bar < n) & (bar >= 0)
        if not live.any():
            break
        bi = np.clip(bar, 0, n - 1)
        o_b = o[bi]
        h_b = h[bi]
        l_b = l[bi]

        is_pre = live & (stage == 0)   # snapshot BEFORE mutations this bar
        is_post = live & (stage == 1)

        if d == 1:
            sl_hit = l_b <= sl
            tp1_hit = h_b >= tp1
            tp2_hit = h_b >= tp2
            fb_hit = l_b <= tp1
            armed_cond = h_b > tp1
        else:
            sl_hit = h_b >= sl
            tp1_hit = l_b <= tp1
            tp2_hit = l_b <= tp2
            fb_hit = h_b >= tp1
            armed_cond = l_b < tp1

        # ---- pre TP1 (conservative: SL wins when SL + any TP touch same bar) ----
        m_sl_first_pre = is_pre & sl_hit & (tp1_hit | tp2_hit)
        finalize(m_sl_first_pre, sl_fill(o_b), False, 1, bar)

        m_tp1 = is_pre & ~m_sl_first_pre & tp1_hit
        if m_tp1.any():
            gross[m_tp1] += (tp1[m_tp1] - entry[m_tp1]) * d * q1
            fees[m_tp1] += tp1[m_tp1] * maker_rate * q1
            qty[m_tp1] = qty[m_tp1] - q1
            stage[m_tp1] = 1
            m_tp1_tp2 = m_tp1 & tp2_hit
            finalize(m_tp1_tp2, tp2, True, 2, bar)
            m_tp1_only = m_tp1 & ~tp2_hit
            armed[m_tp1_only] = armed_cond[m_tp1_only]

        m_sl_plain_pre = is_pre & ~m_sl_first_pre & ~tp1_hit & sl_hit
        finalize(m_sl_plain_pre, sl_fill(o_b), False, 1, bar)

        # ---- post TP1 (policy A fallback) ----
        m_sl_first_post = is_post & armed & sl_hit & (tp2_hit | fb_hit)
        finalize(m_sl_first_post, sl_fill(o_b), False, 1, bar)

        m_tp2_post = is_post & ~m_sl_first_post & tp2_hit
        finalize(m_tp2_post, tp2, True, 2, bar)

        m_fb_post = is_post & ~m_sl_first_post & ~tp2_hit & fb_hit & armed
        finalize(m_fb_post, tp1, False, 3, bar)

        m_sl_post = (is_post & ~m_sl_first_post & ~tp2_hit
                     & ~(fb_hit & armed) & sl_hit)
        finalize(m_sl_post, sl_fill(o_b), False, 1, bar)

    win = active & (stage == 2) & ((gross - fees) > 0)
    return _pack_result(close_ms, active, win, outcome, exit_bar, f_idx)


def _pack_result(close_ms: np.ndarray, filled: np.ndarray, win: np.ndarray,
                 outcome: np.ndarray, exit_bar: np.ndarray, fill_bar: np.ndarray) -> dict:
    n = len(close_ms)
    maturity = np.full(n, np.nan, dtype=float)
    resolved = filled & (exit_bar >= 0)
    maturity[resolved] = close_ms[exit_bar[resolved]].astype(float)
    return {
        "filled": filled, "win": win, "outcome_code": outcome,
        "exit_bar": exit_bar, "fill_bar": fill_bar, "maturity_close_ms": maturity,
        "resolved": resolved,
    }


def compute_label_b(frame, symbol: str, params: StrategyParams,
                    max_hold_bars: int = MAX_HOLD_BARS) -> dict:
    """Return Label B outcome arrays for long (+1) and short (-1)."""
    long = _simulate_direction(frame, symbol, +1, params, max_hold_bars=max_hold_bars)
    short = _simulate_direction(frame, symbol, -1, params, max_hold_bars=max_hold_bars)
    return {"long": long, "short": short}


def maturity_stats(label_close_ms: np.ndarray, cutoff_ms: int) -> dict:
    """Probe: every ingested label must satisfy label_close_ms <= cutoff_ms."""
    arr = np.asarray(label_close_ms, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return {"n_checked": 0, "failures": 0, "max_lead_bars": 0.0}
    lead_bars = (arr[finite] - float(cutoff_ms)) / BAR_MS
    n_fail = int((arr[finite] > float(cutoff_ms)).sum())
    return {
        "n_checked": int(finite.sum()),
        "failures": n_fail,
        "max_lead_bars": float(lead_bars.max()) if len(lead_bars) else 0.0,
    }
