"""Incremental causal SMC feature state (mirrors SMC_v4 backtest/smc_core.py)."""
from __future__ import annotations

from collections import deque

import numpy as np


class IncrementalSMC:
    def __init__(self, pullback_mult: float = 0.5, atr_fast: int = 14, atr_slow: int = 50,
                 ema_fast: int = 20, ema_slow: int = 50, vol_sma: int = 20, ema_trend: int = 96):
        self.pullback_mult = pullback_mult
        self.atr_fast = atr_fast
        self.atr_slow = atr_slow
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.vol_sma = vol_sma
        self.ema_trend = ema_trend
        maxlen = max(atr_slow, ema_slow, vol_sma, ema_trend) + 25
        self.opens = deque(maxlen=maxlen)
        self.highs = deque(maxlen=maxlen)
        self.lows = deque(maxlen=maxlen)
        self.closes = deque(maxlen=maxlen)
        self.volumes = deque(maxlen=maxlen)
        self.bars_seen = 0
        self._ema_fast = None
        self._ema_slow = None
        self._ema_trend = None
        self._atr_fast = None
        self._atr_slow = None

    @property
    def ready(self) -> bool:
        return self.bars_seen >= max(self.atr_slow, self.ema_slow, self.vol_sma) + 5

    def update(self, o: float, h: float, l: float, c: float, v: float) -> None:
        prev_c = self.closes[-1] if self.closes else None
        self.opens.append(o); self.highs.append(h); self.lows.append(l)
        self.closes.append(c); self.volumes.append(v)
        self.bars_seen += 1
        af = 2.0 / (self.ema_fast + 1.0)
        as_ = 2.0 / (self.ema_slow + 1.0)
        at = 2.0 / (self.ema_trend + 1.0)
        if self._ema_fast is None:
            self._ema_fast = c; self._ema_slow = c; self._ema_trend = c
        else:
            self._ema_fast = af * c + (1 - af) * self._ema_fast
            self._ema_slow = as_ * c + (1 - as_) * self._ema_slow
            self._ema_trend = at * c + (1 - at) * self._ema_trend
        if prev_c is not None:
            tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
            a_f = 1.0 / self.atr_fast
            a_s = 1.0 / self.atr_slow
            if self._atr_fast is None:
                self._atr_fast = tr; self._atr_slow = tr
            else:
                self._atr_fast = a_f * tr + (1 - a_f) * self._atr_fast
                self._atr_slow = a_s * tr + (1 - a_s) * self._atr_slow

    def compute(self) -> dict:
        c = self.closes[-1]; h = self.highs[-1]; l = self.lows[-1]; v = self.volumes[-1]
        o = self.opens[-1]
        atr_f = self._atr_fast if self._atr_fast is not None else c * 0.005
        atr_s = self._atr_slow if self._atr_slow is not None else atr_f
        ema_f = self._ema_fast if self._ema_fast is not None else c
        ema_s = self._ema_slow if self._ema_slow is not None else c
        ema_t = self._ema_trend if self._ema_trend is not None else c
        win = list(self.volumes)[-self.vol_sma:]
        vol_avg = sum(win) / len(win) if win else v
        vol_ratio = v / (vol_avg + 1e-9)
        body = abs(c - o)
        rng = max(h - l, 1e-9)
        clv = ((c - l) - (h - c)) / rng
        is_bull = c > o
        is_bear = c < o
        atr_ratio = atr_f / (atr_s + 1e-9)
        sl = 0.0; ss = 0.0
        if c > ema_f > ema_s and c > ema_t:
            sl += 30.0
        elif c < ema_f < ema_s and c < ema_t:
            ss += 30.0
        if vol_ratio > 1.30:
            if is_bull and body > 0.30 * rng:
                sl += 25.0
            elif is_bear and body > 0.30 * rng:
                ss += 25.0
        if clv > 0.35:
            sl += 15.0
        elif clv < -0.35:
            ss += 15.0
        if 0.45 <= atr_ratio <= 2.00:
            sl += 15.0; ss += 15.0
        if is_bull and abs(l - ema_f) / (atr_f + 1e-9) < self.pullback_mult:
            sl += 15.0
        elif is_bear and abs(h - ema_f) / (atr_f + 1e-9) < self.pullback_mult:
            ss += 15.0
        bull_ev = sl / 10.0; bear_ev = ss / 10.0
        S = (bull_ev + 1.0) + (bear_ev + 1.0) + 2.0
        tot = bull_ev + bear_ev
        return {
            "open": o, "high": h, "low": l, "close": c, "volume": v,
            "atr": atr_f, "atr_slow": atr_s, "atr_ratio": atr_ratio,
            "ema_fast": ema_f, "ema_slow": ema_s, "ema_trend": ema_t,
            "vol_ratio": vol_ratio, "clv": clv,
            "score_long": sl, "score_short": ss,
            "u": 3.0 / S, "b_bull": bull_ev / S, "b_bear": bear_ev / S,
            "C": (2.0 * min(bull_ev, bear_ev) / tot) if tot > 1e-6 else 0.0,
        }
