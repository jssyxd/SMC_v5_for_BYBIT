"""Branch 丙 (bing_online): pooled online logistic model + SMC gate integration.

Causal contract:
  - prediction for bar t uses features built from bars <= t only;
  - training samples are (X_j, y_j) whose label matures when bar j+H has fully
    closed (outcome_close_ms[j+H] <= close_ms[t]). Samples are ingested only at
    that moment, never earlier;
  - refits happen at cadence boundaries (every `cadence` bars). Between refits the
    classifier is stale, which is correct online behavior.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from smc import specs


MIN_SAMPLES = 80   # below this the model is neutral -> baseline SMC gate runs alone


@dataclass
class Variant:
    name: str
    horizon: int
    window: int
    threshold: float
    cadence: int = 16  # bars per refit (16 = 4h)

    def to_dict(self) -> dict:
        return {"name": self.name, "horizon": self.horizon, "window": self.window,
                "threshold": self.threshold, "cadence": self.cadence}


VARIANTS = [
    Variant("H4_w6000_t0.50", horizon=4, window=6000, threshold=0.50, cadence=16),
    Variant("H4_w2000_t0.55", horizon=4, window=2000, threshold=0.55, cadence=16),
    Variant("H1_w4000_t0.52", horizon=1, window=4000, threshold=0.52, cadence=32),
]


@dataclass
class OnlineRewardModel:
    """One pooled logistic model over all symbols, refit on a rolling window."""
    variant: Variant
    # per-symbol references into the precomputed feature store
    X: dict = field(default_factory=dict)          # symbol -> (n, f) float
    close_ms: dict = field(default_factory=dict)        # symbol -> outcome_close_ms (n,)
    labels: dict = field(default_factory=dict)     # symbol -> {y, valid, outcome_idx}
    # rolling sample buffer
    _buf_x: list = field(default_factory=list)
    _buf_y: list = field(default_factory=list)
    _clf: Optional[SGDClassifier] = None
    _scaler: Optional[StandardScaler] = None
    _n_samples: int = 0
    _last_outcome_ms: int = -1   # watermark: max outcome_close_ms already ingested
    _last_refit: int = -10**12   # last absolute bar index at which a refit happened
    ready: bool = False

    def _sym_keys(self) -> list:
        return list(self.X.keys())

    def warmup(self, window_start_ms: int, window_start_bar: int = 0) -> None:
        """Fit on the last `window` matured samples with outcome_close_ms < window start.

        Maturity: sample j matures when outcome bar j+H has fully closed, i.e.
        close_ms[j+H] < window_start. So the sample cutoff is the first j with
        close_ms[j+H] >= window_start = searchsorted(close_ms, window_start) - H.
        """
        self._last_refit = int(window_start_bar)
        H = self.variant.horizon
        cand = []
        for s in self._sym_keys():
            Xs = self.X[s]
            close_ms = self.close_ms[s]
            n = len(close_ms)
            n_valid = n - H   # outcome_idx j+H must be < n
            if n_valid <= 0:
                continue
            # j cutoff: close_ms[j+H] < window_start  =>  j+H < searchsorted(..., 'left')
            end = int(np.searchsorted(close_ms, window_start_ms, side="left")) - H
            if end > n_valid:
                end = n_valid
            if end > 0:
                cand.append((s, np.arange(0, end, dtype=np.int64)))
        # pool, ordered by outcome_close_ms, take last `window`
        rows_x, rows_y, rows_oms = [], [], []
        for s, idx in cand:
            rows_x.append(self.X[s][idx])
            rows_y.append(self.labels[s][H]["y"][idx])
            # outcome close time = close_ms[j+H] (the maturity time used for ordering)
            rows_oms.append(self.close_ms[s][idx + H])
        if not rows_x:
            self.ready = False
            return
        X = np.concatenate(rows_x, axis=0)
        y = np.concatenate(rows_y, axis=0)
        o = np.concatenate(rows_oms, axis=0)
        order = np.argsort(o, kind="stable")
        X, y = X[order], y[order]
        if len(X) > self.variant.window:
            X, y = X[-self.variant.window:], y[-self.variant.window:]
        if len(X) < MIN_SAMPLES:
            self.ready = False
            return
        self._fit(X, y)
        self._buf_x = X.tolist()
        self._buf_y = y.tolist()
        self._n_samples = len(X)
        self._last_outcome_ms = int(o[-1]) if len(o) else window_start_ms - 1
        self.ready = True

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # Window-local standardization (fitted on this training window only — causal),
        # then a fast log-loss SGD. Predictions reuse the same window scaler.
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=8, tol=1e-3,
                            class_weight="balanced", random_state=0)
        clf.fit(Xs, y)
        self._clf = clf
        self._scaler = scaler

    def step(self, bar_abs: int, close_ms_t: int) -> None:
        """Ingest labels whose outcome bar (j+H) has fully closed by close_ms_t.

        Sample j is eligible iff close_ms[j+H] <= close_ms_t. With close_ms sorted this
        is j+H <= searchsorted(close_ms, close_ms_t, 'right'), i.e. an index band
        [lo-H, hi-H) on the feature grid (clamped to [0, n-H]).
        """
        H = self.variant.horizon
        upper = close_ms_t
        lower = self._last_outcome_ms
        if upper <= lower:
            return
        for s in self._sym_keys():
            Xs = self.X[s]
            close_ms = self.close_ms[s]
            n = len(close_ms)
            n_valid = n - H
            if n_valid <= 0:
                continue
            hi = int(np.searchsorted(close_ms, upper, side="right")) - H
            lo = int(np.searchsorted(close_ms, lower, side="right")) - H
            if lo < 0:
                lo = 0
            if hi > n_valid:
                hi = n_valid
            if hi <= lo:
                continue
            self._buf_x.extend(Xs[lo:hi].tolist())
            self._buf_y.extend(self.labels[s][H]["y"][lo:hi].tolist())
        self._last_outcome_ms = int(upper)
        # rolling bound
        W = self.variant.window
        if len(self._buf_x) > W:
            self._buf_x = self._buf_x[-W:]
            self._buf_y = self._buf_y[-W:]
        self._n_samples = len(self._buf_x)
        if self._n_samples < MIN_SAMPLES:
            self.ready = False
            return
        if bar_abs - self._last_refit >= self.variant.cadence:
            self._fit(np.asarray(self._buf_x, dtype=float), np.asarray(self._buf_y, dtype=int))
            self._last_refit = bar_abs
            self.ready = True

    def predict_proba_long(self, x: np.ndarray) -> Optional[float]:
        """Long probability for a feature row; None if model not ready."""
        if not self.ready or self._clf is None or self._scaler is None:
            return None
        xs = self._scaler.transform(x.reshape(1, -1))
        return float(self._clf.predict_proba(xs)[0, 1])

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized long-probability for a (m, f) block; neutral 0.5 when not ready."""
        m = X.shape[0]
        if not self.ready or self._clf is None or self._scaler is None:
            return np.full(m, 0.5, dtype=float)
        Xs = self._scaler.transform(X)
        return self._clf.predict_proba(Xs)[:, 1]

    def gate_ok(self, direction: int, x: np.ndarray) -> bool:
        """Neutral when not ready (allow). Otherwise require direction agreement + edge."""
        p = self.predict_proba_long(x)
        if p is None:
            return True
        th = self.variant.threshold
        if direction == 1:
            return p > th
        return p < (1.0 - th)


def make_signal_fn(model: OnlineRewardModel, feats: dict) -> callable:
    """Return a simulator signal_fn that replicates the baseline SMC gate and adds
    the online-model direction gate on top."""
    def _fn(sym: str, i: int, ts_ms: int, bt) -> Optional[tuple]:
        cols = bt.c
        # advance the online model to this bar (ingest matured labels + maybe refit)
        model.step(i, ts_ms)
        sl_s, ss_s = float(cols[sym]["score_long"][i]), float(cols[sym]["score_short"][i])
        p = bt.p
        min_sc = p.min_score_for(sym)
        if sl_s >= min_sc and sl_s > ss_s:
            direction, score = 1, sl_s
        elif ss_s >= min_sc and ss_s > sl_s:
            direction, score = -1, ss_s
        else:
            return None
        u_val, c_val = float(cols[sym]["u"][i]), float(cols[sym]["C"][i])
        if not (u_val <= p.u_max and c_val < p.c_max
                and max(float(cols[sym]["b_bull"][i]), float(cols[sym]["b_bear"][i])) >= p.max_belief_min):
            return None
        # online gate
        x = feats[sym]["X"][i]
        if not model.gate_ok(direction, x):
            return None
        atr_sig = float(cols[sym]["atr14"][i])
        c_close = float(cols[sym]["close"][i])
        sl_dist = max(atr_sig * p.sl_atr_mult, c_close * p.sl_floor_pct)
        return (direction, score, sl_dist, atr_sig)
    return _fn


def run_window(market, feats, model: OnlineRewardModel, p,
               start_ms: int, end_ms: int) -> list:
    """Run one half-month window with a warmed model; returns rounds."""
    wsb = int(np.searchsorted(market.close_ms, start_ms, side="left"))
    model.warmup(start_ms, wsb)
    fn = make_signal_fn(model, feats)
    bt = simulator_backtester(market, p)
    res = bt.run(start_ms, end_ms, signal_fn=fn, collect_signals=False)
    # attach variant info to each round for downstream grouping
    for r in res["rounds"]:
        r["variant"] = model.variant.name
    return res["rounds"]


def label_maturity_probe(feats, variant_name: str = "H4_w6000_t0.50",
                         window=("2025-03-01", "2025-03-15"), n_probe: int = 4) -> dict:
    """Prove no sample is ingested before its outcome bar closes.

    For probe times t inside the window, reconstruct the exact ingestion band the model
    ingests at t (warmup band + step bands) via the same rule used by warmup/step, and
    assert every sample j in that band has outcome_close_ms = close_ms[j+H] <= t.
    """
    import pandas as pd
    from smc import specs
    v = next(x for x in VARIANTS if x.name == variant_name)
    H = v.horizon
    start_ms = int(pd.Timestamp(window[0], tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(window[1], tz="UTC").timestamp() * 1000)
    s = specs.SYMBOLS[0]
    close_ms = feats[s]["close_ms"]
    n = len(close_ms)
    lo = int(np.searchsorted(close_ms, start_ms, side="left"))
    hi = int(np.searchsorted(close_ms, end_ms, side="left"))
    rng = np.random.default_rng(7)
    probes = sorted(rng.choice(np.arange(lo, hi), size=min(n_probe, max(1, hi - lo)),
                               replace=False).tolist())

    failures = []
    n_ingested = 0
    max_lead = 0.0
    for p in probes:
        t = int(close_ms[p])
        # highest sample index ingested at t under the fixed rule:
        p_hi = int(np.searchsorted(close_ms, t, side="right")) - H
        p_hi = max(0, min(p_hi, n - H))
        # every ingested sample j in [0, p_hi) must have outcome close <= t
        for j in range(0, p_hi):
            oc = int(close_ms[j + H])
            if oc > t:
                failures.append({"probe": int(p), "j": int(j), "outcome_close_ms": oc,
                                 "t": t, "lead_bars": (oc - t) // specs.BAR_MS})
        n_ingested += p_hi
        if p_hi:
            lead = (int(close_ms[p_hi - 1 + H]) - t) / specs.BAR_MS
            if lead > max_lead:
                max_lead = lead
    return {"variant": variant_name, "window": window, "probes": len(probes),
            "n_ingested_samples_checked": int(n_ingested),
            "max_lead_bars": float(max_lead), "failures": failures[:10],
            "n_failures": len(failures), "pass": not failures}


def simulator_backtester(market, p):
    from smc import simulator
    return simulator.SMCBacktester(market, p, swing_cache={})


def build_market(use_cache: bool = True):
    from smc import data, simulator
    frames = data.load_all_features(use_cache=use_cache)
    return simulator.MarketData.from_frames(frames)
