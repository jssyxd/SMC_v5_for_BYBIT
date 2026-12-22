"""Rework online model: causal label-maturity gate, recency weighting, 4-slice ensemble.

Causal contract (same as bing_online plus instrumentation):
  - predictions at bar close t only use bars <= t;
  - sample j is ingested only when its outcome bar has closed:
      outcome_close_ms[j] <= t (direction label: close_ms[j+H]; outcome label:
      touch-bar close <= j+H); never earlier;
  - warmup at a window boundary is purged by at least H bars: outcome_close_ms
    < window_start (strict), i.e. the sample's decision bar is <= start - H;
  - ingest_log, when provided, records (phase, decision_ts, outcome_close_ms)
    for every sample entering the training buffer in warmup and step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from smc import specs

warnings.filterwarnings("ignore", category=ConvergenceWarning)


MIN_SAMPLES = 80
BARS_PER_DAY = 96
# Deterministic stride cap for slice fits (matches the uniform 6000-sample window).
# The 24m slice still spans 24 months of history; it fits on an evenly strided
# subsample so runtime stays bounded. Uniform/decay fits are unaffected.
SLICE_FIT_CAP = 6000


@dataclass
class Variant:
    name: str
    horizon: int
    window: int
    threshold: float
    cadence: int = 16
    label_kind: str = "direction"      # direction | outcome
    weighting: str = "uniform"         # uniform | decay | slices
    decay_half_life_days: float = 30.0
    slice_days: tuple = (30, 60, 180, 720)
    slice_cadences: tuple = (16, 16, 96, 384)

    def slice_windows(self) -> tuple:
        # pooled samples across symbols (~96 bars/day/symbol)
        return tuple(int(d * BARS_PER_DAY * len(specs.SYMBOLS)) for d in self.slice_days)

    def max_window(self) -> int:
        if self.weighting == "slices":
            return max(self.slice_windows())
        return int(self.window)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "horizon": self.horizon, "window": self.window,
            "threshold": self.threshold, "cadence": self.cadence,
            "label_kind": self.label_kind, "weighting": self.weighting,
            "decay_half_life_days": self.decay_half_life_days,
            "slice_days": list(self.slice_days) if self.weighting == "slices" else None,
            "slice_cadences": list(self.slice_cadences) if self.weighting == "slices" else None,
            "slice_fit_cap": SLICE_FIT_CAP if self.weighting == "slices" else None,
        }


VARIANTS = [
    Variant("H4_w6000_t0.50", horizon=4, window=6000, threshold=0.50, cadence=16),
]


def make_variant(label_kind: str = "direction", weighting: str = "uniform",
                 name: Optional[str] = None, horizon: int = 4,
                 window: int = 6000, threshold: float = 0.50,
                 decay_half_life_days: float = 30.0) -> Variant:
    nm = name or f"H{horizon}_{label_kind}_{weighting}_w{window}_t{threshold:.2f}"
    return Variant(nm, horizon=horizon, window=window, threshold=threshold,
                   label_kind=label_kind, weighting=weighting,
                   decay_half_life_days=decay_half_life_days)


class OnlineRewardModel:
    """Pooled logistic model with causal maturity gating, optional recency weighting
    and an optional 4-window ensemble (1m/2m/6m/24m)."""

    def __init__(self, variant: Variant, X: dict, close_ms: dict, labels: dict,
                 purge_bars: int = 4, ingest_log: Optional[list] = None):
        self.variant = variant
        if purge_bars < variant.horizon:
            raise ValueError(f"purge_bars={purge_bars} < horizon H={variant.horizon}")
        self.X = X
        self.close_ms = close_ms
        self.labels = labels   # symbol -> label dict with order/sorted_outcome_ms/sorted_y
        self.purge_bars = int(purge_bars)
        self.ingest_log = ingest_log   # list of (phase, decision_ts, outcome_close_ms)

        n_feat = len(next(iter(X.values()))[0]) if X else 0
        self._n_feat = int(n_feat)
        self._buf_x = np.empty((0, self._n_feat), dtype=float)
        self._buf_y = np.empty(0, dtype=np.int64)
        self._buf_oms = np.empty(0, dtype=np.int64)
        self._last_outcome_ms = -1
        self._last_refit = -10**12
        self._ready = False

        self._clf = None
        self._scaler = None
        self._const = None

        k = len(variant.slice_windows()) if variant.weighting == "slices" else 1
        self._slice_models = [{"clf": None, "scaler": None, "const": None} for _ in range(k)]
        self._slice_last_refit = [-10**12] * k
        self._alpha = np.full(k, 1.0 / k, dtype=float)

    # ---- buffers / ingestion ------------------------------------------------
    def _record(self, phase: str, decision_ts: int, oms: np.ndarray) -> None:
        if self.ingest_log is None:
            return
        for oc in oms:
            self.ingest_log.append((phase, int(decision_ts), int(oc)))

    def _trim(self) -> None:
        W = self.variant.max_window()
        if len(self._buf_y) > W:
            self._buf_x = self._buf_x[-W:]
            self._buf_y = self._buf_y[-W:]
            self._buf_oms = self._buf_oms[-W:]

    def warmup(self, window_start_ms: int, window_start_bar: int = 0) -> None:
        """Train on matured, purged samples with outcome_close_ms < window_start."""
        self._last_refit = int(window_start_bar)
        H = self.variant.horizon
        extra = max(0, self.purge_bars - H) * specs.BAR_MS
        cutoff = int(window_start_ms) - extra

        max_w = self.variant.max_window()
        xs_parts, ys_parts, oms_parts = [], [], []
        gated_n = 0
        gated_max = -1
        for s in self.X.keys():
            lab = self.labels[s]
            so = lab["sorted_outcome_ms"]
            order = lab["order"]
            hi = int(np.searchsorted(so, cutoff, side="left"))  # outcome < cutoff
            if hi <= 0:
                continue
            gated_n += hi
            gated_max = max(gated_max, int(so[hi - 1]))
            lo = max(0, hi - max_w)
            idx = order[lo:hi]
            xs_parts.append(self.X[s][idx])
            ys_parts.append(lab["sorted_y"][lo:hi])
            oms_parts.append(so[lo:hi])
        self._warmup_gated_n = int(gated_n)
        self._warmup_gated_max_outcome_ms = int(gated_max)
        if not xs_parts:
            self._buf_x = np.empty((0, self._n_feat), dtype=float)
            self._buf_y = np.empty(0, dtype=np.int64)
            self._buf_oms = np.empty(0, dtype=np.int64)
            self._last_outcome_ms = -1
            self._ready = False
            return
        X = np.concatenate(xs_parts, axis=0)
        y = np.concatenate(ys_parts, axis=0)
        oms = np.concatenate(oms_parts, axis=0)
        order = np.argsort(oms, kind="stable")
        X, y, oms = X[order], y[order], oms[order]
        if len(y) > max_w:
            X, y, oms = X[-max_w:], y[-max_w:], oms[-max_w:]
        self._buf_x, self._buf_y, self._buf_oms = X, y, oms
        self._last_outcome_ms = int(gated_max)
        self._record("warmup", int(window_start_ms), oms)
        self._initial_fit(int(window_start_ms), int(window_start_bar))

    def _initial_fit(self, decision_ts: int, bar_abs: int) -> None:
        v = self.variant
        if v.weighting == "slices":
            wins = v.slice_windows()
            for k, W in enumerate(wins):
                self._slice_last_refit[k] = int(bar_abs)
                if len(self._buf_y) >= MIN_SAMPLES:
                    self._fit_slice(k, W, decision_ts, uniform=True)
            self._ready = any(m["clf"] is not None or m["const"] is not None
                              for m in self._slice_models)
            return
        if len(self._buf_y) < MIN_SAMPLES:
            self._ready = False
            return
        self._fit_single(v.window, decision_ts)
        self._ready = True

    def step(self, bar_abs: int, close_ms_t: int) -> None:
        """Ingest labels whose outcome closed in (last_watermark, close_ms_t]."""
        upper = int(close_ms_t)
        lower = int(self._last_outcome_ms)
        if upper <= lower:
            return
        xs_parts, ys_parts, oms_parts = [], [], []
        for s in self.X.keys():
            lab = self.labels[s]
            so = lab["sorted_outcome_ms"]
            lo = int(np.searchsorted(so, lower, side="right"))
            hi = int(np.searchsorted(so, upper, side="right"))
            if hi <= lo:
                continue
            idx = lab["order"][lo:hi]
            xs_parts.append(self.X[s][idx])
            ys_parts.append(lab["sorted_y"][lo:hi])
            oms_parts.append(so[lo:hi])
        if xs_parts:
            X = np.concatenate(xs_parts, axis=0)
            y = np.concatenate(ys_parts, axis=0)
            oms = np.concatenate(oms_parts, axis=0)
            order = np.argsort(oms, kind="stable")
            X, y, oms = X[order], y[order], oms[order]
            self._record("step", upper, oms)
            self._buf_x = np.concatenate([self._buf_x, X], axis=0)
            self._buf_y = np.concatenate([self._buf_y, y], axis=0)
            self._buf_oms = np.concatenate([self._buf_oms, oms], axis=0)
            self._trim()
        self._last_outcome_ms = upper
        self._n_samples = len(self._buf_y)
        v = self.variant
        if v.weighting == "slices":
            wins = v.slice_windows()
            for k, W in enumerate(wins):
                if len(self._buf_y) < MIN_SAMPLES:
                    continue
                if bar_abs - self._slice_last_refit[k] >= v.slice_cadences[k]:
                    self._fit_slice(k, W, upper, uniform=True)
                    self._slice_last_refit[k] = int(bar_abs)
            self._ready = any(m["clf"] is not None or m["const"] is not None
                              for m in self._slice_models)
            return
        if len(self._buf_y) < MIN_SAMPLES:
            self._ready = False
            return
        if bar_abs - self._last_refit >= v.cadence:
            self._fit_single(v.window, upper)
            self._last_refit = int(bar_abs)
            self._ready = True

    # ---- fitting -------------------------------------------------------------
    def _sample_weights(self, oms: np.ndarray, decision_ts: int, uniform: bool) -> Optional[np.ndarray]:
        if uniform or self.variant.weighting != "decay":
            return None
        hl_bars = max(1e-9, self.variant.decay_half_life_days * BARS_PER_DAY)
        age_bars = np.maximum(0.0, (float(decision_ts) - oms.astype(float)) / specs.BAR_MS)
        w = np.exp(-np.log(2.0) * age_bars / hl_bars)
        mean = float(w.mean())
        return w / mean if mean > 0 else None

    @staticmethod
    def _fit_estimator(X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray]) -> dict:
        classes = np.unique(y)
        if len(classes) < 2:
            const = float(y.mean()) if len(y) else 0.5
            return {"clf": None, "scaler": None, "const": const}
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=8, tol=1e-3,
                            class_weight="balanced", random_state=0)
        if sample_weight is not None:
            clf.fit(Xs, y, sample_weight=sample_weight)
        else:
            clf.fit(Xs, y)
        return {"clf": clf, "scaler": scaler, "const": None}

    def _fit_single(self, W: int, decision_ts: int) -> None:
        lo = max(0, len(self._buf_y) - int(W))
        X = self._buf_x[lo:]
        y = self._buf_y[lo:]
        oms = self._buf_oms[lo:]
        w = self._sample_weights(oms, decision_ts, uniform=(self.variant.weighting != "decay"))
        m = self._fit_estimator(X, y, w)
        self._clf, self._scaler, self._const = m["clf"], m["scaler"], m["const"]

    def _fit_slice(self, k: int, W: int, decision_ts: int, uniform: bool = True) -> None:
        lo = max(0, len(self._buf_y) - int(W))
        X = self._buf_x[lo:]
        y = self._buf_y[lo:]
        oms = self._buf_oms[lo:]
        if len(y) > SLICE_FIT_CAP:
            stride = int(np.ceil(len(y) / SLICE_FIT_CAP))
            X = X[::stride]
            y = y[::stride]
            oms = oms[::stride]
        w = self._sample_weights(oms, decision_ts, uniform=uniform)
        self._slice_models[k] = self._fit_estimator(X, y, w)

    # ---- prediction ----------------------------------------------------------
    @staticmethod
    def _predict_est(m: dict, X: np.ndarray) -> np.ndarray:
        clf = m.get("clf")
        if clf is None:
            return np.full(X.shape[0], float(m.get("const", 0.5)), dtype=float)
        Xs = m["scaler"].transform(X)
        return clf.predict_proba(Xs)[:, 1]

    def set_alpha(self, alpha) -> None:
        a = np.asarray(alpha, dtype=float)
        if len(a) != len(self._alpha) or np.any(a < 0) or a.sum() <= 0:
            raise ValueError("invalid alpha")
        self._alpha = a / a.sum()

    def predict_components_batch(self, X: np.ndarray) -> np.ndarray:
        m = X.shape[0]
        if self.variant.weighting != "slices":
            p = self.predict_proba_batch(X)
            return p.reshape(-1, 1)
        k = len(self._slice_models)
        out = np.full((m, k), 0.5, dtype=float)
        for j, est in enumerate(self._slice_models):
            if est["clf"] is not None or est["const"] is not None:
                out[:, j] = self._predict_est(est, X)
        return out

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        m = X.shape[0]
        if not self._ready:
            return np.full(m, 0.5, dtype=float)
        if self.variant.weighting == "slices":
            comps = self.predict_components_batch(X)
            return comps @ self._alpha
        if self._clf is None:
            return np.full(m, float(self._const if self._const is not None else 0.5), dtype=float)
        Xs = self._scaler.transform(X)
        return self._clf.predict_proba(Xs)[:, 1]

    def predict_proba_long(self, x: np.ndarray) -> Optional[float]:
        if not self._ready:
            return None
        return float(self.predict_proba_batch(x.reshape(1, -1))[0])

    def gate_ok(self, direction: int, x: np.ndarray) -> bool:
        p = self.predict_proba_long(x)
        if p is None:
            return True
        th = self.variant.threshold
        if direction == 1:
            return p > th
        return p < (1.0 - th)


def build_market(use_cache: bool = True):
    from smc import data, simulator
    frames = data.load_all_features(use_cache=use_cache)
    return simulator.MarketData.from_frames(frames)


def default_variant() -> Variant:
    return VARIANTS[0]
