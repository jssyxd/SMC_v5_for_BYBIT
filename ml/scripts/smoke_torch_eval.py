"""Torch integration smoke for ml.evaluate (not part of the torch-free suite).

Verifies predict_panel_for_eval -> build_signal_fn against the real
ml.models/ml.train stack.  Run with the torch venv:
  C:/Users/da/smc-e2e-venv/Scripts/python.exe ml/scripts/smoke_torch_eval.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("BYBIT_LAB_ROOT", str(REPO / "bybit_lab"))
for p in (str(REPO), str(REPO / "bybit_lab"), str(REPO / "autoresearch")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from ml.config import E2EConfig
from ml.evaluate import build_signal_fn, predict_panel_for_eval
from ml.models import build_model, count_parameters, predict_windows
from ml.train import make_synthetic_data

panel, labels = make_synthetic_data(seed=0, T=256, S=2, F=12)
cfg = E2EConfig(context_len=16, hidden=32, layers=2, arch="mlp", steps=5,
                ev_threshold=0.0, min_prob=0.0)
model = build_model(cfg, feature_dim=panel.X.shape[2])
print("params:", count_parameters(model))

preds = predict_panel_for_eval(model, panel, cfg)
assert set(preds) == set(panel.symbols), (set(preds), set(panel.symbols))
T = len(panel.close_ms)
for s, p in preds.items():
    for k in ("dir", "priority", "prob_long", "prob_short", "ev_long", "ev_short"):
        assert len(p[k]) == T, (s, k, len(p[k]), T)
    assert len(p["close_ms"]) == T
    assert set(np.unique(p["dir"])) <= {-1, 0, 1}
    # priority strictly positive wherever a direction is chosen
    chosen = p["dir"] != 0
    assert np.all(p["priority"][chosen] > 0.0), s
print("predict_panel_for_eval OK; abstain bars:",
      int((preds[panel.symbols[0]]["dir"] == 0).sum()))

fn = build_signal_fn(preds, panel, cfg)
n_sig = 0
for s in panel.symbols:
    for i in range(T):
        out = fn(s, i, int(panel.close_ms[i]), None)
        if out is not None:
            n_sig += 1
            d, prio, sl, atr = out
            assert d in (-1, 1)
            assert prio > 0.0
            assert sl > 0.0
            assert atr > 0.0
print("build_signal_fn OK; signals:", n_sig)

# Logits form path ([T,S,4]) must agree with the dict form.
bars = np.arange(cfg.context_len - 1, T, dtype=np.int64)
raw = np.asarray(predict_windows(model, panel, bars, cfg.context_len, "cpu"), dtype=float)
fn2 = build_signal_fn(raw, panel, cfg)
for s in panel.symbols:
    k = panel.symbols.index(s)
    for i in range(cfg.context_len - 1, T):
        a = fn(s, i, int(panel.close_ms[i]), None)
        b = fn2(s, i, int(panel.close_ms[i]), None)
        assert (a is None) == (b is None), (s, i)
        if a is not None:
            assert a[0] == b[0] and abs(a[1] - b[1]) < 1e-6
print("logits-form parity OK")
print("SMOKE OK")
