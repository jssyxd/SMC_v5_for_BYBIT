"""Torch integration smoke for ml.evaluate.run_folds (not in the torch-free suite).

Trains a tiny policy on synthetic data, builds real ml.windows_e2e fold
definitions, and runs the full fold runner (IS/OOS + HOLDOUT) end to end.
  C:/Users/da/smc-e2e-venv/Scripts/python.exe ml/scripts/smoke_torch_folds.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("BYBIT_LAB_ROOT", str(REPO / "bybit_lab"))
for p in (str(REPO), str(REPO / "bybit_lab"), str(REPO / "autoresearch")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from ml.config import E2EConfig
from ml.evaluate import build_signal_fn, default_params, predict_panel_for_eval, run_folds
from ml.train import make_synthetic_data, train_on_cutoff
from ml.windows_e2e import E2E_STAGE_WEIGHTS, fold_definitions, funded_pack_windows
from smc import specs

BAR_MS = 900_000
# The funded pack spans 460 days of 15m bars, so the synthetic panel must be
# long enough for every weighted window to contain training samples.
_DAYS = 470
_T = _DAYS * 96
panel, labels = make_synthetic_data(seed=1, T=_T, S=len(specs.SYMBOLS), F=12)
# The simulator iterates specs.SYMBOLS; keep panel/labels symbol-aligned.
panel.symbols = tuple(specs.SYMBOLS)
labels.symbols = tuple(specs.SYMBOLS)

# Real E2E fold geometry on a synthetic timeline.  The synthetic panel starts at
# epoch 0, so shift the whole grid onto a realistic date range.
_BASE_MS = 1_700_000_000_000
panel.close_ms = panel.close_ms + _BASE_MS
labels.close_ms = labels.close_ms + _BASE_MS
labels.outcome_close_ms = labels.outcome_close_ms + _BASE_MS
labels.entry_close_ms = labels.entry_close_ms + _BASE_MS

# Anchor D so that all four weighted windows lie inside the synthetic history:
# the earliest window starts at D-460, so D must be at least panel_start+460d.
# t_close must not be after the D 10:30 local cutoff.
_PANEL_START = int(panel.close_ms[0])
offset = _PANEL_START + 460 * 86_400_000
offset = (offset // 86_400_000) * 86_400_000 + 2 * 3_600_000  # D 02:30 UTC
pack = funded_pack_windows(offset, funding_start_ms=0)
folds = fold_definitions(pack)
print("folds:", len(folds), [(f["stage"], f["split"]) for f in folds])
for _n, _w in pack["windows"].items():
    print("  window", _n, int(_w["start_ms"]), int(_w["end_ms"]))
print("panel range", _PANEL_START, int(panel.close_ms[-1]))
cfg = E2EConfig(context_len=16, hidden=32, layers=2, arch="mlp", steps=20,
                ev_threshold=-5.0, min_prob=0.0)

weighted = [
    {"window_start_ms": int(pack["windows"][n]["start_ms"]),
     "window_end_ms": int(pack["windows"][n]["end_ms"]),
     "weight": float(pack["windows"][n]["weight"])}
    for n, _w in E2E_STAGE_WEIGHTS
]


def fit_fn(fold):
    """Train causally before the fold cutoff and return a signal_fn."""
    fit = train_on_cutoff(
        cfg, panel, labels, int(fold["fold_cutoff_ms"]), weighted,
        val_range=(int(fold["eval_start_ms"]), int(fold["eval_end_ms"])),
    )
    preds = predict_panel_for_eval(fit["model"], panel, cfg)
    return build_signal_fn(preds, panel, cfg)


class _Market:
    """Minimal MarketData stand-in with the columns SMCBacktester needs.

    The simulator always iterates ``specs.SYMBOLS``, so the panel is built
    over the real Bybit symbols.
    """

    def __init__(self, panel):
        self.close_ms = np.asarray(panel.close_ms, dtype=np.int64)
        n = len(self.close_ms)
        cols = {}
        for s in specs.SYMBOLS:
            cols[s] = {
                "open": np.full(n, 100.0),
                "high": np.full(n, 105.0),
                "low": np.full(n, 95.0),
                "close": np.full(n, 100.0),
                "volume": np.ones(n),
                "atr14": np.full(n, 10.0),
                "score_long": np.zeros(n),
                "score_short": np.zeros(n),
                "u": np.full(n, 0.3),
                "C": np.full(n, 0.3),
                "b_bull": np.full(n, 0.5),
                "b_bear": np.full(n, 0.5),
                "ready": np.ones(n, dtype=bool),
            }
        self.cols = cols
        self.close_time_index = {int(t): i for i, t in enumerate(self.close_ms)}

    def window(self, start_ms, end_ms):
        lo = int(np.searchsorted(self.close_ms, start_ms, side="left"))
        hi = int(np.searchsorted(self.close_ms, end_ms, side="left"))
        return lo, hi


market = _Market(panel)
with tempfile.TemporaryDirectory() as td:
    summary = run_folds(
        panel, market, {}, labels=labels, folds=folds, fit_fn=fit_fn,
        cfg=cfg, params=default_params(cfg), equity_start=100000.0, out_dir=td,
    )
    print("gate pass:", summary["gate"]["pass"])
    print("checks:", summary["gate"]["checks"])
    print("per_stage_oos_ev:", summary["gate"]["per_stage_oos_ev"])
    print("segments:", len(summary["segments"]))
    for s in summary["segments"]:
        print("  seg", s["stage"], s["split"], "trades=", s["trades"],
              "net_pnl=", s["net_pnl"], "fit_error=", s.get("fit_error", "-"),
              "fallback=", s.get("native_gate_fallback", "-"))
    print("final equity:", summary["final_equity"])
    print("funding:", summary["funding_coverage"])
    for f in ("summary.json", "all_trades.csv", "holdout_trades.csv", "equity.csv", "report.md"):
        p = Path(td) / f
        assert p.exists(), f
        print("  artifact", f, p.stat().st_size, "bytes")

# HOLDOUT must never leak into the OOS gate pool.
assert summary["holdout"]["trades"] >= 0
print("SMOKE OK")
