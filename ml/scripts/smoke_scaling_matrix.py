"""Smoke for ml.scaling.run_matrix over the real (tiny) training stack.

Runs one data_size axis x 2 seeds cell against a synthetic panel/labels and
checks the recorded fields.  Run with the torch venv:
  C:/Users/da/smc-e2e-venv/Scripts/python.exe ml/scripts/smoke_scaling_matrix.py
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

from smc import specs
from ml.config import E2EConfig
from ml.scaling import DEFAULT_LEVELS, generate_matrix, run_matrix
from ml.train import make_synthetic_data
from ml.windows_e2e import E2E_STAGE_WEIGHTS, funded_pack_windows

BASE = 1_700_000_000_000
_DAYS = 470
panel, labels = make_synthetic_data(seed=2, T=_DAYS * 96, S=len(specs.SYMBOLS), F=12)
panel.symbols = tuple(specs.SYMBOLS)
labels.symbols = tuple(specs.SYMBOLS)
panel.close_ms = panel.close_ms + BASE
labels.close_ms = labels.close_ms + BASE
labels.outcome_close_ms = labels.outcome_close_ms + BASE
labels.entry_close_ms = labels.entry_close_ms + BASE

_PANEL_START = int(panel.close_ms[0])
offset = _PANEL_START + 460 * 86_400_000
offset = (offset // 86_400_000) * 86_400_000 + 2 * 3_600_000
pack = funded_pack_windows(offset, funding_start_ms=0)


class _Market:
    def __init__(self, panel):
        self.close_ms = np.asarray(panel.close_ms, dtype=np.int64)
        n = len(self.close_ms)
        self.cols = {
            s: {
                "open": np.full(n, 100.0), "high": np.full(n, 105.0),
                "low": np.full(n, 95.0), "close": np.full(n, 100.0),
                "volume": np.ones(n), "atr14": np.full(n, 10.0),
                "score_long": np.zeros(n), "score_short": np.zeros(n),
                "u": np.full(n, 0.3), "C": np.full(n, 0.3),
                "b_bull": np.full(n, 0.5), "b_bear": np.full(n, 0.5),
                "ready": np.ones(n, dtype=bool),
            }
            for s in specs.SYMBOLS
        }
        self.close_time_index = {int(t): i for i, t in enumerate(self.close_ms)}

    def window(self, start_ms, end_ms):
        lo = int(np.searchsorted(self.close_ms, start_ms, side="left"))
        hi = int(np.searchsorted(self.close_ms, end_ms, side="left"))
        return lo, hi


ctx = {
    "market": _Market(panel),
    "funding": {},
    "panel": panel,
    "labels": labels,
    "pack": pack,
    "folds": [],
    "dataset_hash": "synthetic",
}
matrix = generate_matrix("data_size", levels=[0.5, 1.0], seeds=[0, 1])
print("cells:", [(c["axis"], c["level"], c["seed"]) for c in matrix])
assert len(matrix) == 4

# Keep the smoke fast: few optimizer steps (the cell config drives cfg.steps).
for _c in matrix:
    _c["config"]["steps"] = 30

with tempfile.TemporaryDirectory() as td:
    results = run_matrix(matrix, td, data=ctx)
    for r in results:
        print({k: r.get(k) for k in
               ("axis", "level", "seed", "status", "params", "n_samples", "steps",
                "train_loss", "val_loss", "val_trades", "elapsed_sec", "config_hash")})
        assert r["status"] == "ok", r.get("error")
        for k in ("params", "n_bars", "n_samples", "steps", "train_loss", "val_loss",
                  "val_trades", "val_net_expectancy", "val_net_pnl",
                  "val_profit_factor", "val_max_drawdown_pct", "val_sharpe",
                  "val_turnover_return_pct", "elapsed_sec", "config_hash"):
            assert k in r, k
    assert (Path(td) / "results.json").exists()

    from ml.scaling import analyze
    report = analyze(Path(td) / "results.json", out_dir=td)
    print("power law:", report["axes"]["data_size"]["power_law"])
    for name in ("scaling_report.json", "scaling_report.md", "scaling_report.csv"):
        assert (Path(td) / name).exists(), name

print("SMOKE OK")
