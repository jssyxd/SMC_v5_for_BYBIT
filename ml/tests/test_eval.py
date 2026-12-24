"""Behavior tests for ml.gates / ml.evaluate / ml.scaling (Agent C).

Torch-free: exercises the evaluation contract, gate parity with the frozen
clean-v1 ``stage_training._gates``, the SMCBacktester segment runner on tiny
synthetic markets, and the power-law / matrix-generation plumbing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# --- repo bootstrap (mirrors autoresearch/tests/test_protocol_realism.py) ---
REPO = Path(__file__).resolve().parents[2]
os.environ["BYBIT_LAB_ROOT"] = str(REPO / "bybit_lab")
for p in (str(REPO), str(REPO / "bybit_lab"), str(REPO / "autoresearch")):
    if p not in sys.path:
        sys.path.insert(0, p)

from smc import params, simulator, specs  # noqa: E402
from autoresearch.stage_training import _gates as _ref_gates  # noqa: E402
from autoresearch.windows import STAGE_WEIGHTS  # noqa: E402

from ml import evaluate, gates, scaling  # noqa: E402
from ml.config import E2EConfig  # noqa: E402
from ml.contracts import BAR_MS, FeaturePanel  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _mk_row(entry_ts_ms: int, stage: str, split: str = "OOS",
            net_pnl_adj: float = 10.0, symbol: str = "BTCUSDT") -> dict:
    return {
        "symbol": symbol, "direction": "long",
        "entry_ts_ms": entry_ts_ms, "exit_ts_ms": entry_ts_ms + BAR_MS,
        "entry_px": 100.0, "qty_total": 1.0, "sl_dist": 1.5,
        "gross_pnl": net_pnl_adj + 1.0, "fees": 1.0, "funding_cost": 0.0,
        "net_pnl": net_pnl_adj, "net_pnl_adj": net_pnl_adj,
        "entry_notional_usdt": 100.0, "r_net_adj": 0.0, "holding_bars": 1,
        "slice": stage, "split": split,
    }


def _mk_panel(T: int = 64, S: int = 3) -> FeaturePanel:
    close_ms = (np.arange(T) * BAR_MS + 1_700_000_000_000).astype(np.int64)
    symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")[:S]
    return FeaturePanel(
        symbols=tuple(symbols), feature_names=("f",), close_ms=close_ms,
        X=np.zeros((T, S, 1), dtype=np.float32),
        open=np.full((T, S), 99.0), high=np.full((T, S), 101.0),
        low=np.full((T, S), 98.0), close=np.full((T, S), 100.0),
        volume=np.ones((T, S)), atr14=np.full((T, S), 10.0),
        funding_rate=np.zeros((T, S)), funding_available=np.zeros((T, S), dtype=bool),
        valid=np.ones(T, dtype=bool), manifest={},
    )


def _mk_market(n: int = 12) -> simulator.MarketData:
    """Synthetic market; BTCUSDT is ready at bar 2 with a native long signal."""
    t0 = 1_700_000_000_000
    close_ms = (np.arange(n) * BAR_MS + t0).astype(np.int64)
    frames = {}
    for s in specs.SYMBOLS:
        ready = np.zeros(n, dtype=bool)
        score_long = np.zeros(n)
        u = np.full(n, 0.3)
        cconf = np.full(n, 0.3)
        b_bull = np.zeros(n)
        if s == "BTCUSDT":
            ready[2] = True
            score_long[2] = 70.0
            u[2] = 0.1
            cconf[2] = 0.1
            b_bull[2] = 1.0
        frames[s] = pd.DataFrame({
            "close_ms": close_ms,
            "open": np.full(n, 100.0), "high": np.full(n, 110.0),
            "low": np.full(n, 95.0), "close": np.full(n, 100.0),
            "volume": np.full(n, 1.0), "atr14": np.full(n, 10.0),
            "score_long": score_long, "score_short": np.zeros(n),
            "u": u, "C": cconf, "b_bull": b_bull, "b_bear": np.zeros(n),
            "ready": ready,
        })
    return simulator.MarketData.from_frames(frames)


# --------------------------------------------------------------------------- #
# 1. gate parity vs stage_training._gates
# --------------------------------------------------------------------------- #
def test_gate_parity_with_clean_v1():
    rng = np.random.default_rng(20261224)
    stage_names = [name for name, _w in STAGE_WEIGHTS]
    stage_rows: list[dict] = []
    oos_rows: list[dict] = []

    # 8 distinct months -> month clusters >= 6 exercised.
    for m in range(8):
        entry = int(pd.Timestamp(2026, 1 + m, 10, tz="UTC").value // 10**6)
        for si, stage in enumerate(stage_names):
            r = _mk_row(entry + si * BAR_MS, stage, "OOS", net_pnl_adj=float(rng.normal(8.0, 5.0)))
            stage_rows.append(r)
            oos_rows.append(r)
            stage_rows.append(_mk_row(entry + si * BAR_MS + BAR_MS, stage, "IS",
                                      net_pnl_adj=float(rng.normal(5.0, 4.0))))

    mine = gates.gate_checks(stage_rows, oos_rows)
    ref = _ref_gates(stage_rows, oos_rows)

    assert mine["checks"] == ref["checks"]
    assert mine["pass"] == ref["pass"]
    assert mine["per_stage_oos_ev"] == pytest.approx(ref["per_stage_oos_ev"], abs=1e-9)
    assert mine["oos_month_clusters"] == ref["oos_month_clusters"]
    assert mine["oos_block5d_clusters"] == ref["oos_block5d_clusters"]
    assert mine["funding_coverage"] == ref["funding_coverage"]
    # shape contract
    assert set(mine) == {"checks", "pass", "per_stage_oos_ev",
                         "oos_month_clusters", "oos_block5d_clusters", "funding_coverage"}
    assert set(mine["checks"]) == {
        "oos_min_trades", "oos_ev_lcb_block5d_gt_0", "oos_pf_gt_1_2",
        "oos_maxdd_le_20pct", "oos_sharpe_gt_0", "all_stages_oos_ev_gt_0",
        "oos_month_clusters_ge_6", "oos_ev_lcb_month_gt_0", "funding_costs_valid",
    }


def test_gate_parity_explicit_funding_coverage():
    rows = [_mk_row(int(pd.Timestamp("2026-01-15", tz="UTC").value // 10**6), "W_m1", "OOS")
            for _ in range(45)]
    stage_rows = rows + [_mk_row(int(pd.Timestamp("2026-01-15", tz="UTC").value // 10**6),
                                 "W_m1", "IS") for _ in range(10)]
    cov = {"trades_total": len(rows), "trades_incomplete": 3, "status": "INVALID_COSTS"}

    mine = gates.gate_checks(stage_rows, rows, funding_coverage=cov)
    ref = _ref_gates(stage_rows, rows, funding_coverage=cov)
    assert mine["checks"] == ref["checks"]
    assert mine["checks"]["funding_costs_valid"] is False
    assert mine["funding_coverage"] == cov


# --------------------------------------------------------------------------- #
# 2. signal_fn contract / abstain / priority > 0
# --------------------------------------------------------------------------- #
def test_signal_fn_logits_contract():
    panel = _mk_panel()
    cfg = E2EConfig(ev_threshold=0.0, min_prob=0.0)
    T, S = len(panel.close_ms), len(panel.symbols)
    logits = np.zeros((T, S, 4))
    # BTC: long (ev_long 0.5 > ev_short -0.5); ETH: short; BNB: flat.
    logits[:, 0, 0] = 1.0
    logits[:, 0, 1] = -1.0
    logits[:, 0, 2] = 0.5
    logits[:, 0, 3] = -0.5
    logits[:, 1, 0] = -1.0
    logits[:, 1, 1] = 1.0
    logits[:, 1, 2] = -0.5
    logits[:, 1, 3] = 0.5

    fn = evaluate.build_signal_fn(logits, panel, cfg)

    d, prio, sl, atr = fn("BTCUSDT", 10, int(panel.close_ms[10]), None)
    assert d == 1 and prio > 0.0
    assert sl == pytest.approx(max(1.5 * 10.0, 0.005 * 100.0))
    assert atr == pytest.approx(10.0)

    d, prio, sl, atr = fn("ETHUSDT", 10, int(panel.close_ms[10]), None)
    assert d == -1 and prio > 0.0

    assert fn("BNBUSDT", 10, int(panel.close_ms[10]), None) is None


def test_signal_fn_dict_form_abstain_and_priority():
    panel = _mk_panel()
    cfg = E2EConfig(ev_threshold=0.1, min_prob=0.0)
    T, S = len(panel.close_ms), len(panel.symbols)
    grid = panel.close_ms
    preds = {}
    for s in panel.symbols:
        preds[s] = {
            "dir": np.zeros(T, dtype=int),
            "priority": np.zeros(T),
            "prob_long": np.full(T, 0.9), "prob_short": np.full(T, 0.9),
            "ev_long": np.full(T, 0.5), "ev_short": np.full(T, -0.5),
            "close_ms": grid,
        }
    # BTC bar 5: valid long
    preds["BTCUSDT"]["dir"][5] = 1
    preds["BTCUSDT"]["priority"][5] = 42.0
    # ETH bar 6: dir=1 but priority 0 -> fail-closed abstain
    preds["ETHUSDT"]["dir"][6] = 1
    preds["ETHUSDT"]["priority"][6] = 0.0
    # BNB bar 7: dir=1 but ev <= threshold -> abstain
    preds["BNBUSDT"]["dir"][7] = 1
    preds["BNBUSDT"]["priority"][7] = 42.0
    preds["BNBUSDT"]["ev_long"][7] = 0.05

    fn = evaluate.build_signal_fn(preds, panel, cfg)

    d, prio, sl, atr = fn("BTCUSDT", 5, int(grid[5]), None)
    assert (d, prio) == (1, 42.0)
    assert sl == pytest.approx(max(1.5 * 10.0, 0.005 * 100.0))
    assert atr == pytest.approx(10.0)

    assert fn("ETHUSDT", 6, int(grid[6]), None) is None      # priority 0
    assert fn("BNBUSDT", 7, int(grid[7]), None) is None      # ev <= threshold
    assert fn("BTCUSDT", 0, int(grid[0]), None) is None      # dir 0 (abstain)


def test_signal_fn_min_prob_abstain():
    panel = _mk_panel()
    cfg = E2EConfig(ev_threshold=0.0, min_prob=0.9)
    grid = panel.close_ms
    preds = {}
    for s in panel.symbols:
        preds[s] = {
            "dir": np.zeros(len(grid), dtype=int),
            "priority": np.full(len(grid), 42.0),
            "prob_long": np.full(len(grid), 0.5), "prob_short": np.full(len(grid), 0.5),
            "ev_long": np.full(len(grid), 0.5), "ev_short": np.full(len(grid), -0.5),
            "close_ms": grid,
        }
    preds["BTCUSDT"]["dir"][3] = 1
    fn = evaluate.build_signal_fn(preds, panel, cfg)
    assert fn("BTCUSDT", 3, int(grid[3]), None) is None  # prob 0.5 < min_prob 0.9


def test_signal_fn_partial_logits_grid_is_right_aligned():
    """A logits grid covering only the recent bars leaves the older bars abstaining."""
    panel = _mk_panel(T=32, S=3)
    cfg = E2EConfig(ev_threshold=-10.0, min_prob=0.0)
    T, S = len(panel.close_ms), len(panel.symbols)
    lead = 8
    tail = np.zeros((T - lead, S, 4))
    tail[:, 0, 0] = 2.0      # BTC long
    tail[:, 0, 2] = 1.0      # ev_long > ev_short
    fn = evaluate.build_signal_fn(tail, panel, cfg)

    assert fn("BTCUSDT", lead - 1, int(panel.close_ms[lead - 1]), None) is None
    out = fn("BTCUSDT", lead, int(panel.close_ms[lead]), None)
    assert out is not None and out[0] == 1 and out[1] > 0.0


def test_signal_fn_rejects_wrong_symbol_count():
    panel = _mk_panel(T=16, S=3)
    cfg = E2EConfig()
    with pytest.raises(ValueError):
        evaluate.build_signal_fn(np.zeros((16, 2, 4)), panel, cfg)


def test_run_folds_excludes_holdout_from_gate_pool(tmp_path):
    """HOLDOUT rows must never enter the OOS gate pool."""
    market = _mk_market(n=12)
    panel = FeaturePanel(
        symbols=tuple(specs.SYMBOLS),
        feature_names=("f",), close_ms=market.close_ms,
        X=np.zeros((12, 3, 1), dtype=np.float32),
        open=np.full((12, 3), 99.0), high=np.full((12, 3), 101.0),
        low=np.full((12, 3), 98.0), close=np.full((12, 3), 100.0),
        volume=np.ones((12, 3)), atr14=np.full((12, 3), 10.0),
        funding_rate=np.zeros((12, 3)), funding_available=np.zeros((12, 3), dtype=bool),
        valid=np.ones(12, dtype=bool), manifest={},
    )
    t0 = int(market.close_ms[0])
    mid = int(market.close_ms[6])
    end = int(market.close_ms[11])
    folds = [
        {"stage": "W_1", "split": "IS", "fold_cutoff_ms": t0, "eval_start_ms": t0,
         "eval_end_ms": mid, "window_start_ms": t0, "window_end_ms": mid, "weight": 1.0},
        {"stage": "W_1", "split": "OOS", "fold_cutoff_ms": mid, "eval_start_ms": mid,
         "eval_end_ms": end, "window_start_ms": t0, "window_end_ms": end, "weight": 1.0},
        {"stage": "HOLDOUT", "split": "OOS", "fold_cutoff_ms": end,
         "eval_start_ms": end, "eval_end_ms": end + BAR_MS,
         "window_start_ms": end, "window_end_ms": end + BAR_MS, "weight": 0.0},
    ]
    summary = evaluate.run_folds(
        panel, market, {}, labels=None, folds=folds, fit_fn=None,
        cfg=E2EConfig(), params=evaluate.default_params(),
        equity_start=100000.0, out_dir=tmp_path)

    # The gate must be computed from OOS rows only, never from HOLDOUT.
    assert "HOLDOUT" not in summary["gate"]["per_stage_oos_ev"]
    assert (tmp_path / "holdout_trades.csv").exists()


def test_run_folds_falls_back_to_native_gate_on_fit_error(tmp_path):
    """A fold whose training pool is empty must not abort the whole run."""
    market = _mk_market(n=12)
    panel = FeaturePanel(
        symbols=tuple(specs.SYMBOLS),
        feature_names=("f",), close_ms=market.close_ms,
        X=np.zeros((12, 3, 1), dtype=np.float32),
        open=np.full((12, 3), 99.0), high=np.full((12, 3), 101.0),
        low=np.full((12, 3), 98.0), close=np.full((12, 3), 100.0),
        volume=np.ones((12, 3)), atr14=np.full((12, 3), 10.0),
        funding_rate=np.zeros((12, 3)), funding_available=np.zeros((12, 3), dtype=bool),
        valid=np.ones(12, dtype=bool), manifest={},
    )
    t0 = int(market.close_ms[0])
    end = int(market.close_ms[11])
    folds = [{"stage": "W_1", "split": "OOS", "fold_cutoff_ms": t0,
              "eval_start_ms": t0, "eval_end_ms": end,
              "window_start_ms": t0, "window_end_ms": end, "weight": 1.0}]

    def boom(fold):
        raise ValueError("no training samples inside weighted windows at cutoff")

    summary = evaluate.run_folds(
        panel, market, {}, labels=None, folds=folds, fit_fn=boom,
        cfg=E2EConfig(), params=evaluate.default_params(),
        equity_start=100000.0, out_dir=tmp_path)
    seg = summary["segments"][0]
    assert seg["native_gate_fallback"] is True
    assert "no training samples" in seg["fit_error"]
    assert seg["trades"] >= 1  # native SMC gate still produced a round


# --------------------------------------------------------------------------- #
# 3. run_segment on tiny synthetic markets
# --------------------------------------------------------------------------- #
def test_run_segment_b0_native_gate():
    market = _mk_market()
    seg = {"stage": "W_m1", "split": "OOS",
           "eval_start_ms": int(market.close_ms[0]),
           "eval_end_ms": int(market.close_ms[-1])}
    rows, summary, new_eq = evaluate.run_segment(
        market, {}, seg, signal_fn=None, params=evaluate.default_params(),
        equity_start=100000.0)

    assert len(rows) >= 1
    assert rows[0]["symbol"] == "BTCUSDT"
    assert rows[0]["slice"] == "W_m1" and rows[0]["split"] == "OOS"
    assert "net_pnl_adj" in rows[0]
    assert summary["stage"] == "W_m1" and summary["split"] == "OOS"
    assert summary["trades"] == len(rows)
    assert new_eq == pytest.approx(100000.0 + summary["net_pnl"])
    assert summary["start_ms"] == seg["eval_start_ms"]
    assert summary["end_ms"] == seg["eval_end_ms"]


def test_run_segment_with_e2e_signal_fn():
    market = _mk_market()

    def sig(symbol, i, ts_ms, bt):
        if symbol == "BTCUSDT" and i == 2:
            return (1, 50.0, 15.0, 10.0)
        return None

    seg = {"stage": "W_m1", "split": "OOS",
           "eval_start_ms": int(market.close_ms[0]),
           "eval_end_ms": int(market.close_ms[-1])}
    rows, summary, new_eq = evaluate.run_segment(
        market, {}, seg, signal_fn=sig, params=evaluate.default_params(),
        equity_start=100000.0)

    assert len(rows) >= 1
    assert rows[0]["direction"] == "long"
    assert rows[0]["atr_signal"] == pytest.approx(10.0)
    assert summary["trades"] == len(rows)


def test_run_folds_b0_chains_equity_and_writes(tmp_path):
    """Full fold runner with B0 (native SMC) + tiny folds; no torch."""
    market = _mk_market(n=12)
    panel = FeaturePanel(
        symbols=tuple(specs.SYMBOLS),
        feature_names=("f",), close_ms=market.close_ms,
        X=np.zeros((12, 3, 1), dtype=np.float32),
        open=np.full((12, 3), 99.0), high=np.full((12, 3), 101.0),
        low=np.full((12, 3), 98.0), close=np.full((12, 3), 100.0),
        volume=np.ones((12, 3)), atr14=np.full((12, 3), 10.0),
        funding_rate=np.zeros((12, 3)), funding_available=np.zeros((12, 3), dtype=bool),
        valid=np.ones(12, dtype=bool), manifest={},
    )
    t0 = int(market.close_ms[0])
    mid = int(market.close_ms[6])
    end = int(market.close_ms[11])
    folds = [
        {"stage": "W_4", "split": "IS", "fold_cutoff_ms": t0, "eval_start_ms": t0,
         "eval_end_ms": mid, "window_start_ms": t0, "window_end_ms": mid, "weight": 0.1},
        {"stage": "W_4", "split": "OOS", "fold_cutoff_ms": mid, "eval_start_ms": mid,
         "eval_end_ms": end, "window_start_ms": t0, "window_end_ms": end, "weight": 0.1},
        {"stage": "HOLDOUT", "split": "OOS", "fold_cutoff_ms": end,
         "eval_start_ms": end, "eval_end_ms": end + BAR_MS,
         "window_start_ms": end, "window_end_ms": end + BAR_MS, "weight": 0.0},
    ]
    summary = evaluate.run_folds(
        panel, market, {}, labels=None, folds=folds, fit_fn=None,
        cfg=E2EConfig(), params=evaluate.default_params(),
        equity_start=100000.0, out_dir=tmp_path)

    assert "gate" in summary
    assert set(summary["gate"]["checks"]) == set(gates.gate_checks([], [])["checks"])
    assert summary["protocol"]["baseline_b0"] is True
    for name in ("summary.json", "all_trades.csv", "holdout_trades.csv",
                 "equity.csv", "report.md"):
        assert (tmp_path / name).exists(), name
    data = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert data["final_equity"] == summary["final_equity"]


# --------------------------------------------------------------------------- #
# 4. power-law fit recovers synthetic exponents
# --------------------------------------------------------------------------- #
def test_power_law_fit_recovers_exponent():
    rng = np.random.default_rng(0)
    N = np.logspace(2, 5, 12)
    L_inf_true, a_true, alpha_true = 0.2, 3.0, 0.6
    L = L_inf_true + a_true * N ** (-alpha_true)
    L = L * (1.0 + rng.normal(0.0, 0.01, len(N)))

    fit = scaling.fit_power_law(L, N)
    assert fit["alpha"] == pytest.approx(alpha_true, abs=0.05)
    assert fit["L_inf"] == pytest.approx(L_inf_true, abs=0.15)
    assert fit["a"] > 0.0
    assert fit["r2"] > 0.99
    assert fit["n_points"] == len(N)


def test_power_law_fit_requires_points():
    with pytest.raises(ValueError):
        scaling.fit_power_law([1.0, 2.0], [100.0, 200.0])


# --------------------------------------------------------------------------- #
# 5. matrix generation covers axes/seeds
# --------------------------------------------------------------------------- #
def test_generate_matrix_covers_axes_and_seeds():
    cells = scaling.generate_matrix(list(scaling.AXES), seeds=(0, 1))
    expected = sum(len(scaling.DEFAULT_LEVELS[a]) for a in scaling.AXES) * 2
    assert len(cells) == expected
    assert {c["axis"] for c in cells} == set(scaling.AXES)
    assert {c["seed"] for c in cells} == {0, 1}
    assert len({c["cell_id"] for c in cells}) == len(cells)

    ms = [c for c in cells if c["axis"] == "model_size"]
    assert all("hidden" in c["config"] and "layers" in c["config"] for c in ms)

    ds = [c for c in cells if c["axis"] == "data_size"]
    assert all(0.0 < c["config"]["data_fraction"] <= 1.0 for c in ds)

    co = [c for c in cells if c["axis"] == "compute"]
    assert {c["config"]["steps"] for c in co} == set(scaling.DEFAULT_LEVELS["compute"])

    mk = [c for c in cells if c["axis"] == "market"]
    assert {tuple(c["config"]["symbols"]) for c in mk} == {
        ("BTCUSDT",), ("BTCUSDT", "ETHUSDT"), ("BTCUSDT", "ETHUSDT", "BNBUSDT")}


def test_generate_matrix_single_axis_and_levels():
    cells = scaling.generate_matrix("compute", levels=[100, 500], seeds=7)
    assert len(cells) == 2
    assert {c["seed"] for c in cells} == {7}
    assert {c["config"]["steps"] for c in cells} == {100, 500}


def test_generate_matrix_rejects_unknown_axis():
    with pytest.raises(ValueError):
        scaling.generate_matrix("nope", seeds=0)


def test_analyze_fits_power_law(tmp_path):
    """analyze() over a synthetic results.json fits a per-axis power law."""
    N = np.logspace(3, 5, 5)
    cells = []
    for i, n in enumerate(N):
        for seed in (0, 1):
            cells.append({
                "axis": "data_size", "level": f"frac{i}", "seed": seed,
                "cell_id": f"data_size__frac{i}__s{seed}", "status": "ok",
                "n_samples": int(n), "params": int(n),
                "val_loss": 0.2 + 3.0 * n ** (-0.6),
                "val_net_expectancy": 0.1, "val_sharpe": 0.2,
            })
    (tmp_path / "results.json").write_text(json.dumps(cells), encoding="utf-8")

    report = scaling.analyze(tmp_path / "results.json", out_dir=tmp_path)
    assert "data_size" in report["axes"]
    pl = report["axes"]["data_size"]["power_law"]
    assert pl is not None
    assert pl["alpha"] == pytest.approx(0.6, abs=0.1)
    for name in ("scaling_report.json", "scaling_report.md", "scaling_report.csv"):
        assert (tmp_path / name).exists(), name
