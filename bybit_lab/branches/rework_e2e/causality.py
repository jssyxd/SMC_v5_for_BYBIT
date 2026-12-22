"""Causality, label-maturity, label-B alignment and artifact audit for rework E2E."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from smc import causality as smc_causality
from smc import specs
from smc.params import baseline_params

from branches.wu_e2e import causality_test as wu_causality_test
from branches.wu_e2e import features
from smc import data as smc_data

from . import labels
from . import protocol

SYMBOLS = specs.SYMBOLS
ARTIFACT_DIR = specs.ARTIFACTS_DIR / "rework" / "e2e_v2"


def label_b_alignment(trades_df: pd.DataFrame, frames: dict, label_b: dict) -> dict:
    """Compare Label B simulated outcomes against actual simulator closed rounds."""
    n_total = 0
    n_resolved = 0
    n_unresolved = 0
    n_outcome_match = 0
    n_win_match = 0
    n_full_match = 0
    mismatches = []
    for r in trades_df.to_dict("records"):
        n_total += 1
        s = r["symbol"]
        d = "long" if r["direction"] == "long" else "short"
        t = int(np.searchsorted(frames[s]["close_ms"].to_numpy(dtype=np.int64),
                                int(r["signal_ts_ms"]), side="left"))
        cm = frames[s]["close_ms"].to_numpy(dtype=np.int64)
        if t >= len(cm) or int(cm[t]) != int(r["signal_ts_ms"]):
            mismatches.append({"type": "signal_index_missing", "symbol": s,
                               "signal_ts_ms": int(r["signal_ts_ms"])})
            continue
        lb = label_b[s][d]
        if not bool(lb["resolved"][t]):
            n_unresolved += 1
            continue
        n_resolved += 1
        code = int(lb["outcome_code"][t])
        pred_outcome = labels.OUTCOME_NAMES.get(code, "UNRESOLVED")
        actual_outcome = str(r["outcome"])
        win_b = bool(lb["win"][t])
        win_a = bool(r["win"]) if not isinstance(r["win"], str) else r["win"].lower() == "true"
        om = (pred_outcome == actual_outcome)
        wm = (win_b == win_a)
        n_outcome_match += int(om)
        n_win_match += int(wm)
        n_full_match += int(om and wm)
        if (not om or not wm) and len(mismatches) < 20:
            mismatches.append({
                "symbol": s, "direction": d, "signal_ts_ms": int(r["signal_ts_ms"]),
                "actual_outcome": actual_outcome, "label_b_outcome": pred_outcome,
                "actual_win": win_a, "label_b_win": win_b,
                "holding_bars": r.get("holding_bars"),
            })
    denom = max(n_resolved, 1)
    return {
        "n_trades": int(n_total),
        "n_resolved_within_max_hold": int(n_resolved),
        "n_unresolved_outside_horizon": int(n_unresolved),
        "outcome_agreement_pct": float(100.0 * n_outcome_match / denom),
        "win_agreement_pct": float(100.0 * n_win_match / denom),
        "full_agreement_pct": float(100.0 * n_full_match / denom),
        "n_mismatches": int(n_resolved - n_full_match),
        "mismatch_examples": mismatches[:20],
        "max_hold_bars": int(labels.MAX_HOLD_BARS),
        "pass": bool(n_resolved > 0 and (n_full_match / denom) >= 0.99),
    }


def run_all(artifact_dir: Path = ARTIFACT_DIR, frames: dict | None = None,
            label_b: dict | None = None, market=None, params=None) -> dict:
    adir = Path(artifact_dir)
    adir.mkdir(parents=True, exist_ok=True)
    if frames is None:
        frames = features.build_feature_store(use_cache=True)
    if params is None:
        params = baseline_params()

    blocks = protocol.generate_monthly_blocks()
    out: dict = {}
    out["label_maturity_probe"] = protocol.label_maturity_probe(frames, SYMBOLS, blocks)
    out["feature_mutation_causality"] = wu_causality_test.run_feature_mutation_causality(
        symbol="BTCUSDT", n_probe=3)
    out["feature_mutation_note"] = (
        "covers branches.wu_e2e.features (feature store reused read-only by rework); "
        "cross-asset ret columns are trailing pct_change aggregations")
    out["prediction_invariance"] = wu_causality_test.run_prediction_invariance(
        symbol="BTCUSDT")
    out["smc_feature_causality"] = smc_causality.check_feature_causality(
        symbol="BTCUSDT", n_probe=3)
    probe_bars = smc_data.load_bars("BTCUSDT", "15m").iloc[:400].copy()
    out["smc_feature_mutilation"] = smc_causality.feature_future_mutilation_test(
        smc_data.compute_raw_features, probe_bars, probes=[100, 250],
        feature_cols=["score_long", "score_short", "u", "C", "ema20", "ema50",
                      "ema96", "atr14", "atr50", "vol_ratio", "clv"])
    out["label_maturity_selftest"] = smc_causality.maturity_mutation_selftest()
    out["incremental_parity"] = smc_causality.check_incremental_parity(
        symbol="BTCUSDT", start=50000, length=300)

    trades_path = adir / "all_trades.csv"
    if trades_path.exists():
        tdf = pd.read_csv(trades_path)
        out["trade_causality"] = smc_causality.check_trade_causality(
            tdf.to_dict("records"))
        if label_b is None:
            label_b = {s: labels.compute_label_b(frames[s], s, params) for s in SYMBOLS}
        out["label_b_simulator_alignment"] = label_b_alignment(tdf, frames, label_b)
    else:
        out["trade_causality"] = {"pass": False, "error": "all_trades.csv missing"}
        out["label_b_simulator_alignment"] = {"pass": False, "error": "all_trades.csv missing"}

    try:
        out["artifact_audit"] = smc_causality.audit_artifact_dir(adir)
    except Exception as e:  # pragma: no cover - audit diagnostic
        out["artifact_audit"] = {"pass": False, "error": repr(e)}

    required = ["label_maturity_probe", "feature_mutation_causality",
                "smc_feature_mutilation", "label_maturity_selftest", "trade_causality",
                "label_b_simulator_alignment", "artifact_audit"]
    out["pass"] = bool(all(out[k].get("pass", False) for k in required))
    out["pass_detail"] = {
        "label_maturity_probe": bool(out["label_maturity_probe"].get("pass", False)),
        "label_maturity_failures_zero": out["label_maturity_probe"].get("failures") == 0,
        "label_maturity_max_lead_le_zero":
            out["label_maturity_probe"].get("max_lead_bars", 1.0) <= 0.0,
        "feature_mutation_causality": bool(
            out["feature_mutation_causality"].get("pass", False)),
        "smc_feature_mutilation": bool(
            out["smc_feature_mutilation"].get("pass", False)),
        "label_maturity_selftest": bool(
            out["label_maturity_selftest"].get("pass", False)),
        "trade_causality": bool(out["trade_causality"].get("pass", False)),
        "label_b_simulator_alignment": bool(
            out["label_b_simulator_alignment"].get("pass", False)),
        "artifact_audit": bool(out["artifact_audit"].get("pass", False)),
    }
    (adir / "causality.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2, default=float))
