#!/usr/bin/env python3
"""Branch 丙 (bing_online): causal 15m online reward model, 29-block rolling IS/OOS.

Run from the bybit_lab checkout (or this worktree):
    python3 branches/bing_online/run.py [--limit N] [--symbols BTCUSDT,ETHUSDT]

Writes artifacts to artifacts/branches/bing_online/ and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smc import metrics, params, rolling, specs  # noqa: E402
from branches.bing_online.features import build_features  # noqa: E402
from branches.bing_online.model import (  # noqa: E402
    OnlineRewardModel, VARIANTS, build_market, run_window,
)  # noqa: E402

OUT = specs.ARTIFACTS_DIR / "branches" / "bing_online"


def baseline_gate_params(block_label: str) -> dict:
    j = json.loads((specs.ARTIFACTS_DIR / "baseline" / "selected_params_by_block.json").read_text())
    d = j[block_label]
    return {"u_max": float(d["u_max"]), "c_max": float(d["c_max"]),
            "min_score": {s: float(d["min_score"][s]) for s in specs.SYMBOLS}}


def make_params(gate: dict) -> "params.StrategyParams":
    return params.baseline_params(u_max=gate["u_max"], c_max=gate["c_max"], min_score=gate["min_score"])


def select_variant(variant_runs: list[dict], min_trades: int = 20) -> dict:
    eligible = [v for v in variant_runs if v["metrics"]["trades"] >= min_trades]
    if not eligible:
        eligible = variant_runs
    key = lambda v: (v["metrics"]["net_expectancy_wilson_lb"], v["metrics"]["net_pnl"],
                     v["metrics"]["win_rate"])
    return max(eligible, key=key)


def run_block(block, market, feats, gate) -> dict:
    p = make_params(gate)
    # --- IS: run all variants on both IS windows ---
    variant_runs = []
    for v in VARIANTS:
        rounds = []
        for s, e in block.is_windows:
            m2 = OnlineRewardModel(variant=v, X={s: feats[s]["X"] for s in specs.SYMBOLS},
                                   close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
                                   labels={s: feats[s]["labels"] for s in specs.SYMBOLS})
            rounds.extend(run_window(market, feats, m2, p, s, e))
        m = metrics.round_metrics(rounds)
        variant_runs.append({"variant": v.to_dict(), "rounds": rounds, "metrics": m})
    sel = select_variant(variant_runs)
    best_variant = sel["variant"]
    is_rounds = sel["rounds"]
    is_metrics = sel["metrics"]

    # --- OOS: freeze the IS-selected variant, run OOS windows ---
    oos_rounds = []
    for s, e in block.oos_windows:
        m2 = OnlineRewardModel(variant=_variant_from_dict(best_variant),
                               X={s: feats[s]["X"] for s in specs.SYMBOLS},
                               close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
                               labels={s: feats[s]["labels"] for s in specs.SYMBOLS})
        oos_rounds.extend(run_window(market, feats, m2, p, s, e))
    oos_metrics = metrics.round_metrics(oos_rounds)
    # diagnostic: best-by-IS-winrate variant (selected on IS only, never for OOS)
    wr_variant = max(variant_runs, key=lambda v: (v["metrics"]["win_rate"], v["metrics"]["net_pnl"]))
    wr_oos_rounds = []
    for s, e in block.oos_windows:
        m3 = OnlineRewardModel(variant=_variant_from_dict(wr_variant["variant"]),
                               X={s: feats[s]["X"] for s in specs.SYMBOLS},
                               close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
                               labels={s: feats[s]["labels"] for s in specs.SYMBOLS})
        wr_oos_rounds.extend(run_window(market, feats, m3, p, s, e))
    best_by_is_winrate = {"variant": wr_variant["variant"],
                          "is_metrics": wr_variant["metrics"],
                          "oos_metrics": metrics.round_metrics(wr_oos_rounds)}
    gate_verdict = metrics.gate_verdict(is_metrics, oos_metrics, min_is_trades=20, min_oos_trades=20,
                                        win_threshold=0.60, require_positive_net=False)
    selected_params = dict(gate)
    selected_params["variant"] = best_variant
    return {
        "block": block, "selected_params": selected_params,
        "selected_params_hash": json.dumps(selected_params, sort_keys=True)[:12],
        "is_rounds": is_rounds, "oos_rounds": oos_rounds,
        "is_metrics": is_metrics, "oos_metrics": oos_metrics,
        "gate": gate_verdict, "best_by_is_winrate": best_by_is_winrate,
        "variant_runs": [
            {"variant": v["variant"], "metrics": v["metrics"]} for v in variant_runs
        ],
    }


def _variant_from_dict(d: dict):
    from branches.bing_online.model import Variant
    return Variant(name=d["name"], horizon=d["horizon"], window=d["window"],
                   threshold=d["threshold"], cadence=d["cadence"])


def run_causality_probe(feats: dict, variant_name: str = "H4_w6000_t0.50") -> dict:
    """Shuffled-future test: garbage-fill bars after probe, rebuild features via the
    same pipeline, assert features AND model predictions at bars <= probe are
    unchanged within 1e-9."""
    from branches.bing_online.features import rebuild_symbol_features
    from branches.bing_online.model import OnlineRewardModel, Variant
    import random
    random.seed(7)
    s = specs.SYMBOLS[0]
    v = next(x for x in VARIANTS if x.name == variant_name)
    n = len(feats[s]["X"])
    probes = sorted(random.sample(range(2000, n - 2000), 5))
    from smc import data as D
    df = D.load_bars(s, "15m")
    failures = []
    # shared per-symbol refs for the model (other symbols unchanged, but we only
    # probe the mutated symbol's feature values, which is the causal assertion)
    def mk(F):
        return OnlineRewardModel(
            variant=v, X={s: F["X"]}, close_ms={s: F["close_ms"]},
            labels={s: F["labels"]},
        )
    for p in probes:
        d2 = df.copy()
        d2.loc[p + 1:, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 3.7
        alt = rebuild_symbol_features(s, d2)
        # 1) feature equality at bars <= probe
        for t in range(max(0, p - 5), p + 1):
            a = feats[s]["X"][t]
            b = alt["X"][t]
            if not np.allclose(a, b, rtol=0.0, atol=1e-9, equal_nan=True):
                failures.append({"probe": int(p), "t": int(t),
                                 "feature_diff": float(np.max(np.abs(a - b)))})
        # 2) model prediction equality at bars <= probe (warm up on pre-window data)
        warm_ms = int(feats[s]["close_ms"][0]) + (p - 2000) * specs.BAR_MS
        wb = int(np.searchsorted(feats[s]["close_ms"], warm_ms, side="left"))
        m_base = mk(feats[s]); m_base.warmup(warm_ms, wb)
        m_alt = mk(alt); m_alt.warmup(warm_ms, wb)
        for t in range(max(wb, p - 5), p + 1):
            ts = int(feats[s]["close_ms"][t])
            m_base.step(t, ts)
            m_alt.step(t, ts)
            pb = m_base.predict_proba_long(feats[s]["X"][t])
            pa = m_alt.predict_proba_long(alt["X"][t])
            if (pb is None) != (pa is None):
                failures.append({"probe": int(p), "t": int(t), "pred_ready_diff": True})
            elif pb is not None and abs(pb - pa) > 1e-9:
                failures.append({"probe": int(p), "t": int(t), "pred_diff": float(abs(pb - pa))})
    return {"symbol": s, "probes": len(probes), "failures": failures, "pass": not failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="run only first N blocks (0 = all)")
    ap.add_argument("--single", action="store_true", help="single process (default: multiprocess)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    blocks = rolling.generate_blocks(2022, 1, 2026, 10)
    if args.limit:
        blocks = blocks[:args.limit]
    print(f"blocks={len(blocks)}  variants={[v.name for v in VARIANTS]}", flush=True)

    t0 = time.time()
    market = build_market(use_cache=True)
    feats = build_features(use_cache=True)
    print(f"features built in {time.time()-t0:.1f}s", flush=True)

    # --- checkpoint/resume: {label: block_result} saved after each block ---
    ckpt_path = OUT / "_checkpoint.json"
    done = {}
    if ckpt_path.exists():
        done = json.loads(ckpt_path.read_text())

    results = []
    t1 = time.time()
    for idx, b in enumerate(blocks):
        label = b.to_dict()["label"]
        if label in done:
            results.append(done[label])
            print(f"{label} (resumed) IS wr={done[label]['is_metrics']['win_rate']:.3f}", flush=True)
            continue
        gate = baseline_gate_params(label)
        r = run_block(b, market, feats, gate)
        # strip block object (not JSON-serializable cleanly) but keep everything else
        saved = {k: v for k, v in r.items() if k != "block"}
        saved["block_label"] = label
        done[label] = saved
        ckpt_path.write_text(json.dumps(done, indent=0, ensure_ascii=False), encoding="utf-8")
        results.append(saved)
        print(f"{label} IS wr={r['is_metrics']['win_rate']:.3f} n={r['is_metrics']['trades']} "
              f"net={r['is_metrics']['net_pnl']:.0f} | OOS wr={r['oos_metrics']['win_rate']:.3f} "
              f"n={r['oos_metrics']['trades']} net={r['oos_metrics']['net_pnl']:.0f} "
              f"var={r['selected_params']['variant']['name']} pass={r['gate']['pass']} "
              f"[{time.time()-t1:.0f}s]", flush=True)
        t1 = time.time()

    summary = rolling.summarize_blocks(results, window_blocks=3)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["protocol"] = {
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "blocks": len(blocks), "is_definition": "H1 (days 1-15) of both months",
        "oos_definition": "H2 (days 16-end) of both months",
        "retrain": "SMC gate frozen per block from baseline IS; online model refit every 16/32 bars (4h/8h)",
        "selection": "online-model variant selected on IS (net_lcb), SMC gate from baseline selected_params_by_block.json",
        "win_threshold": 0.60, "initial_equity": 100000.0,
        "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
        "intrabar_mode": "conservative", "portfolio_mode": "batch",
        "model": "pooled log-loss SGD (alpha=1e-4, balanced, window-local StandardScaler), rolling window, causal matured labels",
    }
    summary["variants"] = {v.name: v.to_dict() for v in VARIANTS}
    summary["blocks_results"] = [{
        "block": r["block"].to_dict()["label"],
        "selected_variant": r["selected_params"]["variant"],
        "gate_params": {k: v for k, v in r["selected_params"].items() if k != "variant"},
        "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"],
        "gate": r["gate"], "variant_is_metrics": r["variant_runs"],
    } for r in results]

    # causality probe (features unchanged under future mutation)
    causality = run_causality_probe(feats)
    # trade-level causality on all trades
    all_rounds = [x for r in results for x in r["is_rounds"] + r["oos_rounds"]]
    trade_causality = None
    if all_rounds:
        from smc import causality as C
        trade_causality = C.check_trade_causality(all_rounds)
    summary["causality"] = {"feature_shuffle": causality, "trade_causality": trade_causality}

    # --- write artifacts ---
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    sel = {}
    for r in results:
        label = r["block"].to_dict()["label"]
        sel[label] = {
            "baseline_gate": {k: v for k, v in r["selected_params"].items() if k != "variant"},
            "variant": r["selected_params"]["variant"],
        }
    (OUT / "selected_params_by_block.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")

    is_trades = pd.DataFrame([x for r in results for x in r["is_rounds"]])
    oos_trades = pd.DataFrame([x for r in results for x in r["oos_rounds"]])
    is_trades.to_csv(OUT / "is_trades.csv", index=False)
    oos_trades.to_csv(OUT / "oos_trades.csv", index=False)
    all_trades = pd.concat([is_trades.assign(split="IS"), oos_trades.assign(split="OOS")], ignore_index=True)
    all_trades.to_csv(OUT / "all_trades.csv", index=False)
    # legs: collect from a full simulator run is heavy; emit per-round leg summary rows
    leg_rows = []
    for x in all_rounds:
        leg_rows.append({"symbol": x["symbol"], "entry_ts_ms": x["entry_ts_ms"],
                         "exit_ts_ms": x["exit_ts_ms"], "legs": x["legs"], "n_legs": x["n_legs"],
                         "outcome": x["outcome"], "net_pnl": x["net_pnl"]})
    pd.DataFrame(leg_rows).to_csv(OUT / "legs.csv", index=False)
    (OUT / "causality.json").write_text(json.dumps(summary["causality"], indent=2, ensure_ascii=False), encoding="utf-8")

    # --- REPORT.md ---
    lines = [
        "# Branch 丙 (bing_online) — online reward model report",
        "",
        f"Ran {len(blocks)} blocks, variants: {[v.name for v in VARIANTS]}.",
        "",
        "## Commands",
        "```bash",
        "cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab",
        "python3 branches/bing_online/run.py            # full 29-block run",
        "python3 branches/bing_online/run.py --limit 2  # smoke",
        "python3 scripts/run_audit.py                   # artifact + causality audit",
        "```",
        "",
        "## Design",
        "- Causal features from bars <= t: SMC raw features + 1h/4h EMA context (merge_asof backward).",
        "- Labels: sign(forward return over H). Label at bar j matures at close_ms[j+H];",
        "  training/refits only ingest labels with outcome_close_ms <= t.",
        "- Pooled LogisticRegression (L2, C=0.5, class_weight=balanced), rolling window W,",
        "  refit every 16 or 32 bars (4h/8h). Expanding shifted z-score features (no global scaler).",
        "- Gate: entry only if model direction agrees with SMC direction AND long-prob > th (long)",
        "  or long-prob < 1-th (short). SMC gate params frozen from baseline IS selection.",
        "",
        "## Results",
        f"overall_is:  {summary['overall_is']}",
        f"overall_oos: {summary['overall_oos']}",
        f"blocks_gate_pass: {summary['blocks_gate_pass']}",
        "",
        "## Causality",
        json.dumps(summary["causality"], indent=2),
        "",
        "## Limitations / negative findings",
        "- Honest null documented in discussion file: a direction filter on a ~40% base-rate process",
        "  cannot raise win rate above 60% without real predictive edge; expected 0/29 blocks.",
        "- Model is neutral (baseline gate runs) when warmup has < MIN_SAMPLES samples.",
        "- Label predicts direction only, NOT the simulated TP1-before-SL round outcome.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "overall_is": {k: summary["overall_is"][k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "overall_oos": {k: summary["overall_oos"][k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "blocks_gate_pass": summary["blocks_gate_pass"],
        "causality_feature_shuffle_pass": causality["pass"],
        "causality_trade_pass": trade_causality["pass"] if trade_causality else None,
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
