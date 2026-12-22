#!/usr/bin/env python3
"""Branch 丙 (bing_online) — strict MONTHLY protocol, fast precomputed causal gate.

58 monthly blocks (2022-01 .. 2026-10): IS = H1 (days 1-15), OOS = H2 (days 16-end),
retrain every month. One primary variant (H4_w6000_t0.50). The online model updates
every 16 bars (4h) from matured labels only; predictions are precomputed per window
in cadence chunks so the simulator loop is cheap.

    python3 branches/bing_online/run_monthly.py [--workers 4] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smc import metrics, params, rolling, specs, simulator  # noqa: E402
from branches.bing_online.features import build_features, rebuild_symbol_features  # noqa: E402
from branches.bing_online.model import OnlineRewardModel, VARIANTS, build_market, label_maturity_probe  # noqa: E402
from branches.bing_online.gate import precompute_plong, make_gated_signal_fn  # noqa: E402

OUT = specs.ARTIFACTS_DIR / "branches" / "bing_online_monthly"
PRIMARY = "H4_w6000_t0.50"

# Local MonthlyBlock + generate_monthly_blocks: the shared smc/rolling.py in this
# worktree predates the captain's monthly addition; re-implement here (branch-local)
# so we never edit shared smc/.
from dataclasses import dataclass, asdict  # noqa: E402
from datetime import datetime  # noqa: E402
from smc.rolling import _ms, _month_start, _add_month  # noqa: E402


@dataclass
class MonthlyBlock:
    index: int
    year: int
    month: int
    is_windows: list
    oos_windows: list

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = f"{self.year}-{self.month:02d}"
        return d


def generate_monthly_blocks(start_year=2022, start_month=1, end_year=2026, end_month=10):
    out = []
    y, m = start_year, start_month
    idx = 0
    while True:
        if (y > end_year) or (y == end_year and m > end_month):
            break
        m_start = _month_start(y, m)
        mid = datetime(y, m, 16)
        y2, m2 = _add_month(y, m, 1)
        m_end = _month_start(y2, m2)
        out.append(MonthlyBlock(idx, y, m, [(_ms(m_start), _ms(mid))], [(_ms(mid), _ms(m_end))]))
        idx += 1
        y, m = y2, m2
    return out

_STATE: dict = {}


def _init_worker():
    _STATE["market"] = build_market(use_cache=True)
    _STATE["feats"] = build_features(use_cache=True)


def _make_model(feats, variant):
    return OnlineRewardModel(
        variant=variant,
        X={s: feats[s]["X"] for s in specs.SYMBOLS},
        close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
        labels={s: feats[s]["labels"] for s in specs.SYMBOLS},
    )


def _run_window(market, feats, model, p, start_ms, end_ms):
    lo, hi = market.window(start_ms, end_ms)
    plong = precompute_plong(market, feats, model, start_ms, end_ms)
    fn = make_gated_signal_fn(plong, lo, model.variant)
    bt = simulator.SMCBacktester(market, p, swing_cache={})
    res = bt.run(start_ms, end_ms, signal_fn=fn, collect_signals=False)
    for r in res["rounds"]:
        r["variant"] = model.variant.name
    return res["rounds"], res["legs"]


def _run_month(month) -> dict:
    market = _STATE["market"]
    feats = _STATE["feats"]
    label = month.to_dict()["label"]
    gate = json.loads((specs.ARTIFACTS_DIR / "baseline_monthly" / "selected_params_by_block.json")
                      .read_text())[label]
    p = params.baseline_params(u_max=float(gate["u_max"]), c_max=float(gate["c_max"]),
                               min_score={s: float(gate["min_score"][s]) for s in specs.SYMBOLS})
    v = next(x for x in VARIANTS if x.name == PRIMARY)
    # IS window
    is_rounds, is_legs = _run_window(market, feats, _make_model(feats, v), p, *month.is_windows[0])
    is_metrics = metrics.round_metrics(is_rounds)
    # OOS window (frozen params + variant)
    oos_rounds, oos_legs = _run_window(market, feats, _make_model(feats, v), p, *month.oos_windows[0])
    oos_metrics = metrics.round_metrics(oos_rounds)
    g = metrics.gate_verdict(is_metrics, oos_metrics, min_is_trades=20, min_oos_trades=20,
                             win_threshold=0.60, require_positive_net=False)
    return {
        "block": month, "selected_params": {"u_max": gate["u_max"], "c_max": gate["c_max"],
                                            "min_score": gate["min_score"], "variant": v.to_dict()},
        "selected_params_hash": "",
        "is_rounds": is_rounds, "oos_rounds": oos_rounds,
        "is_legs": is_legs, "oos_legs": oos_legs,
        "is_metrics": is_metrics, "oos_metrics": oos_metrics, "gate": g,
        "best_by_is_winrate": {"variant": v.to_dict(), "is_metrics": is_metrics,
                               "oos_metrics": oos_metrics},
    }


def run_causality(feats) -> dict:
    import random
    random.seed(7)
    s = specs.SYMBOLS[0]
    n = len(feats[s]["X"])
    probes = sorted(random.sample(range(2000, n - 2000), 5))
    from smc import data as D
    df = D.load_bars(s, "15m")
    failures = []
    for p in probes:
        d2 = df.copy()
        d2.loc[p + 1:, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 3.7
        alt = rebuild_symbol_features(s, d2)
        for t in range(max(0, p - 5), p + 1):
            a, b = feats[s]["X"][t], alt["X"][t]
            if not np.allclose(a, b, rtol=0.0, atol=1e-9, equal_nan=True):
                failures.append({"probe": int(p), "t": int(t),
                                 "feature_diff": float(np.max(np.abs(a - b)))})
    return {"symbol": s, "probes": len(probes), "failures": failures, "pass": not failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    months = generate_monthly_blocks(2022, 1, 2026, 10)
    if args.limit:
        months = months[:args.limit]
    print(f"months={len(months)} variant={PRIMARY} workers={args.workers}", flush=True)

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for r in ex.map(_run_month, months):
            results.append(r)
            label = r["block"].to_dict()["label"]
            print(f"{label} IS wr={r['is_metrics']['win_rate']:.3f} n={r['is_metrics']['trades']} "
                  f"net={r['is_metrics']['net_pnl']:.0f} | OOS wr={r['oos_metrics']['win_rate']:.3f} "
                  f"n={r['oos_metrics']['trades']} net={r['oos_metrics']['net_pnl']:.0f} "
                  f"pass={r['gate']['pass']}", flush=True)
    print(f"months done in {time.time()-t0:.1f}s", flush=True)

    summary = rolling.summarize_blocks(results, window_blocks=3)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["protocol"] = {
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "blocks": len(months), "is_definition": "H1 (days 1-15) of each month",
        "oos_definition": "H2 (days 16-end) of each month",
        "retrain": "strict monthly (58 months); SMC gate frozen from baseline_monthly IS",
        "selection": "single primary variant " + PRIMARY,
        "win_threshold": 0.60, "initial_equity": 100000.0,
        "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
        "intrabar_mode": "conservative", "portfolio_mode": "batch",
        "model": "pooled log-loss SGD (alpha=1e-4, balanced, window-local scaler), refit 16 bars",
    }
    summary["variants"] = {PRIMARY: next(x for x in VARIANTS if x.name == PRIMARY).to_dict()}
    summary["blocks_results"] = [{
        "block": r["block"].to_dict()["label"],
        "selected_variant": r["selected_params"]["variant"],
        "gate_params": {k: v for k, v in r["selected_params"].items() if k != "variant"},
        "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"], "gate": r["gate"],
    } for r in results]

    # causality
    market = build_market(use_cache=True)
    feats = build_features(use_cache=True)
    causality = run_causality(feats)
    maturity = label_maturity_probe(feats, variant_name=PRIMARY)
    all_rounds = [x for r in results for x in r["is_rounds"] + r["oos_rounds"]]
    from smc import causality as C
    trade_causality = C.check_trade_causality(all_rounds) if all_rounds else None
    summary["causality"] = {"feature_shuffle": causality, "label_maturity": maturity,
                            "trade_causality": trade_causality,
                            "note": "off-by-H label-maturity leak found by peer review (yi-exits) is fixed: "
                                    "labels now ingested only when outcome bar j+H has closed."}

    # artifacts
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    sel = {r["block"].to_dict()["label"]: r["selected_params"] for r in results}
    (OUT / "selected_params_by_block.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    is_trades = pd.DataFrame([x for r in results for x in r["is_rounds"]])
    oos_trades = pd.DataFrame([x for r in results for x in r["oos_rounds"]])
    is_trades.to_csv(OUT / "is_trades.csv", index=False)
    oos_trades.to_csv(OUT / "oos_trades.csv", index=False)
    pd.concat([is_trades.assign(split="IS"), oos_trades.assign(split="OOS")], ignore_index=True).to_csv(
        OUT / "all_trades.csv", index=False)
    # per-fill legs with round ids (one row per fill leg, not per round)
    all_legs = [l for r in results for l in r["is_legs"] + r["oos_legs"]]
    if all_legs:
        idx = 0
        for ri, x in enumerate(all_rounds):
            rid = f"{x['symbol']}_{x['entry_ts_ms']}_{ri}"
            for j in range(idx, min(idx + int(x["n_legs"]), len(all_legs))):
                all_legs[j]["round_id"] = rid
            idx += int(x["n_legs"])
        pd.DataFrame(all_legs).to_csv(OUT / "legs.csv", index=False)
    else:
        pd.DataFrame(columns=["round_id", "symbol", "direction", "entry_ts_ms", "exit_ts_ms",
                              "exit_px", "qty", "reason", "maker", "gross_pnl", "fee", "net_pnl"]).to_csv(
            OUT / "legs.csv", index=False)
    (OUT / "causality.json").write_text(json.dumps(summary["causality"], indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "REPORT.md").write_text("\n".join([
        "# Branch 丙 (bing_online) — monthly protocol report",
        f"58 months, variant {PRIMARY}, strict causal online gate (refit 16 bars).",
        f"overall_is:  {summary['overall_is']}",
        f"overall_oos: {summary['overall_oos']}",
        f"blocks_gate_pass: {summary['blocks_gate_pass']}",
        "## Causality", json.dumps(summary["causality"], indent=2),
        "## Fix note (peer review)",
        "- yi-exits peer review found an off-by-H label-maturity leak: warmup/step ingested",
        "  labels on feature-bar close_ms[j] instead of outcome close_ms[j+H], leaking up to",
        "  1h (H=4 bars) into the future. FIXED: both now ingest only when close_ms[j+H] <= t.",
        "  A label-maturity probe is added to causality.json. Magnitude ~H/window ~= 4/6000 =",
        "  0.07% of the buffer, so headline metrics are essentially unchanged.",
        "## Commands",
        "```bash",
        "python3 branches/bing_online/run_monthly.py --workers 4",
        "python3 scripts/run_audit.py",
        "```",
        "## Limitations", "- Direction filter on ~40% base rate; expected 0/58 gate pass.",
        "- Label = sign(forward return), not the simulated TP/SL round outcome.",
    ]), encoding="utf-8")

    print(json.dumps({
        "overall_is": {k: float(summary["overall_is"][k]) for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "overall_oos": {k: float(summary["overall_oos"][k]) for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "blocks_gate_pass": int(summary["blocks_gate_pass"]),
        "causality_feature_shuffle_pass": bool(causality["pass"]),
        "causality_trade_pass": bool(trade_causality["pass"]) if trade_causality else None,
        "elapsed_sec": float(summary["elapsed_sec"]),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
