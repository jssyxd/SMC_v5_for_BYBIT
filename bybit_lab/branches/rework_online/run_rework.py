#!/usr/bin/env python3
"""Rework online v2: purged monthly WF, label alignment, recency weighting, net-LCB gate.

Modes compared on the same purged monthly WF (IS=H1, OOS=H2, gate params frozen
from baseline_monthly IS; purge boundary >= H=4 bars):
  uniform : single model, 6000 pooled samples, uniform weights (primary)
  decay   : single model, exponential time-decay w=exp(-ln2*age_bars/half_life),
            half-life 30 days
  slices  : 4-window ensemble 1m/2m/6m/24m with alpha calibrated ONLY on IS
            (purged), frozen for OOS

Label families:
  A direction : sign(forward return over H=4 bars)
  B outcome   : first-touch TP1 vs SL within H=4 bars (long round, pending limit,
                conservative same-bar SL), resolved touches only

Acceptance: OOS net_expectancy_wilson_lb > 0 + minimum trades (>=20 per block),
not win_rate > 60%. protocol.win_threshold=0.60 is kept for audit compatibility.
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

from smc import causality as C  # noqa: E402
from smc import data as D  # noqa: E402
from smc import metrics, params, specs, simulator  # noqa: E402
from smc.rolling import generate_monthly_blocks  # noqa: E402

from branches.rework_online.features import build_features, _symbol_features  # noqa: E402
from branches.rework_online.gate import (precompute_plong, make_gated_signal_fn,  # noqa: E402
                                         combined_plong, calibrate_slice_alpha)
from branches.rework_online.model import (OnlineRewardModel, make_variant, build_market,  # noqa: E402
                                          SLICE_FIT_CAP)

OUT_DEFAULT = specs.ARTIFACTS_DIR / "rework" / "online_v2"
HORIZON = 4
PURGE_BARS = 4          # == H; warmup outcome < window_start => decision bar <= start - H
MIN_TRADES_PER_BLOCK = 20
REP_MONTHS = ["2024-07", "2024-08", "2024-09", "2024-10", "2024-11", "2024-12"]

MODE_SPECS = {
    "uniform": dict(label_kind="direction", weighting="uniform",
                    name="direction_uniform_H4_w6000"),
    "decay": dict(label_kind="direction", weighting="decay",
                  name="direction_decay_hl30d_H4_w6000", decay_half_life_days=30.0),
    "slices": dict(label_kind="direction", weighting="slices",
                   name="direction_slices_1m2m6m24m_H4"),
    "outcome_uniform": dict(label_kind="outcome", weighting="uniform",
                            name="outcome_uniform_H4_w6000"),
    "outcome_decay": dict(label_kind="outcome", weighting="decay",
                          name="outcome_decay_hl30d_H4_w6000", decay_half_life_days=30.0),
    "outcome_slices": dict(label_kind="outcome", weighting="slices",
                           name="outcome_slices_1m2m6m24m_H4"),
}


def make_mode_variant(mode: str):
    return make_variant(horizon=HORIZON, window=6000, threshold=0.50, **MODE_SPECS[mode])


def net_gate_verdict(is_m: dict, oos_m: dict, min_is_trades: int = MIN_TRADES_PER_BLOCK,
                     min_oos_trades: int = MIN_TRADES_PER_BLOCK) -> dict:
    checks = {
        "is_min_trades_ok": is_m["trades"] >= min_is_trades,
        "oos_min_trades_ok": oos_m["trades"] >= min_oos_trades,
        "oos_net_expectancy_lcb_ok": oos_m["net_expectancy_wilson_lb"] > 0.0,
        "is_net_expectancy_lcb_ok": is_m["net_expectancy_wilson_lb"] > 0.0,
    }
    # Acceptance is OOS net-LCB + min trades (not WR>60%).
    passed = bool(checks["is_min_trades_ok"] and checks["oos_min_trades_ok"]
                  and checks["oos_net_expectancy_lcb_ok"])
    return {"pass": passed, "checks": checks,
            "acceptance": "oos_net_expectancy_wilson_lb>0 and min_trades>=20/block",
            "win_threshold_legacy": 0.60}


def fee_drag(m: dict) -> dict:
    trades = m["trades"]
    gross = m["gross_pnl"]
    return {
        "fees": float(m["fees"]),
        "fee_per_trade": float(m["fees"] / trades) if trades else 0.0,
        "fee_to_abss_gross_pct": float(100.0 * m["fees"] / abs(gross)) if gross else None,
        "gross_per_trade": float(m["gross_pnl"] / trades) if trades else 0.0,
        "net_ev_per_trade": float(m["net_expectancy"]),
        "net_ev_lcb": float(m["net_expectancy_wilson_lb"]),
        "win_rate": float(m["win_rate"]),
    }


# ---------------------------------------------------------------------------
# Worker state
# ---------------------------------------------------------------------------
_STATE: dict = {}


def _init_worker():
    _STATE["market"] = build_market(use_cache=True)
    _STATE["feats"] = build_features(use_cache=True, label_horizon=HORIZON, with_outcome=True)
    _STATE["blocks"] = generate_monthly_blocks(2022, 1, 2026, 10)
    _STATE["sel"] = json.loads(
        (specs.ARTIFACTS_DIR / "baseline_monthly" / "selected_params_by_block.json").read_text())


def _params_for(label: str):
    return params.baseline_params(**_STATE["sel"][label])


def _fresh_model(variant, feats):
    return OnlineRewardModel(
        variant=variant,
        X={s: feats[s]["X"] for s in specs.SYMBOLS},
        close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
        labels={s: feats[s]["labels"][variant.label_kind] for s in specs.SYMBOLS},
        purge_bars=PURGE_BARS,
    )


def _run_window(market, feats, p, variant, start_ms: int, end_ms: int,
                alpha=None, calibrate: bool = False):
    model = _fresh_model(variant, feats)
    if variant.weighting == "slices" and alpha is not None:
        model.set_alpha(alpha)
    lo, hi = market.window(start_ms, end_ms)
    alpha_info = None
    if variant.weighting == "slices" and calibrate:
        out = precompute_plong(market, feats, model, start_ms, end_ms, collect_components=True)
        comps = out["components"]
        alpha_info = calibrate_slice_alpha(
            feats, comps, out["lo"], out["hi"],
            calib_cutoff_ms=end_ms - PURGE_BARS * specs.BAR_MS,
            label_kind=variant.label_kind)
        alpha = alpha_info["alpha"]
        plong = combined_plong(comps, alpha, out["lo"])
    else:
        plong = precompute_plong(market, feats, model, start_ms, end_ms)
    fn = make_gated_signal_fn(plong, lo, variant)
    bt = simulator.SMCBacktester(market, p, swing_cache={})
    res = bt.run(start_ms, end_ms, signal_fn=fn, collect_signals=False)
    for r in res["rounds"]:
        r["variant"] = variant.name
        r["label_kind"] = variant.label_kind
        r["weighting"] = variant.weighting
    return res["rounds"], res["legs"], alpha_info, alpha


def _run_block_mode(task) -> dict:
    mode, block_idx, keep_trades = task
    month = _STATE["blocks"][block_idx]
    feats = _STATE["feats"]
    market = _STATE["market"]
    label = month.to_dict()["label"]
    p = _params_for(label)
    variant = make_mode_variant(mode)
    is_start, is_end = month.is_windows[0]
    oos_start, oos_end = month.oos_windows[0]

    is_rounds, is_legs, alpha_info, alpha = _run_window(
        market, feats, p, variant, is_start, is_end, alpha=None, calibrate=True)
    oos_rounds, oos_legs, _, _ = _run_window(
        market, feats, p, variant, oos_start, oos_end,
        alpha=(alpha if variant.weighting == "slices" else None), calibrate=False)

    is_m = metrics.round_metrics(is_rounds)
    oos_m = metrics.round_metrics(oos_rounds)
    gate = net_gate_verdict(is_m, oos_m)
    return {
        "mode": mode, "block": label, "block_index": int(block_idx),
        "variant": variant.to_dict(),
        "selected_params": {"u_max": p.u_max, "c_max": p.c_max,
                            "min_score": dict(p.min_score) if isinstance(p.min_score, dict) else p.min_score,
                            "purge_bars": PURGE_BARS},
        "alpha_info": alpha_info,
        "is_metrics": is_m, "oos_metrics": oos_m, "gate": gate,
        "is_rounds": is_rounds, "oos_rounds": oos_rounds,
        "is_legs": is_legs if keep_trades else None,
        "oos_legs": oos_legs if keep_trades else None,
    }


# ---------------------------------------------------------------------------
# Causality task (runs inside a warm worker to reuse built features/market)
# ---------------------------------------------------------------------------
def _feature_shuffle(feats, symbol="BTCUSDT", n_probe=3) -> dict:
    import random
    random.seed(7)
    n = len(feats[symbol]["X"])
    probes = sorted(random.sample(range(2000, n - 2000), n_probe))
    df = D.load_bars(symbol, "15m")
    htf1 = D.load_higher_tf("1h")[symbol]
    htf4 = D.load_higher_tf("4h")[symbol]
    failures = []
    for p in probes:
        d2 = df.copy()
        d2.loc[p + 1:, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 3.7
        feat_mut = D.compute_raw_features(d2)
        alt = _symbol_features(feat_mut, htf1, htf4, label_horizon=HORIZON, with_outcome=True)
        for t in range(max(0, p - 5), p + 1):
            a, b = feats[symbol]["X"][t], alt["X"][t]
            if not np.allclose(a, b, rtol=0.0, atol=1e-9, equal_nan=True):
                failures.append({"probe": int(p), "t": int(t),
                                 "feature_diff": float(np.max(np.abs(a - b)))})
    return {"symbol": symbol, "probes": len(probes), "failures": failures[:10],
            "n_failures": len(failures), "pass": not failures}


def _label_maturity_probe(market, feats, mode: str, window=("2025-03-01", "2025-03-03")):
    """Instrumented probe: records every (decision_ts, outcome_close_ms) ingested
    by warmup() and step() through the real precompute gate path."""
    start_ms = int(pd.Timestamp(window[0], tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(window[1], tz="UTC").timestamp() * 1000)
    variant = make_mode_variant(mode)
    log = []
    model = OnlineRewardModel(
        variant=variant,
        X={s: feats[s]["X"] for s in specs.SYMBOLS},
        close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
        labels={s: feats[s]["labels"][variant.label_kind] for s in specs.SYMBOLS},
        purge_bars=PURGE_BARS, ingest_log=log)
    precompute_plong(market, feats, model, start_ms, end_ms)
    failures = []
    max_lead = -1e9
    n_warmup = n_step = 0
    records = []
    for phase, dt, oc in log:
        lead = (oc - dt) / specs.BAR_MS
        max_lead = max(max_lead, lead)
        if oc > dt:
            failures.append({"phase": phase, "decision_ts": int(dt),
                             "outcome_close_ms": int(oc), "lead_ts": int(oc - dt)})
        if phase == "warmup":
            n_warmup += 1
        else:
            n_step += 1
        records.append({"mode": mode, "phase": phase, "decision_ts": int(dt),
                        "outcome_close_ms": int(oc), "lead_bars": float(lead)})
    warmup_ok = bool(model._warmup_gated_max_outcome_ms < start_ms) if getattr(
        model, "_warmup_gated_max_outcome_ms", -1) >= 0 else False
    if not warmup_ok:
        failures.append({"phase": "warmup_gated_candidates",
                         "warmup_gated_max_outcome_ms": int(
                             getattr(model, "_warmup_gated_max_outcome_ms", -1)),
                         "window_start_ms": int(start_ms)})
    if max_lead < 0 and not failures:
        max_lead = 0.0
    return {
        "mode": mode, "variant": variant.to_dict(), "window": list(window),
        "purge_bars": PURGE_BARS, "window_start_ms": int(start_ms),
        "n_warmup_ingested": int(n_warmup), "n_step_ingested": int(n_step),
        "n_ingested_total": int(len(log)),
        "warmup_gated_candidates": int(getattr(model, "_warmup_gated_n", 0)),
        "warmup_gated_max_outcome_ms": int(getattr(model, "_warmup_gated_max_outcome_ms", -1)),
        "max_lead_bars": float(max_lead),
        "n_failures": len(failures), "failures": failures[:10],
        "pass": bool(len(failures) == 0 and max_lead <= 0.0),
    }, records


def _purge_sensitivity_probe(market, feats, slow_memory_bars: int = 300,
                             window=("2025-03-01", "2025-03-03")) -> dict:
    """Structural sensitivity: with purge_bars=300 (slow-memory sensitivity),
    warmup ingest only outcomes < window_start - (purge_bars - H) bars, and
    every step ingest only outcomes <= its decision timestamp."""
    start_ms = int(pd.Timestamp(window[0], tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(window[1], tz="UTC").timestamp() * 1000)
    variant = make_mode_variant("uniform")
    log = []
    model = OnlineRewardModel(
        variant=variant,
        X={s: feats[s]["X"] for s in specs.SYMBOLS},
        close_ms={s: feats[s]["close_ms"] for s in specs.SYMBOLS},
        labels={s: feats[s]["labels"][variant.label_kind] for s in specs.SYMBOLS},
        purge_bars=slow_memory_bars, ingest_log=log)
    precompute_plong(market, feats, model, start_ms, end_ms)
    cutoff = int(start_ms) - (slow_memory_bars - HORIZON) * specs.BAR_MS
    bad = [{"phase": ph, "decision_ts": int(dt), "outcome_close_ms": int(oc)}
           for ph, dt, oc in log
           if (ph == "warmup" and oc >= cutoff) or (ph != "warmup" and oc > dt)]
    return {
        "purge_bars": slow_memory_bars, "horizon": HORIZON, "window": list(window),
        "warmup_cutoff_ms": int(cutoff), "n_ingested": len(log),
        "n_warmup_ingested": int(sum(1 for ph, _, _ in log if ph == "warmup")),
        "n_step_ingested": int(sum(1 for ph, _, _ in log if ph != "warmup")),
        "n_failures": len(bad), "failures": bad[:10], "pass": not bad,
    }


def _run_causality_task(modes_for_probe) -> dict:
    feats = _STATE["feats"]
    market = _STATE["market"]
    out = {"feature_shuffle": _feature_shuffle(feats),
           "maturity_mutation_selftest": C.maturity_mutation_selftest(),
           "purge_sensitivity_300": _purge_sensitivity_probe(market, feats)}
    probes = {}
    records = []
    for m in modes_for_probe:
        pr, rec = _label_maturity_probe(market, feats, m)
        probes[m] = pr
        records.extend(rec)
    out["label_maturity"] = probes.get("uniform") or next(iter(probes.values()))
    out["label_maturity_all"] = probes
    out["_records"] = records
    return out


# ---------------------------------------------------------------------------
# Aggregation / outputs
# ---------------------------------------------------------------------------
def _aggregate_mode(results: list[dict], label: str | None = None) -> dict:
    is_rounds = [x for r in results for x in r["is_rounds"]]
    oos_rounds = [x for r in results for x in r["oos_rounds"]]
    is_m = metrics.round_metrics(is_rounds)
    oos_m = metrics.round_metrics(oos_rounds)
    return {
        "overall_is": is_m, "overall_oos": oos_m,
        "fee_drag_is": fee_drag(is_m), "fee_drag_oos": fee_drag(oos_m),
        "blocks_gate_pass_net_lcb": int(sum(1 for r in results if r["gate"]["pass"])),
        "blocks_oos_net_lcb_positive": int(sum(1 for r in results
                                               if r["oos_metrics"]["net_expectancy_wilson_lb"] > 0)),
        "blocks_oos_wr_above_60": int(sum(1 for r in results
                                          if r["oos_metrics"]["win_rate"] > 0.60)),
        "blocks": len(results),
        "min_trades_per_block": MIN_TRADES_PER_BLOCK,
        "aggregate_acceptance": {
            "oos_net_expectancy_lcb_ok": bool(oos_m["net_expectancy_wilson_lb"] > 0),
            "oos_min_trades_ok": bool(oos_m["trades"] >= MIN_TRADES_PER_BLOCK * len(results)),
            "min_total_trades": MIN_TRADES_PER_BLOCK * len(results),
            "pass": bool(oos_m["net_expectancy_wilson_lb"] > 0
                         and oos_m["trades"] >= MIN_TRADES_PER_BLOCK * len(results)),
        },
        "block_rows": [{
            "block": r["block"], "is_trades": r["is_metrics"]["trades"],
            "is_wr": r["is_metrics"]["win_rate"], "is_net_ev": r["is_metrics"]["net_expectancy"],
            "is_net_lcb": r["is_metrics"]["net_expectancy_wilson_lb"],
            "oos_trades": r["oos_metrics"]["trades"], "oos_wr": r["oos_metrics"]["win_rate"],
            "oos_net_ev": r["oos_metrics"]["net_expectancy"],
            "oos_net_lcb": r["oos_metrics"]["net_expectancy_wilson_lb"],
            "oos_fees": r["oos_metrics"]["fees"],
            "gate_pass": r["gate"]["pass"],
            "alpha": r["alpha_info"]["alpha"] if r.get("alpha_info") else None,
            "n_calib": r["alpha_info"]["n_calib"] if r.get("alpha_info") else None,
        } for r in results],
    }


def _link_legs(rounds: list[dict], legs: list[dict], split: str) -> list[dict]:
    key_to_rid = {}
    for ri, r in enumerate(rounds):
        key = (r["symbol"], int(r["entry_ts_ms"]), r["direction"])
        key_to_rid[key] = f"{split}_{ri}_{r['symbol']}_{r['entry_ts_ms']}"
    out = []
    for l in legs:
        key = (l["symbol"], int(l["entry_ts_ms"]), l["direction"])
        rid = key_to_rid.get(key)
        if rid is not None:
            l = dict(l)
            l["round_id"] = rid
            l["split"] = split
            out.append(l)
    return out


def _write_report(out_dir: Path, summary: dict):
    lines = []
    pr = summary["protocol"]
    lines.append("# Rework online v2 report")
    lines.append("")
    lines.append(f"Blocks: {pr['blocks']} ({pr['is_definition']} / {pr['oos_definition']}); "
                 f"artifacts: `{out_dir}`")
    lines.append(f"Label used for primary/recency comparison: **Label A (direction, H={HORIZON})**; "
                 f"Label B (outcome) compared on {len(pr.get('representative_label_months', []))} "
                 f"representative months.")
    lines.append(f"Purge/embargo: warmup outcome < window_start (decision bar <= start - {PURGE_BARS} bars = H); "
                 f"slice-alpha calibration cutoff = IS end - {PURGE_BARS} bars; purge_bars={PURGE_BARS}.")
    lines.append("")
    lines.append("## Commands")
    lines.append("```bash")
    lines.append("git merge master --no-edit  # imports smc/purge.py + extended smc/causality.py")
    lines.append("python3 -m unittest branches.rework_online.tests.test_label_maturity -v")
    lines.append("python3 -m pytest tests/test_purge.py -q")
    lines.append(f"python3 branches/rework_online/run_rework.py --workers "
                 f"{pr.get('workers', 2)} --modes {','.join(pr.get('modes', []))} "
                 f"--out {out_dir}")
    lines.append("```")
    lines.append("")
    lines.append("## Verdict")
    mc = summary.get("mode_comparison", {})
    uni = mc.get("uniform")
    if uni:
        u = uni["overall_oos"]
        lines.append(f"- uniform (Label A, primary): OOS n={u['trades']}, WR={u['win_rate']:.4f}, "
                     f"net EV={u['net_expectancy']:.2f}, net LCB={u['net_expectancy_wilson_lb']:.2f}, "
                     f"blocks passing net-LCB gate {uni['blocks_gate_pass_net_lcb']}/{uni['blocks']}.")
        for m in ("decay", "slices"):
            if m not in mc:
                continue
            r = mc[m]; o = r["overall_oos"]; d = r.get("vs_uniform", {})
            verdict = ("IMPROVES" if d.get("delta_oos_net_lcb", 0.0) > 0 else "does NOT improve")
            lines.append(f"- {m} {verdict} uniform on OOS net-EV LCB "
                         f"(delta EV={d.get('delta_oos_net_ev', 0.0):.2f}, "
                         f"delta LCB={d.get('delta_oos_net_lcb', 0.0):.2f}, "
                         f"delta WR={d.get('delta_oos_wr', 0.0):.4f}, "
                         f"delta blocks pass={d.get('delta_blocks_gate_pass', 0)}; "
                         f"n={o['trades']}, WR={o['win_rate']:.4f}, "
                         f"net EV={o['net_expectancy']:.2f}, net LCB={o['net_expectancy_wilson_lb']:.2f}).")
        rec = summary.get("recommendation")
        if rec:
            lines.append(f"- **Recommendation: {rec}**")
    lines.append("")
    lines.append("## Label maturity hard gate (instrumented)")
    lm = summary["causality"]["label_maturity_all"]
    lines.append("| mode | warmup ingested | step ingested | max_lead_bars | failures | pass |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for m, p in lm.items():
        lines.append(f"| {m} | {p['n_warmup_ingested']} | {p['n_step_ingested']} | "
                     f"{p['max_lead_bars']:.3f} | {p['n_failures']} | {p['pass']} |")
    lines.append("")
    lines.append("Probe uses the real `precompute_plong` gate path (warmup + cadence step); every "
                 "ingested `(decision_ts, outcome_close_ms)` pair is recorded in "
                 "`label_maturity_ingest.csv`. Assertion: failures==0 and max_lead_bars<=0 "
                 "(outcome bar closed at or before the decision timestamp).")
    st = summary["causality"].get("maturity_mutation_selftest")
    if st:
        lines.append(f"- leaky off-by-H selftest detected: {st.get('leaky_detected')}; "
                     f"correct ingester passes: {st.get('correct_passes')}; pass={st.get('pass')} "
                     f"(leaky max_lead_bars={st.get('leaky', {}).get('max_lead_bars')}, "
                     f"correct max_lead_bars={st.get('correct', {}).get('max_lead_bars')}).")
    ps = summary["causality"].get("purge_sensitivity_300")
    if ps:
        lines.append(f"- purge sensitivity (slow_memory_bars=300): warmup cutoff "
                     f"<= window_start - {(300 - HORIZON) * specs.BAR_MS} ms, "
                     f"n_ingested={ps['n_ingested']}, failures={ps['n_failures']}, pass={ps['pass']}.")
    lines.append("")
    lines.append("## Recency weighting comparison (purged monthly WF, IS=H1, OOS=H2)")
    lines.append("| mode | IS n | IS WR | IS net EV | OOS n | OOS WR | OOS net EV | OOS net EV LCB | OOS fees | OOS fee/trade | net-LCB gate blocks | legacy WR>60% blocks |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode, row in summary["mode_comparison"].items():
        i = row["overall_is"]; o = row["overall_oos"]; fd = row["fee_drag_oos"]
        lines.append(f"| {mode} | {i['trades']} | {i['win_rate']:.4f} | {i['net_expectancy']:.2f} | "
                     f"{o['trades']} | {o['win_rate']:.4f} | "
                     f"{o['net_expectancy']:.2f} | {o['net_expectancy_wilson_lb']:.2f} | "
                     f"{o['fees']:.0f} | {fd['fee_per_trade']:.2f} | "
                     f"{row['blocks_gate_pass_net_lcb']}/{row['blocks']} | "
                     f"{row['blocks_oos_wr_above_60']}/{row['blocks']} |")
    lines.append("")
    lines.append("IS metrics and full per-block rows are in `summary.json` (`mode_comparison`). "
                 "Acceptance uses OOS net expectancy LCB > 0 + >=20 trades/block; "
                 "`protocol.win_threshold=0.60` is retained only for audit compatibility "
                 "(WR>60% is NOT the gate).")
    lines.append("")
    lines.append("## Label alignment comparison (representative 6 months)")
    lc = summary.get("label_comparison")
    if lc:
        lines.append(f"Months: {', '.join(lc['months'])} (uniform weighting, same gate params/purge; "
                     "training label matches evaluation label family per run).")
        lines.append("| label | IS n | OOS n | OOS WR | OOS net EV | OOS net EV LCB | OOS fees | net-LCB gate blocks |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, row in lc["labels"].items():
            i = row["overall_is"]; o = row["overall_oos"]
            lines.append(f"| {key} | {i['trades']} | {o['trades']} | {o['win_rate']:.4f} | "
                         f"{o['net_expectancy']:.2f} | {o['net_expectancy_wilson_lb']:.2f} | "
                         f"{o['fees']:.0f} | {row['blocks_gate_pass_net_lcb']}/{row['blocks']} |")
    else:
        lines.append("Not run in this invocation.")
    lines.append("")
    lines.append("## Primary (uniform / Label A) summary & gate counts")
    lines.append(f"- IS: trades={summary['overall_is']['trades']}, WR={summary['overall_is']['win_rate']:.4f}, "
                 f"net={summary['overall_is']['net_pnl']:.2f}, net EV={summary['overall_is']['net_expectancy']:.2f}, "
                 f"net LCB={summary['overall_is']['net_expectancy_wilson_lb']:.2f}")
    lines.append(f"- OOS: trades={summary['overall_oos']['trades']}, WR={summary['overall_oos']['win_rate']:.4f}, "
                 f"net={summary['overall_oos']['net_pnl']:.2f}, net EV={summary['overall_oos']['net_expectancy']:.2f}, "
                 f"net LCB={summary['overall_oos']['net_expectancy_wilson_lb']:.2f}")
    lines.append(f"- blocks passing net-LCB gate (IS+OOS min trades & OOS net LCB>0): "
                 f"{summary['blocks_gate_pass']}/{pr['blocks']}")
    ng = summary.get("net_gate_metrics", {})
    lines.append(f"- aggregate acceptance: {json.dumps(ng.get('aggregate_acceptance'))}")
    lines.append(f"- blocks OOS net LCB>0: {sum(1 for b in mc.get('uniform', {}).get('block_rows', []) if b['oos_net_lcb'] > 0)}"
                 f"/{pr['blocks']}; blocks OOS WR>60% (legacy, not gated): "
                 f"{summary.get('blocks_oos_above_60', 0)}/{pr['blocks']}")
    lines.append(f"- blocks passing legacy WR>60% gate: {summary.get('blocks_gate_pass_legacy_wr', 0)}")
    lines.append("")
    lines.append("## Artifact audit / trade causality")
    lines.append(f"- trade_causality: {summary['causality']['trade_causality']['pass']} "
                 f"(n_rounds={summary['causality']['trade_causality']['n_rounds']}, "
                 f"failures={summary['causality']['trade_causality']['n_failures']})")
    au = summary.get("artifact_audit")
    if au:
        lines.append(f"- audit_artifact_dir: pass={au.get('pass')}, checks={json.dumps(au.get('checks', {}))}")
    lines.append(f"- causality.pass: {summary['causality'].get('pass')}")
    lines.append(f"- artifacts: summary.json, is_trades.csv, oos_trades.csv, all_trades.csv, legs.csv, "
                 f"selected_params_by_block.json, causality.json, label_maturity_ingest.csv, REPORT.md")
    lines.append("")
    lines.append("## Negative findings / limitations")
    for note in summary.get("negative_findings", []):
        lines.append(f"- {note}")
    for note in summary.get("limitations", []):
        lines.append(f"- {note}")
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default=str(OUT_DEFAULT))
    ap.add_argument("--modes", type=str, default="uniform,decay,slices")
    ap.add_argument("--blocks", type=str, default="all", help="all or start:end (block index range)")
    ap.add_argument("--label-months", type=str, default=",".join(REP_MONTHS))
    ap.add_argument("--skip-causality", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODE_SPECS:
            raise SystemExit(f"unknown mode {m}")
    blocks = generate_monthly_blocks(2022, 1, 2026, 10)
    if args.blocks != "all":
        a, b = map(int, args.blocks.split(":"))
        block_ids = list(range(a, min(b, len(blocks))))
    else:
        block_ids = list(range(len(blocks)))
    labels_by_idx = {i: blocks[i].to_dict()["label"] for i in range(len(blocks))}
    rep_months = [x.strip() for x in args.label_months.split(",") if x.strip()]
    rep_ids = [i for i, l in labels_by_idx.items() if l in rep_months]

    t0 = time.time()
    tasks = []
    for mode in modes:
        for bi in block_ids:
            tasks.append((mode, bi, mode == "uniform"))
    # Label B comparison on representative months (only if uniform primary runs there)
    if "uniform" in modes and "outcome_uniform" not in modes and rep_ids:
        for bi in rep_ids:
            if bi in block_ids:
                tasks.append(("outcome_uniform", bi, False))
    print(f"blocks={len(block_ids)} modes={modes} rep_ids={rep_ids} tasks={len(tasks)} workers={args.workers}",
          flush=True)

    block_tasks = [t for t in tasks if t[0] != "__causality__"]
    results_by_mode: dict[str, list[dict]] = {}
    causality_raw = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        # submit everything up front so workers run truly concurrently
        causality_future = (ex.submit(_run_causality_task, modes[:3])
                            if not args.skip_causality else None)
        futures = [ex.submit(_run_block_mode, t) for t in block_tasks]
        for fut in futures:
            r = fut.result()
            results_by_mode.setdefault(r["mode"], []).append(r)
            if r["mode"] in modes:
                print(f"{r['mode']:14s} {r['block']} IS n={r['is_metrics']['trades']} "
                      f"ev={r['is_metrics']['net_expectancy']:.1f} | OOS n={r['oos_metrics']['trades']} "
                      f"ev={r['oos_metrics']['net_expectancy']:.1f} "
                      f"lcb={r['oos_metrics']['net_expectancy_wilson_lb']:.1f} "
                      f"gate={r['gate']['pass']}", flush=True)
        if causality_future is not None:
            causality_raw = causality_future.result()
    print(f"runs done in {time.time()-t0:.1f}s", flush=True)
    del tasks

    for m in results_by_mode:
        results_by_mode[m].sort(key=lambda r: r["block_index"])

    # Primary = uniform direction
    primary_mode = "uniform" if "uniform" in results_by_mode else modes[0]
    primary_results = results_by_mode[primary_mode]
    prim_is = [x for r in primary_results for x in r["is_rounds"]]
    prim_oos = [x for r in primary_results for x in r["oos_rounds"]]
    overall_is = metrics.round_metrics(prim_is)
    overall_oos = metrics.round_metrics(prim_oos)
    blocks_gate_pass = int(sum(1 for r in primary_results if r["gate"]["pass"]))
    legacy_wr_pass = int(sum(1 for r in primary_results
                             if r["is_metrics"]["trades"] >= MIN_TRADES_PER_BLOCK
                             and r["oos_metrics"]["trades"] >= MIN_TRADES_PER_BLOCK
                             and r["is_metrics"]["win_rate"] > 0.60
                             and r["oos_metrics"]["win_rate"] > 0.60))

    # mode comparison (same block set as primary)
    mode_comparison = {}
    for mode, rows in results_by_mode.items():
        if mode not in modes:
            continue
        mode_comparison[mode] = _aggregate_mode(rows)
    if "uniform" in mode_comparison:
        base_u = mode_comparison["uniform"]
        for m, row in mode_comparison.items():
            if m == "uniform":
                continue
            row["vs_uniform"] = {
                "delta_oos_net_ev": float(row["overall_oos"]["net_expectancy"]
                                          - base_u["overall_oos"]["net_expectancy"]),
                "delta_oos_net_lcb": float(row["overall_oos"]["net_expectancy_wilson_lb"]
                                           - base_u["overall_oos"]["net_expectancy_wilson_lb"]),
                "delta_oos_wr": float(row["overall_oos"]["win_rate"]
                                      - base_u["overall_oos"]["win_rate"]),
                "delta_oos_trades": int(row["overall_oos"]["trades"]
                                        - base_u["overall_oos"]["trades"]),
                "delta_blocks_gate_pass": int(row["blocks_gate_pass_net_lcb"]
                                              - base_u["blocks_gate_pass_net_lcb"]),
            }

    # label comparison: direction uniform vs outcome_uniform on rep blocks
    label_comparison = None
    if "outcome_uniform" in results_by_mode and rep_ids:
        dir_rows = [r for r in results_by_mode.get("uniform", []) if r["block_index"] in rep_ids]
        out_rows = [r for r in results_by_mode["outcome_uniform"] if r["block_index"] in rep_ids]
        if dir_rows and out_rows:
            label_comparison = {
                "months": rep_months,
                "labels": {
                    "A_direction": _aggregate_mode(dir_rows),
                    "B_outcome": _aggregate_mode(out_rows),
                },
            }

    # causality (from worker)
    trade_causality = C.check_trade_causality(prim_is + prim_oos)
    causality = {}
    ingest_records = []
    if causality_raw is not None:
        ingest_records = causality_raw.pop("_records")
        causality.update(causality_raw)
    causality["trade_causality"] = trade_causality
    causality["label_alignment"] = {
        "primary_label": "A_direction (sign of H=4 forward return)",
        "outcome_label": "B_outcome (first-touch TP1 vs SL within H=4 bars, conservative same-bar SL, resolved touches only)",
        "comparison_note": "uniform-weight label A vs B compared on representative 6-month window set; "
                           "no silent mixing: training label matches evaluation label family per run.",
    }
    causality["purge_boundary"] = {
        "purge_bars": PURGE_BARS, "horizon": HORIZON,
        "warmup_rule": "outcome_close_ms < window_start (strict)",
        "calibration_rule": "outcome_close_ms <= IS_end - purge_bars*BAR_MS",
        "sensitivity_slow_memory": causality.get("purge_sensitivity_300"),
    }
    causality["note"] = ("Instrumented label_maturity_probe records every ingested (decision_ts, "
                         "outcome_close_ms) through the real warmup+step gate precompute path; "
                         "asserts failures==0 and max_lead_bars<=0.")

    # selected params by block
    sel_by_block = {}
    for bi in sorted({r["block_index"] for rows in results_by_mode.values() for r in rows}):
        label = labels_by_idx[bi]
        entry = {"purge_bars": PURGE_BARS, "modes": {}}
        for mode, rows in results_by_mode.items():
            for r in rows:
                if r["block_index"] != bi:
                    continue
                entry["u_max"] = r["selected_params"]["u_max"]
                entry["c_max"] = r["selected_params"]["c_max"]
                entry["min_score"] = r["selected_params"]["min_score"]
                md = {"variant": r["variant"]}
                if r.get("alpha_info"):
                    md["alpha_calibration"] = r["alpha_info"]
                entry["modes"][mode] = md
        sel_by_block[label] = entry

    summary = {
        "protocol": {
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "blocks": len(primary_results),
            "block_labels": [r["block"] for r in primary_results],
            "is_definition": "H1 (days 1-15) of each month",
            "oos_definition": "H2 (days 16-end) of each month",
            "retrain": "strict monthly (58 months); gate params frozen from baseline_monthly IS",
            "selection": f"primary {primary_mode}; label A direction; recency modes compared on same WF",
            "win_threshold": 0.60,
            "acceptance": {
                "criterion": "OOS net_expectancy_wilson_lb > 0 and >=20 trades per block",
                "min_trades_per_block": MIN_TRADES_PER_BLOCK,
                "win_threshold_legacy": 0.60,
                "note": "win_threshold kept for audit compatibility only; WR>60% is not the gate",
            },
            "initial_equity": 100000.0,
            "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4,
                     "taker_bps": specs.TAKER_FEE_RATE * 1e4},
            "intrabar_mode": "conservative", "portfolio_mode": "batch",
            "label_used_primary": "A_direction (sign of H=4 forward return)",
            "label_used_outcome": "B_outcome (first-touch TP1 vs SL within H=4 bars)",
            "purge_bars": PURGE_BARS, "horizon": HORIZON,
            "model": "pooled log-loss SGD (alpha=1e-4, balanced, window-local scaler)",
            "modes": modes,
            "workers": args.workers,
            "representative_label_months": rep_months,
        },
        "overall_is": overall_is,
        "overall_oos": overall_oos,
        "blocks_gate_pass": blocks_gate_pass,
        "blocks_gate_pass_legacy_wr": legacy_wr_pass,
        "blocks_is_above_60": int(sum(1 for r in primary_results if r["is_metrics"]["win_rate"] > 0.60)),
        "blocks_oos_above_60": int(sum(1 for r in primary_results if r["oos_metrics"]["win_rate"] > 0.60)),
        "net_gate_metrics": {
            "acceptance": "OOS net_expectancy_wilson_lb > 0 + min trades/block",
            "min_trades_per_block": MIN_TRADES_PER_BLOCK,
            "blocks_pass_net_lcb": blocks_gate_pass,
            "blocks_total": len(primary_results),
            "aggregate_acceptance": mode_comparison.get(primary_mode, {}).get("aggregate_acceptance"),
            "primary_fee_drag_is": fee_drag(overall_is),
            "primary_fee_drag_oos": fee_drag(overall_oos),
        },
        "mode_comparison": mode_comparison,
        "label_comparison": label_comparison,
        "primary_mode": primary_mode,
        "causality": causality,
        "negative_findings": [],
        "limitations": [
            "Label B (outcome) is evaluated on a representative 6-month set, not all 58 months.",
            "Slices ensemble alpha calibration uses IS matured labels (log-loss), purged by H bars; "
            "no OOS calibration.",
            f"Slice fits use a deterministic stride subsample capped at SLICE_FIT_CAP={SLICE_FIT_CAP} "
            "samples to bound compute (the 24m slice still spans 24 months); uniform/decay fits are unchanged.",
            "Frozen gate params are reused from baseline_monthly IS selection; not re-selected.",
            "Slow-memory purge (300 bars) is verified structurally in causality.json, not re-run across "
            "all 58 months (primary purge = H = 4 bars).",
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # populate negative findings from comparison
    uni = mode_comparison.get("uniform")
    if uni:
        base_lcb = uni["overall_oos"]["net_expectancy_wilson_lb"]
        for m in ("decay", "slices"):
            if m in mode_comparison:
                diff = mode_comparison[m]["overall_oos"]["net_expectancy_wilson_lb"] - base_lcb
                if diff <= 0:
                    summary["negative_findings"].append(
                        f"{m} OOS net-EV LCB does not improve over uniform "
                        f"({mode_comparison[m]['overall_oos']['net_expectancy_wilson_lb']:.2f} vs "
                        f"{base_lcb:.2f}); prefer dropping complexity.")
                else:
                    summary["negative_findings"].append(
                        f"{m} OOS net-EV LCB improves over uniform by {diff:.2f}; check per-block "
                        f"stability before adopting (blocks pass {mode_comparison[m]['blocks_gate_pass_net_lcb']} "
                        f"vs {uni['blocks_gate_pass_net_lcb']}).")
    if label_comparison:
        a = label_comparison["labels"]["A_direction"]["overall_oos"]
        b = label_comparison["labels"]["B_outcome"]["overall_oos"]
        if b["net_expectancy_wilson_lb"] <= a["net_expectancy_wilson_lb"]:
            summary["negative_findings"].append(
                f"Label B outcome does not beat Label A direction on representative months "
                f"(OOS net LCB {b['net_expectancy_wilson_lb']:.2f} vs {a['net_expectancy_wilson_lb']:.2f}; "
                f"trades {b['trades']} vs {a['trades']}).")
        else:
            summary["negative_findings"].append(
                f"Label B outcome beats Label A direction on representative months "
                f"(OOS net LCB {b['net_expectancy_wilson_lb']:.2f} vs {a['net_expectancy_wilson_lb']:.2f}; "
                f"trades {b['trades']} vs {a['trades']}) but was only run on {len(rep_months)} months.")
    if uni:
        base_lcb = uni["overall_oos"]["net_expectancy_wilson_lb"]
        improved = [m for m in ("decay", "slices")
                    if m in mode_comparison
                    and mode_comparison[m]["overall_oos"]["net_expectancy_wilson_lb"] > base_lcb]
        if improved:
            summary["recommendation"] = (
                "OOS net-EV LCB improves over uniform for " + ", ".join(improved)
                + "; check per-block stability before adopting, otherwise keep uniform Label A")
        else:
            summary["recommendation"] = (
                "no OOS net-EV LCB improvement over uniform from decay or the 4-slice ensemble; "
                "drop the added complexity and keep the uniform Label-A model")
    else:
        summary["recommendation"] = "no uniform baseline in mode_comparison"

    # write trades / legs for primary mode
    prim_all = [dict(x, split="IS") for x in prim_is] + [dict(x, split="OOS") for x in prim_oos]
    is_df = pd.DataFrame(prim_is)
    oos_df = pd.DataFrame(prim_oos)
    is_df.to_csv(out_dir / "is_trades.csv", index=False)
    oos_df.to_csv(out_dir / "oos_trades.csv", index=False)
    pd.DataFrame(prim_all).to_csv(out_dir / "all_trades.csv", index=False)
    prim_legs_is = [l for r in primary_results for l in (r["is_legs"] or [])]
    prim_legs_oos = [l for r in primary_results for l in (r["oos_legs"] or [])]
    legs_rows = _link_legs(prim_is, prim_legs_is, "IS") + _link_legs(prim_oos, prim_legs_oos, "OOS")
    if legs_rows:
        pd.DataFrame(legs_rows).to_csv(out_dir / "legs.csv", index=False)
    else:
        pd.DataFrame(columns=["round_id", "split", "symbol", "direction", "entry_ts_ms",
                              "exit_ts_ms", "exit_px", "qty", "reason", "maker",
                              "gross_pnl", "fee", "net_pnl"]).to_csv(out_dir / "legs.csv", index=False)

    # write artifacts
    (out_dir / "selected_params_by_block.json").write_text(
        json.dumps(sel_by_block, indent=2, ensure_ascii=False), encoding="utf-8")
    if ingest_records:
        pd.DataFrame(ingest_records).to_csv(out_dir / "label_maturity_ingest.csv", index=False)
    (out_dir / "causality.json").write_text(
        json.dumps(causality, indent=2, ensure_ascii=False), encoding="utf-8")

    # artifact audit (needs summary.json on disk first)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        audit = C.audit_artifact_dir(out_dir)
    except Exception as e:  # pragma: no cover
        audit = {"pass": False, "error": repr(e)}
    summary["artifact_audit"] = audit
    causality["artifact_audit"] = audit
    causality["pass"] = bool(
        causality.get("feature_shuffle", {}).get("pass", False)
        and trade_causality["pass"]
        and all(v.get("pass", False) for v in causality.get("label_maturity_all", {}).values())
        and causality.get("maturity_mutation_selftest", {}).get("pass", False)
        and causality.get("purge_sensitivity_300", {}).get("pass", False)
        and audit.get("pass", False))
    summary["causality"] = causality
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "causality.json").write_text(
        json.dumps(causality, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report(out_dir, summary)

    print(json.dumps({
        "overall_is": {k: float(overall_is[k]) for k in ("trades", "win_rate", "net_pnl",
                                                         "net_expectancy", "net_expectancy_wilson_lb")},
        "overall_oos": {k: float(overall_oos[k]) for k in ("trades", "win_rate", "net_pnl",
                                                           "net_expectancy", "net_expectancy_wilson_lb")},
        "blocks_gate_pass": blocks_gate_pass,
        "modes": {m: {
            "oos_trades": v["overall_oos"]["trades"],
            "oos_wr": v["overall_oos"]["win_rate"],
            "oos_net_ev": v["overall_oos"]["net_expectancy"],
            "oos_net_lcb": v["overall_oos"]["net_expectancy_wilson_lb"],
            "oos_fees": v["overall_oos"]["fees"],
            "blocks_pass": v["blocks_gate_pass_net_lcb"],
        } for m, v in mode_comparison.items()},
        "label_comparison": {k: {
            "oos_trades": v["overall_oos"]["trades"],
            "oos_wr": v["overall_oos"]["win_rate"],
            "oos_net_lcb": v["overall_oos"]["net_expectancy_wilson_lb"],
        } for k, v in (label_comparison["labels"].items() if label_comparison else [])},
        "causality_pass": causality["pass"],
        "artifact_audit_pass": audit.get("pass"),
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
