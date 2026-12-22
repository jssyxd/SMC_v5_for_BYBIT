#!/usr/bin/env python3
"""Credal Transformer-inspired overfit / anti-hallucination audit for factor results.

This is an audit analogy, not the Credal Transformer architecture: yearly folds,
symbols and block-bootstrap replicates form an empirical credal set of edge
estimates; vacuity/disagreement and abstention replace a single point estimate.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc import causality, data, specs  # noqa: E402
from smc.purge import eligible_indices, purge_mask  # noqa: E402
from branches.rework_factors import pipeline  # noqa: E402
from branches.rework_factors.factors import compute_factors  # noqa: E402

DEFAULT_OUT = specs.ARTIFACTS_DIR / "rework" / "factor_credal"
TOL = 1e-6


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-recompute", action="store_true")
    args = ap.parse_args()
    out = args.out
    t0 = time.time()

    factor_scores = _load_json(out / "factor_scores.json")
    selected = _load_json(out / "selected_factors.json")
    catalog_csv = pd.read_csv(out / "factor_catalog.csv")
    meta = factor_scores["meta"]
    pipeline.BOOTSTRAP_DRAWS = int(meta["bootstrap_draws"])
    pipeline.PERMUTATION_DRAWS = int(meta["permutation_draws"])

    res = pipeline.build_all(verbose=False)
    names = res["meta"]["catalog_names"]
    ext_names = names + ["ENSEMBLE_SELECTED"]
    symbols = res["meta"]["symbols"]
    H = int(res["meta"]["horizon_bars"])
    BAR = int(res["meta"]["bar_ms"])

    checks: dict[str, dict] = {}

    # 1. Artifact vs fresh deterministic recomputation (anti-hallucination drift check).
    mismatches: list[str] = []
    if len(catalog_csv) != len(res["catalog"]):
        mismatches.append(f"catalog rows {len(catalog_csv)} != {len(res['catalog'])}")
    else:
        if list(catalog_csv["factor"]) != names:
            mismatches.append("catalog factor order/names mismatch")
    if meta["factor_count"] != len(names):
        mismatches.append("factor_count mismatch")
    if factor_scores["meta"]["survivors"] != res["survivors"]:
        mismatches.append("survivors mismatch")
    if len(factor_scores["folds"]) != len(res["folds"]):
        mismatches.append("fold count mismatch")
    for af, rf in zip(factor_scores["folds"], res["folds"]):
        if af["test_year"] != rf["test_year"]:
            mismatches.append("fold year mismatch")
        if af["selection"]["selected"] != rf["selection"]["selected"]:
            mismatches.append(f"{rf['test_year']} selected mismatch")
        for nm in names:
            for split in ("is", "oos"):
                a = af["factors"][nm][split]
                r = rf["factors"][nm][split]
                for key in ("trades", "gross_ev_bps", "cost_bps", "net_ev_bps",
                            "hit_rate", "net_win_rate", "ic_spearman"):
                    if not _close(a[key], r[key], 1e-5):
                        mismatches.append(f"{rf['test_year']} {nm} {split} {key} mismatch")
                        break
        for key in ("net_ev_bps", "gross_ev_bps", "cost_bps", "trades"):
            if not _close(af["ensemble"]["oos"][key], rf["ensemble"]["oos"][key], 1e-5):
                mismatches.append(f"{rf['test_year']} ensemble {key} mismatch")
    for nm in ext_names:
        a = factor_scores["pooled_oos"][nm]
        r = res["pooled_oos"][nm]
        for key in ("trades", "gross_ev_bps", "cost_bps", "net_ev_bps"):
            if not _close(a[key], r[key], 1e-5):
                mismatches.append(f"pooled {nm} {key} mismatch")
    if selected["survivors"] != res["survivors"]:
        mismatches.append("selected_factors survivors mismatch")
    checks["artifact_consistency"] = {
        "pass": not mismatches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
        "note": "Fresh deterministic recomputation of catalog/fold/pooled metrics vs saved JSON.",
    }

    # 2. Label maturity: outcome close_ms[j+H] must be closed before ingest/eval cutoff.
    bars = {s: data.load_bars(s, "15m", validate=False) for s in symbols}
    maturity_failures: list[dict] = []
    purge_failures: list[dict] = []
    allowed_probe_records: list[dict] = []
    for fold in res["folds"]:
        year = int(fold["test_year"])
        test_start = int(fold["test_start_ms"])
        test_end = int(fold["test_end_ms"])
        cutoff = test_start - H * BAR
        for sym in symbols:
            close_ms = bars[sym]["close_ms"].to_numpy(dtype=np.int64)
            n = len(close_ms)
            fi = pipeline.fold_sample_indices(close_ms, n, test_start, test_end)
            j_is, j_oos = fi["j_is"], fi["j_oos"]
            is_out = close_ms[j_is + H]
            oos_dec = close_ms[j_oos]
            oos_out = close_ms[j_oos + H]
            if not (np.all(is_out <= fi["train_end_ms"]) and np.all(is_out <= cutoff)):
                maturity_failures.append({"fold": year, "symbol": sym, "type": "is_label_unmatured"})
            elig = eligible_indices(close_ms, cutoff, H)
            if not np.isin(j_is, elig).all():
                maturity_failures.append({"fold": year, "symbol": sym, "type": "is_not_eligible"})
            if not np.all(oos_dec >= test_start):
                maturity_failures.append({"fold": year, "symbol": sym, "type": "oos_decision_before_test"})
            if not np.all(oos_out <= test_end):
                maturity_failures.append({"fold": year, "symbol": sym, "type": "oos_label_after_test_end"})
            allowed_probe_records.append({
                "decision_ts_ms": int(cutoff), "outcome_close_ms": int(is_out.max())})
            allowed_probe_records.append({
                "decision_ts_ms": int(test_end), "outcome_close_ms": int(oos_out.max())})

            pm = purge_mask(close_ms, cutoff, test_start, H, bar_ms=BAR)
            if not pm["ok"] or int(pm["purge_bars"]) < H:
                purge_failures.append({
                    "fold": year, "symbol": sym, "pm_ok": bool(pm["ok"]),
                    "purge_bars": int(pm["purge_bars"]), "violations": pm["violations"],
                })
            gap_ms = test_start - cutoff
            if gap_ms < H * BAR or int(fi["purge_bars"]) < H:
                purge_failures.append({"fold": year, "symbol": sym, "type": "short_embargo"})
            if not fi["purge_ok"]:
                purge_failures.append({"fold": year, "symbol": sym, "type": "purge_mask_not_ok",
                                       "violations": fi["purge_violations"]})
    probe = causality.label_maturity_probe(allowed_probe_records)
    selftest = causality.maturity_mutation_selftest()
    checks["label_maturity"] = {
        "pass": (not maturity_failures) and probe["pass"] and selftest["pass"],
        "n_records_checked": len(allowed_probe_records),
        "n_failures": len(maturity_failures),
        "failures": maturity_failures[:20],
        "label_maturity_probe_pass": bool(probe["pass"]),
        "max_lead_bars": float(probe["max_lead_bars"]),
        "leaky_off_by_H_selftest_pass": bool(selftest["pass"]),
        "definition": "label for j uses open[j+H+1]/open[j+1]; outcome known at close_ms[j+H]; IS ingest cutoff = test_start - H bars.",
    }
    checks["purge_embargo"] = {
        "pass": not purge_failures,
        "n_failures": len(purge_failures),
        "failures": purge_failures[:20],
        "purge_bars_required_min": H,
        "note": "IS train_end = test_start - H*bar_ms; purge_mask requires gap >= H bars; IS outcomes <= cutoff; OOS decisions >= test_start.",
    }

    # 2b. Factor causality: mutate all bars after each probe; features <= probe unchanged.
    df_c = bars[symbols[0]].iloc[:1600][
        ["timestamp", "open", "high", "low", "close", "volume", "close_ms"]].copy()
    probes = [600, 1000, 1400]
    fm = causality.feature_future_mutilation_test(
        lambda d: compute_factors(d)[0], df_c, probes)
    checks["factor_causality"] = {
        "pass": bool(fm["pass"]),
        "symbol": symbols[0],
        "probes": probes,
        "n_failures": int(fm["n_failures"]),
        "failures": fm["failures"][:20],
        "note": "All 62 factors recomputed after multiplying OHLCV bars p+1.. by 3.7; rows 0..p must be unchanged.",
    }

    # 3. IS-only selection and OOS untouched.
    selection_failures: list[dict] = []
    for fold in res["folds"]:
        is_metrics = {nm: fold["factors"][nm]["is"] for nm in names}
        sel, elig, top_net = pipeline._select_from_is(is_metrics, names)
        if sel != fold["selection"]["selected"]:
            selection_failures.append({"fold": fold["test_year"], "type": "selection_mismatch"})
        if fold["train_end_ms"] >= fold["test_start_ms"]:
            selection_failures.append({"fold": fold["test_year"], "type": "train_not_before_test"})
        for nm in names:
            is_ic = fold["factors"][nm]["is"]["ic_spearman"]
            expected = 1.0 if is_ic > 0 else (-1.0 if is_ic < 0 else 0.0)
            if not _close(fold["frozen"]["orientations"][nm], expected, 1e-12):
                selection_failures.append({"fold": fold["test_year"], "factor": nm,
                                           "type": "orientation_not_from_is_ic"})
        if fold["selection"]["selected"] != [
            nm for nm in fold["selection"]["eligible"]
            if nm in fold["selection"]["selected"]
        ]:
            # Selected order is ranking order, so this only verifies subset membership.
            selection_failures.append({"fold": fold["test_year"], "type": "selected_not_subset"})
    checks["is_only_selection"] = {
        "pass": not selection_failures,
        "n_failures": len(selection_failures),
        "failures": selection_failures[:20],
        "note": "Selection recomputed from IS metrics only; frozen orientation must equal sign(IS Spearman IC).",
    }

    # 4. Cost inclusion identity and cost drag.
    cost_failures: list[dict] = []
    cost_killed = 0
    cost_checked = 0
    for nm in ext_names:
        pooled = res["pooled_oos"][nm]
        if pooled["trades"] > 0:
            cost_checked += 1
            if not _close(pooled["net_ev_bps"], pooled["gross_ev_bps"] - pooled["cost_bps"], 1e-5):
                cost_failures.append({"name": nm, "type": "pooled_net_gross_cost"})
            if not _close(pooled["net_ev_per_period_bps"],
                          pooled["net_ev_bps"] * pooled["active_frac"], 1e-5):
                cost_failures.append({"name": nm, "type": "pooled_per_period_identity"})
            if not (pooled["cost_bps"] > 0):
                cost_failures.append({"name": nm, "type": "nonpositive_cost"})
            if pooled["gross_ev_bps"] > 0 and pooled["net_ev_bps"] <= 0:
                cost_killed += 1
    for fold in res["folds"]:
        for nm in names:
            for split in ("is", "oos"):
                m = fold["factors"][nm][split]
                if m["trades"] > 0 and not _close(m["net_ev_bps"], m["gross_ev_bps"] - m["cost_bps"], 1e-5):
                    cost_failures.append({"fold": fold["test_year"], "name": nm, "split": split,
                                          "type": "fold_net_gross_cost"})
    expected_cost_bps = float(res["meta"]["cost_one_way_bps"])
    if not _close(expected_cost_bps, 6.5, 1e-9):
        cost_failures.append({"type": "unexpected_cost_bps", "value": expected_cost_bps})
    checks["cost_inclusion"] = {
        "pass": not cost_failures,
        "n_failures": len(cost_failures),
        "failures": cost_failures[:20],
        "cost_one_way_bps": expected_cost_bps,
        "cost_assumption": res["meta"]["cost_assumption"],
        "factors_checked": cost_checked,
        "factors_with_positive_gross_but_nonpositive_net": cost_killed,
        "note": "net_ev_bps == gross_ev_bps - cost_bps checked for every fold/split and pooled; costs >0.",
    }

    # 5. Regime / fold stability and credal-style uncertainty.
    stability_failures: list[dict] = []
    for nm in ext_names:
        if nm == "ENSEMBLE_SELECTED":
            continue
        a = factor_scores["uncertainty"][nm]
        r = res["uncertainty"][nm]
        for key in ("positive_folds_net", "positive_folds_ic"):
            if a[key] != r[key]:
                stability_failures.append({"factor": nm, "key": key})
        for key in ("ic_symbol_fold_vacuity", "ic_credal_width", "fold_net_range_bps"):
            if not _close(a[key], r[key], 1e-5):
                stability_failures.append({"factor": nm, "key": key})
    ic_vacuity = [res["uncertainty"][nm]["ic_symbol_fold_vacuity"] for nm in names]
    credal_width = [res["uncertainty"][nm]["ic_credal_width"] for nm in names]
    pos_ic_all = [nm for nm in names if res["uncertainty"][nm]["positive_folds_ic"] == 4]
    pos_net_all = [nm for nm in names if res["uncertainty"][nm]["positive_folds_net"] == 4]
    checks["regime_stability"] = {
        "pass": not stability_failures,
        "n_failures": len(stability_failures),
        "failures": stability_failures[:20],
        "mean_ic_symbol_fold_vacuity": float(np.mean(ic_vacuity)) if ic_vacuity else 0.0,
        "median_ic_credal_width": float(np.median(credal_width)) if credal_width else 0.0,
        "factors_positive_oos_ic_all_4_folds": pos_ic_all,
        "factors_positive_oos_net_all_4_folds": pos_net_all,
        "note": "Empirical credal set = 4 yearly folds x 4 symbols; vacuity = share of estimates <=0; width = p95-p05 IC.",
    }

    # 6. Multiple-hypothesis / selection-overfit guard.
    null = res["null_permutation"]
    null_by = null["by_factor"]
    max_obs = max((abs(null_by[nm]["observed_pooled_spearman_ic"]) for nm in names), default=0.0)
    fw_pass = [nm for nm in names if null_by[nm]["familywise_pass"]]
    mh_failures: list[str] = []
    if len(names) != res["meta"]["factor_count"]:
        mh_failures.append("candidate count mismatch")
    if null["draws"] != int(meta["permutation_draws"]):
        mh_failures.append("permutation draws mismatch")
    for nm in res["survivors"]:
        if not null_by[nm]["familywise_pass"]:
            mh_failures.append(f"survivor {nm} fails familywise permutation")
    checks["multiple_hypothesis_guard"] = {
        "pass": not mh_failures,
        "failures": mh_failures,
        "n_candidates": len(names),
        "permutation_draws": null["draws"],
        "null_max_abs_ic_median": null["null_max_abs_ic_median"],
        "null_max_abs_ic_p95": null["null_max_abs_ic_p95"],
        "max_observed_abs_pooled_ic": float(max_obs),
        "n_factors_above_null_max95": len(fw_pass),
        "factors_familywise_pass": fw_pass,
        "note": "Family-wise guard: max |Spearman IC| across all 62 candidates vs 95th percentile of day-block-permuted max |null IC|.",
    }

    # 7. Bootstrap seed stability for selected/strategy and top candidates.
    boot2 = pipeline.bootstrap_from_block_parts(
        res["block_parts"], res["fold_block_ranges"], ext_names,
        pipeline.BOOTSTRAP_DRAWS, seed=pipeline.SEED + 9001)
    targets = sorted(set(res["survivors"])
                     | {nm for f in res["folds"] for nm in f["selection"]["selected"]}
                     | {"ENSEMBLE_SELECTED"}
                     | set(sorted(names, key=lambda n: -res["pooled_oos"][n]["net_ev_bps"])[:3]))
    boot_targets: dict[str, dict] = {}
    boot_failures: list[str] = []
    for nm in targets:
        b1 = res["bootstrap"][nm]
        b2 = boot2[nm]
        overlap = max(b1["net_ev_bps_ci95"][0], b2["net_ev_bps_ci95"][0]) <= min(
            b1["net_ev_bps_ci95"][1], b2["net_ev_bps_ci95"][1])
        boot_targets[nm] = {
            "seed1": int(pipeline.SEED), "seed2": int(pipeline.SEED + 9001),
            "seed1_net_ev_bps_ci95": b1["net_ev_bps_ci95"],
            "seed2_net_ev_bps_ci95": b2["net_ev_bps_ci95"],
            "ci_overlap": bool(overlap),
            "seed1_p_positive": b1["p_net_ev_positive"],
            "seed2_p_positive": b2["p_net_ev_positive"],
            "p_positive_abs_diff": abs(b1["p_net_ev_positive"] - b2["p_net_ev_positive"]),
            "vacuity_seed1": b1["vacuity"],
            "vacuity_seed2": b2["vacuity"],
        }
        if nm in res["survivors"]:
            if not (b1["net_ev_bps_ci95"][0] > 0 and b2["net_ev_bps_ci95"][0] > 0
                    and b1["p_net_ev_positive"] >= 0.95 and b2["p_net_ev_positive"] >= 0.95):
                boot_failures.append(f"survivor {nm} unstable across bootstrap seeds")
        if b1["p_net_ev_positive"] != b2["p_net_ev_positive"] and (
                b1["p_net_ev_positive"] >= 0.95) != (b2["p_net_ev_positive"] >= 0.95):
            boot_failures.append(f"{nm} p_positive threshold crossed between seeds")
    checks["bootstrap_stability"] = {
        "pass": not boot_failures,
        "failures": boot_failures,
        "draws": int(pipeline.BOOTSTRAP_DRAWS),
        "targets": boot_targets,
        "note": "Stratified day-block bootstrap, two independent seeds; CI overlap and abstention threshold stability.",
    }

    external_claims = {
        "alpha_gpt": {
            "url": "https://github.com/imbue-bit/AlphaGPT",
            "license": "Apache-2.0",
            "verified_from_primary_source": [
                "README.md / CATREADME.md", "LICENSE", "model_core/ops.py",
                "model_core/vocab.py", "model_core/factors.py", "model_core/vm.py",
                "model_core/backtest.py", "model_core/engine.py", "model_core/config.py",
                "model_core/data_loader.py", "requirements.txt",
            ],
            "method_summary": (
                "Transformer generates token sequences from 6/12 base features and 12 stack operators; "
                "StackVM executes formula into factor series; MemeBacktest scores median per-token net return "
                "with 0.5% fee + impact slippage; policy-gradient loop (optional LoRD low-rank decay) trains generator. "
                "Data pipeline targets Solana meme DEX OHLCV/liquidity via Postgres/Birdeye/DexScreener."
            ),
            "runtime_summary": (
                "Python 3.10+/3.11; torch>=2.0; Postgres/Solana/Streamlit deps; config TRAIN_STEPS=1000, "
                "BATCH_SIZE=8192, MAX_FORMULA_LEN=12, CUDA if available else CPU. Not executed here; "
                "repo CATREADME notes best_meme_strategy.json is not shipped and requires training."
            ),
            "verification_status": "verified by read of repository files on 2026-12-22; runtime not benchmarked (inferred from config)",
        },
        "credal_transformer": {
            "url": "https://arxiv.org/abs/2510.12137",
            "html": "https://arxiv.org/html/2510.12137",
            "title": "Credal Transformer: A Principled Approach for Quantifying and Mitigating Hallucinations in Large Language Models",
            "authors": ["Shihao Ji", "Zihui Song", "Jiajie Huang"],
            "published": "2025-10-14",
            "method_summary": (
                "Replaces softmax attention with Credal Attention Mechanism: attention scores as evidence "
                "e_ij=exp(s_ij), Dirichlet alpha=e+1, expected attention weights, vacuity U_i=L/alpha_i0; "
                "reports ID/OOD/nonsense uncertainty separation, unanswerable-QA abstention, and ~4.4% inference overhead."
            ),
            "run_status": (
                "Not executed: paper describes an architecture without a released pretrained checkpoint/code; "
                "mapped its credal-set / vacuity / abstention ideas to an empirical audit protocol (inferred design analogy)."
            ),
            "verification_status": "verified by read of arXiv abstract/HTML on 2026-12-22",
        },
        "limitations": (
            "No proof of no overfit; 4 symbols, 4 annual folds, 62 candidates; OHLCV only (no funding/L2); "
            "AlphaGPT RL and Credal Transformer model were not executed; cost includes taker fee + explicit 1bp/side slippage."
        ),
    }

    check_list = {k: bool(v["pass"]) for k, v in checks.items()}
    protocol_pass = all(check_list.values())
    if protocol_pass and not res["survivors"]:
        verdict = "AUDIT PASS — all executable protocol checks green; zero survivors (honest abstention)."
    elif protocol_pass:
        verdict = f"AUDIT PASS — checks green; survivors: {res['survivors']}."
    else:
        verdict = "AUDIT FAIL — see failing checks."
    audit = {
        "audit_protocol": "Credal-inspired empirical uncertainty + anti-overfitting audit (not the Credal Transformer model)",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - t0, 2),
        "protocol_pass": protocol_pass,
        "checks_passed": check_list,
        "verdict": verdict,
        "survivors": res["survivors"],
        "abstention_triggered": len(res["survivors"]) == 0,
        "credal_audit_findings": {
            "mean_ic_symbol_fold_vacuity": checks["regime_stability"]["mean_ic_symbol_fold_vacuity"],
            "median_ic_credal_width": checks["regime_stability"]["median_ic_credal_width"],
            "factors_positive_oos_ic_all_4_folds": pos_ic_all,
            "factors_positive_oos_net_all_4_folds": pos_net_all,
            "familywise_permutation_pass": fw_pass,
        },
        "checks": checks,
        "external_claims": external_claims,
    }
    audit_path = out / "credal_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "audit_path": str(audit_path),
        "protocol_pass": protocol_pass,
        "checks_passed": check_list,
        "survivors": res["survivors"],
        "verdict": verdict,
        "runtime_seconds": audit["runtime_seconds"],
    }, indent=2))
    return 0 if protocol_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
