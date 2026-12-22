#!/usr/bin/env python3
"""Run the causal Bybit 15m factor-mining experiment and write shared artifacts."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc import specs  # noqa: E402
from branches.rework_factors import pipeline  # noqa: E402

DEFAULT_OUT = specs.ARTIFACTS_DIR / "rework" / "factor_credal"


def _json_dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--bootstrap-draws", type=int, default=pipeline.BOOTSTRAP_DRAWS)
    ap.add_argument("--permutation-draws", type=int, default=pipeline.PERMUTATION_DRAWS)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    pipeline.BOOTSTRAP_DRAWS = int(args.bootstrap_draws)
    pipeline.PERMUTATION_DRAWS = int(args.permutation_draws)

    t0 = time.time()
    res = pipeline.build_all(verbose=True)
    elapsed = time.time() - t0
    names = res["meta"]["catalog_names"]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    catalog_df = pd.DataFrame(res["catalog"])
    catalog_path = out / "factor_catalog.csv"
    catalog_df.to_csv(catalog_path, index=False)

    # Drop in-memory-only structures before JSON serialization.
    serial_res = {k: v for k, v in res.items() if k not in ("segments", "block_parts", "fold_block_ranges")}
    serial_res["meta"] = {**serial_res["meta"], "runtime_seconds": round(elapsed, 3)}
    factor_scores = {
        "meta": serial_res["meta"],
        "folds": serial_res["folds"],
        "pooled_oos": serial_res["pooled_oos"],
        "bootstrap": serial_res["bootstrap"],
        "null_permutation": serial_res["null_permutation"],
        "uncertainty": serial_res["uncertainty"],
        "survivor_criteria": serial_res["survivor_criteria"],
        "survivor_details": serial_res["survivor_details"],
    }
    _json_dump(out / "factor_scores.json", factor_scores)

    top_candidates = sorted(
        names,
        key=lambda n: (-serial_res["pooled_oos"][n]["net_ev_bps"],
                       -abs(serial_res["pooled_oos"][n].get("ic_spearman", 0.0)), n),
    )[:10]
    selected_payload = {
        "meta": {
            "protocol": serial_res["meta"]["protocol"],
            "symbols": serial_res["meta"]["symbols"],
            "test_years": serial_res["meta"]["test_years"],
            "horizon_bars": serial_res["meta"]["horizon_bars"],
            "cost_assumption": serial_res["meta"]["cost_assumption"],
            "factor_count": serial_res["meta"]["factor_count"],
            "selection_objective": (
                "Per natural-year fold, select on IS only: require >=100 IS trades and IS net_ev_bps>0 "
                "after one-way cost; rank eligible factors by |IS Spearman IC| then IS net_ev_bps; take top 5."
            ),
            "survivor_criteria": serial_res["survivor_criteria"],
            "abstention": len(serial_res["survivors"]) == 0,
            "abstention_note": (
                "No factor passed all pre-registered OOS/cost/consistency/bootstrap/familywise checks."
                if len(serial_res["survivors"]) == 0 else
                "At least one factor passed all pre-registered checks."
            ),
        },
        "folds": [
            {
                "test_year": f["test_year"],
                "n_is_samples": f["n_is_samples"],
                "n_oos_samples": f["n_oos_samples"],
                "selection": f["selection"],
                "selected_is_metrics": {
                    nm: f["factors"][nm]["is"] for nm in f["selection"]["selected"]
                },
                "selected_oos_metrics": {
                    nm: f["factors"][nm]["oos"] for nm in f["selection"]["selected"]
                },
                "ensemble_is": f["ensemble"]["is"],
                "ensemble_oos": f["ensemble"]["oos"],
            }
            for f in serial_res["folds"]
        ],
        "survivors": serial_res["survivors"],
        "survivor_details": serial_res["survivor_details"],
        "top_candidates_by_pooled_oos_net_ev": [
            {
                "factor": nm,
                "pooled_oos": serial_res["pooled_oos"][nm],
                "uncertainty": serial_res["uncertainty"][nm],
                "bootstrap": serial_res["bootstrap"][nm],
                "null": serial_res["null_permutation"]["by_factor"][nm],
                "survivor_checks": serial_res["survivor_details"][nm]["checks"],
            }
            for nm in top_candidates
        ],
        "uncertainty": serial_res["uncertainty"],
        "null_permutation_summary": {
            k: v for k, v in serial_res["null_permutation"].items() if k != "by_factor"
        },
        "reproduce": {
            "factor_mining": "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 branches/rework_factors/run_experiment.py",
            "credal_audit": "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 branches/rework_factors/credal_review.py",
            "report": "python3 branches/rework_factors/render_report.py",
        },
    }
    _json_dump(out / "selected_factors.json", selected_payload)

    print(json.dumps({
        "out": str(out),
        "runtime_seconds": round(elapsed, 2),
        "factors": len(names),
        "survivors": serial_res["survivors"],
        "per_fold_selected": {str(f["test_year"]): f["selection"]["selected"] for f in serial_res["folds"]},
        "ensemble_pooled_oos": serial_res["pooled_oos"]["ENSEMBLE_SELECTED"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
