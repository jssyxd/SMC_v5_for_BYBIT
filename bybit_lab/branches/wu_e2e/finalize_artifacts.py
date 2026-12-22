"""One-off: restructure already-produced artifacts into the final contract layout.

The rolling run (run_e2e.main) already produced correct per-variant metrics and a full
all_trades.csv (both variants, with a `variant` column).  This script re-derives the
top-level summary keys (overall_is / overall_oos / overall_oos_nohalt / blocks_gate_pass
from the PRIMARY variant = block_is) and rewrites is_trades.csv / oos_trades.csv to carry
only the primary variant, so `smc.causality.audit_artifact_dir` stays consistent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ARTIFACT_DIR = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/branches/wu_e2e")
PRIMARY = "block_is"


def main() -> None:
    summary = json.loads((ARTIFACT_DIR / "summary.json").read_text())
    prim = summary["variants"][PRIMARY]
    summary["primary_variant"] = PRIMARY
    summary["overall_is"] = prim["overall_is"]
    summary["overall_oos"] = prim["overall_oos"]
    summary["overall_oos_nohalt"] = prim["overall_oos_nohalt"]
    summary["blocks_gate_pass"] = prim["blocks_gate_pass"]
    (ARTIFACT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    all_df = pd.read_csv(ARTIFACT_DIR / "all_trades.csv")
    all_df.to_csv(ARTIFACT_DIR / "all_trades.csv", index=False)
    is_df = all_df[(all_df["variant"] == PRIMARY) & (all_df["split"] == "IS")]
    oos_df = all_df[(all_df["variant"] == PRIMARY) & (all_df["split"] == "OOS")]
    is_df.to_csv(ARTIFACT_DIR / "is_trades.csv", index=False)
    oos_df.to_csv(ARTIFACT_DIR / "oos_trades.csv", index=False)
    print(f"finalized: is={len(is_df)} oos={len(oos_df)} all={len(all_df)}")


if __name__ == "__main__":
    main()
