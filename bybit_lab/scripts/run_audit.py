#!/usr/bin/env python3
"""Run causality + artifact consistency audit for baseline and any branch dirs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc import causality, specs  # noqa: E402


def main():
    out = {"feature_causality": causality.check_feature_causality("BTCUSDT", n_probe=4),
           "incremental_parity": causality.check_incremental_parity("BTCUSDT", start=50000, length=300)}
    dirs = []
    base = specs.ARTIFACTS_DIR / "baseline"
    if base.exists():
        dirs.append(("baseline", base))
    bdir = specs.ARTIFACTS_DIR / "branches"
    if bdir.exists():
        for d in sorted(bdir.iterdir()):
            if d.is_dir():
                dirs.append((f"branches/{d.name}", d))
    artifact_checks = {}
    for name, d in dirs:
        if not (d / "summary.json").exists() and (d / "parity_summary.json").exists():
            import json as _json
            ps = _json.loads((d / "parity_summary.json").read_text())
            w = ps.get("windows", [])
            ok = bool(ps.get("same_bar_test", {}).get("pass")) and all(x.get("outcome_agreement_pct", 0) == 1.0 and x.get("rejections", 1) == 0 for x in w)
            artifact_checks[name] = {"pass": ok, "checks": {"same_bar_test": bool(ps.get("same_bar_test", {}).get("pass")),
                                                            "windows_checked": len(w),
                                                            "outcome_agreement_100pct": all(x.get("outcome_agreement_pct", 0) == 1.0 for x in w),
                                                            "zero_rejections": all(x.get("rejections", 1) == 0 for x in w)}}
            continue
        if not (d / "summary.json").exists():
            continue
        try:
            r = causality.audit_artifact_dir(d)
            # trade causality check on all_trades.csv if present
            p = d / "all_trades.csv"
            if p.exists():
                import pandas as pd
                df = pd.read_csv(p)
                tc = causality.check_trade_causality(df.to_dict("records"))
                r["trade_causality"] = tc
                if not tc["pass"]:
                    r["pass"] = False
            artifact_checks[name] = r
        except Exception as e:
            artifact_checks[name] = {"pass": False, "error": repr(e)}
    out["artifacts"] = artifact_checks
    out["pass"] = (out["feature_causality"]["pass"] and out["incremental_parity"]["pass"]
                   and all(v.get("pass", False) for v in artifact_checks.values()))
    audit_dir = specs.ARTIFACTS_DIR / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "audit_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "feature_causality": out["feature_causality"]["pass"],
        "incremental_parity": out["incremental_parity"]["pass"],
        "artifacts": {k: {"pass": v.get("pass"), "checks": list(v.get("checks", {}).keys())} for k, v in artifact_checks.items()},
        "overall_pass": out["pass"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
