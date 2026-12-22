#!/usr/bin/env python3
"""Collect branch artifact summaries into one comparison table + report fragments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smc import specs  # noqa: E402


def main():
    bdir = specs.ARTIFACTS_DIR / "branches"
    rows = []
    if bdir.exists():
        for d in sorted(bdir.iterdir()):
            sp = d / "summary.json"
            if not sp.exists():
                continue
            try:
                s = json.loads(sp.read_text())
            except Exception as e:
                rows.append({"branch": d.name, "error": repr(e)})
                continue
            ism = s.get("overall_is", {})
            oosm = s.get("overall_oos", {})
            rows.append({
                "branch": d.name,
                "is_trades": ism.get("trades"), "is_win_rate": ism.get("win_rate"),
                "is_net_pnl": ism.get("net_pnl"), "is_max_dd": ism.get("max_drawdown"),
                "oos_trades": oosm.get("trades"), "oos_win_rate": oosm.get("win_rate"),
                "oos_net_pnl": oosm.get("net_pnl"), "oos_max_dd": oosm.get("max_drawdown"),
                "gate_pass": s.get("blocks_gate_pass"),
                "both_above_60_blocks": s.get("blocks_both_above_60"),
                "files": sorted(p.name for p in d.iterdir() if p.is_file()),
            })
    out = {"branches": rows}
    audit_dir = specs.ARTIFACTS_DIR / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "branch_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
