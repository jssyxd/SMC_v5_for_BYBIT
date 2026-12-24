#!/usr/bin/env python3
"""Static validation for the autoresearch branch (prompts, manifest, syntax, secrets)."""
from __future__ import annotations

import json
import py_compile
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AR = ROOT / "autoresearch"
ERRORS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        ERRORS.append(msg)


def main() -> int:
    manifest_path = AR / "prompts" / "structured" / "manifest.json"
    check(manifest_path.exists(), "structured prompt manifest missing")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        check(manifest.get("interval_hours") == 72, "manifest interval_hours must be 72")
        for key in ("master_prompt", "cycle_prompt", "regime_prompt"):
            rel = manifest.get(key)
            check(bool(rel) and (ROOT / rel).exists(), f"prompt missing: {key}={rel}")
        ids = set()
        for comp in manifest.get("components", []):
            ids.add(comp["id"])
            p = manifest_path.parent / comp["file"]
            check(p.exists(), f"component file missing: {p}")
            for dep in comp.get("depends_on", []):
                check(dep in ids or dep in {c["id"] for c in manifest.get("components", [])},
                      f"unknown dependency {dep} for {comp['id']}")
    cadence = AR / "CADENCE.json"
    check(cadence.exists(), "CADENCE.json missing")
    if cadence.exists():
        c = json.loads(cadence.read_text(encoding="utf-8"))
        check(c.get("interval_hours") == 72, "cadence interval_hours must be 72")
        check(c.get("data", {}).get("symbols") == ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
              "cadence symbols must be the three Bybit contract symbols")
        check(c.get("data", {}).get("timeframe") == "15m", "cadence timeframe must be 15m")

    workflow = ROOT / ".github" / "workflows" / "autoresearch.yml"
    check(workflow.exists(), "workflow missing")
    if workflow.exists():
        wf = workflow.read_text(encoding="utf-8")
        check("cron:" in wf and "workflow_dispatch" in wf, "workflow must have schedule + dispatch")
        check("refresh_bybit_data.py" in wf, "workflow must run data refresh")
        check("autoresearch.sh" in wf, "workflow must run benchmark harness")

    for py in list(AR.glob("*.py")) + list((AR / "scripts").glob("*.py")):
        try:
            py_compile.compile(str(py), doraise=True)
        except py_compile.PyCompileError as exc:
            ERRORS.append(f"python syntax: {exc}")

    # clean-v1: three-instrument universe, no SOLUSDT, no other-venue references.
    banned = re.compile(r"SOLUSDT|\bOKX\b|okx", re.IGNORECASE)
    skip_dirs = {".cache", "__pycache__", ".git", "session"}
    for p in AR.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".md", ".json", ".py", ".sh", ".yml", ".yaml", ".txt"}:
            continue
        if any(part in skip_dirs for part in p.relative_to(AR).parts):
            continue
        if p.name == "validate_autoresearch.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = banned.search(txt)
        if m:
            ERRORS.append(f"banned token {m.group(0)!r} in {p.relative_to(ROOT)}")

    secret_pat = re.compile(
        r"(?i)(?:api[_-]?key|api[_-]?secret|password|snapshot_token)\s*[:=]\s*[\"']?[A-Za-z0-9_\-]{12,}"
    )
    allowed = {"<redacted>", "<your-key>", "<your-secret>"}
    for p in AR.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".md", ".json", ".py", ".sh", ".yml", ".yaml", ".txt"}:
            continue
        if p.name in {"BYBIT-DEMO-001_detail.md", "BYBIT-DEMO-001_trades.csv"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for m in secret_pat.finditer(txt):
            val = m.group(0).split("=", 1)[-1].strip().strip("\"'")
            if val.lower() not in allowed and "REDACTED" not in val:
                ERRORS.append(f"possible secret in {p.relative_to(ROOT)}")

    if ERRORS:
        print("VALIDATION FAILED")
        for e in ERRORS:
            print(" -", e)
        return 1
    print("VALIDATION OK: manifest, cadence, workflow, python syntax, secret scan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
