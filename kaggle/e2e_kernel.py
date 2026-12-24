#!/usr/bin/env python3
"""Kaggle CPU kernel: run one training or scaling cell on the E2E dataset.

This is the ``code_file`` for kernel ``opclown1/smc-e2e-train``.  It reads the
private dataset ``opclown1/smc-e2e-ml`` (mounted under ``/kaggle/input``),
points ``BYBIT_DATA_ROOT`` / ``BYBIT_FUNDING_ROOT`` at the baked parquet, puts
the baked ``code/`` on ``sys.path``, and runs exactly one whitelisted module
(``ml.train`` or ``ml.scaling``) as a subprocess.

Hard rules enforced here:
* No internet (kernel metadata sets ``enable_internet: false``).
* No secrets are read or printed; the token never reaches this kernel.
* No order placement / no trading API.
* Holdout is governed entirely by the frozen window contract inside ``ml``;
  this kernel never computes or selects on holdout data itself.

The cell to run is injected at *stage* time by ``scripts/kaggle_kernel.py``,
which replaces the ``CELL = None`` assignment below with a JSON literal.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CELL = None  # CELL_JSON_REPLACE

ALLOWED_MODULES = {"ml.train", "ml.scaling"}
INPUT_BASE = Path("/kaggle/input")
WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
DATASET_SLUGS = [
    "datasets/opclown1/smc-e2e-ml",
    "opclown1/smc-e2e-ml",
    "smc-e2e-ml",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_dataset() -> Path:
    override = os.environ.get("E2E_DATASET_DIR")
    if override and (Path(override) / "dataset_manifest.json").is_file():
        return Path(override)
    for slug in DATASET_SLUGS:
        cand = INPUT_BASE / slug
        if (cand / "dataset_manifest.json").is_file():
            return cand
    for p in sorted(INPUT_BASE.glob("*/dataset_manifest.json")):
        return p.parent
    raise FileNotFoundError("dataset opclown1/smc-e2e-ml not found under /kaggle/input")


def validate_cell(cell: dict) -> dict:
    if not isinstance(cell, dict):
        raise ValueError("CELL must be a dict")
    module = cell.get("module")
    if module not in ALLOWED_MODULES:
        raise ValueError(f"disallowed module {module!r}; allowed: {sorted(ALLOWED_MODULES)}")
    args = cell.get("args") or []
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("cell.args must be a list of strings")
    for a in args:
        if a == "--live" or a.startswith("--data-root") or a.startswith("--funding-root"):
            raise ValueError(f"disallowed argument in cell: {a!r}")
    return {"module": module, "args": list(args)}


def main() -> int:
    WORKING.mkdir(parents=True, exist_ok=True)
    ds = find_dataset()
    code_root = ds / "code"
    data_root = ds / "parquet" / "klines"
    funding_root = ds / "parquet" / "funding"

    sys.path.insert(0, str(code_root))
    os.environ["BYBIT_DATA_ROOT"] = str(data_root)
    os.environ["BYBIT_FUNDING_ROOT"] = str(funding_root)
    os.environ["BYBIT_LAB_ROOT"] = str(code_root / "bybit_lab")
    os.environ["BYBIT_LAB_MAIN"] = str(code_root / "bybit_lab")
    os.environ["BYBIT_LAB_CACHE"] = str(WORKING / ".cache")
    os.environ.setdefault("BYBIT_DEMO", "1")

    manifest = json.loads((ds / "dataset_manifest.json").read_text(encoding="utf-8"))
    cell = validate_cell(dict(CELL or {}))

    started = utc_now()
    cmd = [sys.executable, "-m", cell["module"], *cell["args"]]
    # The child must import the dataset's `code/` tree (ml, smc, autoresearch).
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(code_root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    print(f"[e2e_kernel] running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(WORKING), env=env)
    ended = utc_now()

    artifacts = []
    for p in sorted(WORKING.rglob("*")):
        if p.is_file() and p.name not in ("REPORT.md",):
            artifacts.append({"path": str(p.relative_to(WORKING)),
                              "sha256": sha256_file(p), "bytes": p.stat().st_size})

    report = [
        "# SMC E2E kernel run report",
        "",
        f"- started: {started}",
        f"- ended: {ended}",
        f"- module: {cell['module']}",
        f"- args: {json.dumps(cell['args'])}",
        f"- exit_code: {proc.returncode}",
        f"- dataset: {manifest.get('dataset_id', 'opclown1/smc-e2e-ml')}",
        f"- symbols: {json.dumps(manifest.get('symbols', []))}",
        "- secrets: none (no token, no API key in this kernel)",
        "- order placement: none (research only)",
        "- holdout: governed by the frozen window contract inside ml; not touched here",
        "",
        "## Artifacts",
        "",
        "```json",
        json.dumps(artifacts, indent=2, ensure_ascii=False),
        "```",
    ]
    (WORKING / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[e2e_kernel] wrote REPORT.md (exit {proc.returncode})", flush=True)
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
