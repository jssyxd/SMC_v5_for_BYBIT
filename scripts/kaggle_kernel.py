#!/usr/bin/env python3
"""Build and manage the private Kaggle kernel ``opclown1/smc-e2e-train``.

Stages a kernel directory from the ``kaggle/e2e_kernel.py`` template with a
single whitelisted cell (``ml.train`` or ``ml.scaling``) baked in, plus the
Kaggle ``kernel-metadata.json`` (private, CPU, ``enable_internet: false``,
``dataset_sources: [opclown1/smc-e2e-ml]``).

Authentication uses the ``KAGGLE_API_TOKEN`` environment variable ONLY (see
``kaggle/README.md``); no secret is ever written into the staged files.

Usage::

    python scripts/kaggle_kernel.py stage --out .cache/kernel --cell-json cell.json
    python scripts/kaggle_kernel.py push --dir .cache/kernel
    python scripts/kaggle_kernel.py status
    python scripts/kaggle_kernel.py logs
    python scripts/kaggle_kernel.py output --path .cache/kernel_out
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

KERNEL_ID = "opclown1/smc-e2e-train"
DATASET_ID = "opclown1/smc-e2e-ml"
TEMPLATE = REPO_ROOT / "kaggle" / "e2e_kernel.py"
CODE_FILE = "e2e_kernel.py"
SENTINEL = "CELL = None  # CELL_JSON_REPLACE"

ALLOWED_MODULES = {"ml.train": "train", "ml.scaling": "scaling"}
def kernel_metadata() -> dict:
    """Load the canonical Kaggle metadata template (single source of truth)."""
    return json.loads((REPO_ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))

def load_cell(cell_json: str) -> dict:
    """``cell_json`` is a path to a JSON file, or inline JSON."""
    p = Path(cell_json)
    if p.is_file():
        cell = json.loads(p.read_text(encoding="utf-8"))
    else:
        cell = json.loads(cell_json)
    return validate_cell(cell)


def validate_cell(cell: dict) -> dict:
    if not isinstance(cell, dict):
        raise ValueError("cell must be a JSON object")
    module = cell.get("module")
    name = cell.get("cell")
    if module not in ALLOWED_MODULES:
        raise ValueError(f"disallowed module {module!r}; allowed: {sorted(ALLOWED_MODULES)}")
    if name not in ("train", "scaling"):
        raise ValueError(f"cell must be 'train' or 'scaling', got {name!r}")
    if ALLOWED_MODULES[module] != name:
        raise ValueError(f"cell {name!r} does not match module {module!r}")
    args = cell.get("args") or []
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("cell.args must be a list of strings")
    for a in args:
        if a == "--live" or a.startswith("--data-root") or a.startswith("--funding-root"):
            raise ValueError(f"disallowed argument in cell: {a!r}")
    return {"cell": name, "module": module, "args": list(args)}


def stage(out: Path, cell: dict) -> dict:
    """Write ``kernel-metadata.json`` and the injected ``e2e_kernel.py``."""
    out.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")
    if SENTINEL not in template:
        raise RuntimeError(f"template {TEMPLATE} is missing the cell injection sentinel")
    injected = template.replace(SENTINEL, "CELL = " + json.dumps(cell, indent=2), 1)

    (out / CODE_FILE).write_text(injected, encoding="utf-8")
    meta = kernel_metadata()
    (out / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return meta


def _kaggle(args: list[str], *, dry_run: bool) -> int:
    cmd = ["kaggle"] + args
    if dry_run:
        print("[dry-run] " + " ".join(cmd))
        return 0
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(prog="kaggle_kernel.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stage", help="stage the kernel directory locally")
    s.add_argument("--out", required=True)
    s.add_argument("--cell-json", required=True, help="path or inline JSON: {cell, module, args}")
    s.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("push", help="push the kernel (private)")
    p.add_argument("--dir", required=True)
    p.add_argument("--dry-run", action="store_true")

    st = sub.add_parser("status", help="kernel status")
    st.add_argument("kernel", nargs="?", default=KERNEL_ID)
    st.add_argument("--dry-run", action="store_true")

    lg = sub.add_parser("logs", help="kernel status/logs (alias of status)")
    lg.add_argument("kernel", nargs="?", default=KERNEL_ID)
    lg.add_argument("--dry-run", action="store_true")

    o = sub.add_parser("output", help="download kernel output")
    o.add_argument("kernel", nargs="?", default=KERNEL_ID)
    o.add_argument("--path", required=True, help="download directory")
    o.add_argument("--dry-run", action="store_true")
    pl = sub.add_parser("poll", help="wait for a kernel run and download its output")
    pl.add_argument("kernel", nargs="?", default=KERNEL_ID)
    pl.add_argument("--path", required=True, help="download directory")
    pl.add_argument("--timeout", type=int, default=3600, help="seconds to wait")
    pl.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()

    if args.cmd == "stage":
        cell = load_cell(args.cell_json)
        meta = stage(Path(args.out), cell)
        print(json.dumps({
            "out": str(Path(args.out)),
            "kernel_id": meta["id"],
            "code_file": meta["code_file"],
            "dataset_sources": meta["dataset_sources"],
            "enable_internet": meta["enable_internet"],
            "enable_gpu": meta["enable_gpu"],
            "cell": cell,
            "dry_run": args.dry_run,
        }, indent=2))
    elif args.cmd == "push":
        return _kaggle(["kernels", "push", "-p", args.dir], dry_run=args.dry_run)
    elif args.cmd in ("status", "logs"):
        return _kaggle(["kernels", "status", args.kernel], dry_run=args.dry_run)
    elif args.cmd == "output":
        return _kaggle(["kernels", "output", args.kernel, "-p", args.path], dry_run=args.dry_run)
    elif args.cmd == "poll":
        if args.dry_run:
            print(f"[dry-run] kaggle kernels status {args.kernel} && "
                  f"kaggle kernels output {args.kernel} -p {args.path} -o")
            return 0
        return _poll(args)
    return 0


def _poll(args: argparse.Namespace) -> int:
    """Wait for a pushed kernel to finish, then download its output.

    Uses the Kaggle CLI only (``kernels status`` / ``kernels output``).  The
    token comes from the ``KAGGLE_API_TOKEN`` environment variable; nothing is
    written to the repository.
    """
    import time

    deadline = time.time() + float(args.timeout)
    while True:
        rc = subprocess.call(["kaggle", "kernels", "status", args.kernel])
        status = subprocess.run(["kaggle", "kernels", "status", args.kernel],
                                capture_output=True, text=True)
        text = (status.stdout or "") + (status.stderr or "")
        if "COMPLETE" in text:
            break
        if "ERROR" in text or "FAIL" in text:
            print(text)
            return 1
        if time.time() > deadline:
            print(f"[kaggle_kernel] timeout waiting for {args.kernel}")
            return 2
        time.sleep(30)
    out_dir = Path(args.path)
    out_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.call(["kaggle", "kernels", "output", args.kernel,
                            "-p", str(out_dir), "-o"])


if __name__ == "__main__":
    raise SystemExit(main())
