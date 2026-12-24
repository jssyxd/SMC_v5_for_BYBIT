#!/usr/bin/env python3
"""Build and manage the private Kaggle dataset ``opclown1/smc-e2e-ml``.

Stages a self-contained, no-secrets dataset directory::

    <out>/
      dataset-metadata.json
      dataset_manifest.json
      parquet/klines/{SYM}/15m/{SYM}_15m.parquet
      parquet/funding/{SYM}/{SYM}_funding_rate.parquet
      code/ml/**, code/bybit_lab/smc/**, code/autoresearch/*.py

Authentication uses the ``KAGGLE_API_TOKEN`` environment variable ONLY.  The
dead ``~/.kaggle/kaggle.json`` token is never read and no secret is ever
written into the dataset or metadata.  See ``kaggle/README.md``.

Usage::

    python scripts/kaggle_dataset.py build --out .cache/kaggle_ds
    python scripts/kaggle_dataset.py build --out .cache/kaggle_ds --dry-run
    python scripts/kaggle_dataset.py create --dir .cache/kaggle_ds
    python scripts/kaggle_dataset.py version --dir .cache/kaggle_ds -m "notes"
    python scripts/kaggle_dataset.py status
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.registry import sha256_file  # noqa: E402

DATASET_ID = "opclown1/smc-e2e-ml"
KERNEL_ID = "opclown1/smc-e2e-train"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
TIMEFRAME = "15m"

DEFAULT_DATA_ROOT = Path(os.environ.get(
    "BYBIT_DATA_ROOT",
    "W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals",
))
DEFAULT_FUNDING_ROOT = Path(os.environ.get(
    "BYBIT_FUNDING_ROOT",
    "W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit",
))

SIZE_WARN_BYTES = 500 * 1024 * 1024  # warn above 500 MiB

# Secret-detection patterns.  These match secret *values* (or PEM/PGP
# envelopes), never the env-var *names* we legitimately reference.
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(api[_-]?key|apikey|secret|access[_-]?token|password|passwd|private[_-]?key)\b\s*[:=]\s*[\"'][^\"']{12,}[\"']"),
    re.compile(r"(?i)\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
]
TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".yaml", ".yml", ".sh", ".toml", ".cfg", ".ini"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def find_secrets(root: Path) -> list[dict]:
    """Scan text files under ``root`` and return any secret-looking hits."""
    hits: list[dict] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for pat in SECRET_PATTERNS:
                m = pat.search(line)
                if m:
                    hits.append({"path": str(p.relative_to(root)), "line": i,
                                 "pattern": pat.pattern, "snippet": line.strip()[:120]})
    return hits


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


def _kline_rel(symbol: str) -> str:
    return f"parquet/klines/{symbol}/15m/{symbol}_15m.parquet"


def _funding_rel(symbol: str) -> str:
    return f"parquet/funding/{symbol}/{symbol}_funding_rate.parquet"


def _parquet_meta(path: Path, ts_col: str) -> dict:
    import pandas as pd
    df = pd.read_parquet(path, columns=[ts_col])
    ts = df[ts_col].to_numpy(dtype="int64")
    return {
        "rows": int(len(ts)),
        "first_ts_ms": int(ts.min()),
        "last_ts_ms": int(ts.max()),
    }


def collect_code_files() -> list[tuple[Path, str]]:
    """Return [(abs_src, relative_to_repo)] for the code shipped to Kaggle."""
    files: list[tuple[Path, str]] = []

    for p in sorted((REPO_ROOT / "ml").rglob("*.py")):
        rel = p.relative_to(REPO_ROOT)
        if "tests" in rel.parts or "__pycache__" in rel.parts:
            continue
        files.append((p, str(rel)))

    for p in sorted((REPO_ROOT / "bybit_lab" / "smc").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        files.append((p, str(p.relative_to(REPO_ROOT))))

    # Top-level autoresearch modules only (windows.py + helpers ml may reuse).
    for p in sorted((REPO_ROOT / "autoresearch").glob("*.py")):
        files.append((p, str(p.relative_to(REPO_ROOT))))

    return files


def build_dataset(
    out: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    funding_root: Path = DEFAULT_FUNDING_ROOT,
    symbols: list[str] | tuple[str, ...] = DEFAULT_SYMBOLS,
    max_size: int = SIZE_WARN_BYTES,
) -> dict:
    """Stage the dataset directory and write ``dataset_manifest.json`` + metadata.

    Returns the manifest dict.  Raises on missing klines or any secret hit.
    """
    out.mkdir(parents=True, exist_ok=True)

    kline_meta: dict[str, dict] = {}
    funding_meta: dict[str, dict] = {}
    total_bytes = 0

    for sym in symbols:
        src = data_root / sym / TIMEFRAME / f"{sym}_{TIMEFRAME}.parquet"
        if not src.is_file():
            raise FileNotFoundError(f"missing kline parquet: {src}")
        dst = out / _kline_rel(sym)
        _copy(src, dst)
        b = dst.stat().st_size
        total_bytes += b
        kline_meta[sym] = {
            "path": _kline_rel(sym),
            "sha256": sha256_file(dst),
            "bytes": b,
            **_parquet_meta(src, "timestamp"),
        }

        fsrc = funding_root / sym / f"{sym}_funding_rate.parquet"
        if fsrc.is_file():
            fdst = out / _funding_rel(sym)
            _copy(fsrc, fdst)
            fb = fdst.stat().st_size
            total_bytes += fb
            funding_meta[sym] = {
                "path": _funding_rel(sym),
                "sha256": sha256_file(fdst),
                "bytes": fb,
                **_parquet_meta(fsrc, "ts_event"),
            }
        else:
            funding_meta[sym] = {"path": None, "missing": True}

    code_files: list[dict] = []
    for src, rel in collect_code_files():
        dst = out / "code" / rel
        _copy(src, dst)
        code_files.append({"path": f"code/{rel}", "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
        total_bytes += dst.stat().st_size

    manifest = {
        "dataset_id": DATASET_ID,
        "kernel_id": KERNEL_ID,
        "created_at_utc": utc_now(),
        "symbols": list(symbols),
        "timeframe": TIMEFRAME,
        "klines": kline_meta,
        "funding": funding_meta,
        "code_files": code_files,
        "total_bytes": total_bytes,
        "no_secrets": True,
    }
    (out / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "dataset-metadata.json").write_text(
        json.dumps(dataset_metadata(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Fail closed on any secret in the staged tree.
    secrets = find_secrets(out)
    if secrets:
        raise SystemExit("secret scan failed:\n" + json.dumps(secrets, indent=2))

    if total_bytes > max_size:
        print(f"WARNING: dataset is {total_bytes} bytes, above --max-size {max_size}", file=sys.stderr)
    return manifest


def dataset_metadata() -> dict:
    """Load the canonical Kaggle metadata template (single source of truth)."""
    return json.loads((REPO_ROOT / "kaggle" / "dataset-metadata.json").read_text(encoding="utf-8"))


def _kaggle(args: list[str], *, dry_run: bool) -> int:
    cmd = ["kaggle"] + args
    if dry_run:
        print("[dry-run] " + " ".join(cmd))
        return 0
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(prog="kaggle_dataset.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="stage the dataset directory locally")
    b.add_argument("--out", required=True, help="output directory")
    b.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    b.add_argument("--funding-root", default=str(DEFAULT_FUNDING_ROOT))
    b.add_argument("--symbols", nargs="*", default=list(DEFAULT_SYMBOLS))
    b.add_argument("--max-size", type=int, default=SIZE_WARN_BYTES)
    b.add_argument("--dry-run", action="store_true", help="validate only (no Kaggle contact)")

    c = sub.add_parser("create", help="create the dataset on Kaggle (private)")
    c.add_argument("--dir", required=True)
    c.add_argument("--dry-run", action="store_true")

    v = sub.add_parser("version", help="publish a new dataset version (private)")
    v.add_argument("--dir", required=True)
    v.add_argument("-m", "--message", default="update")
    v.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("status", help="dataset status on Kaggle")
    s.add_argument("dataset", nargs="?", default=DATASET_ID)
    s.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()

    if args.cmd == "build":
        manifest = build_dataset(
            Path(args.out),
            data_root=Path(args.data_root),
            funding_root=Path(args.funding_root),
            symbols=args.symbols,
            max_size=args.max_size,
        )
        print(json.dumps({
            "out": str(Path(args.out)),
            "symbols": manifest["symbols"],
            "code_files": len(manifest["code_files"]),
            "total_bytes": manifest["total_bytes"],
            "no_secrets": manifest["no_secrets"],
            "dry_run": args.dry_run,
        }, indent=2))
    elif args.cmd == "create":
        return _kaggle(["datasets", "create", "-p", str(Path(args.dir).resolve()),
                        "-t", "-r", "zip"], dry_run=args.dry_run)
    elif args.cmd == "version":
        return _kaggle(["datasets", "version", "-p", str(Path(args.dir).resolve()),
                        "-m", args.message, "-t", "-r", "zip"], dry_run=args.dry_run)
    elif args.cmd == "status":
        return _kaggle(["datasets", "status", args.dataset], dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
