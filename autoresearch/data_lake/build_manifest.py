"""Assemble lake_manifest.json from the governed lake root.

Walks the Bybit perpetual root and the funding root, classifies each parquet
by filename, computes per-file sha256 + validation, and writes one manifest
with per-symbol coverage and a pass/fail rollup.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from . import governance

DATASET_ID = "bybit-linear-perpetuals"
BAR_MS = {"15m": 15 * 60 * 1000, "1m": 60 * 1000}
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")


def classify(rel: str) -> dict | None:
    """Map a lake-relative parquet path to {symbol, timeframe, kind}."""
    parts = Path(rel).parts
    if len(parts) < 2 or not rel.endswith(".parquet"):
        return None
    # lake layout is {SYMBOL}/{tf}/{file}.parquet; funding root is {SYMBOL}/{file}.parquet
    symbol, fname = parts[0], parts[-1]
    if fname.endswith("_funding_rate.parquet"):
        return {"symbol": symbol, "timeframe": None, "kind": "funding"}
    if fname.endswith("_mark_15m.parquet"):
        return {"symbol": symbol, "timeframe": "15m", "kind": "mark"}
    if fname.endswith("_premium_15m.parquet"):
        return {"symbol": symbol, "timeframe": "15m", "kind": "premium"}
    for tf in ("15m", "1m"):
        if fname.endswith(f"_{tf}.parquet"):
            return {"symbol": symbol, "timeframe": tf, "kind": "kline"}
    return None


def file_entry(root: Path, rel: str) -> dict:
    meta = classify(rel)
    path = root / rel
    entry = {
        "path": rel,
        "sha256": governance.sha256_file(path),
        "symbol": meta["symbol"],
        "timeframe": meta["timeframe"],
        "kind": meta["kind"],
    }
    df = pd.read_parquet(path)
    if meta["kind"] == "funding":
        v = governance.validate_funding(df)
    elif meta["kind"] == "kline":
        v = governance.validate_ohlc(df, bar_ms=BAR_MS[meta["timeframe"]])
    elif meta["kind"] == "mark":
        v = governance.validate_ohlc(df, bar_ms=BAR_MS["15m"],
                                     require_positive=True, has_volume=False)
    else:  # premium
        v = governance.validate_ohlc(df, bar_ms=BAR_MS["15m"],
                                     require_positive=False, has_volume=False)
    entry.update({
        "rows": v["rows"],
        "first_utc": v["first_utc"],
        "last_utc": v["last_utc"],
        "missing_bars": v["missing_bars"],
        "gaps": v["gaps"],
        "duplicate_count": v["duplicate_count"],
        "validation": {"status": v["status"], "failures": v["failures"]},
    })
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root",
                    default=os.environ.get("BYBIT_DATA_ROOT",
                                           "/opt/smc-v5-data/bybit_perpetuals"))
    ap.add_argument("--funding-root",
                    default=os.environ.get("BYBIT_FUNDING_ROOT",
                                           "/opt/smc-v5-data/funding_rate_bybit"))
    ap.add_argument("--out",
                    default="/opt/smc-v5-data/manifests/lake_manifest.json")
    args = ap.parse_args()

    root = Path(args.root)
    funding_root = Path(args.funding_root)
    entries = [file_entry(root, str(p.relative_to(root)))
               for p in sorted(root.rglob("*.parquet"))]
    funding_entries = [file_entry(funding_root, str(p.relative_to(funding_root)))
                       for p in sorted(funding_root.rglob("*.parquet"))]

    symbols = sorted({e["symbol"] for e in entries + funding_entries})
    per_symbol: dict[str, dict] = {}
    for e in entries + funding_entries:
        if e["kind"] == "kline":
            key = e["timeframe"]
        elif e["kind"] in ("mark", "premium"):
            key = f"{e['kind']}_15m"
        else:
            key = "funding"
        per_symbol.setdefault(e["symbol"], {})[key] = {
            "rows": e["rows"],
            "first_utc": e["first_utc"],
            "last_utc": e["last_utc"],
            "missing_bars": e["missing_bars"],
            "duplicate_count": e["duplicate_count"],
            "status": e["validation"]["status"],
        }

    failures = [f"{e['path']}: {e['validation']['failures']}"
                for e in entries + funding_entries
                if e["validation"]["status"] == "fail"]
    manifest = {
        "dataset_id": DATASET_ID,
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "venue": "bybit",
        "category": "linear",
        "symbols": symbols,
        "per_symbol_coverage": per_symbol,
        "retention": {
            "15m": "full_history",
            "mark_premium_15m": "full_history",
            "funding": "full_history",
            "1m": "rolling_window_pruned_by_ingest_klines",
        },
        "files": entries + funding_entries,
        "validation": {"status": "fail" if failures else "pass",
                       "failures": failures},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps({"manifest": str(out),
                      "files": len(entries + funding_entries),
                      "validation": manifest["validation"]["status"]},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
