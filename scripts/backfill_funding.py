#!/usr/bin/env python3
"""Deterministic Bybit funding-history backfill for the governed lake.

The governed lake currently starts at 2025-09-10, which makes the frozen
promotion gate ``funding_costs_valid`` permanently false for the long
research windows (the clean-v1 pack spans 2021-12-21..2026-12).  Bybit's public
``/v5/market/funding/history`` endpoint serves the full settlement history
since 2021-12-21, so the coverage gap can be closed deterministically.

This script:

* pages ``/v5/market/funding/history`` per symbol (8h settlements, 200/page);
* merges with whatever is already stored (existing rows are never deleted);
* validates the 8h grid, monotonic timestamps, finite rates and a bounded gap;
* writes the parquet atomically and prints a SHA256 manifest.

It never writes anything outside the funding root, needs no API key, and never
touches trading endpoints.

Usage
-----
    python scripts/backfill_funding.py --out <funding_root> --symbols BTCUSDT ETHUSDT BNBUSDT
    python scripts/backfill_funding.py --out <funding_root> --start 2021-12-21T00:00:00Z --dry-run
"""
from __future__ import annotations

import numpy as np
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_URL = os.environ.get("BYBIT_PUBLIC_BASE_URL", "https://api.bybit.com")
PAGE_LIMIT = 200
FUNDING_INTERVAL_MS = 8 * 60 * 60 * 1000
DEFAULT_START = "2021-12-21T00:00:00Z"
COLUMNS = ["ts_event", "funding_interval_hours", "funding_rate"]
USER_AGENT = "smc-e2e-funding-backfill/1.0"


def utc_ms(value: str) -> int:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("--start must include a timezone, preferably Z")
    return int(dt.timestamp() * 1000)


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(url: str, attempts: int = 5, sleep_s: float = 1.5) -> dict:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("retCode") != 0:
                raise RuntimeError(
                    f"Bybit retCode={payload.get('retCode')}: {payload.get('retMsg')}")
            return payload
        except (urllib.error.URLError, TimeoutError, RuntimeError,
                json.JSONDecodeError) as exc:
            last = exc
            if attempt < attempts:
                time.sleep(sleep_s * attempt)
    raise RuntimeError(f"Bybit funding request failed after {attempts} attempts: {last}")


def fetch_symbol(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch every settlement in [start_ms, end_ms] ascending."""
    rows: list[dict] = []
    window_end = end_ms
    while start_ms < window_end:
        query = urllib.parse.urlencode({
            "category": "linear",
            "symbol": symbol,
            "startTime": start_ms,
            "endTime": window_end,
            "limit": PAGE_LIMIT,
        })
        page = _get(f"{BASE_URL}/v5/market/funding/history?{query}")
        items = page.get("result", {}).get("list") or []
        if not items:
            break
        for item in items:
            ts = int(item["fundingRateTimestamp"])
            if start_ms <= ts <= end_ms:
                rows.append({
                    "ts_event": ts,
                    "funding_interval_hours": 8,
                    "funding_rate": float(item["fundingRate"]),
                })
        oldest = min(int(item["fundingRateTimestamp"]) for item in items)
        if oldest >= window_end:
            break
        window_end = oldest - 1
        time.sleep(0.08)

    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.DataFrame(rows)
    out = out.drop_duplicates("ts_event", keep="last")
    out = out.sort_values("ts_event").reset_index(drop=True)
    out["ts_event"] = out["ts_event"].astype("int64")
    out["funding_interval_hours"] = out["funding_interval_hours"].astype("int64")
    out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="raise").astype("float64")
    return out[COLUMNS]


def validate(df: pd.DataFrame, symbol: str, max_gap_bars: int = 1) -> dict:
    if df.empty:
        raise ValueError(f"{symbol}: no funding rows")
    ts = df["ts_event"].to_numpy(dtype=np.int64)
    if not (ts[1:] > ts[:-1]).all():
        raise ValueError(f"{symbol}: ts_event not strictly increasing")
    diffs = np.diff(ts)
    off_grid = int((diffs % FUNDING_INTERVAL_MS != 0).sum())
    gaps = int((diffs != FUNDING_INTERVAL_MS).sum())
    if gaps > max_gap_bars:
        raise ValueError(
            f"{symbol}: {gaps} gaps in the 8h funding grid (max allowed {max_gap_bars})")
    if not df["funding_rate"].map(lambda v: v == v and abs(v) != float("inf")).all():
        raise ValueError(f"{symbol}: non-finite funding rate")
    return {
        "rows": int(len(df)),
        "start_ms": int(ts[0]),
        "end_ms": int(ts[-1]),
        "start_utc": iso(int(ts[0])),
        "end_utc": iso(int(ts[-1])),
        "gaps": gaps,
        "off_grid": off_grid,
        "pass": True,
    }


def atomic_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        df.to_parquet(tmp, index=False, compression="snappy")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get(
        "BYBIT_FUNDING_ROOT",
        r"W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit")))
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "BNBUSDT"])
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=None, help="ISO-8601 UTC end (default: now)")
    ap.add_argument("--max-gap-bars", type=int, default=1,
                    help="allowed number of missing 8h settlements (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="fetch and validate, write nothing")
    args = ap.parse_args(argv)

    start_ms = utc_ms(args.start)
    end_ms = utc_ms(args.end) if args.end else int(time.time() * 1000)
    manifest = {
        "schema_version": 1,
        "venue": "BYBIT",
        "category": "linear",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "requested_start_utc": iso(start_ms),
        "requested_end_utc": iso(end_ms),
        "dry_run": bool(args.dry_run),
        "symbols": {},
    }

    for symbol in args.symbols:
        path = args.out / symbol / f"{symbol}_funding_rate.parquet"
        existing = pd.DataFrame(columns=COLUMNS)
        if path.exists():
            existing = pd.read_parquet(path)
            for col in COLUMNS:
                if col not in existing.columns:
                    existing[col] = pd.NA
            existing = existing[COLUMNS]
            existing["ts_event"] = existing["ts_event"].astype("int64")
            existing["funding_interval_hours"] = existing["funding_interval_hours"].astype("int64")
            existing["funding_rate"] = pd.to_numeric(
                existing["funding_rate"], errors="raise").astype("float64")

        # Fetch the missing history: when the stored lake starts later than the
        # requested start, the whole prefix is fetched; otherwise only the
        # incremental tail is.
        if len(existing) and int(existing["ts_event"].min()) <= start_ms:
            fetch_from = int(existing["ts_event"].max()) + 1
        else:
            fetch_from = start_ms
        fresh = pd.DataFrame(columns=COLUMNS)
        if fetch_from <= end_ms:
            fresh = fetch_symbol(symbol, fetch_from, end_ms)
        frames = [df for df in (existing, fresh) if len(df)]
        merged = (pd.concat(frames, ignore_index=True) if frames
                  else pd.DataFrame(columns=COLUMNS))
        # Stored rows win: the backfill only appends history, it never
        # rewrites a settlement that is already in the lake.
        merged = merged.drop_duplicates("ts_event", keep="first")
        merged = merged.sort_values("ts_event").reset_index(drop=True)
        report = validate(merged, symbol, max_gap_bars=args.max_gap_bars)
        if not args.dry_run:
            atomic_write(merged[COLUMNS], path)
        manifest["symbols"][symbol] = {
            **report,
            "file": str(path.relative_to(args.out)) if args.dry_run is False else str(path),
            "sha256": sha256_file(path) if path.exists() else None,
            "new_rows": int(len(fresh)),
        }
        print(f"{symbol}: rows={report['rows']} ({report['start_utc']} .. "
              f"{report['end_utc']}) new={len(fresh)} gaps={report['gaps']}", flush=True)

    if not args.dry_run:
        (args.out / "funding-backfill-manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
