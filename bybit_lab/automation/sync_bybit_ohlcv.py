#!/usr/bin/env python3
"""Deterministic Bybit linear-perpetual 15m OHLCV sync for SMC research.

No LLM, API key, or third-party exchange SDK is required. Requires pandas and
a Parquet engine (pyarrow recommended). Kaggle publication is opt-in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_URL = "https://api.bybit.com"
SYMBOLS_DEFAULT = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
INTERVAL = "15"
INTERVAL_MS = 15 * 60 * 1000
LIMIT = 1000
DEFAULT_START = "2021-12-21T19:30:00Z"
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]


def utc_ms(value: str) -> int:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("--start must include a timezone, preferably Z")
    return int(dt.timestamp() * 1000)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request_page(symbol: str, start_ms: int, end_ms: int, retries: int = 5) -> list[list[str]]:
    query = urllib.parse.urlencode({
        "category": "linear", "symbol": symbol, "interval": INTERVAL,
        "start": start_ms, "end": end_ms, "limit": LIMIT,
    })
    url = f"{BASE_URL}/v5/market/kline?{query}"
    last_error = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "smc-research-data-sync/1.0"})
            with urllib.request.urlopen(req, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("retCode") != 0:
                raise RuntimeError(f"Bybit retCode={payload.get('retCode')}: {payload.get('retMsg')}")
            return payload.get("result", {}).get("list", [])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(f"Bybit request failed for {symbol}: {last_error}") from last_error


def fetch_range(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch forward in <=1000-bar windows; Bybit returns each page newest-first."""
    rows: list[list[str]] = []
    cursor = start_ms
    while cursor <= end_ms:
        page_end = min(end_ms, cursor + (LIMIT - 1) * INTERVAL_MS)
        page = request_page(symbol, cursor, page_end)
        if not page:
            raise RuntimeError(
                f"{symbol}: empty API page for {cursor}..{page_end}; refusing to skip a possible gap"
            )
        parsed = sorted(page, key=lambda row: int(row[0]))
        for row in parsed:
            ts = int(row[0])
            if cursor <= ts <= page_end:
                rows.append(row)
        # Move by the requested window, not response length: missing candles are
        # detected by the integrity check below instead of silently skipped.
        cursor = page_end + INTERVAL_MS
        time.sleep(0.12)

    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.DataFrame(rows, columns=[
        "timestamp", "open", "high", "low", "close", "volume", "quote_volume"
    ])
    out["timestamp"] = out["timestamp"].astype("int64")
    for col in COLUMNS[1:]:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
    return out[COLUMNS]


def validate_frame(df: pd.DataFrame, symbol: str) -> dict:
    if df.empty:
        raise ValueError(f"{symbol}: no candles")
    if df["timestamp"].duplicated().any():
        raise ValueError(f"{symbol}: duplicate timestamps")
    ts = df["timestamp"].to_numpy(dtype="int64")
    if (ts % INTERVAL_MS != 0).any():
        raise ValueError(f"{symbol}: timestamps are not aligned to 15m UTC grid")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"{symbol}: non-positive OHLC price")
    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError(f"{symbol}: invalid high price envelope")
    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError(f"{symbol}: invalid low price envelope")
    if (df[["volume", "quote_volume"]] < 0).any().any():
        raise ValueError(f"{symbol}: negative volume")
    gaps = int((df["timestamp"].diff().dropna() != INTERVAL_MS).sum())
    return {
        "rows": int(len(df)), "start_ms": int(ts[0]), "end_ms": int(ts[-1]),
        "missing_15m_bars": gaps, "pass": gaps == 0,
    }


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        df.to_parquet(tmp, index=False, compression="snappy")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def kaggle_publish(root: Path, dataset_id: str, create: bool) -> None:
    metadata_path = root / "dataset-metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} is required. Initialize the Kaggle Dataset folder with "
            "'kaggle datasets init -p <folder>' and review its license metadata first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("id") != dataset_id:
        raise ValueError(
            f"Kaggle metadata id {metadata.get('id')!r} does not match {dataset_id!r}"
        )
    if not metadata.get("licenses"):
        raise ValueError("Kaggle dataset metadata must declare a license; do not guess one.")
    if create:
        cmd = ["kaggle", "datasets", "create", "-p", str(root), "-t", "-r", "skip"]
    else:
        cmd = [
            "kaggle", "datasets", "version", "-p", str(root),
            "-m", f"Automated OHLCV refresh {datetime.now(timezone.utc).isoformat()}",
            "-t", "-r", "skip",
        ]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv(
        "BYBIT_DATA_ROOT", "/data/bybit_perpetuals"
    )))
    parser.add_argument("--start", default=DEFAULT_START,
                        help="Initial backfill start (ISO-8601 UTC); ignored for symbols with existing data")
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS_DEFAULT))
    parser.add_argument("--publish-kaggle", action="store_true",
                        help="Upload a new private Kaggle Dataset version after all checks pass")
    parser.add_argument("--kaggle-dataset", default=os.getenv("KAGGLE_DATASET_ID"))
    parser.add_argument("--create-kaggle-dataset", action="store_true",
                        help="Create the Kaggle Dataset instead of creating a new version")
    args = parser.parse_args()

    if args.publish_kaggle and not args.kaggle_dataset:
        parser.error("--publish-kaggle requires --kaggle-dataset or KAGGLE_DATASET_ID")
    args.root.mkdir(parents=True, exist_ok=True)
    # Keep the lock outside the Kaggle upload folder so it is never published.\n    lock = args.root.parent / f".{args.root.name}.bybit_sync.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"Another sync appears active (lock exists): {lock}")
    os.close(fd)

    try:
        now_ms = int(time.time() * 1000)
        latest_closed_start = (now_ms // INTERVAL_MS) * INTERVAL_MS - INTERVAL_MS
        initial_start = utc_ms(args.start)
        manifest = {
            "schema_version": 1,
            "venue": "BYBIT",
            "category": "linear",
            "timeframe": "15m",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "symbols": {},
        }

        for symbol in args.symbols:
            path = args.root / symbol / "15m" / f"{symbol}_15m.parquet"
            if path.exists():
                old = pd.read_parquet(path, columns=COLUMNS)
                if old.empty:
                    cursor = initial_start
                else:
                    cursor = int(old["timestamp"].max()) + INTERVAL_MS
            else:
                old = pd.DataFrame(columns=COLUMNS)
                cursor = initial_start

            if cursor <= latest_closed_start:
                new = fetch_range(symbol, cursor, latest_closed_start)
                merged = pd.concat([old, new], ignore_index=True)
                merged = merged.drop_duplicates("timestamp", keep="last")
                merged = merged.sort_values("timestamp").reset_index(drop=True)
                for col in COLUMNS[1:]:
                    merged[col] = pd.to_numeric(merged[col], errors="raise").astype("float64")
                merged["timestamp"] = merged["timestamp"].astype("int64")
                report = validate_frame(merged, symbol)
                if not report["pass"]:
                    raise RuntimeError(
                        f"{symbol}: {report['missing_15m_bars']} missing 15m bars; "
                        "dataset is not published. Backfill/reconcile the gap first."
                    )
                atomic_write_parquet(merged[COLUMNS], path)
            else:
                merged = old.sort_values("timestamp").reset_index(drop=True)
                report = validate_frame(merged, symbol)

            manifest["symbols"][symbol] = {
                **report, "file": str(path.relative_to(args.root)),
                "sha256": sha256_file(path),
            }
            print(f"{symbol}: rows={report['rows']} gaps={report['missing_15m_bars']} "
                  f"latest={report['end_ms']}", flush=True)

        manifest_path = args.root / "data-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if args.publish_kaggle:
            kaggle_publish(args.root, args.kaggle_dataset, args.create_kaggle_dataset)
        print(json.dumps({"status": "ok", "manifest": str(manifest_path),
                          "kaggle_published": bool(args.publish_kaggle)}, indent=2))
        return 0
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
