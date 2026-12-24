#!/usr/bin/env python3
"""Deterministic Bybit linear-perpetual data sync for SMC research.

No LLM, API key, or third-party exchange SDK is required.  Requires pandas and
a Parquet engine (pyarrow recommended).  Kaggle publication is opt-in.

Collected series (public Bybit V5 market endpoints, no authentication):

    {root}/{SYM}/15m/{SYM}_15m.parquet          trade klines   (15m)
    {root}/{SYM}/15m/{SYM}_mark_15m.parquet     mark price    (15m)
    {funding_root}/{SYM}/{SYM}_funding_rate.parquet   funding settlements (8h)

The kline/mark layout is the one ``bybit_lab/smc/data.py`` expects and the one
``autoresearch/data_lake/build_manifest.py`` classifies.  The funding layout is
the one ``autoresearch/scripts/refresh_bybit_funding.py`` and
``ml/features.py::_load_funding`` expect.  ``--funding-root`` defaults to
``{root}/../funding_rate_bybit`` so the two roots stay siblings, exactly like
the governed lake on disk.

One run writes one ``{root}/data-manifest.json`` with a SHA256 per file plus
row counts and coverage for every collected series.
"""
from __future__ import annotations

import argparse
import argparse
import contextlib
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
# Funding settlements are 8h apart.  SOLUSDT temporarily settled every 2h
# between 2022-11-10 and 2022-12-20, so the floor keeps every symbol on one
# 8h grid and the downstream 8h cost model stays exact.
DEFAULT_FUNDING_START = "2022-12-21T00:00:00Z"
FUNDING_INTERVAL_HOURS = 8
FUNDING_INTERVAL_MS = FUNDING_INTERVAL_HOURS * 60 * 60 * 1000
KLINE_COLUMNS = ["timestamp", "datetime", "open", "high", "low", "close",
                 "volume", "quote_volume"]
MARK_COLUMNS = ["timestamp", "datetime", "open", "high", "low", "close"]
FUNDING_COLUMNS = ["ts_event", "funding_interval_hours", "funding_rate"]

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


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


@contextlib.contextmanager
def exclusive_lock(path: Path):
    """Cross-process exclusive lock that the OS releases when the process dies.

    A plain O_EXCL lock *file* survives a killed process, so one interrupted
    run would block every later scheduled run forever.  An advisory lock is
    released by the kernel on process exit, including SIGKILL.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another sync appears active (lock held): {path}") from exc
        try:
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)


def request_page(endpoint: str, symbol: str, start_ms: int, end_ms: int,
                 retries: int = 8) -> list[list[str]]:
    """One page of a Bybit V5 kline-style endpoint (newest first)."""
    query = urllib.parse.urlencode({
        "category": "linear", "symbol": symbol, "interval": INTERVAL,
        "start": start_ms, "end": end_ms, "limit": LIMIT,
    })
    url = f"{BASE_URL}/v5/market/{endpoint}?{query}"
    last_error = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "smc-research-data-sync/1.0"})
            with urllib.request.urlopen(req, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("retCode") != 0:
                # Bybit returns retCode 10016 ("svc error") in bursts of 1-3
                # consecutive requests under load; it is transient, so retry.
                raise RuntimeError(f"Bybit retCode={payload.get('retCode')}: {payload.get('retMsg')}")
            return payload.get("result", {}).get("list", [])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 16) + 0.5 * attempt)
    raise RuntimeError(f"Bybit request failed for {symbol}: {last_error}") from last_error


def fetch_bars(symbol: str, endpoint: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch bars of ``endpoint`` in [start_ms, end_ms] ascending.

    ``kline`` rows carry volume, ``mark-price-kline`` rows do not.
    """
    rows: list[list[str]] = []
    cursor = start_ms
    while cursor <= end_ms:
        page_end = min(end_ms, cursor + (LIMIT - 1) * INTERVAL_MS)
        page = request_page(endpoint, symbol, cursor, page_end)
        if not page:
            raise RuntimeError(
                f"{symbol}: empty API page for {cursor}..{page_end}; refusing to skip a possible gap"
            )
        for row in sorted(page, key=lambda r: int(r[0])):
            ts = int(row[0])
            if cursor <= ts <= page_end:
                rows.append(row)
        # Move by the requested window, not response length: missing candles are
        # detected by the integrity check below instead of silently skipped.
        cursor = page_end + INTERVAL_MS
        time.sleep(0.12)

    if not rows:
        return pd.DataFrame(columns=KLINE_COLUMNS if endpoint == "kline" else MARK_COLUMNS)
    # kline rows are [ts,o,h,l,c,volume,turnover]; mark-price rows are [ts,o,h,l,c].
    width = len(rows[0])
    raw_columns = (["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]
                   if width >= 7 else ["timestamp", "open", "high", "low", "close"])
    out = pd.DataFrame(rows, columns=raw_columns)
    out["timestamp"] = out["timestamp"].astype("int64")
    for col in raw_columns[1:]:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
    out["datetime"] = pd.to_datetime(out["timestamp"], unit="ms")
    return out[KLINE_COLUMNS] if width >= 7 else out[MARK_COLUMNS]


def fetch_funding(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch funding settlements in [start_ms, end_ms] ascending.

    Reuses the reviewed pager in ``autoresearch/scripts/refresh_bybit_funding.py``
    instead of a second implementation.
    """
    from autoresearch.scripts.refresh_bybit_funding import fetch_symbol  # noqa: PLC0415

    rows = fetch_symbol(symbol, start_ms, end_ms, BASE_URL)
    # The shared pager returns the whole page it last read, which can reach
    # below start_ms (and for SOLUSDT into its 2h settlement era).  Keep only
    # the requested window so the 8h grid check stays exact.
    rows = [r for r in rows if start_ms <= int(r["ts_event"]) <= end_ms]
    if not rows:
        return pd.DataFrame(columns=FUNDING_COLUMNS)
    out = pd.DataFrame(rows)
    out["ts_event"] = out["ts_event"].astype("int64")
    out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="raise").astype("float64")
    out["funding_interval_hours"] = FUNDING_INTERVAL_HOURS
    return out[FUNDING_COLUMNS].sort_values("ts_event").reset_index(drop=True)


def validate_bars(df: pd.DataFrame, symbol: str, kind: str) -> dict:
    if df.empty:
        raise ValueError(f"{symbol}: no {kind} bars")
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
    if "volume" in df.columns:
        if (df[["volume", "quote_volume"]] < 0).any().any():
            raise ValueError(f"{symbol}: negative volume")
    gaps = int((df["timestamp"].diff().dropna() != INTERVAL_MS).sum())
    return {
        "rows": int(len(df)), "start_ms": int(ts[0]), "end_ms": int(ts[-1]),
        "missing_15m_bars": gaps, "pass": gaps == 0,
    }


def validate_funding(df: pd.DataFrame, symbol: str) -> dict:
    if df.empty:
        raise ValueError(f"{symbol}: no funding settlements")
    ts = df["ts_event"].to_numpy(dtype="int64")
    if (pd.Series(ts).diff().dropna() != FUNDING_INTERVAL_MS).any():
        raise ValueError(
            f"{symbol}: funding settlements are not on a continuous 8h grid; "
            "refusing to publish a gap"
        )
    if not df["funding_rate"].map(lambda v: v == v and abs(v) != float("inf")).all():
        raise ValueError(f"{symbol}: non-finite funding rate")
    return {
        "rows": int(len(df)), "start_ms": int(ts[0]), "end_ms": int(ts[-1]),
        "interval_hours": FUNDING_INTERVAL_HOURS, "pass": True,
    }


def read_existing(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a stored parquet, tolerating older schemas (missing columns)."""
    if not path.exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_parquet(path)
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    return df[columns]


def merge_series(existing: pd.DataFrame, fresh: pd.DataFrame,
                 columns: list[str]) -> pd.DataFrame:
    frames = [f for f in (existing, fresh) if len(f)]
    if not frames:
        return pd.DataFrame(columns=columns)
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates("timestamp", keep="last") if "timestamp" in merged \
        else merged.drop_duplicates("ts_event", keep="last")
    merged = merged.sort_values("timestamp" if "timestamp" in merged else "ts_event")
    return merged.reset_index(drop=True)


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
            "-m", f"Automated data refresh {datetime.now(timezone.utc).isoformat()}",
            "-t", "-r", "skip",
        ]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv(
        "BYBIT_DATA_ROOT", "/data/bybit_perpetuals"
    )))
    parser.add_argument("--funding-root", type=Path, default=None,
                        help="Funding root; defaults to {root}/../funding_rate_bybit")
    parser.add_argument("--start", default=DEFAULT_START,
                        help="Initial backfill start (ISO-8601 UTC); ignored for symbols with existing data")
    parser.add_argument("--funding-start", default=DEFAULT_FUNDING_START,
                        help="Initial funding backfill start (ISO-8601 UTC)")
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS_DEFAULT))
    parser.add_argument("--with-mark", action="store_true",
                        help="Also collect 15m mark-price klines")
    parser.add_argument("--publish-kaggle", action="store_true",
                        help="Upload a new private Kaggle Dataset version after all checks pass")
    parser.add_argument("--kaggle-dataset", default=os.getenv("KAGGLE_DATASET_ID"))
    parser.add_argument("--create-kaggle-dataset", action="store_true",
                        help="Create the Kaggle Dataset instead of creating a new version")
    args = parser.parse_args()

    if args.publish_kaggle and not args.kaggle_dataset:
        parser.error("--publish-kaggle requires --kaggle-dataset or KAGGLE_DATASET_ID")
    root = args.root
    funding_root = args.funding_root or root.parent / "funding_rate_bybit"
    root.mkdir(parents=True, exist_ok=True)
    funding_root.mkdir(parents=True, exist_ok=True)
    # Keep the lock outside the Kaggle upload folder so it is never published.
    lock = root.parent / f".{root.name}.bybit_sync.lock"
    with exclusive_lock(lock):
        now_ms = int(time.time() * 1000)
        latest_closed_start = (now_ms // INTERVAL_MS) * INTERVAL_MS - INTERVAL_MS
        initial_start = utc_ms(args.start)
        initial_funding_start = utc_ms(args.funding_start)
        manifest = {
            "schema_version": 2,
            "venue": "BYBIT",
            "category": "linear",
            "timeframe": "15m",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "roots": {"klines": str(root), "funding": str(funding_root)},
            "symbols": {},
        }

        for symbol in args.symbols:
            entry: dict = {}

            kline_path = root / symbol / "15m" / f"{symbol}_15m.parquet"
            old = read_existing(kline_path, KLINE_COLUMNS)
            cursor = int(old["timestamp"].max()) + INTERVAL_MS if len(old) else initial_start
            if cursor <= latest_closed_start:
                fresh = fetch_bars(symbol, "kline", cursor, latest_closed_start)
                merged = merge_series(old, fresh, KLINE_COLUMNS)
                merged["timestamp"] = merged["timestamp"].astype("int64")
                for col in ("open", "high", "low", "close", "volume", "quote_volume"):
                    merged[col] = pd.to_numeric(merged[col], errors="raise").astype("float64")
                merged["datetime"] = pd.to_datetime(merged["timestamp"], unit="ms")
                report = validate_bars(merged, symbol, "kline")
                if not report["pass"]:
                    raise RuntimeError(
                        f"{symbol}: {report['missing_15m_bars']} missing 15m bars; "
                        "dataset is not published. Backfill/reconcile the gap first."
                    )
                atomic_write_parquet(merged[KLINE_COLUMNS], kline_path)
            else:
                merged = old
                report = validate_bars(merged, symbol, "kline")
            entry["klines"] = {
                **report, "file": str(kline_path.relative_to(root)),
                "sha256": sha256_file(kline_path),
            }
            print(f"{symbol}: klines rows={report['rows']} gaps={report['missing_15m_bars']}",
                  flush=True)

            if args.with_mark:
                mark_path = root / symbol / "15m" / f"{symbol}_mark_15m.parquet"
                old_mark = read_existing(mark_path, MARK_COLUMNS)
                cursor = int(old_mark["timestamp"].max()) + INTERVAL_MS if len(old_mark) else initial_start
                if cursor <= latest_closed_start:
                    fresh = fetch_bars(symbol, "mark-price-kline", cursor, latest_closed_start)
                    merged_mark = merge_series(old_mark, fresh, MARK_COLUMNS)
                    merged_mark["timestamp"] = merged_mark["timestamp"].astype("int64")
                    for col in ("open", "high", "low", "close"):
                        merged_mark[col] = pd.to_numeric(merged_mark[col], errors="raise").astype("float64")
                    merged_mark["datetime"] = pd.to_datetime(merged_mark["timestamp"], unit="ms")
                    mark_report = validate_bars(merged_mark, symbol, "mark")
                    if not mark_report["pass"]:
                        raise RuntimeError(
                            f"{symbol}: {mark_report['missing_15m_bars']} missing mark bars; "
                            "dataset is not published. Backfill/reconcile the gap first."
                        )
                    atomic_write_parquet(merged_mark[MARK_COLUMNS], mark_path)
                else:
                    mark_report = validate_bars(old_mark, symbol, "mark")
                entry["mark_15m"] = {
                    **mark_report, "file": str(mark_path.relative_to(root)),
                    "sha256": sha256_file(mark_path),
                }
                print(f"{symbol}: mark rows={mark_report['rows']} "
                      f"gaps={mark_report['missing_15m_bars']}", flush=True)

            funding_path = funding_root / symbol / f"{symbol}_funding_rate.parquet"
            old_funding = read_existing(funding_path, FUNDING_COLUMNS)
            cursor = (int(old_funding["ts_event"].max()) + 1 if len(old_funding)
                      else initial_funding_start)
            if cursor <= now_ms:
                fresh = fetch_funding(symbol, cursor, now_ms)
                merged_funding = merge_series(old_funding, fresh, FUNDING_COLUMNS)
                merged_funding["ts_event"] = merged_funding["ts_event"].astype("int64")
                merged_funding["funding_rate"] = pd.to_numeric(
                    merged_funding["funding_rate"], errors="raise").astype("float64")
                merged_funding["funding_interval_hours"] = FUNDING_INTERVAL_HOURS
                funding_report = validate_funding(merged_funding, symbol)
                atomic_write_parquet(merged_funding[FUNDING_COLUMNS], funding_path)
            else:
                funding_report = validate_funding(old_funding, symbol)
            entry["funding"] = {
                **funding_report, "file": str(funding_path.relative_to(funding_root)),
                "sha256": sha256_file(funding_path),
            }
            print(f"{symbol}: funding rows={funding_report['rows']} "
                  f"start={funding_report['start_ms']}", flush=True)

            manifest["symbols"][symbol] = entry

        manifest_path = root / "data-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if args.publish_kaggle:
            kaggle_publish(root, args.kaggle_dataset, args.create_kaggle_dataset)
        print(json.dumps({"status": "ok", "manifest": str(manifest_path),
                          "kaggle_published": bool(args.publish_kaggle)}, indent=2))
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
