"""Incremental Bybit kline ingestion for the governed lake.

Layout under ``--root`` (default /opt/smc-v5-data/bybit_perpetuals):

    {root}/{SYM}/15m/{SYM}_15m.parquet          spot kline 15m
    {root}/{SYM}/1m/{SYM}_1m.parquet            spot kline 1m
    {root}/{SYM}/15m/{SYM}_mark_15m.parquet     mark-price kline 15m
    {root}/{SYM}/15m/{SYM}_premium_15m.parquet  premium-index-price kline 15m

Only fully closed bars (``ts + tf <= now``) are written.  Ingestion is
incremental: it continues from the last stored bar, pages 1000 bars at a
time, and writes atomically (tmp + os.replace) after sort/dedupe and
validation.

Retention policy: 15m klines (and 15m mark/premium) are the long-term store
and keep full history.  1m klines are a rolling window of the last
``--keep-1m-days`` days (default 2).  When a 1m file is absent, ingestion
starts at ``now - keep_days`` instead of the historical 1m coverage start;
after merge/validation rows older than ``last_bar - keep_days`` are pruned
before the file is written, so rows/coverage reflect the trimmed window.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from . import bybit_api, governance

SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
TIMEFRAMES = {"15m": 15 * 60 * 1000, "1m": 60 * 1000}
# Earliest bar for a fresh file, inclusive.  Bybit linear perp klines start
# 2021-12-21 ~19:30 UTC; the API returns nothing before its first bar.
DAY_MS = 24 * 60 * 60 * 1000
COVERAGE_START = {
    "15m": 1_640_044_800_000,   # 2021-12-21 00:00 UTC
}
MARK_PREMIUM_START = 1_758_240_000_000  # 2025-09-19 00:00 UTC
DEFAULT_KEEP_1M_DAYS = 2


def prune_rolling(df: pd.DataFrame, bar_ms: int, keep_days: float) -> pd.DataFrame:
    """Drop rows older than ``last_bar - keep_days`` (inclusive lower bound)."""
    if df is None or df.empty or keep_days is None or keep_days <= 0:
        return df
    keep_ms = int(round(keep_days * DAY_MS))
    last = int(df["timestamp"].max())
    cutoff = last - keep_ms
    kept = df[df["timestamp"] >= cutoff]
    return kept.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def last_closed_start_ms(now_ms: int, bar_ms: int) -> int:
    """Latest bar start whose bar has fully closed (ts + bar_ms <= now)."""
    return ((now_ms // bar_ms) * bar_ms) - bar_ms


def load_existing(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_parquet(path)
        df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if len(df) and "datetime" in df.columns and \
                not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df
    except Exception:  # noqa: BLE001  unreadable file: rebuild from API
        return pd.DataFrame(columns=cols)


def merge_frames(existing: pd.DataFrame, fresh: pd.DataFrame, ceiling_ms: int,
                 cols: list[str]) -> pd.DataFrame:
    """Sort, dedupe on timestamp, and drop bars past the closed ceiling."""
    frames = [f for f in (existing, fresh) if len(f)]
    if not frames:
        return pd.DataFrame(columns=cols)
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    merged = merged[merged["timestamp"] <= ceiling_ms].reset_index(drop=True)
    return merged


def ingest_kline(symbol: str, tf: str, root: Path, *, base_url: str,
                 sleep_s: float, log=print,
                 keep_1m_days: float = DEFAULT_KEEP_1M_DAYS) -> dict:
    bar_ms = TIMEFRAMES[tf]
    interval = "1" if tf == "1m" else "15"
    cols = bybit_api.KLINE_COLS
    path = root / symbol / tf / f"{symbol}_{tf}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    ceiling = last_closed_start_ms(now_ms, bar_ms)
    existing = load_existing(path, cols)
    if len(existing):
        floor = int(existing["timestamp"].max()) + bar_ms
    elif tf == "1m" and keep_1m_days and keep_1m_days > 0:
        # rolling 1m store: a fresh file starts from the retention window
        keep_ms = int(round(keep_1m_days * DAY_MS))
        floor = ((now_ms - keep_ms) // bar_ms) * bar_ms
    else:
        floor = COVERAGE_START[tf]
    fresh = pd.DataFrame(columns=cols)
    if floor <= ceiling:
        rows = bybit_api.iter_kline(symbol, interval, floor, ceiling,
                                    base_url=base_url, sleep_s=sleep_s)
        if rows:
            fresh = pd.DataFrame(rows, columns=cols)
    merged = merge_frames(existing, fresh, ceiling, cols)
    stats = governance.validate_ohlc(merged, bar_ms=bar_ms)
    if stats["status"] == "fail":
        raise RuntimeError(f"{symbol} {tf}: validation failed: {stats['failures']}")
    trimmed_rows = 0
    if tf == "1m" and keep_1m_days and keep_1m_days > 0:
        before = len(merged)
        merged = prune_rolling(merged, bar_ms, keep_1m_days)
        trimmed_rows = before - len(merged)
        if trimmed_rows:
            stats = governance.validate_ohlc(merged, bar_ms=bar_ms)
            if stats["status"] == "fail":
                raise RuntimeError(f"{symbol} {tf}: validation failed after prune: "
                                   f"{stats['failures']}")
    tmp = path.with_suffix(".parquet.tmp")
    merged[cols].to_parquet(tmp, index=False)
    os.replace(tmp, path)
    stats.update({"symbol": symbol, "timeframe": tf, "path": str(path),
                  "fresh_bars": int(len(fresh)), "trimmed_rows": int(trimmed_rows)})
    log(f"{symbol} {tf}: rows={stats['rows']} fresh={stats['fresh_bars']} "
        f"trimmed={stats['trimmed_rows']} missing={stats['missing_bars']} "
        f"{stats['first_utc']}..{stats['last_utc']}")
    return stats


def ingest_index(symbol: str, kind: str, root: Path, *, base_url: str,
                 sleep_s: float, log=print) -> dict:
    """kind in {"mark", "premium"}: 15m mark/premium kline into {SYM}_mark_15m.parquet."""
    bar_ms = TIMEFRAMES["15m"]
    cols = bybit_api.INDEX_COLS
    fname = f"{symbol}_{kind}_15m.parquet"
    path = root / symbol / "15m" / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    ceiling = last_closed_start_ms(now_ms, bar_ms)
    existing = load_existing(path, cols)
    if len(existing):
        floor = int(existing["timestamp"].max()) + bar_ms
    else:
        floor = MARK_PREMIUM_START
    fresh = pd.DataFrame(columns=cols)
    if floor <= ceiling:
        if kind == "mark":
            rows = bybit_api.iter_mark_price_kline(symbol, "15", floor, ceiling,
                                                   base_url=base_url, sleep_s=sleep_s)
        else:
            rows = bybit_api.iter_premium_index_kline(symbol, "15", floor, ceiling,
                                                      base_url=base_url, sleep_s=sleep_s)
        if rows:
            fresh = pd.DataFrame(rows, columns=cols)
    merged = merge_frames(existing, fresh, ceiling, cols)
    require_positive = kind != "premium"
    stats = governance.validate_ohlc(merged, bar_ms=bar_ms,
                                     require_positive=require_positive,
                                     has_volume=False)
    if stats["status"] == "fail":
        raise RuntimeError(f"{symbol} {kind}: validation failed: {stats['failures']}")
    tmp = path.with_suffix(".parquet.tmp")
    merged[cols].to_parquet(tmp, index=False)
    os.replace(tmp, path)
    stats.update({"symbol": symbol, "timeframe": "15m", "kind": kind,
                  "path": str(path), "fresh_bars": int(len(fresh))})
    log(f"{symbol} {kind} 15m: rows={stats['rows']} fresh={stats['fresh_bars']} "
        f"missing={stats['missing_bars']} {stats['first_utc']}..{stats['last_utc']}")
    return stats


def main() -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root",
                    default=os.environ.get("BYBIT_DATA_ROOT",
                                           "/opt/smc-v5-data/bybit_perpetuals"))
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--timeframes", default="15m,1m")
    ap.add_argument("--keep-1m-days", type=float, default=DEFAULT_KEEP_1M_DAYS,
                    help="rolling retention window in days for 1m klines "
                         "(default 2; 0 disables pruning); 15m keeps full history")
    ap.add_argument("--index", action="store_true",
                    help="also ingest 15m mark and premium index klines")
    ap.add_argument("--base-url",
                    default=os.environ.get("BYBIT_PUBLIC_BASE_URL")
                    or bybit_api.DEFAULT_BASE_URL)
    ap.add_argument("--sleep", type=float, default=0.08)
    args = ap.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    bad = [s for s in symbols if s not in SYMBOLS]
    if bad:
        raise SystemExit(f"symbols outside contract: {bad}")
    tfs = [t.strip() for t in args.timeframes.split(",") if t.strip()]
    bad_tf = [t for t in tfs if t not in TIMEFRAMES]
    if bad_tf:
        raise SystemExit(f"timeframes outside contract: {bad_tf}")

    root = Path(args.root)
    summary = {"source": "bybit_v5_public_kline", "base_url": args.base_url,
               "symbols": {}}
    for symbol in symbols:
        per = {"symbol": symbol, "timeframes": {}, "index": {}}
        for tf in tfs:
            per["timeframes"][tf] = ingest_kline(
                symbol, tf, root, base_url=args.base_url, sleep_s=args.sleep,
                keep_1m_days=args.keep_1m_days)
        if args.index:
            for kind in ("mark", "premium"):
                per["index"][kind] = ingest_index(
                    symbol, kind, root, base_url=args.base_url, sleep_s=args.sleep)
        summary["symbols"][symbol] = per
    (root / "ingest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ingest failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
