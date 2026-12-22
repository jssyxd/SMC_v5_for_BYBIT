#!/usr/bin/env python3
"""Incrementally refresh Bybit V5 linear perpetual 15m klines.

Only the four task-contract symbols are allowed: BTCUSDT, ETHUSDT, SOLUSDT,
BNBUSDT. Public market data only; no API keys are used or needed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
BAR_MS = 15 * 60 * 1000
DEFAULT_BASE_URL = "https://api.bybit.com"
COLS = ["timestamp", "datetime", "open", "high", "low", "close", "volume", "quote_volume"]


def fetch_page(base_url: str, symbol: str, start_ms: int, end_ms: int, timeout: float = 20.0) -> list[list]:
    params = {
        "category": "linear",
        "symbol": symbol,
        "interval": "15",
        "start": str(int(start_ms)),
        "end": str(int(end_ms)),
        "limit": "1000",
    }
    url = base_url.rstrip("/") + "/v5/market/kline?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "smc-autoresearch/1.0", "Accept": "application/json"})
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if int(data.get("retCode", -1)) != 0:
                raise RuntimeError(f"bybit retCode={data.get('retCode')} retMsg={data.get('retMsg')}")
            return (data.get("result") or {}).get("list") or []
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{symbol} page {start_ms}-{end_ms} failed: {last}")


def fetch_range(base_url: str, symbol: str, start_ms: int, end_ms: int,
                sleep_s: float = 0.08, log=print) -> pd.DataFrame:
    rows: dict[int, dict] = {}
    cursor = int(start_ms)
    end_limit = int(end_ms)
    pages = 0
    while cursor <= end_limit:
        page_end = min(cursor + 1000 * BAR_MS - 1, end_limit)
        raw = fetch_page(base_url, symbol, cursor, page_end)
        if not raw:
            cursor = page_end + 1
            continue
        max_ts = cursor
        for r in raw:
            if not isinstance(r, (list, tuple)) or len(r) < 7:
                continue
            try:
                ts = int(r[0])
                o, h, l, c, v, qv = (float(r[1]), float(r[2]), float(r[3]),
                                     float(r[4]), float(r[5]), float(r[6]))
            except (TypeError, ValueError):
                continue
            if ts < start_ms or ts > end_limit or ts in rows:
                continue
            rows[ts] = {
                "timestamp": ts,
                "datetime": pd.Timestamp(ts, unit="ms", tz="UTC").tz_localize(None),
                "open": o, "high": h, "low": l, "close": c,
                "volume": v, "quote_volume": qv,
            }
            max_ts = max(max_ts, ts)
        pages += 1
        cursor = max_ts + BAR_MS
        if sleep_s > 0:
            time.sleep(sleep_s)
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows.values()).sort_values("timestamp").reset_index(drop=True)
    if pages > 5:
        log(f"{symbol}: fetched {len(df)} bars in {pages} pages")
    return df[COLS]


def validate_df(df: pd.DataFrame, symbol: str) -> dict:
    if len(df) == 0:
        raise ValueError(f"{symbol}: empty dataframe")
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    if not np.all(np.diff(ts) > 0):
        raise ValueError(f"{symbol}: timestamps not strictly increasing")
    if len(np.unique(ts)) != len(ts):
        raise ValueError(f"{symbol}: duplicate timestamps")
    if np.any(ts % BAR_MS != 0):
        raise ValueError(f"{symbol}: timestamps not aligned to 15m grid")
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    if not (np.all(h >= np.maximum(o, c)) and np.all(l <= np.minimum(o, c)) and np.all(h >= l)):
        raise ValueError(f"{symbol}: OHLC envelope violation")
    if not (np.all(o > 0) and np.all(h > 0) and np.all(l > 0) and np.all(c > 0)):
        raise ValueError(f"{symbol}: non-positive price")
    if not (np.all(df["volume"].to_numpy(dtype=float) >= 0)
            and np.all(df["quote_volume"].to_numpy(dtype=float) >= 0)):
        raise ValueError(f"{symbol}: negative volume")
    return {
        "rows": int(len(df)),
        "start_utc": str(pd.Timestamp(int(ts[0]), unit="ms", tz="UTC")),
        "end_utc": str(pd.Timestamp(int(ts[-1]), unit="ms", tz="UTC")),
        "last_close_utc": str(pd.Timestamp(int(ts[-1]) + BAR_MS, unit="ms", tz="UTC")),
        "missing_grid_bars": int((np.diff(ts) != BAR_MS).sum()),
    }


def refresh_symbol(base_url: str, out_root: Path, symbol: str, days: int,
                   sleep_s: float) -> dict:
    path = out_root / symbol / "15m" / f"{symbol}_15m.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    last_closed_start = ((now_ms // BAR_MS) * BAR_MS) - BAR_MS
    existing = pd.DataFrame(columns=COLS)
    if path.exists():
        try:
            existing = pd.read_parquet(path)
            existing = existing.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
            if len(existing) and not pd.api.types.is_datetime64_any_dtype(existing["datetime"]):
                existing["datetime"] = pd.to_datetime(existing["timestamp"], unit="ms")
        except Exception as exc:  # noqa: BLE001
            print(f"{symbol}: ignoring unreadable existing parquet ({type(exc).__name__})", file=sys.stderr)
            existing = pd.DataFrame(columns=COLS)
    lookback_start = ((last_closed_start - int(days) * 24 * 60 * 60 * 1000) // BAR_MS) * BAR_MS
    if len(existing):
        # Incremental: continue from the last stored bar so no gap is introduced.
        existing = existing[existing["timestamp"] <= last_closed_start].copy()
        start_ms = int(existing["timestamp"].max()) + BAR_MS if len(existing) else lookback_start
    else:
        start_ms = lookback_start
    fresh = pd.DataFrame(columns=COLS)
    if start_ms <= last_closed_start:
        fresh = fetch_range(base_url, symbol, start_ms, last_closed_start, sleep_s=sleep_s)
    frames = [f for f in (existing, fresh) if len(f)]
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
    if len(merged):
        merged = merged.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        merged = merged[merged["timestamp"] <= last_closed_start].reset_index(drop=True)
        merged["datetime"] = pd.to_datetime(merged["timestamp"], unit="ms")
    stats = validate_df(merged, symbol)
    tmp = path.with_suffix(".parquet.tmp")
    merged[COLS].to_parquet(tmp, index=False)
    tmp.replace(path)
    stats.update({"symbol": symbol, "path": str(path), "fresh_bars": int(len(fresh))})
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("BYBIT_DATA_ROOT", "data/bybit_perpetuals"))
    ap.add_argument("--days", type=int, default=760)
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--base-url",
                    default=os.environ.get("BYBIT_PUBLIC_BASE_URL") or DEFAULT_BASE_URL)
    ap.add_argument("--sleep", type=float, default=0.08)
    args = ap.parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    bad = [s for s in symbols if s not in SYMBOLS]
    if bad:
        raise SystemExit(f"symbols outside contract: {bad}")
    out_root = Path(args.out)
    summary = {"source": "bybit_v5_public_kline", "base_url": args.base_url,
               "days": args.days, "symbols": {}}
    for symbol in symbols:
        stats = refresh_symbol(args.base_url, out_root, symbol, args.days, args.sleep)
        summary["symbols"][symbol] = stats
        print(f"{symbol}: rows={stats['rows']} fresh={stats['fresh_bars']} "
              f"range={stats['start_utc']}..{stats['end_utc']}", flush=True)
    (out_root / "refresh_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
