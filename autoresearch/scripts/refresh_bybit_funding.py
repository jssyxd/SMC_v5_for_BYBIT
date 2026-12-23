"""Refresh Bybit V5 USDT-linear perpetual funding history (public endpoint).

Writes one immutable-style Parquet per symbol into the Bybit-venue funding
root, schema: ts_event int64 (UTC ms, settlement time), funding_interval_hours
int64, funding_rate float64.  No API keys are required.  Incremental: continues
from the last stored settlement when a file exists.

Usage:
  python scripts/refresh_bybit_funding.py --out <funding_root> [--days 470]
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
INTERVAL_HOURS = 8
USER_AGENT = "smc-autoresearch/1.0"
PAGE_LIMIT = 200
DEFAULT_BASE_URL = os.environ.get("BYBIT_PUBLIC_BASE_URL", "https://api.bybit.com")
DEFAULT_OUT = os.environ.get(
    "BYBIT_FUNDING_ROOT",
    r"W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit",
)
DAY_MS = 86_400_000


def _get(url: str, attempts: int = 4, sleep_s: float = 1.5) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("retCode") != 0:
                raise RuntimeError(
                    f"Bybit retCode={payload.get('retCode')} {payload.get('retMsg')}")
            return payload
        except (urllib.error.URLError, TimeoutError, RuntimeError,
                json.JSONDecodeError) as err:
            last_err = err
            time.sleep(sleep_s * attempt)
    raise RuntimeError(f"fetch failed after {attempts} attempts: {last_err}")


def fetch_symbol(symbol, start_ms, end_ms, base_url, sleep_s=0.08):
    """Page through funding history ascending; settlements are 8h apart."""
    rows: list[dict] = []
    window_end = end_ms
    while start_ms < window_end:
        params = urllib.parse.urlencode({
            "category": "linear",
            "symbol": symbol,
            "startTime": start_ms,
            "endTime": window_end,
            "limit": PAGE_LIMIT,
        })
        payload = _get(f"{base_url}/v5/market/funding/history?{params}")
        page = payload["result"]["list"]
        if not page:
            break
        for item in page:
            rows.append({
                "ts_event": int(item["fundingRateTimestamp"]),
                "funding_interval_hours": INTERVAL_HOURS,
                "funding_rate": float(item["fundingRate"]),
            })
        oldest = min(int(item["fundingRateTimestamp"]) for item in page)
        if oldest >= window_end:
            break
        window_end = oldest - 1
        time.sleep(sleep_s)
    rows.sort(key=lambda r: r["ts_event"])
    seen: set[int] = set()
    out = []
    for r in rows:
        if r["ts_event"] in seen:
            continue
        seen.add(r["ts_event"])
        out.append(r)
    return out


def validate_df(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("empty funding frame")
    ts = df["ts_event"].to_numpy()
    if not (ts[1:] > ts[:-1]).all():
        raise ValueError("ts_event not strictly increasing")
    if not (df["funding_interval_hours"] == INTERVAL_HOURS).all():
        raise ValueError("unexpected funding interval")
    if not float("inf") > float(df["funding_rate"].max()) \
            or not float("-inf") < float(df["funding_rate"].min()):
        raise ValueError("non-finite funding_rate")
    return {
        "rows": int(len(df)),
        "start_utc": pd.Timestamp(int(ts[0]), unit="ms", tz="UTC").isoformat(),
        "end_utc": pd.Timestamp(int(ts[-1]), unit="ms", tz="UTC").isoformat(),
    }


def refresh_symbol(out_root, symbol, start_ms, end_ms, base_url):
    path = out_root / symbol / f"{symbol}_funding_rate.parquet"
    existing = pd.DataFrame(
        columns=["ts_event", "funding_interval_hours", "funding_rate"])
    if path.exists():
        try:
            existing = pd.read_parquet(path)
        except Exception:
            existing = pd.DataFrame(
                columns=["ts_event", "funding_interval_hours", "funding_rate"])
    if not existing.empty:
        start_ms = int(existing["ts_event"].max()) + 1
    fresh = (fetch_symbol(symbol, start_ms, end_ms, base_url)
             if start_ms <= end_ms else [])
    if fresh:
        frame = pd.concat([existing, pd.DataFrame(fresh)], ignore_index=True)
    else:
        frame = existing
    frame = (frame.drop_duplicates(subset=["ts_event"])
             .sort_values("ts_event").reset_index(drop=True))
    info = validate_df(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    info.update({"symbol": symbol, "path": str(path), "fresh_rows": len(fresh)})
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=DEFAULT_OUT, help="funding parquet root")
    parser.add_argument("--days", type=int, default=470,
                        help="lookback days for empty files")
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--sleep", type=float, default=0.08)
    args = parser.parse_args()
    out_root = Path(args.out)
    symbols = tuple(args.symbols.split(","))
    if any(s not in SYMBOLS for s in symbols):
        raise SystemExit(f"symbols must be within {SYMBOLS}")
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - args.days * DAY_MS
    summary = {}
    for symbol in symbols:
        info = refresh_symbol(out_root, symbol, start_ms, end_ms, args.base_url)
        summary[symbol] = info
        print(json.dumps(info))
    (out_root / "refresh_funding_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
