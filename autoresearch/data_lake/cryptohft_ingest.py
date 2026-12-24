#!/usr/bin/env python3
"""Ingest cryptohftdata Bybit-futures hourly parquet and derive compact metrics.

Retention policy: every micro data type (orderbook, trades, mark_price,
open_interest, liquidations) keeps a rolling window of ``--keep-days`` days
(default 2).  After deriving, raw hourly files and derived rows older than
the window are deleted.  If the retained raw tree still exceeds
``--keep-max-bytes`` (default 300 MB), the oldest raw hourly files are
deleted first; the derived 1m/1h artifacts keep the full rolling window.

Source: GET https://api.cryptohftdata.com/v1/download?file=bybit/{YYYY-MM-DD}/{HH}/{SYMBOL}_{data_type}.parquet
Auth: X-API-Key header (read from CRYPTOHFTDATA_API_KEY env, else /opt/smc-v5-data/.cryptohftdata_key).

Raw files land under <root>/crypto_hft/raw/bybit/{YYYY-MM-DD}/{HH}/{SYMBOL}_{data_type}.parquet
and are kept for governance (sha256 + coverage recorded in the manifest). Compact derived
artifacts land under <root>/crypto_hft/derived/. The run is idempotent: existing raw files
are skipped on re-run and derived frames are rebuilt deterministically from raw files.

Timestamps: exchange event times are milliseconds since epoch. Orderbook snapshots are keyed
by ``received_time`` (nanoseconds) and carry ``event_time`` (milliseconds) for the bar clock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
DATA_TYPES = ("trades", "orderbook", "mark_price", "open_interest", "liquidations")
EXCHANGE = "bybit"
BASE_URL = os.environ.get("CRYPTOHFTDATA_BASE_URL", "https://api.cryptohftdata.com/v1/download")
USER_AGENT = "smc-autoresearch/1.0"
DEFAULT_KEY_FILE = "/opt/smc-v5-data/.cryptohftdata_key"

# Columns actually read from each raw parquet, plus the decimal-string columns parsed to float.
RAW_COLS: dict[str, list[str]] = {
    "orderbook": ["received_time", "event_time", "symbol", "event_type", "side", "price", "quantity", "last_update_id"],
    "trades": ["event_time", "trade_id", "price", "quantity", "is_buyer_maker"],
    "mark_price": ["event_time", "mark_price", "index_price", "funding_rate"],
    "open_interest": ["timestamp", "sum_open_interest", "sum_open_interest_value"],
    "liquidations": ["event_time", "side", "price", "filled_quantity", "quantity"],
}

DERIVED_KIND = {
    "orderbook": "orderbook_1m",
    "trades": "trades_1m",
    "mark_price": "mark_price_1m",
    "open_interest": "open_interest_1h",
    "liquidations": "liquidations_1h",
}

ORDERBOOK_COLS = [
    "ts_ms", "mid", "spread_bps", "bid_depth_usd_01", "bid_depth_usd_05",
    "ask_depth_usd_01", "ask_depth_usd_05", "best_bid", "best_ask", "n_updates",
]
TRADES_COLS = ["ts_ms", "buy_volume", "sell_volume", "trade_count", "vwap", "notional"]
MARK_COLS = ["ts_ms", "mark_price", "index_price", "funding_rate"]
OI_COLS = ["ts_ms", "oi_btc_mean", "oi_btc_last", "oi_usd_mean", "oi_usd_last"]
LIQ_COLS = ["ts_ms", "n_liq", "sell_qty", "buy_qty", "notional"]


_BAND_EPS = 1e-9  # relative; expands band edges by a negligible amount so levels exactly on the boundary (which float can push just outside) are included


def _to_float(s: pd.Series) -> pd.Series:
    """Parse decimal-string columns to float64; unparsable/missing become NaN."""
    if s.dtype == object or str(s.dtype) in ("string", "str", "large_string"):
        return pd.to_numeric(s.astype("string").str.strip(), errors="coerce")
    return pd.to_numeric(s, errors="coerce")

# --------------------------------------------------------------------------- aggregation

def _book_metrics(bid: dict, ask: dict, n_upd: int) -> tuple | None:
    if not bid or not ask:
        return None
    bb = max(bid)
    ba = min(ask)
    if ba <= bb:
        return None  # crossed book: transient inconsistency, skip the minute
    mid = (bb + ba) / 2.0
    spread_bps = (ba - bb) / mid * 1e4
    lo01 = mid * (1.0 - 0.001 - _BAND_EPS)
    hi01 = mid * (1.0 + 0.001 + _BAND_EPS)
    lo05 = mid * (1.0 - 0.005 - _BAND_EPS)
    hi05 = mid * (1.0 + 0.005 + _BAND_EPS)
    b01 = sum(p * q for p, q in bid.items() if p >= lo01)
    b05 = sum(p * q for p, q in bid.items() if p >= lo05)
    a01 = sum(p * q for p, q in ask.items() if p <= hi01)
    a05 = sum(p * q for p, q in ask.items() if p <= hi05)
    return (bb, ba, mid, spread_bps, b01, b05, a01, a05, n_upd)


def aggregate_orderbook(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the orderbook from the hourly snapshot + update deltas -> one row per minute."""
    cols = ORDERBOOK_COLS
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    df = df.copy()
    df["price"] = _to_float(df["price"])
    df["qty"] = _to_float(df["quantity"])
    df = df.dropna(subset=["price", "qty"])

    snap = df[df["event_type"].eq("snapshot")]
    if snap.empty:
        return pd.DataFrame(columns=cols)
    bid: dict[float, float] = {}
    ask: dict[float, float] = {}
    for side, p, q in zip(snap["side"].to_numpy(), snap["price"].to_numpy(), snap["qty"].to_numpy()):
        if q > 0:
            (bid if side == "bid" else ask)[float(p)] = float(q)
    if not bid or not ask:
        return pd.DataFrame(columns=cols)

    upd = df[df["event_type"].eq("update")]
    if upd.empty:
        return pd.DataFrame(columns=cols)
    upd = upd.sort_values("last_update_id", kind="stable")
    sides = upd["side"].to_numpy()
    prices = upd["price"].to_numpy()
    qtys = upd["qty"].to_numpy()
    minutes = (upd["event_time"].astype("int64") // 60000 * 60000).to_numpy()

    rows: list[tuple] = []
    prev_min = int(minutes[0])
    n_upd = 0
    for i in range(len(upd)):
        m = int(minutes[i])
        if m != prev_min:
            mtr = _book_metrics(bid, ask, n_upd)
            if mtr is not None:
                rows.append((prev_min, *mtr))
            prev_min = m
            n_upd = 0
        s = sides[i]
        p = float(prices[i])
        q = float(qtys[i])
        book = bid if s == "bid" else ask
        if q <= 0:
            book.pop(p, None)
        else:
            book[p] = q
        n_upd += 1
    mtr = _book_metrics(bid, ask, n_upd)
    if mtr is not None:
        rows.append((prev_min, *mtr))
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=["ts_ms", "best_bid", "best_ask", "mid", "spread_bps",
                                      "bid_depth_usd_01", "bid_depth_usd_05",
                                      "ask_depth_usd_01", "ask_depth_usd_05", "n_updates"])
    out["ts_ms"] = out["ts_ms"].astype("int64")
    return out[cols]


def aggregate_trades(df: pd.DataFrame) -> pd.DataFrame:
    cols = TRADES_COLS
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    df = df.copy()
    df["price"] = _to_float(df["price"])
    df["qty"] = _to_float(df["quantity"])
    df = df.dropna(subset=["price", "qty"])
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["minute"] = (df["event_time"].astype("int64") // 60000) * 60000
    df["notional"] = df["price"] * df["qty"]
    df["buy_qty"] = np.where(df["is_buyer_maker"].fillna(True).to_numpy(), 0.0, df["qty"].to_numpy())
    df["sell_qty"] = np.where(df["is_buyer_maker"].fillna(True).to_numpy(), df["qty"].to_numpy(), 0.0)
    agg = df.groupby("minute").agg(
        buy_volume=("buy_qty", "sum"), sell_volume=("sell_qty", "sum"),
        trade_count=("qty", "size"), notional=("notional", "sum"), total_qty=("qty", "sum"),
    ).reset_index()
    agg["vwap"] = agg["notional"] / agg["total_qty"].replace(0.0, np.nan)
    agg = agg.drop(columns=["total_qty"]).rename(columns={"minute": "ts_ms"})
    agg["ts_ms"] = agg["ts_ms"].astype("int64")
    return agg[cols]


def aggregate_mark_price(df: pd.DataFrame) -> pd.DataFrame:
    cols = MARK_COLS
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    df = df.copy()
    for c in ("mark_price", "index_price", "funding_rate"):
        if c in df.columns:
            df[c] = _to_float(df[c])
    df["minute"] = (df["event_time"].astype("int64") // 60000) * 60000
    df = df.sort_values("event_time")
    agg = df.groupby("minute").agg(
        mark_price=("mark_price", "last"),
        index_price=("index_price", "last"),
        funding_rate=("funding_rate", "last"),
    ).reset_index().rename(columns={"minute": "ts_ms"})
    agg["ts_ms"] = agg["ts_ms"].astype("int64")
    return agg[cols]


def aggregate_open_interest(df: pd.DataFrame) -> pd.DataFrame:
    cols = OI_COLS
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    df = df.copy()
    df["oi_btc"] = _to_float(df["sum_open_interest"])
    df["oi_usd"] = _to_float(df["sum_open_interest_value"])
    df["hour"] = (df["timestamp"].astype("int64") // 3600000) * 3600000
    df = df.sort_values("timestamp")
    agg = df.groupby("hour").agg(
        oi_btc_mean=("oi_btc", "mean"), oi_btc_last=("oi_btc", "last"),
        oi_usd_mean=("oi_usd", "mean"), oi_usd_last=("oi_usd", "last"),
    ).reset_index().rename(columns={"hour": "ts_ms"})
    agg["ts_ms"] = agg["ts_ms"].astype("int64")
    return agg[cols]


def aggregate_liquidations(df: pd.DataFrame) -> pd.DataFrame:
    cols = LIQ_COLS
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    df = df.copy()
    qty_col = "filled_quantity" if "filled_quantity" in df.columns else "quantity"
    df["qty"] = _to_float(df[qty_col])
    df["price"] = _to_float(df["price"])
    df = df.dropna(subset=["qty", "price"])
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["hour"] = (df["event_time"].astype("int64") // 3600000) * 3600000
    df["notional"] = df["price"] * df["qty"]
    side = df["side"].astype("string")
    df["sell_qty"] = np.where(side.eq("SELL").to_numpy(), df["qty"].to_numpy(), 0.0)
    df["buy_qty"] = np.where(side.eq("BUY").to_numpy(), df["qty"].to_numpy(), 0.0)
    agg = df.groupby("hour").agg(
        n_liq=("qty", "size"), sell_qty=("sell_qty", "sum"),
        buy_qty=("buy_qty", "sum"), notional=("notional", "sum"),
    ).reset_index().rename(columns={"hour": "ts_ms"})
    agg["ts_ms"] = agg["ts_ms"].astype("int64")
    return agg[cols]


AGGREGATORS = {
    "orderbook": aggregate_orderbook,
    "trades": aggregate_trades,
    "mark_price": aggregate_mark_price,
    "open_interest": aggregate_open_interest,
    "liquidations": aggregate_liquidations,
}


# --------------------------------------------------------------------------- download

def resolve_api_key() -> str:
    key = os.environ.get("CRYPTOHFTDATA_API_KEY")
    if key:
        return key.strip()
    keyfile = Path(os.environ.get("CRYPTOHFTDATA_KEY_FILE", DEFAULT_KEY_FILE))
    if keyfile.exists():
        return keyfile.read_text(encoding="utf-8").strip()
    raise SystemExit("no CRYPTOHFTDATA_API_KEY env var and no key file at " + str(keyfile))


def _headers(key: str) -> dict:
    return {"X-API-Key": key, "User-Agent": USER_AGENT}


def probe_status(key: str, api_path: str, timeout: float = 30.0) -> int:
    url = f"{BASE_URL}?file={urllib.parse.quote(api_path, safe='/')}"
    req = urllib.request.Request(url, headers=_headers(key))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(1)
        return 200
    except urllib.error.HTTPError as e:
        return e.code
    except urllib.error.URLError:
        return 0


def download_file(key: str, api_path: str, dest: Path, sleep_s: float, max_retries: int = 6) -> dict:
    """Download one hourly parquet. Returns {status, sha256?, bytes?}. 404 -> no events."""
    url = f"{BASE_URL}?file={urllib.parse.quote(api_path, safe='/')}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    hasher = hashlib.sha256()
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=_headers(key))
            with urllib.request.urlopen(req, timeout=120) as resp:
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
            tmp.replace(dest)
            return {"status": 200, "sha256": hasher.hexdigest(), "bytes": dest.stat().st_size}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"status": 404}
            if e.code == 401:
                raise SystemExit("API key rejected (HTTP 401)") from e
            if e.code == 429:
                wait = float(e.headers.get("Retry-After") or 2)
                time.sleep(max(wait, 1.0))
            elif e.code in (500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 30))
            else:
                last_err = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(min(2 ** attempt, 30))
        if attempt < max_retries - 1:
            time.sleep(sleep_s)
    raise RuntimeError(f"download failed after {max_retries} attempts: {last_err}")


def find_latest_hour(key: str, max_back: int = 24) -> datetime:
    now = datetime.now(timezone.utc)
    cur = now.replace(minute=0, second=0, microsecond=0)
    for back in range(max_back + 1):
        h = cur - timedelta(hours=back)
        path = f"{EXCHANGE}/{h:%Y-%m-%d}/{h:%H}/BTCUSDT_trades.parquet"
        if probe_status(key, path) == 200:
            return h
    raise RuntimeError("could not locate the latest closed hour")


def hour_range(start: datetime, end: datetime) -> list[datetime]:
    hours = []
    h = start
    while h <= end:
        hours.append(h)
        h += timedelta(hours=1)
    return hours

def retention_cutoff(latest: datetime, keep_days: float) -> datetime:
    """Start of the retained hourly window aligned with the plan windows."""
    return latest - timedelta(days=keep_days) + timedelta(hours=1)


def prune_raw_hours(raw_root: Path, cutoff: datetime,
                    keep_max_bytes: int | None = None) -> dict:
    """Delete raw hourly files older than cutoff, then oldest-first until under cap."""
    base = raw_root / "bybit"
    files: list[tuple[datetime, Path]] = []
    if base.exists():
        for p in base.rglob("*.parquet"):
            try:
                h = datetime.strptime(f"{p.parent.parent.name} {p.parent.name}",
                                      "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            files.append((h, p))
    files.sort(key=lambda x: (x[0], str(x[1])))
    deleted_files = 0
    deleted_bytes = 0

    def _rm(p: Path) -> None:
        nonlocal deleted_files, deleted_bytes
        try:
            size = p.stat().st_size
            p.unlink()
        except OSError:
            return
        deleted_files += 1
        deleted_bytes += size

    remaining: list[tuple[datetime, Path]] = []
    for h, p in files:
        if h < cutoff:
            _rm(p)
        else:
            remaining.append((h, p))
    if keep_max_bytes is not None and keep_max_bytes > 0:
        total = sum(p.stat().st_size for _, p in remaining if p.exists())
        if total > keep_max_bytes:
            for _, p in remaining:
                if total <= keep_max_bytes:
                    break
                if p.exists():
                    sz = p.stat().st_size
                    _rm(p)
                    total -= sz
    if base.exists():
        for d in sorted(base.rglob("*"), reverse=True):
            if d.is_dir():
                try:
                    d.rmdir()
                except OSError:
                    pass
        left = list(base.rglob("*.parquet"))
    else:
        left = []
    return {"deleted_files": deleted_files, "deleted_bytes": deleted_bytes,
            "remaining_files": len(left),
            "remaining_bytes": int(sum(p.stat().st_size for p in left))}


def trim_derived(derived_root: Path, cutoff_ms: int) -> dict:
    """Drop derived rows older than cutoff_ms and rewrite changed parquets atomically."""
    files = sorted(derived_root.rglob("*.parquet")) if derived_root.exists() else []
    trimmed_rows = 0
    for p in files:
        try:
            df = pd.read_parquet(p)
        except Exception:  # noqa: BLE001
            continue
        if "ts_ms" not in df.columns or df.empty:
            continue
        before = len(df)
        kept = df[df["ts_ms"].astype("int64") >= cutoff_ms].reset_index(drop=True)
        removed = before - len(kept)
        if removed:
            trimmed_rows += removed
            tmp = p.with_suffix(".parquet.tmp")
            kept.to_parquet(tmp, index=False)
            tmp.replace(p)
    return {"files": len(files), "trimmed_rows": trimmed_rows}


# --------------------------------------------------------------------------- plan / run

@dataclass
class FileRef:
    symbol: str
    data_type: str
    hour: datetime
    api_path: str
    raw_path: Path


def build_plan(symbols: list[str], latest: datetime, release_hours: int,
               extended_days: int, raw_root: Path) -> list[FileRef]:
    release_start = latest - timedelta(hours=release_hours - 1)
    extended_start = latest - timedelta(days=extended_days) + timedelta(hours=1)
    refs: list[FileRef] = []
    # priority order: orderbook + trades (release window) first, then extended light data.
    for data_type in ("orderbook", "trades"):
        for symbol in symbols:
            for h in sorted(hour_range(release_start, latest), reverse=True):
                refs.append(_ref(symbol, data_type, h, raw_root))
    for data_type in ("mark_price", "open_interest", "liquidations"):
        for symbol in symbols:
            for h in sorted(hour_range(extended_start, latest), reverse=True):
                refs.append(_ref(symbol, data_type, h, raw_root))
    return refs


def _ref(symbol: str, data_type: str, hour: datetime, raw_root: Path) -> FileRef:
    api_path = f"{EXCHANGE}/{hour:%Y-%m-%d}/{hour:%H}/{symbol}_{data_type}.parquet"
    raw_path = raw_root / "bybit" / f"{hour:%Y-%m-%d}" / f"{hour:%H}" / f"{symbol}_{data_type}.parquet"
    return FileRef(symbol, data_type, hour, api_path, raw_path)


def _coverage(df: pd.DataFrame, ts_col: str) -> tuple[int, int | None, int | None]:
    if df is None or df.empty:
        return 0, None, None
    ts = df[ts_col].astype("int64")
    return int(len(df)), int(ts.min()), int(ts.max())


def _ts_col(data_type: str) -> str:
    return "timestamp" if data_type == "open_interest" else "event_time"


def run(args) -> dict:
    root = Path(args.out)
    raw_root = root / "crypto_hft" / "raw"
    derived_root = root / "crypto_hft" / "derived"
    manifest_dir = root / "manifests"
    raw_root.mkdir(parents=True, exist_ok=True)
    derived_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    bad = [s for s in symbols if s not in SYMBOLS]
    if bad:
        raise SystemExit(f"symbols outside contract: {bad}")

    _key_cache: dict[str, str] = {}

    def key() -> str:
        if "k" not in _key_cache:
            _key_cache["k"] = resolve_api_key()
        return _key_cache["k"]

    if args.latest_hour:
        latest = datetime.fromisoformat(args.latest_hour).replace(tzinfo=timezone.utc)
    else:
        latest = find_latest_hour(key(), args.max_back)
    print(f"latest closed hour: {latest.isoformat()}", flush=True)
    cutoff = retention_cutoff(latest, args.keep_days)
    cutoff_ms = int(cutoff.timestamp() * 1000)

    plan = build_plan(symbols, latest, args.release_hours, args.extended_days, raw_root)
    print(f"plan: {len(plan)} files", flush=True)

    files_records: list[dict] = []
    derived_outputs: dict[str, dict] = {}
    schema_ok = True
    duplicates = 0
    missing_hours: list[dict] = []
    liquidations_empty: list[dict] = []
    budget_bytes = 0
    budget_stopped = False
    skipped_by_budget = 0

    # Group by (data_type, symbol) so derived artifacts are written once per group.
    from itertools import groupby
    plan_sorted = sorted(plan, key=lambda r: (DATA_TYPES.index(r.data_type), r.symbol))
    for (data_type, symbol), group in groupby(plan_sorted, key=lambda r: (r.data_type, r.symbol)):
        refs = list(group)
        frames: list[pd.DataFrame] = []
        n_attempted = 0
        for ref in refs:
            if budget_bytes >= args.max_bytes and not ref.raw_path.exists():
                budget_stopped = True
                skipped_by_budget += 1
                print(f"budget reached ({budget_bytes / 1e9:.2f} GB); skipping remaining", flush=True)
                continue
            n_attempted += 1
            rec = {"data_type": data_type, "symbol": symbol,
                   "hour": ref.hour.isoformat(), "path": str(ref.raw_path.relative_to(root))}
            if ref.raw_path.exists() and ref.raw_path.stat().st_size > 0:
                rec.update({"sha256": _sha256(ref.raw_path), "bytes": ref.raw_path.stat().st_size})
            elif args.skip_download:
                continue
            else:
                dl = download_file(key(), ref.api_path, ref.raw_path, args.sleep)
                if dl["status"] == 404:
                    rec["status"] = 404
                    if data_type == "liquidations":
                        liquidations_empty.append({"symbol": symbol, "hour": ref.hour.isoformat()})
                    else:
                        missing_hours.append({"data_type": data_type, "symbol": symbol,
                                              "hour": ref.hour.isoformat()})
                    files_records.append(rec)
                    continue
                rec.update({"sha256": dl["sha256"], "bytes": dl["bytes"]})
                budget_bytes += dl["bytes"]
            # derive this file
            try:
                raw = pd.read_parquet(ref.raw_path, columns=RAW_COLS[data_type])
                rows, ts_min, ts_max = _coverage(raw, _ts_col(data_type))
                rec.update({"rows": rows, "ts_min_ms": ts_min, "ts_max_ms": ts_max})
                frame = AGGREGATORS[data_type](raw)
                if frame is not None and len(frame):
                    frames.append(frame)
            except Exception as e:  # noqa: BLE001
                schema_ok = False
                rec["parse_error"] = f"{type(e).__name__}: {e}"
            files_records.append(rec)
            time.sleep(args.sleep)

        if not n_attempted:
            continue
        derived_path = derived_root / DERIVED_KIND[data_type] / f"{symbol}.parquet"
        merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(merged):
            merged = merged.sort_values("ts_ms")
            before = len(merged)
            merged = merged.drop_duplicates("ts_ms", keep="last")
            duplicates += before - len(merged)
            merged = merged[merged["ts_ms"].astype("int64") >= cutoff_ms].reset_index(drop=True)
        else:
            merged = pd.DataFrame(columns=AGGREGATORS[data_type](None).columns)
        derived_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = derived_path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        tmp.replace(derived_path)
        derived_outputs.setdefault(DERIVED_KIND[data_type], {})[symbol] = {
            "path": str(derived_path.relative_to(root)), "rows": int(len(merged)),
        }
        print(f"{data_type}/{symbol}: derived rows={len(merged)} files={n_attempted}", flush=True)

    # retention: delete old raw hourly files first (oldest-first cap), then trim derived rows
    prune_info = prune_raw_hours(raw_root, cutoff, args.keep_max_bytes)
    derived_trim = trim_derived(derived_root, cutoff_ms)
    files_records = [rec for rec in files_records
                     if rec.get("status") == 404 or (root / rec["path"]).exists()]

    # spread stats from orderbook_1m (after retention trim)
    spread_stats = _spread_stats(derived_root, symbols)
    (derived_root / "spread_stats.json").write_text(
        json.dumps(spread_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    release_start = latest - timedelta(hours=args.release_hours - 1)
    extended_start = latest - timedelta(days=args.extended_days) + timedelta(hours=1)
    manifest = {
        "dataset_id": "crypto_hft_bybit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": BASE_URL,
        "windows": {
            "latest_closed_hour_utc": latest.isoformat(),
            "orderbook_trades": {
                "start_utc": release_start.isoformat(), "end_utc": latest.isoformat(),
                "hours": args.release_hours,
            },
            "mark_oi_liquidations": {
                "start_utc": extended_start.isoformat(), "end_utc": latest.isoformat(),
                "hours": 24 * args.extended_days,
            },
        },
        "budget": {"max_bytes": args.max_bytes, "downloaded_bytes": budget_bytes,
                   "stopped": budget_stopped, "skipped_files": skipped_by_budget},
        "files": files_records,
        "validation": {
            "schema_ok": schema_ok, "duplicates": duplicates,
            "missing_hours": missing_hours, "missing_hours_count": len(missing_hours),
            "liquidations_empty_hours": len(liquidations_empty),
        },
        "derived": derived_outputs,
        "spread_stats": spread_stats,
        "retention": {
            "keep_days": args.keep_days,
            "cutoff_utc": cutoff.isoformat(),
            "keep_max_bytes": args.keep_max_bytes,
            "policy": ("raw hourly files and derived rows older than keep_days are "
                       "deleted after deriving; oldest raw files are deleted first "
                       "when the raw tree exceeds keep_max_bytes"),
            "pruned_raw": prune_info,
            "trimmed_derived": derived_trim,
        },
    }
    manifest_path = manifest_dir / "crypto_hft_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "dataset_id": manifest["dataset_id"], "files": len(files_records),
        "downloaded_bytes": budget_bytes, "duplicates": duplicates,
        "missing_hours_count": len(missing_hours),
        "budget_stopped": budget_stopped, "manifest": str(manifest_path),
    }, indent=2))
    return manifest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _spread_stats(derived_root: Path, symbols: list[str]) -> dict:
    def pct(x):
        return float(np.percentile(x, 90)) if len(x) else None

    out: dict = {}
    for symbol in symbols:
        p = derived_root / "orderbook_1m" / f"{symbol}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        stats: dict = {}
        for col in ("spread_bps", "bid_depth_usd_01", "bid_depth_usd_05",
                    "ask_depth_usd_01", "ask_depth_usd_05"):
            x = df[col].dropna()
            stats[col] = {
                "median": float(x.median()) if len(x) else None,
                "mean": float(x.mean()) if len(x) else None,
                "p90": pct(x),
            }
        out[symbol] = stats
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.environ.get("SMC_V5_DATA_ROOT", "/opt/smc-v5-data"))
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--release-hours", type=int, default=48)
    ap.add_argument("--extended-days", type=int, default=2)
    ap.add_argument("--keep-days", type=float, default=2.0,
                    help="rolling retention window in days for raw micro files and derived rows (default 2)")
    ap.add_argument("--keep-max-bytes", type=int, default=300_000_000,
                    help="cap on retained crypto_hft/raw bytes; oldest raw files are deleted first (default 300 MB)")
    ap.add_argument("--max-bytes", type=int, default=1_150_000_000)
    ap.add_argument("--sleep", type=float, default=0.12)
    ap.add_argument("--latest-hour", default=None, help="ISO UTC hour, e.g. 2026-12-24T03:00")
    ap.add_argument("--max-back", type=int, default=24)
    ap.add_argument("--skip-download", action="store_true", help="derive from existing raw files only")
    args = ap.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
