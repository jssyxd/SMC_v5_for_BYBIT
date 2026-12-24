"""Bybit V5 public REST client (urllib, no auth, retry/backoff).

Covers kline, funding history, mark-price-kline and premium-index-price-kline.
Every iterator pages the endpoint backward from ``end_ms`` toward ``start_ms``
(both inclusive), deduplicates on the bar timestamp, and returns rows sorted
ascending.  The mark-price and premium-index endpoints are probed here and
fail loudly when Bybit returns a non-zero retCode so ingestion records the
failure instead of fabricating data.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

DEFAULT_BASE_URL = "https://api.bybit.com"
USER_AGENT = "smc-autoresearch/1.0"
DEFAULT_ATTEMPTS = 4
DEFAULT_BACKOFF_S = 1.5
DEFAULT_TIMEOUT_S = 20.0
KLINE_PAGE_LIMIT = 1000
FUNDING_PAGE_LIMIT = 200

KLINE_COLS = ["timestamp", "datetime", "open", "high", "low", "close",
              "volume", "quote_volume"]
INDEX_COLS = ["timestamp", "datetime", "open", "high", "low", "close"]
FUNDING_COLS = ["ts_event", "funding_interval_hours", "funding_rate"]


class BybitApiError(RuntimeError):
    """Raised when a Bybit request exhausts retries or returns retCode != 0."""


def _get(url: str, *, attempts: int = DEFAULT_ATTEMPTS,
         backoff_s: float = DEFAULT_BACKOFF_S,
         timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("retCode") != 0:
                raise BybitApiError(
                    f"Bybit retCode={payload.get('retCode')} retMsg={payload.get('retMsg')}")
            return payload
        except (urllib.error.URLError, TimeoutError, BybitApiError,
                json.JSONDecodeError) as exc:
            last = exc
            time.sleep(backoff_s * attempt)
    raise BybitApiError(f"Bybit request failed after {attempts} attempts: {last}")


def _list(url: str) -> list:
    return (_get(url).get("result") or {}).get("list") or []


def _utc_naive(ts_ms: int) -> pd.Timestamp:
    return pd.Timestamp(ts_ms, unit="ms", tz="UTC").tz_localize(None)


def _parse_kline(item) -> tuple[int, dict] | None:
    """[startTime, open, high, low, close, volume, turnover] -> (ts, record)."""
    if not isinstance(item, (list, tuple)) or len(item) < 7:
        return None
    try:
        ts = int(item[0])
        o, h, l, c, v, qv = (float(item[1]), float(item[2]), float(item[3]),
                             float(item[4]), float(item[5]), float(item[6]))
    except (TypeError, ValueError):
        return None
    return ts, {
        "timestamp": ts,
        "datetime": _utc_naive(ts),
        "open": o, "high": h, "low": l, "close": c,
        "volume": v, "quote_volume": qv,
    }


def _parse_index(item) -> tuple[int, dict] | None:
    """[startTime, open, high, low, close] -> (ts, record)."""
    if not isinstance(item, (list, tuple)) or len(item) < 5:
        return None
    try:
        ts = int(item[0])
        o, h, l, c = (float(item[1]), float(item[2]), float(item[3]), float(item[4]))
    except (TypeError, ValueError):
        return None
    return ts, {
        "timestamp": ts,
        "datetime": _utc_naive(ts),
        "open": o, "high": h, "low": l, "close": c,
    }


def _page(endpoint: str, params_fn, floor_ms: int, ceiling_ms: int, parse,
          *, base_url: str = DEFAULT_BASE_URL, sleep_s: float = 0.08) -> list[dict]:
    """Backward-paginate a list-typed market endpoint. Returns ascending rows."""
    floor = int(floor_ms)
    cursor = int(ceiling_ms)
    seen: set[int] = set()
    rows: list[dict] = []
    while cursor >= floor:
        url = (base_url.rstrip("/") + "/v5/market/" + endpoint + "?"
               + urllib.parse.urlencode(params_fn(floor, cursor)))
        page = _list(url)
        if not page:
            break
        progressed = False
        oldest = cursor
        for item in page:
            parsed = parse(item)
            if parsed is None:
                continue
            ts, rec = parsed
            if ts < floor or ts > cursor or ts in seen:
                continue
            seen.add(ts)
            rows.append(rec)
            progressed = True
            if ts < oldest:
                oldest = ts
        if not progressed or oldest >= cursor:
            break
        if oldest <= floor:
            break
        cursor = oldest - 1
        if sleep_s > 0:
            time.sleep(sleep_s)
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def iter_kline(symbol: str, interval: str, start_ms: int, end_ms: int, *,
               category: str = "linear", base_url: str = DEFAULT_BASE_URL,
               limit: int = KLINE_PAGE_LIMIT, sleep_s: float = 0.08) -> list[dict]:
    """Kline bars (open/high/low/close + volume) in [start_ms, end_ms] ascending."""

    def params(floor: int, cursor: int) -> dict:
        return {"category": category, "symbol": symbol, "interval": interval,
                "start": str(floor), "end": str(cursor), "limit": str(limit)}

    return _page("kline", params, start_ms, end_ms, _parse_kline,
                 base_url=base_url, sleep_s=sleep_s)


def iter_mark_price_kline(symbol: str, interval: str, start_ms: int, end_ms: int, *,
                          category: str = "linear", base_url: str = DEFAULT_BASE_URL,
                          limit: int = KLINE_PAGE_LIMIT,
                          sleep_s: float = 0.08) -> list[dict]:
    """Mark-price kline bars (no volume) in [start_ms, end_ms] ascending."""

    def params(floor: int, cursor: int) -> dict:
        return {"category": category, "symbol": symbol, "interval": interval,
                "start": str(floor), "end": str(cursor), "limit": str(limit)}

    return _page("mark-price-kline", params, start_ms, end_ms, _parse_index,
                 base_url=base_url, sleep_s=sleep_s)


def iter_premium_index_kline(symbol: str, interval: str, start_ms: int, end_ms: int, *,
                             category: str = "linear", base_url: str = DEFAULT_BASE_URL,
                             limit: int = KLINE_PAGE_LIMIT,
                             sleep_s: float = 0.08) -> list[dict]:
    """Premium-index-price kline bars (no volume) in [start_ms, end_ms] ascending."""

    def params(floor: int, cursor: int) -> dict:
        return {"category": category, "symbol": symbol, "interval": interval,
                "start": str(floor), "end": str(cursor), "limit": str(limit)}

    return _page("premium-index-price-kline", params, start_ms, end_ms, _parse_index,
                 base_url=base_url, sleep_s=sleep_s)


def iter_funding(symbol: str, start_ms: int, end_ms: int, *,
                 category: str = "linear", base_url: str = DEFAULT_BASE_URL,
                 interval_hours: int = 8, limit: int = FUNDING_PAGE_LIMIT,
                 sleep_s: float = 0.08) -> list[dict]:
    """Funding settlements in [start_ms, end_ms] ascending.

    Settlement timestamps are 8h apart for the four contract symbols; the
    interval is recorded per row so governance can assert continuity.
    """
    floor = int(start_ms)
    cursor = int(end_ms)
    seen: set[int] = set()
    rows: list[dict] = []
    while cursor >= floor:
        params = urllib.parse.urlencode({
            "category": category, "symbol": symbol,
            "startTime": str(floor), "endTime": str(cursor), "limit": str(limit),
        })
        page = _list(f"{base_url.rstrip('/')}/v5/market/funding/history?{params}")
        if not page:
            break
        progressed = False
        oldest = cursor
        for item in page:
            try:
                ts = int(item["fundingRateTimestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if ts < floor or ts > cursor or ts in seen:
                continue
            seen.add(ts)
            rows.append({"ts_event": ts, "funding_interval_hours": interval_hours,
                         "funding_rate": float(item["fundingRate"])})
            progressed = True
            if ts < oldest:
                oldest = ts
        if not progressed or oldest >= cursor:
            break
        if oldest <= floor:
            break
        cursor = oldest - 1
        if sleep_s > 0:
            time.sleep(sleep_s)
    rows.sort(key=lambda r: r["ts_event"])
    return rows
