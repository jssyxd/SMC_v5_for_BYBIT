#!/usr/bin/env python3
"""Read-only Bybit V5 snapshot API for the SMC v5 dashboard.

Runs on 127.0.0.1:8787 (behind nginx ``/smc-api/``) and only performs Bybit V5
GET requests. It never places, amends, or cancels orders.

Endpoints:
  GET /health    liveness, no auth
  GET /status    wallet balance, positions, open orders, recent fills
  GET /runtime   runtime_state.json from SMC_LOG_DIR
  GET /history   equity_history.jsonl summary
  GET /daily     realized PnL / fills grouped by UTC day (best effort)
"""
from __future__ import annotations

import hmac
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SERVICE = "smc-v5-snapshot"
HOST = os.environ.get("SNAPSHOT_HOST", "127.0.0.1")
PORT = int(os.environ.get("SNAPSHOT_PORT", "8787"))
API_KEY = os.environ.get("BYBIT_API_KEY", "").strip()
API_SECRET = os.environ.get("BYBIT_API_SECRET", "").strip()
DEMO = os.environ.get("BYBIT_DEMO", "0").strip().lower() in ("1", "true", "yes", "on")
TOKEN = os.environ.get("SNAPSHOT_TOKEN", "").strip()
SMC_LOG_DIR = Path(os.environ.get("SMC_LOG_DIR", "/opt/smc-v5/logs"))
RUNTIME_PATH = SMC_LOG_DIR / "runtime_state.json"
HISTORY_PATH = SMC_LOG_DIR / "equity_history.jsonl"
BASE_URL = (
    os.environ.get("BYBIT_BASE_URL", "").strip()
    or ("https://api-demo.bybit.com" if DEMO else "https://api.bybit.com")
)
PUBLIC_BASE_URL = os.environ.get("BYBIT_PUBLIC_URL", "https://api.bybit.com").strip()
RECV_WINDOW = "10000"
CACHE_TTL = 2.0
LEVERAGE_CACHE_TTL = 30.0
TICKERS_CACHE_TTL = 5.0
_HTTP_TIMEOUT = 12.0
_LEVERAGE_SYMBOLS = ("BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT")
_TICKER_SYMBOLS = ("BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT")
_STATUS_LOCK = threading.Lock()
_STATUS_CACHE = {"ts": 0.0, "body": None, "status": 200}
_LEVERAGE_LOCK = threading.Lock()
_LEVERAGE_CACHE = {"ts": 0.0, "data": {}, "errors": {}}
_TICKERS_LOCK = threading.Lock()
_TICKERS_CACHE = {"ts": 0.0, "body": None}

FILLS_BY_DAY = 30


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _num(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def bybit_sign(api_key: str, api_secret: str, timestamp: str, recv_window: str, query: str) -> str:
    """Bybit V5 GET signature: HMAC_SHA256(timestamp + apiKey + recvWindow + query)."""
    payload = f"{timestamp}{api_key}{recv_window}{query}"
    return hmac.new(api_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def build_signed_headers(path: str, params: dict | None = None,
                         api_key: str | None = None, api_secret: str | None = None,
                         timestamp: str | None = None) -> tuple[str, dict]:
    key = API_KEY if api_key is None else api_key
    secret = API_SECRET if api_secret is None else api_secret
    query = urllib.parse.urlencode(sorted((params or {}).items()))
    ts = timestamp if timestamp is not None else str(int(time.time() * 1000))
    sign = bybit_sign(key, secret, ts, RECV_WINDOW, query)
    url = f"{BASE_URL.rstrip('/')}{path}" + (f"?{query}" if query else "")
    headers = {
        "User-Agent": "smc-v5-snapshot/1.0",
        "Accept": "application/json",
        "X-BAPI-API-KEY": key,
        "X-BAPI-TIMESTAMP": ts,
        "X-BAPI-RECV-WINDOW": RECV_WINDOW,
        "X-BAPI-SIGN": sign,
    }
    return url, headers


def urlopen_json(req: urllib.request.Request, timeout: float = _HTTP_TIMEOUT) -> dict:
    """Single seam for tests to mock Bybit HTTP (never called in unit tests)."""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def signed_get(path: str, params: dict | None = None, timeout: float = _HTTP_TIMEOUT) -> dict:
    if not API_KEY or not API_SECRET:
        raise RuntimeError("Bybit API credentials not configured")
    url, headers = build_signed_headers(path, params)
    req = urllib.request.Request(url, headers=headers)
    data = urlopen_json(req, timeout=timeout)
    ret_code = _int(data.get("retCode", -1), -1)
    if ret_code != 0:
        raise RuntimeError(f"Bybit {path} retCode={ret_code} retMsg={data.get('retMsg')}")
    result = data.get("result")
    return result if isinstance(result, dict) else {}


def public_get(path: str, params: dict | None = None, timeout: float = _HTTP_TIMEOUT) -> dict:
    query = urllib.parse.urlencode(sorted((params or {}).items()))
    url = f"{PUBLIC_BASE_URL.rstrip('/')}{path}" + (f"?{query}" if query else "")
    req = urllib.request.Request(url, headers={
        "User-Agent": "smc-v5-snapshot/1.0",
        "Accept": "application/json",
    })
    data = urlopen_json(req, timeout=timeout)
    ret_code = _int(data.get("retCode", -1), -1)
    if ret_code != 0:
        raise RuntimeError(f"Bybit {path} retCode={ret_code} retMsg={data.get('retMsg')}")
    result = data.get("result")
    return result if isinstance(result, dict) else {}


def fetch_leverages(force: bool = False) -> tuple[dict, dict]:
    """Read contract leverage settings from Bybit position/list per symbol.

    Bybit returns a flat row (size=0) with the configured leverage when a
    symbol is requested explicitly; the all-symbol query only returns open
    positions, so each tracked symbol is queried separately.
    """
    now = time.time()
    with _LEVERAGE_LOCK:
        if not force and _LEVERAGE_CACHE["data"] and now - _LEVERAGE_CACHE["ts"] < LEVERAGE_CACHE_TTL:
            return dict(_LEVERAGE_CACHE["data"]), dict(_LEVERAGE_CACHE["errors"])
    data: dict = {}
    errors: dict = {}
    for sym in _LEVERAGE_SYMBOLS:
        try:
            raw = signed_get("/v5/position/list", {
                "category": "linear", "symbol": sym, "limit": "200",
            })
            rows = raw.get("list") if isinstance(raw, dict) else []
            lev = None
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                if row.get("leverage") not in (None, ""):
                    lev = _num(row.get("leverage"))
                    break
            data[sym] = lev
        except Exception as exc:  # noqa: BLE001
            errors[sym] = f"{type(exc).__name__}: {exc}"
            data[sym] = None
    with _LEVERAGE_LOCK:
        _LEVERAGE_CACHE.update(ts=time.time(), data=dict(data), errors=dict(errors))
    return data, errors


def build_tickers() -> dict:
    now = time.time()
    with _TICKERS_LOCK:
        if _TICKERS_CACHE["body"] is not None and now - _TICKERS_CACHE["ts"] < TICKERS_CACHE_TTL:
            return json.loads(_TICKERS_CACHE["body"].decode("utf-8"))
    try:
        raw = public_get("/v5/market/tickers", {"category": "linear"})
        rows = raw.get("list") if isinstance(raw, dict) else []
        by_sym = {str(r.get("symbol", "")).upper(): r for r in (rows or []) if isinstance(r, dict)}
        items = []
        for sym in _TICKER_SYMBOLS:
            row = by_sym.get(sym)
            if not row:
                continue
            items.append({
                "instId": sym,
                "symbol": sym,
                "last": _num(row.get("lastPrice")),
                "changePct": _num(row.get("price24hPcnt")) * 100.0,
                "high24h": _num(row.get("highPrice24h")),
                "low24h": _num(row.get("lowPrice24h")),
                "turnover24h": _num(row.get("turnover24h")),
            })
        payload = {"ts": now_iso(), "source": "bybit_v5_public_tickers", "items": items, "errors": {}}
        code = 200
    except Exception as exc:  # noqa: BLE001
        payload = {"ts": now_iso(), "source": "bybit_v5_public_tickers", "items": [],
                   "errors": {"tickers": f"{type(exc).__name__}: {exc}"}}
        code = 200
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with _TICKERS_LOCK:
        _TICKERS_CACHE.update(ts=time.time(), body=body)
    return payload


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_wallet(result: dict) -> dict:
    rows = result.get("list") if isinstance(result, dict) else None
    account = rows[0] if isinstance(rows, list) and rows else {}
    coins = account.get("coin") if isinstance(account, dict) else []
    coin_rows = []
    usdt = {}
    for coin in coins or []:
        if not isinstance(coin, dict):
            continue
        entry = {
            "coin": str(coin.get("coin", "")),
            "equity": _num(coin.get("equity")),
            "walletBalance": _num(coin.get("walletBalance")),
            "availableToWithdraw": _num(coin.get("availableToWithdraw")),
            "unrealisedPnl": _num(coin.get("unrealisedPnl")),
            "cumRealisedPnl": _num(coin.get("cumRealisedPnl")),
            "usdValue": _num(coin.get("usdValue")),
        }
        coin_rows.append(entry)
        if entry["coin"].upper() == "USDT":
            usdt = entry
    total_equity = _num(account.get("totalEquity"))
    wallet_balance = usdt.get("walletBalance", 0.0) if usdt else 0.0
    if total_equity <= 0 and not usdt:
        for c in coin_rows:
            total_equity += c["usdValue"]
            wallet_balance += c["walletBalance"]
    available = _num(account.get("totalAvailableBalance"))
    if available <= 0 and total_equity > 0:
        available = total_equity
    return {
        "accountType": account.get("accountType") if isinstance(account, dict) else None,
        "totalEquity": total_equity,
        "totalAvailableBalance": available,
        "totalWalletBalance": wallet_balance,
        "totalPerpUPL": _num(account.get("totalPerpUPL")),
        "totalInitialMargin": _num(account.get("totalInitialMargin")),
        "usdt": usdt,
        "coins": coin_rows,
    }


def parse_position(row: dict) -> dict:
    side_raw = str(row.get("side", ""))
    side_lower = side_raw.lower()
    if side_lower == "buy":
        direction = "long"
    elif side_lower == "sell":
        direction = "short"
    else:
        direction = "flat"
    return {
        "symbol": str(row.get("symbol", "")),
        "side": side_raw,
        "direction": direction,
        "size": _num(row.get("size")),
        "avgPrice": _num(row.get("avgPrice")),
        "markPrice": _num(row.get("markPrice")),
        "unrealisedPnl": _num(row.get("unrealisedPnl")),
        "curRealisedPnl": _num(row.get("curRealisedPnl")),
        "leverage": _num(row.get("leverage")),
        "liquidationPrice": _num(row.get("liquidationPrice")),
        "stopLoss": _num(row.get("stopLoss")),
        "takeProfit": _num(row.get("takeProfit")),
        "positionIdx": _int(row.get("positionIdx")),
        "positionStatus": row.get("positionStatus"),
        "createdTime": _int(row.get("createdTime")),
        "updatedTime": _int(row.get("updatedTime")),
    }


def parse_order(row: dict) -> dict:
    return {
        "orderId": str(row.get("orderId", "")),
        "orderLinkId": str(row.get("orderLinkId", "")),
        "symbol": str(row.get("symbol", "")),
        "side": str(row.get("side", "")),
        "orderType": str(row.get("orderType", "")),
        "price": _num(row.get("price")),
        "qty": _num(row.get("qty")),
        "leavesQty": _num(row.get("leavesQty")),
        "cumExecQty": _num(row.get("cumExecQty")),
        "avgPrice": _num(row.get("avgPrice")),
        "triggerPrice": _num(row.get("triggerPrice")),
        "triggerBy": row.get("triggerBy"),
        "reduceOnly": str(row.get("reduceOnly", "")).lower() in ("true", "1"),
        "stopOrderType": str(row.get("stopOrderType", "")),
        "orderStatus": str(row.get("orderStatus", "")),
        "timeInForce": str(row.get("timeInForce", "")),
        "createdTime": _int(row.get("createdTime")),
        "updatedTime": _int(row.get("updatedTime")),
    }


def parse_fill(row: dict) -> dict:
    exec_fee = _num(row.get("execFee"))
    closed_pnl = _num(row.get("closedPnl"))
    return {
        "execId": str(row.get("execId", "")),
        "orderId": str(row.get("orderId", "")),
        "orderLinkId": str(row.get("orderLinkId", "")),
        "symbol": str(row.get("symbol", "")),
        "side": str(row.get("side", "")),
        "orderType": str(row.get("orderType", "")),
        "stopOrderType": str(row.get("stopOrderType", "")),
        "execPrice": _num(row.get("execPrice")),
        "execQty": _num(row.get("execQty")),
        "execFee": exec_fee,
        "closedPnl": closed_pnl,
        "closedSize": _num(row.get("closedSize")),
        "execType": str(row.get("execType", "")),
        "execTime": _int(row.get("execTime")),
        "isMaker": str(row.get("isMaker", "")).lower() in ("true", "1"),
        "feeRate": _num(row.get("feeRate")),
    }


# ---------------------------------------------------------------------------
# Endpoint builders
# ---------------------------------------------------------------------------

def _fetch_optional(path: str, params: dict, errors: dict, key: str) -> dict:
    try:
        return signed_get(path, params)
    except Exception as exc:  # noqa: BLE001
        errors[key] = f"{type(exc).__name__}: {exc}"
        return {}


def build_status() -> dict:
    errors: dict = {}
    wallet_raw = _fetch_optional("/v5/account/wallet-balance",
                                 {"accountType": "UNIFIED", "coin": "USDT"}, errors, "wallet")
    positions_raw = _fetch_optional("/v5/position/list",
                                    {"category": "linear", "settleCoin": "USDT", "limit": "200"},
                                    errors, "positions")
    orders_raw = _fetch_optional("/v5/order/realtime",
                                 {"category": "linear", "settleCoin": "USDT", "openOnly": "0", "limit": "50"},
                                 errors, "orders")
    fills_raw = _fetch_optional("/v5/execution/list",
                                {"category": "linear", "limit": "50"}, errors, "fills")
    core_errors = [errors.get(k) for k in ("wallet", "positions", "orders", "fills")]
    if all(core_errors):
        raise RuntimeError("; ".join(f"{k}: {errors.get(k)}" for k in ("wallet", "positions", "orders", "fills")))
    leverages, lev_errors = fetch_leverages()
    for sym, err in (lev_errors or {}).items():
        errors[f"leverage_{sym}"] = err
    wallet = parse_wallet(wallet_raw)
    positions = [parse_position(r) for r in (positions_raw.get("list") or []) if isinstance(r, dict)]
    positions = [p for p in positions if p["size"] > 1e-12 or p["side"] not in ("", "None")]
    orders = [parse_order(r) for r in (orders_raw.get("list") or []) if isinstance(r, dict)]
    fills = [parse_fill(r) for r in (fills_raw.get("list") or []) if isinstance(r, dict)]
    fills.sort(key=lambda f: f["execTime"], reverse=True)
    zero_balance = wallet["totalEquity"] <= 0 and wallet["totalWalletBalance"] <= 0
    environment = "DEMO" if DEMO else "MAINNET"
    return {
        "ts": now_iso(),
        "source": "bybit_v5_read_only",
        "account": {
            "environment": environment,
            "mode": "demo" if DEMO else "mainnet",
            "zero_balance": bool(zero_balance),
            "read_only": True,
        },
        "wallet": wallet,
        "positions": positions,
        "orders": orders,
        "fills": fills[:100],
        "counts": {
            "positions": len(positions),
            "open_orders": len(orders),
            "fills": len(fills[:100]),
        },
        "leverages": leverages,
        "leverage_source": "bybit_v5_position_list",
        "errors": errors,
        "base_url": BASE_URL,
    }


def _get_status() -> tuple[int, bytes]:
    now = time.time()
    with _STATUS_LOCK:
        if _STATUS_CACHE["body"] is not None and now - _STATUS_CACHE["ts"] < CACHE_TTL:
            return _STATUS_CACHE["status"], _STATUS_CACHE["body"]
    try:
        body = json.dumps(build_status(), ensure_ascii=False).encode("utf-8")
        code = 200
    except Exception as exc:  # noqa: BLE001
        body = json.dumps({"error": str(exc), "ts": now_iso()}).encode("utf-8")
        code = 502
    with _STATUS_LOCK:
        _STATUS_CACHE.update(ts=time.time(), body=body, status=code)
    return code, body


def read_runtime() -> dict:
    try:
        if RUNTIME_PATH.exists():
            data = json.loads(RUNTIME_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {
        "exists": False,
        "params": {},
        "positions": {},
        "pending": {},
        "counters": {},
        "symbols": {},
        "sizing_mode": "usdt_notional_to_base_qty_v1",
        "updated_at": None,
    }


def read_history_points() -> list[dict]:
    points: list[dict] = []
    try:
        if HISTORY_PATH.exists():
            for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    point = json.loads(line)
                except Exception:
                    continue
                if not isinstance(point, dict):
                    continue
                if "eq" not in point:
                    continue
                try:
                    point["eq"] = float(point["eq"])
                except (TypeError, ValueError):
                    continue
                points.append(point)
    except Exception:
        pass
    return points[-2000:]


def build_history() -> dict:
    points = read_history_points()
    peak = None
    max_dd = 0.0
    for p in points:
        eq = float(p.get("eq") or 0.0)
        peak = eq if peak is None else max(peak, eq)
        if peak:
            max_dd = min(max_dd, eq / peak - 1.0)
    initial = float(points[0]["eq"]) if points else None
    current = float(points[-1]["eq"]) if points else None
    return {
        "ts": now_iso(),
        "points": points,
        "count": len(points),
        "initial": initial,
        "current": current,
        "max_drawdown": max_dd,
        "total_return": (current / initial - 1.0) if initial else None,
    }


def _day_from_ms(ms: int) -> str:
    if not ms:
        return "1970-01-01"
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def build_daily() -> dict:
    errors: dict = {}
    rows: list[dict] = []
    try:
        first = signed_get("/v5/execution/list", {"category": "linear", "limit": "100"})
        rows.extend(r for r in (first.get("list") or []) if isinstance(r, dict))
        cursor = first.get("nextPageCursor")
        pages = 0
        while cursor and pages < 3:
            more = signed_get("/v5/execution/list",
                              {"category": "linear", "limit": "100", "cursor": cursor})
            rows.extend(r for r in (more.get("list") or []) if isinstance(r, dict))
            cursor = more.get("nextPageCursor")
            pages += 1
    except Exception as exc:  # noqa: BLE001
        errors["fills"] = f"{type(exc).__name__}: {exc}"
    if rows:
        buckets: dict[str, dict] = {}
        for row in rows:
            fill = parse_fill(row)
            day = _day_from_ms(fill["execTime"])
            b = buckets.setdefault(day, {
                "date": day, "fills": 0, "realized_pnl": 0.0, "fees": 0.0,
                "net_pnl": 0.0, "volume": 0.0,
            })
            fee_paid = abs(fill["execFee"])
            pnl = fill["closedPnl"]
            b["fills"] += 1
            b["realized_pnl"] += pnl
            b["fees"] += fee_paid
            b["net_pnl"] += pnl - fee_paid
            b["volume"] += fill["execQty"] * fill["execPrice"]
        days = []
        for day in sorted(buckets):
            b = buckets[day]
            days.append({
                "date": day,
                "fills": b["fills"],
                "realized_pnl": round(b["realized_pnl"], 8),
                "fees": round(b["fees"], 8),
                "net_pnl": round(b["net_pnl"], 8),
                "volume": round(b["volume"], 8),
            })
        total = {
            "fills": sum(d["fills"] for d in days),
            "realized_pnl": round(sum(d["realized_pnl"] for d in days), 8),
            "fees": round(sum(d["fees"] for d in days), 8),
            "net_pnl": round(sum(d["net_pnl"] for d in days), 8),
            "volume": round(sum(d["volume"] for d in days), 8),
        }
        return {
            "ts": now_iso(),
            "days": days,
            "total": total,
            "source": "bybit_execution_list",
            "errors": errors,
        }
    # Best-effort fallback: day-over-day equity change from local history.
    hist = build_history()
    points = hist.get("points") or []
    by_day: dict[str, float] = {}
    for p in points:
        ts_val = p.get("ts")
        if ts_val:
            day = str(ts_val)[:10]
        else:
            day = _day_from_ms(_int(p.get("ts_ms")))
        by_day[day] = float(p.get("eq") or 0.0)
    days = []
    prev = None
    for day in sorted(by_day):
        eq = by_day[day]
        pnl = 0.0 if prev is None else eq - prev
        days.append({
            "date": day, "fills": 0, "realized_pnl": round(pnl, 8),
            "fees": 0.0, "net_pnl": round(pnl, 8), "volume": 0.0,
        })
        prev = eq
    return {
        "ts": now_iso(),
        "days": days,
        "total": {
            "fills": 0,
            "realized_pnl": round(sum(d["realized_pnl"] for d in days), 8),
            "fees": 0.0,
            "net_pnl": round(sum(d["net_pnl"] for d in days), 8),
            "volume": 0.0,
        },
        "source": "equity_history_fallback",
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "smc-v5-snapshot/1.0"

    def _send(self, code: int, body: bytes, content_type: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self, parsed) -> bool:
        if not TOKEN:
            return True
        auth = self.headers.get("Authorization", "")
        if hmac.compare_digest(auth, f"Bearer {TOKEN}"):
            return True
        qs = urllib.parse.parse_qs(parsed.query)
        supplied = (qs.get("token") or [""])[0]
        return bool(supplied) and hmac.compare_digest(supplied, TOKEN)

    def do_OPTIONS(self):
        self._send(204, b"")

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path.startswith("/smc-api/"):
            path = path[len("/smc-api"):]
        if path == "/health":
            body = json.dumps({
                "ok": True,
                "service": SERVICE,
                "ts": now_iso(),
                "environment": "DEMO" if DEMO else "MAINNET",
                "read_only": True,
            }).encode("utf-8")
            self._send(200, body)
            return
        if not self._authorized(parsed):
            self._send(401, b'{"error":"unauthorized"}')
            return
        try:
            if path == "/status":
                code, body = _get_status()
                self._send(code, body)
                return
            if path == "/runtime":
                self._send(200, json.dumps(read_runtime(), ensure_ascii=False, default=str).encode("utf-8"))
                return
            if path == "/history":
                self._send(200, json.dumps(build_history(), ensure_ascii=False).encode("utf-8"))
                return
            if path == "/daily":
                self._send(200, json.dumps(build_daily(), ensure_ascii=False).encode("utf-8"))
                return
            if path == "/tickers":
                self._send(200, json.dumps(build_tickers(), ensure_ascii=False).encode("utf-8"))
                return
            if path in ("/", "/index.html"):
                self._send(200, json.dumps({
                    "service": SERVICE, "read_only": True,
                    "endpoints": ["/health", "/status", "/runtime", "/history", "/daily", "/tickers"],
                }).encode("utf-8"))
                return
            self._send(404, b'{"error":"not found"}')
        except Exception as exc:  # noqa: BLE001
            self._send(502, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"))

    def do_POST(self):
        self._send(405, b'{"error":"read-only service: method not allowed"}')

    def do_PUT(self):
        self._send(405, b'{"error":"read-only service: method not allowed"}')

    def do_DELETE(self):
        self._send(405, b'{"error":"read-only service: method not allowed"}')

    def log_message(self, fmt, *args):
        pass


def make_server(host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host or HOST, PORT if port is None else port), Handler)


def main() -> int:
    server = make_server()
    print(f"{SERVICE} listening on http://{HOST}:{PORT} env={'DEMO' if DEMO else 'MAINNET'} log_dir={SMC_LOG_DIR}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
