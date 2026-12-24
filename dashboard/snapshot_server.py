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
  GET /training  daily autoresearch status, LCB checks and version history
"""
from __future__ import annotations

import hmac
import hashlib
import json
import os
import sqlite3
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
RECV_WINDOW = "10000"
CACHE_TTL = 2.0
_HTTP_TIMEOUT = 12.0
_STATUS_LOCK = threading.Lock()
_STATUS_CACHE = {"ts": 0.0, "body": None, "status": 200}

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

    if len(errors) == 4:
        raise RuntimeError("; ".join(f"{k}: {v}" for k, v in errors.items()))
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
# Daily autoresearch training read-only view
# ---------------------------------------------------------------------------

def _read_json_file(path: Path) -> dict | None:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        pass
    return None


def _ledger_rows(state_root: Path) -> dict:
    out: dict = {"runs": [], "stages": [], "trials": [], "errors": []}
    db_path = state_root / "ledger.db"
    if not db_path.exists():
        out["errors"].append(f"ledger.db not found under {state_root}")
        return out
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        queries = {
            "runs": "SELECT * FROM runs ORDER BY started_utc DESC",
            "stages": "SELECT * FROM stage_events ORDER BY id",
            "trials": "SELECT * FROM trials ORDER BY id",
        }
        for key, sql in queries.items():
            try:
                out[key] = [dict(r) for r in conn.execute(sql).fetchall()]
            except Exception as exc:
                out[key] = []
                out["errors"].append(f"ledger query {key} failed: {type(exc).__name__}: {exc}")
    except Exception as exc:
        out["errors"].append(f"ledger open failed: {type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return out


def _normalize_lcb_checks(gate_report: dict | None) -> list[dict]:
    """Extract LCB checks from a gate report in either native or legacy shape."""
    if not isinstance(gate_report, dict):
        return []
    raw = gate_report.get("checks")
    items: list[dict] = []
    if isinstance(raw, list):
        items = [c for c in raw if isinstance(c, dict)]
    elif isinstance(raw, dict):
        for name, c in raw.items():
            if isinstance(c, dict):
                item = dict(c)
                item.setdefault("name", name)
                items.append(item)
            else:
                items.append({"name": name, "value": c})
    if not items:
        for key, value in gate_report.items():
            if "lcb" not in key.lower():
                continue
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("name", key)
                items.append(item)
            elif isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict):
                        item = dict(entry)
                        item.setdefault("name", key)
                        items.append(item)
            else:
                items.append({"name": key, "value": value,
                              "threshold": gate_report.get(f"{key}_threshold")})
    checks: list[dict] = []
    for c in items:
        name = str(c.get("name") or c.get("check") or c.get("key") or c.get("id") or "")
        if "lcb" not in name.lower():
            continue
        value = c.get("observed", c.get("value", c.get("observation")))
        threshold = c.get("threshold")
        if isinstance(c.get("passed"), bool):
            passed = c["passed"]
        elif "status" in c:
            passed = str(c.get("status")).upper() == "PASS"
        elif "ok" in c:
            passed = bool(c.get("ok"))
        else:
            passed = bool(c.get("pass", False))
        checks.append({
            "name": name,
            "value": value,
            "threshold": threshold,
            "passed": bool(passed),
        })
    return checks


def _summarize_gate_checks(gate_report: dict | None) -> dict:
    """Count every gate check in a gate report (not only the LCB subset)."""
    if not isinstance(gate_report, dict):
        return {"total": 0, "failed": 0, "failed_names": []}
    raw = gate_report.get("checks")
    items: list[dict] = []
    if isinstance(raw, list):
        items = [c for c in raw if isinstance(c, dict)]
    elif isinstance(raw, dict):
        for name, c in raw.items():
            if isinstance(c, dict):
                item = dict(c)
                item.setdefault("name", name)
                items.append(item)
            else:
                items.append({"name": name, "value": c, "passed": bool(c)})
    failed: list[str] = []
    for c in items:
        name = str(c.get("name") or c.get("check") or c.get("key") or c.get("id") or "")
        if isinstance(c.get("passed"), bool):
            passed = c["passed"]
        elif "status" in c:
            passed = str(c.get("status")).upper() == "PASS"
        elif "ok" in c:
            passed = bool(c.get("ok"))
        else:
            passed = bool(c.get("pass", False))
        if not passed:
            failed.append(name)
    return {"total": len(items), "failed": len(failed), "failed_names": failed}


def _resolve_verdict(ledger_verdict, gate_report: dict | None) -> tuple:
    """Gate report checks are authoritative; a failed check can never show PASS."""
    summary = _summarize_gate_checks(gate_report)
    gate_verdict = gate_report.get("verdict") if isinstance(gate_report, dict) else None
    ledger_pass = (str(ledger_verdict).upper() in ("PASS", "APPROVED")
                   if ledger_verdict else False)
    conflict = False
    if isinstance(gate_report, dict):
        verdict = gate_verdict
        if summary["total"] > 0 and summary["failed"] > 0:
            if not verdict or str(verdict).upper() in ("PASS", "APPROVED", "ACCEPT"):
                verdict = "REJECT"
            conflict = ledger_pass or (
                gate_verdict is not None
                and str(gate_verdict).upper() in ("PASS", "APPROVED"))
        elif verdict is None and summary["total"] > 0:
            verdict = "PASS"
        if verdict is None:
            verdict = ledger_verdict
    else:
        verdict = ledger_verdict
    return verdict, summary, conflict


def _collect_run_artifacts(state_root: Path) -> dict:
    outcomes_by_candidate: dict[str, dict] = {}
    outcomes_by_run: dict[str, dict] = {}
    gates_by_candidate: dict[str, dict] = {}
    gates_by_run: dict[str, dict] = {}
    runs_root = state_root / "runs"
    if not runs_root.exists():
        return {
            "outcomes_by_candidate": outcomes_by_candidate,
            "outcomes_by_run": outcomes_by_run,
            "gates_by_candidate": gates_by_candidate,
            "gates_by_run": gates_by_run,
        }
    for cycle_dir in sorted(runs_root.iterdir()):
        if not cycle_dir.is_dir():
            continue
        cycle_date = cycle_dir.name
        for run_dir in sorted(cycle_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            run_id = run_dir.name
            outcome = _read_json_file(run_dir / "research_outcome.json")
            if outcome is not None:
                entry = {
                    "outcome": outcome,
                    "cycle_date": cycle_date,
                    "run_id": run_id,
                    "parameter_diff": outcome.get("parameter_diff")
                    if isinstance(outcome.get("parameter_diff"), dict) else {},
                }
                outcomes_by_run[run_id] = entry
                cid = outcome.get("candidate_id")
                if cid:
                    outcomes_by_candidate[str(cid)] = entry
            gate = _read_json_file(run_dir / "gate_report.json")
            if gate is not None:
                entry = {
                    "gate_report": gate,
                    "cycle_date": cycle_date,
                    "run_id": run_id,
                    "lcb_checks": _normalize_lcb_checks(gate),
                    "verdict": gate.get("verdict"),
                }
                gates_by_run[run_id] = entry
                cid = gate.get("candidate_id")
                if cid:
                    gates_by_candidate[str(cid)] = entry
    return {
        "outcomes_by_candidate": outcomes_by_candidate,
        "outcomes_by_run": outcomes_by_run,
        "gates_by_candidate": gates_by_candidate,
        "gates_by_run": gates_by_run,
    }


def _manifest_params(manifest: dict, outcome: dict | None) -> dict:
    for source in (manifest, manifest.get("candidate") if isinstance(manifest.get("candidate"), dict) else {}):
        if not isinstance(source, dict):
            continue
        for key in ("parameter_diff", "parameters", "params"):
            value = source.get(key)
            if isinstance(value, dict) and value:
                return value
    if isinstance(outcome, dict):
        for key in ("parameter_diff", "parameters", "params"):
            value = outcome.get(key)
            if isinstance(value, dict) and value:
                return value
    return {}


def _component_entry(components: dict | None, name: str) -> dict:
    if not isinstance(components, dict):
        return {"used": False, "installed": False,
                "detail": "components_status.json not found"}
    tools = components.get("tools")
    tool = tools.get(name) if isinstance(tools, dict) else None
    if not isinstance(tool, dict):
        return {"used": False, "installed": False,
                "detail": "not listed in components_status.json"}
    installed = bool(tool.get("installed", False))
    used = bool(tool.get("used_in_cycle", tool.get("used", False)))
    bits = []
    if tool.get("version"):
        bits.append(str(tool.get("version")))
    if tool.get("note"):
        bits.append(str(tool.get("note")))
    detail = "; ".join(bits) if bits else ("installed" if installed else "not installed")
    return {"used": used, "installed": installed, "detail": detail}


def _version_date(manifest: dict, outcome_entry: dict | None, run_id: str | None) -> str:
    if outcome_entry and outcome_entry.get("cycle_date"):
        return str(outcome_entry["cycle_date"])
    if run_id and len(run_id) >= 10 and run_id[4] == "-" and run_id[7] == "-":
        return run_id[:10]
    created = str(manifest.get("created_at_utc") or manifest.get("approved_at_utc") or "")
    if len(created) >= 10 and created[4] == "-" and created[7] == "-":
        return created[:10]
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")


def build_training(state_root=None, components_path=None) -> dict:
    """Build the daily autoresearch dashboard payload from read-only state."""
    root = Path(state_root) if state_root is not None else Path(
        os.environ.get("SMC_AUTO_STATE") or "/var/lib/smc-auto")
    if components_path is not None:
        comp_path = Path(components_path)
    else:
        comp_path = Path(os.environ.get("SMC_AUTO_COMPONENTS")
                         or os.environ.get("SMC_AUTO_COMPONENTS_STATUS")
                         or "/opt/smc-auto/components_status.json")

    ledger = _ledger_rows(root)
    state_errors = list(ledger.get("errors") or [])
    runs = ledger["runs"]
    stages = ledger["stages"]
    trials = ledger["trials"]
    artifacts = _collect_run_artifacts(root)
    components = _read_json_file(comp_path)
    if comp_path.exists() and components is None:
        state_errors.append(f"components file unreadable: {comp_path}")

    runs_by_id = {str(r.get("run_id")): r for r in runs if r.get("run_id")}
    runs_by_candidate = {str(r.get("candidate_id")): r for r in runs if r.get("candidate_id")}

    latest_run = runs[0] if runs else None
    if latest_run:
        cycle_date = str(latest_run.get("cycle_date_local") or "")
        run_id = str(latest_run.get("run_id") or "")
    else:
        cycle_date = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
        run_id = ""

    run_dir = root / "runs" / cycle_date / run_id if cycle_date and run_id else None
    outcome = None
    if run_dir is not None:
        outcome = _read_json_file(run_dir / "research_outcome.json")
        if outcome is None and run_id in artifacts["outcomes_by_run"]:
            outcome = artifacts["outcomes_by_run"][run_id].get("outcome")

    # Today's gate report: selected run first, then any same-cycle run that has one.
    gate_report = None
    if run_dir is not None:
        gate_report = _read_json_file(run_dir / "gate_report.json")
    if gate_report is None:
        same_day = [e for e in artifacts["gates_by_run"].values()
                    if e.get("cycle_date") == cycle_date]
        same_day.sort(key=lambda e: str(e.get("run_id") or ""), reverse=True)
        if same_day:
            gate_report = same_day[0].get("gate_report")
    lcb_checks = _normalize_lcb_checks(gate_report)

    run_stages = []
    for s in stages:
        if run_id and str(s.get("run_id")) == run_id:
            run_stages.append({
                "stage": s.get("stage"),
                "status": s.get("status"),
                "started_utc": s.get("started_utc"),
                "ended_utc": s.get("ended_utc"),
            })

    run_trials = [t for t in trials if run_id and str(t.get("run_id")) == run_id]

    verdict, gate_summary, verdict_conflict = _resolve_verdict(
        latest_run.get("verdict") if latest_run else None, gate_report)
    candidate_id = None
    if latest_run:
        candidate_id = latest_run.get("candidate_id")
    if not candidate_id and isinstance(gate_report, dict):
        candidate_id = gate_report.get("candidate_id")
    if not candidate_id and isinstance(outcome, dict):
        candidate_id = outcome.get("candidate_id")

    hypotheses = []
    if isinstance(outcome, dict) and isinstance(outcome.get("hypotheses"), list):
        hypotheses = outcome["hypotheses"]

    env = _read_json_file(root / "runs" / cycle_date / "environment.json") if cycle_date else None
    agent_cli = env.get("agent_cli") if isinstance(env, dict) and isinstance(env.get("agent_cli"), dict) else {}
    research_used = any(s.get("stage") == "RESEARCH" for s in run_stages) or outcome is not None
    research_version = agent_cli.get("version")
    research_binary = agent_cli.get("binary") or "omp"
    research_installed = bool(agent_cli.get("available", False))
    if not env:
        research_detail = "environment.json not found"
    else:
        research_detail = str(research_version or research_binary)
        if not research_installed:
            research_detail += " (unavailable)"

    today = {
        "cycle_date": cycle_date,
        "run_id": latest_run.get("run_id") if latest_run else None,
        "status": latest_run.get("status") if latest_run else None,
        "verdict": verdict,
        "verdict_conflict": verdict_conflict,
        "gate_checks": gate_summary,
        "candidate_id": candidate_id,
        "stages": run_stages,
        "trials": len(run_trials),
        "lcb_rounds": len(lcb_checks),
        "lcb_checks": lcb_checks,
        "hypotheses": hypotheses,
        "kaggle": _component_entry(components, "kaggle"),
        "rd_agent": _component_entry(components, "rd_agent"),
        "research_agent": {
            "engine": "omp",
            "installed": research_installed,
            "version": research_version,
            "binary": research_binary,
            "used": bool(research_used),
            "detail": research_detail,
        },
    }

    # Registry versions, newest first, with labels V<YYYYMMDD>[-N] per day.
    pointer = _read_json_file(root / "registry" / "active.json")
    active_raw = None
    if isinstance(pointer, dict):
        active_raw = pointer.get("strategy_version") or pointer.get("version")
    elif isinstance(pointer, str):
        active_raw = pointer
    active_raw = str(active_raw) if active_raw else None

    versions: list[dict] = []
    versions_dir = root / "registry" / "versions"
    if versions_dir.exists():
        for manifest_path in sorted(versions_dir.glob("*/manifest.json")):
            manifest = _read_json_file(manifest_path)
            if not manifest:
                continue
            raw_version = str(manifest.get("strategy_version") or manifest_path.parent.name)
            cid = str(manifest.get("candidate_id") or "") or None
            m_run_id = str(manifest.get("run_id") or "") or None
            outcome_entry = artifacts["outcomes_by_candidate"].get(cid) if cid else None
            if outcome_entry is None and m_run_id:
                outcome_entry = artifacts["outcomes_by_run"].get(m_run_id)
            if outcome_entry is None and cid:
                for rid, entry in artifacts["outcomes_by_run"].items():
                    o = entry.get("outcome") or {}
                    if o.get("candidate_id") == cid or cid.startswith(rid):
                        outcome_entry = entry
                        m_run_id = m_run_id or rid
                        break
            if not m_run_id and outcome_entry:
                m_run_id = outcome_entry.get("run_id")
            if not m_run_id and cid:
                for rid in artifacts["outcomes_by_run"]:
                    if cid.startswith(rid):
                        m_run_id = rid
                        break

            manifest_outcome = outcome_entry.get("outcome") if outcome_entry else None
            params = _manifest_params(manifest, manifest_outcome)

            # Gate report: immutable copy in the version dir, then run artifacts.
            gate = _read_json_file(manifest_path.parent / "gate_report.json")
            if gate is None and cid:
                gate_entry = artifacts["gates_by_candidate"].get(cid)
                if gate_entry:
                    gate = gate_entry.get("gate_report")
            if gate is None and m_run_id:
                gate_entry = artifacts["gates_by_run"].get(m_run_id)
                if gate_entry:
                    gate = gate_entry.get("gate_report")
            v_lcb_checks = _normalize_lcb_checks(gate)
            run_row = runs_by_id.get(m_run_id) if m_run_id else None
            if run_row is None and cid:
                run_row = runs_by_candidate.get(cid)
            ledger_v_verdict = ((run_row.get("verdict") if run_row else None)
                                or manifest.get("release_status"))
            v_verdict, v_gate_summary, v_conflict = _resolve_verdict(ledger_v_verdict, gate)

            created_at = manifest.get("created_at_utc") or manifest.get("approved_at_utc")
            v_date = _version_date(manifest, outcome_entry, m_run_id)
            versions.append({
                "version_label": "",
                "strategy_version": raw_version,
                "created_at": created_at,
                "active": bool(active_raw and raw_version == active_raw),
                "params": params,
                "lcb": {
                    "rounds": len(v_lcb_checks),
                    "checks": v_lcb_checks,
                    "all_passed": (all(c["passed"] for c in v_lcb_checks)
                                   if v_lcb_checks else None),
                },
                "verdict": v_verdict,
                "verdict_conflict": v_conflict,
                "gate_checks": v_gate_summary,
                "_cycle_date": v_date,
            })

    versions.sort(key=lambda v: (v["_cycle_date"], str(v.get("created_at") or ""),
                                 str(v.get("strategy_version") or "")))
    daily_counts: dict[str, int] = {}
    for v in versions:
        day = v["_cycle_date"]
        daily_counts[day] = daily_counts.get(day, 0) + 1
        suffix = f"-{daily_counts[day]}" if daily_counts[day] > 1 else ""
        v["version_label"] = f"V{day.replace('-', '')}{suffix}"
    versions.reverse()
    for v in versions:
        v.pop("_cycle_date", None)

    active_version = next((v["version_label"] for v in versions if v["active"]), None)
    active_entry = next((v for v in versions if v["active"]), None)
    current_params = dict(active_entry["params"]) if active_entry else None

    return {
        "generated_at": now_iso(),
        "date": cycle_date,
        "active_version": active_version,
        "today": today,
        "current_params": current_params,
        "versions": versions,
        "state_errors": state_errors,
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
        if os.environ.get("SNAPSHOT_ALLOW_UNAUTH", "").strip().lower() in (
                "1", "true", "yes", "on"):
            return True
        if not TOKEN:
            return False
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
            if path == "/training":
                self._send(200, json.dumps(build_training(), ensure_ascii=False, default=str).encode("utf-8"))
                return
            if path in ("/", "/index.html"):
                self._send(200, json.dumps({
                    "service": SERVICE, "read_only": True,
                    "endpoints": ["/health", "/status", "/runtime", "/history", "/daily", "/training"],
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
