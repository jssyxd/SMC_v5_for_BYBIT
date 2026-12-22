#!/usr/bin/env python3
"""Read-only OKX demo snapshot API for the Vercel dashboard.

The OKX key is IP-whitelisted to this host, so Vercel cannot call OKX directly.
This service runs on the host, signs the OKX requests, and exposes read-only
endpoints behind a bearer token. It never accepts trading actions.

Endpoints:
  GET /health    liveness, no auth
  GET /status    current balances, positions, pending orders, fills
  GET /history   sampled equity series and drawdown
  GET /daily     realized daily PnL from account bills
"""

import base64
import hashlib
import hmac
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

TOKEN = os.environ.get("SNAPSHOT_TOKEN", "")
PORT = int(os.environ.get("SNAPSHOT_PORT", "8787"))
OKX = "https://www.okx.com"
CACHE_TTL = 2.0
NAUTILUS_BASE_DIR = Path(os.environ.get("NAUTILUS_BASE_DIR", "/opt/nautilus"))
HISTORY_PATH = NAUTILUS_BASE_DIR / "equity_history.jsonl"
DASHBOARD_DIR = Path(os.environ.get("SNAPSHOT_DASHBOARD_DIR", "/opt/dashboard"))
RUNTIME_PATH = NAUTILUS_BASE_DIR / "logs/runtime_state.json"
VERSION_PATH = NAUTILUS_BASE_DIR / "logs/version.json"
OKX_SIMULATED = os.environ.get("OKX_SIMULATED", "1").strip() not in ("0", "false", "False")
SNAPSHOT_ACCOUNT = os.environ.get("SNAPSHOT_ACCOUNT", "demo")
SNAPSHOT_ENVIRONMENT = os.environ.get("SNAPSHOT_ENVIRONMENT") or ("DEMO" if OKX_SIMULATED else "LIVE")
SNAPSHOT_ACCOUNT_ID = os.environ.get("SNAPSHOT_ACCOUNT_ID", "")
SNAPSHOT_PEERS = json.loads(os.environ.get("SNAPSHOT_PEERS", "{}") or "{}")
TICKER_INST_IDS = ["BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP", "BNB-USDT-SWAP"]
SAMPLE_SECONDS = 60

_CACHE = {"ts": 0.0, "body": None}
_TRADE_CACHE = {"ts": 0.0, "body": None}
_TICKER_CACHE = {"ts": 0.0, "body": None}
_HIST_LOCK = threading.Lock()
_LAST_APPEND = 0.0
TRADE_CACHE_TTL = 15.0
TICKER_CACHE_TTL = 5.0

PATHS = {
    "balance": "/api/v5/account/balance",
    "positions": "/api/v5/account/positions?instType=SWAP",
    "orders": "/api/v5/trade/orders-pending?instType=SWAP",
    "fills": "/api/v5/trade/fills-history?instType=SWAP&limit=100",
    "positions_history": "/api/v5/account/positions-history?instType=SWAP&limit=50",
    "funding_bills": "/api/v5/account/bills?instType=SWAP&type=8&limit=100",
}

CLOSING_SIDE = {"long": "sell", "short": "buy"}
MATCH_WINDOW_MS = 1500
FILL_ROWS = 20


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _ts(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _version_info() -> dict:
    try:
        if VERSION_PATH.exists():
            data = json.loads(VERSION_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _stats_since_ms() -> int:
    info = _version_info()
    value = info.get("stats_since_utc")
    if not value:
        return 0
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        return 0


def _iso_ms(value) -> int:
    if not value:
        return 0
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        return 0


def _attribute_pnl(fills_raw: list, positions_raw: list, funding_raw: list) -> dict:
    """Attach realized PnL, fee and funding to every fill.

    OKX reports a fill's price PnL in `fillPnl` and its commission in `fee`, but
    funding fee is billed separately against the position, not the order. A closed
    position is rebuilt from `positions-history`, where one row describes one
    position lifecycle (a partially closed position is rewritten in place until it
    is fully closed, so it is still a single row).

    Every fill is matched to the innermost position that was open at that moment,
    which keeps a long-lived position from absorbing the closing fills of the
    shorter positions nested inside it:

      fillPnl != 0 -> the fill closed a position, so it matches the innermost
                      open position whose closing side equals the fill side
      fillPnl == 0 -> the fill opened a position, so it matches the innermost
                      open position whose opening side equals the fill side

    Funding bills carry the instrument only, so each is matched the same way, to
    the innermost position open at the billing timestamp. Every bill is consumed
    once, so overlapping windows cannot bill the same funding twice.

    A position counts as reconciled only when the exchange's own numbers add up:
      sum(exit fillPnl) == pnl
      sum(entry + exit fees) == fee
      sum(funding bills) == fundingFee
      pnl + fee + fundingFee == realizedPnl
    Only reconciled positions contribute funding to a fill; the rest keep their
    fill-level price PnL and commission, which OKX reports directly.
    """
    fills = []
    for f in fills_raw:
        fills.append({
            "id": f.get("billId") or f.get("tradeId"),
            "instId": f.get("instId"),
            "side": f.get("side"),
            "posSide": f.get("posSide"),
            "fillPx": f.get("fillPx"),
            "fillSz": f.get("fillSz"),
            "fillTime": f.get("fillTime"),
            "fee": f.get("fee"),
            "feeCcy": f.get("feeCcy"),
            "pnl": _num(f.get("fillPnl")),
            "funding": None,
            "net": None,
            "reconciled": False,
            "position": None,
        })
    positions = []
    for p in positions_raw:
        positions.append({
            "instId": p.get("instId"),
            "cTime": _ts(p.get("cTime")),
            "uTime": _ts(p.get("uTime")),
            "direction": p.get("direction"),
            "type": p.get("type"),
            "pnl": _num(p.get("pnl")),
            "fee": _num(p.get("fee")),
            "fundingFee": _num(p.get("fundingFee")),
            "realizedPnl": _num(p.get("realizedPnl")),
            "closeTotalPos": _num(p.get("closeTotalPos")),
            "openAvgPx": _num(p.get("openAvgPx")),
            "closeAvgPx": _num(p.get("closeAvgPx")),
            "pnlRatio": _num(p.get("pnlRatio")),
            "lever": _num(p.get("lever")),
            "closeSide": CLOSING_SIDE.get(p.get("direction"), "sell"),
        })
    for pos in positions:
        pos["entry_side"] = "buy" if pos["closeSide"] == "sell" else "sell"
        pos["close_fills"] = []
        pos["entry_fills"] = []
    bills = []
    for b in funding_raw:
        bills.append({
            "id": b.get("billId"),
            "instId": b.get("instId"),
            "ts": _ts(b.get("ts")),
            "amount": _num(b.get("pnl")),
            "used": False,
        })

    def _open_positions(inst_id: str, ts: int) -> list:
        return [
            pos for pos in positions
            if pos["instId"] == inst_id and pos["cTime"] - MATCH_WINDOW_MS <= ts <= pos["uTime"]
        ]

    # Match every fill to the innermost position that was open at that moment.
    for f in fills:
        ts = _ts(f["fillTime"])
        candidates = _open_positions(f["instId"], ts)
        if not candidates:
            continue
        if f["pnl"] != 0:
            role = "close"
        else:
            role = "entry"
        matches = [
            pos for pos in candidates
            if (pos["closeSide"] if role == "close" else pos["entry_side"]) == f["side"]
        ]
        if not matches:
            continue
        pos = max(matches, key=lambda p: (p["cTime"], -p["uTime"]))
        pos["close_fills" if role == "close" else "entry_fills"].append(f)
        f["position"] = pos

    for pos in positions:
        close_pnl = sum(f["pnl"] for f in pos["close_fills"])
        all_fee = sum(_num(f["fee"]) for f in pos["entry_fills"] + pos["close_fills"])
        closed_sz = sum(_num(f["fillSz"]) for f in pos["close_fills"])
        pos["pnl_ok"] = bool(pos["close_fills"]) and abs(close_pnl - pos["pnl"]) < 1e-6
        pos["fee_ok"] = abs(all_fee - pos["fee"]) < 1e-6
        pos["size_ok"] = abs(closed_sz - pos["closeTotalPos"]) < 1e-6
        pos["net_ok"] = abs(
            (pos["pnl"] + pos["fee"] + pos["fundingFee"]) - pos["realizedPnl"]
        ) < 1e-6
        # A row whose fills do not add up cannot vouch for its funding window, so
        # it is not allowed to claim funding bills that belong to other rows.
        pos["fill_reconciled"] = pos["pnl_ok"] and pos["fee_ok"] and pos["size_ok"]

    # Second pass: hand funding bills to the fill-reconciled rows only, oldest
    # close first, so an older window keeps its own funding instead of losing it
    # to a shorter position nested inside it.
    for pos in sorted(positions, key=lambda x: x["uTime"]):
        if not pos["fill_reconciled"]:
            pos["funding_bills"] = []
            pos["funding_ok"] = False
            pos["reconciled"] = False
            continue
        pos["funding_bills"] = [
            b for b in bills
            if not b["used"] and b["instId"] == pos["instId"]
            and pos["cTime"] < b["ts"] <= pos["uTime"]
        ]
        for b in pos["funding_bills"]:
            b["used"] = True
        pos["funding_ok"] = abs(
            sum(b["amount"] for b in pos["funding_bills"]) - pos["fundingFee"]
        ) < 1e-6
        pos["reconciled"] = pos["funding_ok"] and pos["net_ok"]

        closed_sz = sum(_num(f["fillSz"]) for f in pos["close_fills"])
        for f in pos["close_fills"]:
            if pos["reconciled"] and closed_sz:
                share = pos["fundingFee"] * _num(f["fillSz"]) / closed_sz
            else:
                share = None
            f["funding"] = share
            f["net"] = f["pnl"] + _num(f["fee"]) + (share if share is not None else 0.0)
            f["reconciled"] = pos["reconciled"]
        for f in pos["entry_fills"]:
            f["funding"] = 0.0
            f["net"] = f["pnl"] + _num(f["fee"])
            f["reconciled"] = pos["reconciled"]

    for f in fills:
        if f["funding"] is None:
            f["net"] = None

    reconciled = sum(1 for p in positions if p["reconciled"])
    return {
        "fills": fills,
        "positions": positions,
        "reconciled_positions": reconciled,
        "total_positions": len(positions),
        "unattributed_funding_bills": sum(1 for b in bills if not b["used"]),
    }


def _sign(secret: str, ts: str, method: str, path: str, body: str = "") -> str:
    msg = f"{ts}{method}{path}{body}".encode()
    return base64.b64encode(hmac.new(secret.encode(), msg, hashlib.sha256).digest()).decode()


def _get(path: str):
    key = os.environ["OKX_API_KEY"]
    secret = os.environ["OKX_API_SECRET"]
    passphrase = os.environ["OKX_API_PASSPHRASE"]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    headers = {
        "OK-ACCESS-KEY": key,
        "OK-ACCESS-SIGN": _sign(secret, ts, "GET", path),
        "OK-ACCESS-TIMESTAMP": ts,
        "OK-ACCESS-PASSPHRASE": passphrase,
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
    }
    if OKX_SIMULATED:
        headers["x-simulated-trading"] = "1"
    req = urllib.request.Request(OKX + path, headers=headers)
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode())


def _append_history(point: dict) -> None:
    global _LAST_APPEND
    now = time.time()
    with _HIST_LOCK:
        if now - _LAST_APPEND < SAMPLE_SECONDS - 1:
            return
        _LAST_APPEND = now
        try:
            HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            with HISTORY_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(point) + "\n")
        except Exception:
            pass


def _load_last_append() -> float:
    try:
        if HISTORY_PATH.exists():
            last = HISTORY_PATH.read_text(encoding="utf-8").strip().splitlines()[-1]
            return datetime.fromisoformat(json.loads(last)["ts"]).timestamp()
    except Exception:
        pass
    return 0.0


def _trade_pnl() -> dict:
    """Closed-position PnL with funding attribution, cached separately from the snapshot."""
    now = time.time()
    if _TRADE_CACHE["body"] is not None and now - _TRADE_CACHE["ts"] < TRADE_CACHE_TTL:
        return _TRADE_CACHE["body"]
    since_ms = _stats_since_ms()
    fills = _get(PATHS["fills"]).get("data", [])
    positions = _get(PATHS["positions_history"]).get("data", [])
    funding = _get(PATHS["funding_bills"]).get("data", [])
    if since_ms > 0:
        fills = [f for f in fills if _ts(f.get("fillTime")) >= since_ms]
        positions = [p for p in positions if _ts(p.get("cTime")) >= since_ms]
        funding = [b for b in funding if _ts(b.get("ts")) >= since_ms]
    body = _attribute_pnl(fills, positions, funding)
    _TRADE_CACHE.update(ts=now, body=body)
    return body


def _snapshot() -> dict:
    balance = _get(PATHS["balance"])
    positions = _get(PATHS["positions"])
    orders = _get(PATHS["orders"])
    trade = _trade_pnl()

    data = balance.get("data", [{}])[0] if balance.get("data") else {}
    usdt = next((b for b in data.get("details", []) if b.get("ccy") == "USDT"), {})
    pos_rows = [
        {
            "instId": p.get("instId"),
            "posSide": p.get("posSide"),
            "pos": p.get("pos"),
            "avgPx": p.get("avgPx"),
            "markPx": p.get("markPx"),
            "upl": p.get("upl"),
            "uplRatio": p.get("uplRatio"),
            "lever": p.get("lever"),
            "mgnMode": p.get("mgnMode"),
            "liqPx": p.get("liqPx"),
            "margin": p.get("margin"),
            "imr": p.get("imr"),
            "notionalUsd": p.get("notionalUsd"),
        }
        for p in positions.get("data", [])
    ]
    order_rows = [
        {
            "instId": o.get("instId"),
            "side": o.get("side"),
            "posSide": o.get("posSide"),
            "px": o.get("px"),
            "sz": o.get("sz"),
            "ordType": o.get("ordType"),
            "state": o.get("state"),
            "cTime": o.get("cTime"),
        }
        for o in orders.get("data", [])
    ]
    fill_rows = [
        {
            "instId": f["instId"],
            "side": f["side"],
            "posSide": f["posSide"],
            "fillPx": f["fillPx"],
            "fillSz": f["fillSz"],
            "fillTime": f["fillTime"],
            "fee": f["fee"],
            "feeCcy": f["feeCcy"],
            "realizedPnl": round(f["pnl"], 8),
            "fundingFee": None if f["funding"] is None else round(f["funding"], 8),
            "netPnl": None if f["net"] is None else round(f["net"], 8),
            "reconciled": f["reconciled"],
        }
        for f in trade["fills"][:FILL_ROWS]
    ]
    upl = sum(float(p.get("upl") or 0) for p in pos_rows)
    snap = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "balance": {
            "total_eq": data.get("totalEq"),
            "usdt_eq": usdt.get("eq"),
            "usdt_avail": usdt.get("availBal"),
            "usdt_frozen": usdt.get("frozenBal"),
            "upl": round(upl, 4),
        },
        "positions": pos_rows,
        "pending_orders": order_rows,
        "fills": fill_rows,
        "pnl_reconciliation": {
            "reconciled_positions": trade["reconciled_positions"],
            "total_positions": trade["total_positions"],
            "unattributed_funding_bills": trade["unattributed_funding_bills"],
        },
        "counts": {
            "positions": len(pos_rows),
            "pending_orders": len(order_rows),
            "fills": len(fill_rows),
        },
        "version": _version_info(),
    }
    _append_history({
        "ts": snap["ts"],
        "eq": float(snap["balance"]["usdt_eq"] or 0),
        "upl": snap["balance"]["upl"],
        "total_eq": float(snap["balance"]["total_eq"] or 0),
    })
    return snap


def _history() -> dict:
    points = []
    try:
        if HISTORY_PATH.exists():
            for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
                try:
                    points.append(json.loads(line))
                except Exception:
                    continue
    except Exception:
        pass
    since_ms = _stats_since_ms()
    if since_ms > 0:
        points = [p for p in points if _iso_ms(p.get("ts")) >= since_ms]
    points = points[-2000:]
    peak = None
    max_dd = 0.0
    for p in points:
        eq = float(p.get("eq") or 0)
        peak = eq if peak is None else max(peak, eq)
        if peak:
            max_dd = min(max_dd, eq / peak - 1)
    initial = float(points[0]["eq"]) if points else None
    current = float(points[-1]["eq"]) if points else None
    return {
        "points": points,
        "initial": initial,
        "current": current,
        "max_drawdown": max_dd,
        "total_return": (current / initial - 1) if initial else None,
    }


def _runtime_state() -> dict:
    try:
        if RUNTIME_PATH.exists():
            data = json.loads(RUNTIME_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _account_id() -> str:
    if SNAPSHOT_ACCOUNT_ID:
        return SNAPSHOT_ACCOUNT_ID
    rt = _runtime_state()
    if rt.get("account_id"):
        return str(rt["account_id"])
    info = _version_info()
    if info.get("account_id"):
        return str(info["account_id"])
    return ""


def _mean(values) -> float:
    return sum(values) / len(values) if values else None


def _stdev(values) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return var ** 0.5


def _month_key(ms: int) -> str:
    if not ms:
        return "1970-01"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m")


def _metrics(rows: list, initial_equity: float) -> dict:
    """Shared per-strategy / totals metrics over a list of trade rows."""
    n = len(rows)
    pnls = [r["realizedPnl"] for r in rows]
    total_pnl = sum(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    returns = [r["r"] for r in rows if r.get("r") is not None]
    win_rate = (len(wins) / n) if n else None
    avg_win = _mean(wins)
    avg_loss = _mean(losses)
    profit_factor = (sum(wins) / abs(sum(losses))) if losses else None
    sharpe = None
    if len(returns) >= 2:
        sd = _stdev(returns)
        if sd:
            sharpe = _mean(returns) / sd
    sortino = None
    downs = [min(r, 0.0) ** 2 for r in returns]
    if downs and sum(downs) > 0:
        sortino = _mean(returns) / (sum(downs) / len(downs)) ** 0.5
    curve_rows = sorted(rows, key=lambda r: r["closeTime"])
    curve = []
    cum = 0.0
    peak = None
    max_dd_usdt = 0.0
    for r in curve_rows:
        cum += r["realizedPnl"]
        curve.append({"t": r["closeTime"], "v": round(cum, 8)})
        peak = cum if peak is None else max(peak, cum)
        max_dd_usdt = max(max_dd_usdt, peak - cum)
    max_dd_pct = None
    if initial_equity and initial_equity > 0:
        max_dd_pct = round(max_dd_usdt / initial_equity, 8)
    monthly_map = {}
    for r in rows:
        m = _month_key(r["closeTime"])
        bucket = monthly_map.setdefault(m, {"pnl": 0.0, "trades": 0})
        bucket["pnl"] += r["realizedPnl"]
        bucket["trades"] += 1
    monthly = [
        {"month": m, "pnl": round(monthly_map[m]["pnl"], 8), "trades": monthly_map[m]["trades"]}
        for m in sorted(monthly_map)
    ]
    return {
        "trades": n,
        "totalPnl": round(total_pnl, 8),
        "winRate": round(win_rate, 8) if win_rate is not None else None,
        "avgWin": round(avg_win, 8) if avg_win is not None else None,
        "avgLoss": round(avg_loss, 8) if avg_loss is not None else None,
        "profitFactor": round(profit_factor, 8) if profit_factor is not None else None,
        "sharpe": round(sharpe, 8) if sharpe is not None else None,
        "sortino": round(sortino, 8) if sortino is not None else None,
        "maxDrawdownUsdt": round(max_dd_usdt, 8),
        "maxDrawdownPct": max_dd_pct,
        "curve": curve,
        "monthly": monthly,
    }


def _build_analytics(positions: list) -> dict:
    """Strategy-level performance analytics from attributed positions."""
    runtime = _runtime_state()
    symbols = runtime.get("symbols") if isinstance(runtime.get("symbols"), dict) else {}

    rows = []
    for p in positions:
        inst_id = p.get("instId")
        open_avg = _num(p.get("openAvgPx"))
        close_avg = _num(p.get("closeAvgPx"))
        size = _num(p.get("closeTotalPos"))
        realized = _num(p.get("realizedPnl"))
        ct_val = 0.0
        sym = symbols.get(inst_id)
        if isinstance(sym, dict):
            ct_val = _num(sym.get("ct_val"))
        denom = open_avg * size * ct_val
        r = realized / denom if denom > 0 else None
        rows.append({
            "instId": inst_id,
            "direction": p.get("direction"),
            "openTime": _ts(p.get("cTime")),
            "closeTime": _ts(p.get("uTime")),
            "openAvgPx": open_avg,
            "closeAvgPx": close_avg,
            "size": size,
            "pnl": _num(p.get("pnl")),
            "fee": _num(p.get("fee")),
            "fundingFee": _num(p.get("fundingFee")),
            "realizedPnl": realized,
            "r": r,
        })

    trades = sorted(
        [
            {
                "instId": row["instId"],
                "direction": row["direction"],
                "openTime": row["openTime"],
                "closeTime": row["closeTime"],
                "openAvgPx": round(row["openAvgPx"], 8),
                "closeAvgPx": round(row["closeAvgPx"], 8),
                "size": round(row["size"], 8),
                "pnl": round(row["pnl"], 8),
                "fee": round(row["fee"], 8),
                "fundingFee": round(row["fundingFee"], 8),
                "realizedPnl": round(row["realizedPnl"], 8),
                "returnPct": round(row["r"], 8) if row["r"] is not None else None,
            }
            for row in rows
        ],
        key=lambda t: t["closeTime"],
        reverse=True,
    )

    initial_equity = _history().get("initial")

    inst_ids = set(symbols.keys())
    for row in rows:
        inst_ids.add(row["instId"])
    by_inst = {}
    for row in rows:
        by_inst.setdefault(row["instId"], []).append(row)

    strategies = []
    for inst_id in inst_ids:
        metrics = _metrics(by_inst.get(inst_id, []), initial_equity)
        strategies.append({"id": inst_id, **metrics})
    strategies.sort(key=lambda s: s["totalPnl"], reverse=True)

    totals_metrics = _metrics(rows, initial_equity)
    sharpes = [s["sharpe"] for s in strategies if s["sharpe"] is not None]
    totals = {
        "totalPnl": totals_metrics["totalPnl"],
        "trades": totals_metrics["trades"],
        "winRate": totals_metrics["winRate"],
        "avgSharpe": round(_mean(sharpes), 8) if sharpes else None,
        "bestSharpe": round(max(sharpes), 8) if sharpes else None,
        "strategies": len(strategies),
    }

    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "account": {
            "key": SNAPSHOT_ACCOUNT,
            "environment": SNAPSHOT_ENVIRONMENT,
            "account_id": _account_id(),
        },
        "strategies": strategies,
        "totals": totals,
        "monthly": totals_metrics["monthly"],
        "trades": trades,
    }


def _analytics() -> dict:
    """Strategy-level performance analytics for the dashboard."""
    return _build_analytics(_trade_pnl().get("positions", []))


def _tickers() -> dict:
    """Cached public OKX swap tickers for the dashboard's fixed instrument set."""
    now = time.time()
    if _TICKER_CACHE["body"] is not None and now - _TICKER_CACHE["ts"] < TICKER_CACHE_TTL:
        return _TICKER_CACHE["body"]
    url = OKX + "/api/v5/market/tickers?instType=SWAP"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode())
    by_id = {r.get("instId"): r for r in data.get("data", [])}
    items = []
    for inst_id in TICKER_INST_IDS:
        r = by_id.get(inst_id, {})
        last = _num(r.get("last"))
        open24h = _num(r.get("open24h"))
        change_pct = round((last / open24h - 1) * 100, 3) if open24h else 0.0
        items.append({
            "instId": inst_id,
            "last": last,
            "open24h": open24h,
            "high24h": _num(r.get("high24h")),
            "low24h": _num(r.get("low24h")),
            "vol24h": _num(r.get("vol24h")),
            "changePct": change_pct,
        })
    body = {"ts": datetime.now(timezone.utc).isoformat(), "items": items}
    _TICKER_CACHE.update(ts=now, body=body)
    return body


def _daily() -> dict:
    """Daily PnL from the sampled equity curve: day-over-day change in USDT equity."""
    points = _history()["points"]
    if not points:
        return {"days": [], "total": 0.0, "source": "equity history"}
    by_day = {}
    for p in points:
        day = p["ts"][:10]
        by_day[day] = float(p["eq"])
    days = []
    prev = None
    for day in sorted(by_day):
        eq = by_day[day]
        pnl = None if prev is None else eq - prev
        days.append({"date": day, "pnl": round(pnl, 4) if pnl is not None else 0.0,
                     "equity": round(eq, 4)})
        prev = eq
    return {
        "days": days,
        "total": round(sum(d["pnl"] for d in days), 4),
        "source": "equity history",
        "note": "day-over-day USDT equity change; first day is baseline only",
    }


def _sampler() -> None:
    while True:
        time.sleep(SAMPLE_SECONDS)
        try:
            _snapshot()
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        return bool(TOKEN) and hmac.compare_digest(auth, f"Bearer {TOKEN}")

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        account = urllib.parse.parse_qs(parsed.query).get("account", [None])[0]
        if path == "/health":
            self._send(200, b'{"ok":true}')
            return
        if path in ("/", "/index.html"):
            page = DASHBOARD_DIR / "index.html"
            if page.exists():
                html = page.read_text(encoding="utf-8")
                tag = f'<script>window.__SNAPSHOT_TOKEN__={json.dumps(TOKEN)};</script>'
                html = html.replace("</head>", tag + "</head>", 1)
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                return
        if not self._authorized():
            self._send(401, b'{"error":"unauthorized"}')
            return
        if account is not None and account != SNAPSHOT_ACCOUNT:
            peer = SNAPSHOT_PEERS.get(account)
            if not peer or not peer.get("url"):
                self._send(400, json.dumps({"error": f"unknown account: {account}"}).encode())
                return
            upstream_path = path[4:] if path.startswith("/api/") else path
            url = peer["url"].rstrip("/") + upstream_path
            headers = {}
            if peer.get("token"):
                headers["Authorization"] = f"Bearer {peer['token']}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=12) as resp:
                    body = resp.read()
                    self._send(resp.status, body, resp.headers.get("Content-Type", "application/json"))
            except urllib.error.HTTPError as exc:
                self._send(exc.code, exc.read(), exc.headers.get("Content-Type", "application/json"))
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode())
            return
        self.path = path
        if self.path.startswith("/api/"):
            self.path = self.path[4:] or "/status"
        if self.path == "/status":
            if _CACHE["body"] is not None and time.time() - _CACHE["ts"] < CACHE_TTL:
                self._send(200, _CACHE["body"])
                return
            try:
                body = json.dumps(_snapshot(), ensure_ascii=False).encode()
                _CACHE.update(ts=time.time(), body=body)
                self._send(200, body)
            except urllib.error.HTTPError as exc:
                self._send(502, json.dumps({"error": f"okx {exc.code}", "body": exc.read().decode(errors="ignore")}).encode())
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode())
            return
        if self.path == "/history":
            self._send(200, json.dumps(_history(), ensure_ascii=False).encode())
            return
        if self.path == "/runtime":
            try:
                body = RUNTIME_PATH.read_bytes()
            except Exception:
                body = b'{"symbols": {}, "exit_counts": {}, "exit_total": 0, "updated_at": null}'
            self._send(200, body)
            return
        if self.path == "/daily":
            try:
                self._send(200, json.dumps(_daily(), ensure_ascii=False).encode())
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode())
            return
        if self.path == "/analytics":
            try:
                self._send(200, json.dumps(_analytics(), ensure_ascii=False).encode())
            except urllib.error.HTTPError as exc:
                self._send(502, json.dumps({"error": f"okx {exc.code}", "body": exc.read().decode(errors="ignore")}).encode())
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode())
            return
        if self.path == "/tickers":
            try:
                self._send(200, json.dumps(_tickers(), ensure_ascii=False).encode())
            except urllib.error.HTTPError as exc:
                self._send(502, json.dumps({"error": f"okx {exc.code}", "body": exc.read().decode(errors="ignore")}).encode())
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode())
            return
        self._send(404, b'{"error":"not found"}')

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    _LAST_APPEND = _load_last_append()
    threading.Thread(target=_sampler, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
