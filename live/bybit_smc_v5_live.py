#!/usr/bin/env python3
"""SMC v5 live strategy for Bybit USDT-margined linear perpetuals.

NautilusTrader 1.221 live API (TradingNode + BybitDataClientFactory /
BybitExecClientFactory). Strategy semantics follow ``bybit_lab/smc`` frozen v5
geometry, with two explicit live contracts from the operator:

* TP2 is executed as a MARKET reduce-only order (triggered by quote ticks, with
  bar high/low as backstop), never as a resting LIMIT order.
* Position size is USDT risk-budget -> base-asset quantity aligned to Bybit
  qtyStep / minOrderQty / minNotionalValue; never integer contract counts.

Causality: decisions are made only on closed 15m bars (ts_event = close). Entry
is a passive GTC LIMIT at 0.20*ATR offset, cancelled after max_pending_bars=3
subsequent closed bars; it can never fill on the signal bar. Exits are native
reduce-only orders (SL STOP_MARKET, TP1 LIMIT 30%, TP2 MARKET 70%, TP1
fallback STOP_MARKET after price trades beyond TP1).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "bybit_lab"
for _p in (str(ROOT), str(LAB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from live.smc_core import (  # noqa: E402
    BAR_MS,
    SIZING_MODE,
    TP2_EXECUTION_MODE,
    advance_pending_bars,
    append_jsonl,
    atomic_write_json,
    calc_entry_price,
    calc_levels,
    calc_sizing,
    decide_signal,
    is_new_closed_bar,
    split_exit_qty,
    tp1_beyond,
    tp2_close_qty,
    tp2_reached,
)
from smc import specs  # noqa: E402
from smc.incremental import IncrementalSMC  # noqa: E402
from smc.params import StrategyParams, baseline_params  # noqa: E402

APP_VERSION = "smc-v5-bybit-live-1.0.0"
SIZING_MODE_NAME = SIZING_MODE
EXIT_ROLES = ("SL", "TP1", "TP2_MARKET", "TP1_FALLBACK")
ROLE_CODES = {
    "ENTRY": "EN",
    "SL": "SL",
    "TP1": "T1",
    "TP2_MARKET": "T2M",
    "TP1_FALLBACK": "T1FB",
}
CODE_ROLES = {v: k for k, v in ROLE_CODES.items()}


# ---------------------------------------------------------------------------
# Bybit V5 REST helpers (public market data + read-only private checks)
# ---------------------------------------------------------------------------

def bybit_sign(api_key: str, api_secret: str, timestamp: str, recv_window: str, query: str) -> str:
    """Bybit V5 HMAC signature for GET: timestamp + apiKey + recvWindow + query."""
    payload = f"{timestamp}{api_key}{recv_window}{query}"
    return hmac.new(api_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def public_get_json(base_url: str, path: str, params: dict | None = None, timeout: float = 15.0) -> dict:
    query = urllib.parse.urlencode(sorted((params or {}).items()))
    url = f"{base_url.rstrip('/')}{path}" + (f"?{query}" if query else "")
    req = urllib.request.Request(url, headers={"User-Agent": "smc-v5-live/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def signed_get_json(base_url: str, api_key: str, api_secret: str, path: str,
                    params: dict | None = None, recv_window: int = 5000,
                    timeout: float = 15.0) -> dict:
    query = urllib.parse.urlencode(sorted((params or {}).items()))
    ts = str(int(time.time() * 1000))
    sign = bybit_sign(api_key, api_secret, ts, str(recv_window), query)
    url = f"{base_url.rstrip('/')}{path}" + (f"?{query}" if query else "")
    req = urllib.request.Request(url, headers={
        "User-Agent": "smc-v5-live/1.0",
        "Accept": "application/json",
        "X-BAPI-API-KEY": api_key,
        "X-BAPI-TIMESTAMP": ts,
        "X-BAPI-RECV-WINDOW": str(recv_window),
        "X-BAPI-SIGN": sign,
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_closed_klines(rows: list, now_ms: int, limit: int = 300) -> list[dict]:
    """Parse Bybit kline rows, keep only closed 15m bars, oldest -> newest."""
    by_start: dict[int, dict] = {}
    for row in rows or []:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        try:
            start = int(row[0])
            o, h, l, c, v = (float(row[1]), float(row[2]), float(row[3]),
                             float(row[4]), float(row[5]))
        except (TypeError, ValueError):
            continue
        if start + BAR_MS > now_ms:
            continue  # still-forming bar
        if start in by_start:
            continue  # duplicate bar start
        by_start[start] = {
            "ts_ms": start + BAR_MS,  # close timestamp, matching live bar ts_event
            "start_ms": start,
            "open": o, "high": h, "low": l, "close": c, "volume": v,
        }
    ordered = sorted(by_start.values(), key=lambda b: b["start_ms"])
    return ordered[-int(limit):]


def fetch_closed_klines(symbol: str, base_url: str, limit: int = 300,
                        now_ms: int | None = None, timeout: float = 15.0) -> list[dict]:
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    # `end` just before the current forming bar makes Bybit return `limit`
    # closed bars instead of limit-1 closed + 1 unclosed bar.
    current_bar_open = now - (now % BAR_MS)
    params = {
        "category": "linear", "symbol": symbol, "interval": "15",
        "limit": str(limit), "end": str(current_bar_open - 1),
    }
    data = public_get_json(base_url, "/v5/market/kline", params, timeout=timeout)
    if int(data.get("retCode", -1)) != 0:
        raise RuntimeError(f"bybit kline error retCode={data.get('retCode')} retMsg={data.get('retMsg')}")
    rows = (data.get("result") or {}).get("list") or []
    bars = parse_closed_klines(rows, now_ms=now, limit=limit)
    if not bars:
        raise RuntimeError("bybit kline returned no closed bars")
    return bars


def warmup_all_symbols(base_url: str, symbols: list[str], limit: int = 300,
                       retries: int = 3, log=None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for sym in symbols:
        last_err = None
        for attempt in range(max(1, retries)):
            try:
                out[sym] = fetch_closed_klines(sym, base_url, limit=limit)
                if log:
                    log.info(f"warmup {sym}: {len(out[sym])} closed 15m bars, last_close_ts={out[sym][-1]['ts_ms']}")
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001 - log sanitized error
                last_err = exc
                if log:
                    log.warning(f"warmup {sym} attempt {attempt + 1} failed: {type(exc).__name__}: {exc}")
                if attempt + 1 < retries:
                    time.sleep(2.0)
        if last_err is not None:
            if log:
                log.error(f"warmup {sym} failed after {retries} attempts; will wait for live bars")
            out[sym] = []
    return out


class FileLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _write(self, level: str, msg: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat()} [{level}] {msg}"
        with self._lock:
            try:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:
                pass
        try:
            print(line, flush=True)
        except Exception:
            pass

    def info(self, msg: str) -> None:
        self._write("INFO", msg)

    def warning(self, msg: str) -> None:
        self._write("WARNING", msg)

    def error(self, msg: str) -> None:
        self._write("ERROR", msg)


# ---------------------------------------------------------------------------
# Nautilus imports (kept lazy-tolerant for --selftest diagnostics)
# ---------------------------------------------------------------------------

try:
    import nautilus_trader
    from nautilus_trader.adapters.bybit import (
        BybitDataClientConfig,
        BybitExecClientConfig,
        BybitLiveDataClientFactory,
        BybitLiveExecClientFactory,
        BybitProductType,
    )
    from nautilus_trader.common.config import Environment, LoggingConfig
    from nautilus_trader.config import (
        InstrumentProviderConfig,
        LiveExecEngineConfig,
        RoutingConfig,
        StrategyConfig,
        TradingNodeConfig,
    )
    from nautilus_trader.live.node import TradingNode
    from nautilus_trader.model.data import Bar, BarSpecification, BarType
    from nautilus_trader.model.enums import (
        AggregationSource, BarAggregation, OrderSide, OrderType, PriceType, TimeInForce,
    )
    from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId, TraderId
    from nautilus_trader.model.objects import Currency, Price, Quantity
    from nautilus_trader.trading.strategy import Strategy
    NAUTILUS_AVAILABLE = True
except Exception as _import_exc:  # pragma: no cover - only for broken installs
    NAUTILUS_AVAILABLE = False
    _NAUTILUS_IMPORT_ERROR = _import_exc


def nautilus_symbol(sym: str) -> str:
    return f"{sym}-LINEAR"


def nautilus_instrument_id(sym: str):
    return InstrumentId.from_str(f"{nautilus_symbol(sym)}.BYBIT")


def raw_symbol_from_instrument_id(instrument_id) -> str:
    value = str(instrument_id)
    sym = value.split(".")[0]
    if sym.endswith("-LINEAR"):
        sym = sym[:-7]
    return sym


def make_bar_type(sym: str):
    iid = nautilus_instrument_id(sym)
    spec = BarSpecification(15, BarAggregation.MINUTE, PriceType.LAST)
    return BarType(iid, spec, AggregationSource.EXTERNAL)


def submit_tp2_market_order(order_factory, instrument_id, direction: int,
                            quantity, client_order_id=None):
    """Build the TP2 exit order. Contract: MARKET reduce-only, never LIMIT."""
    side = OrderSide.SELL if int(direction) == 1 else OrderSide.BUY
    return order_factory.market(
        instrument_id=instrument_id,
        order_side=side,
        quantity=quantity,
        time_in_force=TimeInForce.GTC,
        reduce_only=True,
        tags=["TP2_MARKET"],
        client_order_id=client_order_id,
    )


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class SMCBybitLiveConfig(StrategyConfig, kw_only=True, frozen=True):
    log_dir: str = "/opt/smc-v5/logs"
    account_mode: str = "mainnet"
    demo: bool = False
    base_url: str = "https://api.bybit.com"
    params_json: str = ""
    flatten_uncertain: bool = False


class SMCBybitLiveStrategy(Strategy):
    def __init__(self, config: SMCBybitLiveConfig):
        super().__init__(config)
        self.cfg = config
        self.log_dir = Path(config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flog = FileLog(self.log_dir / "strategy.log")
        self.runtime_path = self.log_dir / "runtime_state.json"
        self.equity_path = self.log_dir / "equity_history.jsonl"
        # Frozen v5 geometry from baseline_params; live forces TP2 market.
        self.p = baseline_params(tp2_fill_mode="market")
        if config.params_json:
            try:
                overrides = json.loads(config.params_json)
                # Only retrainable gate params may be overridden.
                for key in ("u_max", "c_max", "max_belief_min", "min_score"):
                    if key in overrides:
                        setattr(self.p, key, overrides[key])
            except Exception as exc:  # noqa: BLE001
                self.flog.warning(f"ignoring invalid params_json: {type(exc).__name__}")
        self.p.tp2_fill_mode = "market"
        self.p.exit_policy = "A"

        self.venue_name = "BYBIT"
        self.symbols = list(specs.SYMBOLS)
        self.iid_by_sym = {s: nautilus_instrument_id(s) for s in self.symbols}
        self.sym_by_iid = {str(v): k for k, v in self.iid_by_sym.items()}
        self.bar_types = {s: make_bar_type(s) for s in self.symbols}

        self.order_roles: dict[str, str] = {}
        self.exit_counts: dict[str, int] = {}
        self.counters: dict[str, int] = {
            "bars": 0, "signals": 0, "signals_passed": 0, "entries_submitted": 0,
            "entries_filled": 0, "entries_canceled": 0, "sizing_attempts": 0,
            "sizing_skipped": 0, "tp2_market_submitted": 0, "tp1_fallback_submitted": 0,
            "rounds_closed": 0, "wins": 0, "losses": 0, "rejections": 0,
            "orphan_exit_fills": 0, "hydrated_positions": 0, "uncertain_positions": 0,
            "reconciliation_actions": 0,
        }
        self.recent_rounds: list[dict] = []
        self.recent_fills: list[dict] = []
        self.recent_signals: list[dict] = []
        self.sizing_meta: dict = {
            "free_usdt": 0.0, "total_usdt": 0.0, "source": "init", "ts": None,
        }
        self._order_seq = 0
        self._last_equity_append_ts = 0.0
        self._rest_cache_ts = 0.0
        self._rest_cache: dict = {}
        self._rest_cache_ttl = 30.0
        self._heartbeat_count = 0
        self._hydrated_on_start = False
        self._stopping = False
        self._state_lock = threading.RLock()
        self.sym_states: dict[str, dict] = {}
        for sym in self.symbols:
            spec = dict(specs.INSTRUMENT_SPECS[sym])
            self.sym_states[sym] = {
                "symbol": sym,
                "instrument_id": self.iid_by_sym[sym],
                "spec": spec,
                "feats": IncrementalSMC(
                    pullback_mult=self.p.pullback_mult,
                    atr_fast=self.p.atr_fast, atr_slow=self.p.atr_slow,
                    ema_fast=self.p.ema_fast, ema_slow=self.p.ema_slow,
                    vol_sma=self.p.vol_sma, ema_trend=self.p.ema_trend,
                ),
                "last_bar_ts": None,
                "last_close": None,
                "last_features": {},
                "cooldown": 0,
                "cooldown_set_ts": None,
                "consec_losses": 0,
                "pending": None,
                "pos": None,
                "last_quote": None,
                "last_skip": None,
                "blocked_uncertain": False,
                "hydrated": False,
                "sl_retry_ts": 0.0,
            }
        self._load_previous_state = self._read_previous_state()

    # ---------------- lifecycle ----------------
    def seed_warmup(self, warmup: dict[str, list[dict]]) -> None:
        with self._state_lock:
            for sym, bars in warmup.items():
                if sym not in self.sym_states or not bars:
                    continue
                st = self.sym_states[sym]
                st["feats"] = IncrementalSMC(
                    pullback_mult=self.p.pullback_mult,
                    atr_fast=self.p.atr_fast, atr_slow=self.p.atr_slow,
                    ema_fast=self.p.ema_fast, ema_slow=self.p.ema_slow,
                    vol_sma=self.p.vol_sma, ema_trend=self.p.ema_trend,
                )
                bars_sorted = sorted(
                    {int(b["ts_ms"]): b for b in bars if b.get("ts_ms") is not None}.values(),
                    key=lambda b: int(b["ts_ms"]),
                )
                last_ts = None
                for b in bars_sorted:
                    close_ts = int(b["ts_ms"])
                    st["feats"].update(float(b["open"]), float(b["high"]), float(b["low"]),
                                       float(b["close"]), float(b["volume"]))
                    last_ts = close_ts
                    st["last_close"] = float(b["close"])
                if last_ts is not None:
                    st["last_bar_ts"] = last_ts
                if st["feats"].bars_seen > 1:
                    st["last_features"] = self._feature_summary(st["feats"].compute())
                self.flog.info(
                    f"seeded {sym}: bars={st['feats'].bars_seen} ready={st['feats'].ready} "
                    f"last_bar_ts={st['last_bar_ts']}"
                )

    def _feature_summary(self, f: dict) -> dict:
        keys = ("open", "high", "low", "close", "volume", "atr", "atr_slow", "atr_ratio",
                "ema_fast", "ema_slow", "ema_trend", "vol_ratio", "clv",
                "score_long", "score_short", "u", "b_bull", "b_bear", "C")
        return {k: float(f[k]) for k in keys if k in f}

    def on_start(self) -> None:
        self.flog.info(
            f"on_start {APP_VERSION} nautilus={nautilus_trader.__version__} "
            f"account_mode={self.cfg.account_mode} tp2={TP2_EXECUTION_MODE} sizing={SIZING_MODE_NAME}"
        )
        # Warm up from public REST if main did not pre-seed (e.g. manual start).
        missing = [s for s in self.symbols if self.sym_states[s]["feats"].bars_seen == 0]
        if missing:
            warmup = warmup_all_symbols(self.cfg.base_url, missing, log=self.flog)
            self.seed_warmup(warmup)
        for sym in self.symbols:
            iid = self.iid_by_sym[sym]
            self.subscribe_bars(self.bar_types[sym])
            self.subscribe_quote_ticks(iid)
        self.clock.set_timer(
            "smc-v5-heartbeat",
            timedelta(seconds=60),
            callback=self._on_heartbeat,
        )
        try:
            self._hydrate_on_start()
        except Exception as exc:  # noqa: BLE001
            self.flog.error(f"hydration error: {type(exc).__name__}: {exc}")
        self._write_state()

    def on_stop(self) -> None:
        self.flog.info("on_stop: writing final runtime state")
        try:
            self._write_state()
        except Exception as exc:  # noqa: BLE001
            self.flog.error(f"on_stop state write failed: {type(exc).__name__}: {exc}")

    # ---------------- account / REST helpers ----------------
    def _env_credentials(self) -> tuple[str, str]:
        return os.environ.get("BYBIT_API_KEY", "").strip(), os.environ.get("BYBIT_API_SECRET", "").strip()

    def _rest_get(self, path: str, params: dict | None = None) -> dict | None:
        key, secret = self._env_credentials()
        if not key or not secret:
            return None
        try:
            data = signed_get_json(self.cfg.base_url, key, secret, path, params)
            if int(data.get("retCode", -1)) != 0:
                self.flog.warning(f"REST {path} retCode={data.get('retCode')} retMsg={data.get('retMsg')}")
                return None
            return data
        except Exception as exc:  # noqa: BLE001 - never log headers/creds
            self.flog.warning(f"REST {path} error: {type(exc).__name__}: {exc}")
            return None

    def _rest_account_snapshot(self) -> dict:
        now = time.time()
        if self._rest_cache and now - self._rest_cache_ts < self._rest_cache_ttl:
            return dict(self._rest_cache)
        out = {"free": 0.0, "total": 0.0, "source": "rest_unavailable"}
        data = self._rest_get("/v5/account/wallet-balance", {"accountType": "UNIFIED", "coin": "USDT"})
        if data:
            try:
                rows = (data.get("result") or {}).get("list") or []
                account = rows[0] if rows else {}
                coins = account.get("coin") or []
                coin = next((c for c in coins if str(c.get("coin", "")).upper() == "USDT"), {})
                total_eq = float(account.get("totalEquity") or 0.0)
                free = float(
                    coin.get("totalAvailableBalance")
                    or coin.get("availableToWithdraw")
                    or coin.get("walletBalance")
                    or 0.0
                )
                wallet = float(coin.get("walletBalance") or 0.0)
                if total_eq <= 0:
                    total_eq = wallet
                out = {"free": max(free, 0.0), "total": max(total_eq, 0.0),
                       "wallet": wallet, "source": "bybit_rest_wallet"}
            except Exception as exc:  # noqa: BLE001
                self.flog.warning(f"REST wallet parse error: {type(exc).__name__}: {exc}")
        self._rest_cache = dict(out)
        self._rest_cache_ts = now
        return out

    def _account_snapshot(self) -> dict:
        usdt = Currency.from_str("USDT")
        free = total = 0.0
        source = "unavailable"
        try:
            account = self.portfolio.account(self.venue(self.venue_name))
            if account is not None:
                try:
                    fm = account.balance_free(usdt)
                    tm = account.balance_total(usdt)
                    free = float(fm.as_double()) if fm is not None else 0.0
                    total = float(tm.as_double()) if tm is not None else 0.0
                except Exception:
                    free = total = 0.0
                if free > 0 or total > 0:
                    source = "nautilus_account"
                else:
                    # Open-position margin ledger (matches backtest free equity).
                    margin = 0.0
                    try:
                        for pos in self.cache.positions_open(venue=self.venue(self.venue_name)):
                            margin += (float(pos.quantity.as_double()) * float(pos.avg_px_open)
                                       / max(float(self.p.leverage), 1e-9))
                    except Exception:
                        margin = 0.0
                    if total > 0:
                        free = max(total - margin, 0.0)
                        source = "nautilus_account_total_minus_margin"
                    else:
                        source = "nautilus_account_zero"
        except Exception:
            account = None
        if source in ("unavailable", "nautilus_account_zero") or (free <= 0 and total <= 0):
            rest = self._rest_account_snapshot()
            if rest.get("source") == "bybit_rest_wallet":
                return rest
        return {"free": max(free, 0.0), "total": max(total, 0.0), "source": source}

    @staticmethod
    def venue(name: str):
        from nautilus_trader.model.identifiers import Venue
        return Venue(name)

    def _refresh_sizing_meta(self) -> dict:
        snap = self._account_snapshot()
        self.sizing_meta = {
            "free_usdt": round(float(snap.get("free", 0.0)), 8),
            "total_usdt": round(float(snap.get("total", 0.0)), 8),
            "source": snap.get("source", "unavailable"),
            "sizing_mode": SIZING_MODE_NAME,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        return snap

    # ---------------- order id / role helpers ----------------
    @staticmethod
    def _b36(value: int) -> str:
        chars = "0123456789abcdefghijklmnopqrstuvwxyz"
        out = ""
        n = int(value)
        if n == 0:
            return "0"
        while n > 0:
            out = chars[n % 36] + out
            n //= 36
        return out

    def _new_order_id(self, sym: str, role: str):
        self._order_seq += 1
        code = ROLE_CODES[role]
        stamp = self._b36(int(time.time() * 1000))[-8:]
        cid = ClientOrderId(f"SMC5-{sym}-{code}-{stamp}-{self._order_seq % 100:02d}")
        self.order_roles[str(cid)] = role
        return cid

    @staticmethod
    def _role_from_cid(cid: str) -> str | None:
        parts = str(cid).split("-")
        if len(parts) >= 3 and parts[0] == "SMC5" and parts[2] in CODE_ROLES:
            return CODE_ROLES[parts[2]]
        return None

    def _register_role(self, cid, role: str) -> None:
        self.order_roles[str(cid)] = role

    def _order_obj(self, cid):
        if not cid:
            return None
        try:
            return self.cache.order(ClientOrderId(str(cid)))
        except Exception:
            return None

    def _order_is_open(self, cid) -> bool:
        order = self._order_obj(cid)
        try:
            return bool(order is not None and order.is_open)
        except Exception:
            return False

    @staticmethod
    def _fmt_qty(qty: float, spec: dict) -> str:
        return f"{float(qty):.{int(spec['size_precision'])}f}"

    @staticmethod
    def _fmt_px(px: float, spec: dict) -> str:
        return f"{float(px):.{int(spec['price_precision'])}f}"

    def _qty_obj(self, qty: float, spec: dict) -> Quantity:
        return Quantity.from_str(self._fmt_qty(qty, spec))

    def _px_obj(self, px: float, spec: dict) -> Price:
        return Price.from_str(self._fmt_px(px, spec))

    @staticmethod
    def _closing_side(direction: int) -> OrderSide:
        return OrderSide.SELL if int(direction) == 1 else OrderSide.BUY

    # ---------------- bar pipeline ----------------
    def on_bar(self, bar: Bar) -> None:
        with self._state_lock:
            sym = self.sym_by_iid.get(str(bar.bar_type.instrument_id))
            if sym is None:
                sym = raw_symbol_from_instrument_id(bar.bar_type.instrument_id)
            st = self.sym_states.get(sym)
            if st is None:
                return
            ts_ms = int(bar.ts_event // 1_000_000)
            if not is_new_closed_bar(st["last_bar_ts"], ts_ms):
                return  # duplicate or already-seen bar
            st["last_bar_ts"] = ts_ms
            self.counters["bars"] += 1
            o, h, l, c, v = (float(bar.open), float(bar.high), float(bar.low),
                             float(bar.close), float(bar.volume))
            st["last_close"] = c
            st["feats"].update(o, h, l, c, v)
            feat = st["feats"].compute()
            st["last_features"] = self._feature_summary(feat)

            if st["cooldown"] > 0:
                if st["cooldown_set_ts"] == ts_ms:
                    st["cooldown_set_ts"] = None
                else:
                    st["cooldown"] -= 1

            # Pending entry expiry counts only subsequent closed bars.
            if st["pending"] is not None and st["pos"] is None:
                _, expired = advance_pending_bars(st["pending"], ts_ms, self.p.max_pending_bars)
                if expired:
                    self._cancel_pending_entry(sym, "max_pending_bars")

            # Bar backstop for TP2 / TP1 fallback arming.
            if st["pos"] is not None and not st["pos"].get("closed"):
                self._monitor_position(sym, high=h, low=l, bar_ts_ms=ts_ms)
                self._ensure_sl_order(sym)

            self._maybe_enter(sym, feat, ts_ms)
            self._write_state()

    def _maybe_enter(self, sym: str, feat: dict, ts_ms: int) -> None:
        st = self.sym_states[sym]
        if st["pos"] is not None or st["pending"] is not None:
            return
        if st["cooldown"] > 0 or st["blocked_uncertain"]:
            return
        if not st["feats"].ready:
            return
        sig = decide_signal(feat, self.p, sym)
        if sig["direction"] == 0:
            return
        self.counters["signals"] += 1
        self.recent_signals.append({
            "ts_ms": ts_ms, "symbol": sym,
            "direction": "long" if sig["direction"] == 1 else "short",
            "score": sig["score"], "min_score": sig["min_score"],
            "u": sig["u"], "C": sig["C"], "passed": sig["passed"],
        })
        self.recent_signals = self.recent_signals[-50:]
        if not sig["passed"]:
            return
        self.counters["signals_passed"] += 1
        active = sum(1 for s in self.sym_states.values() if s["pos"] is not None)
        if active >= int(self.p.max_concurrent_positions):
            st["last_skip"] = {"ts_ms": ts_ms, "reason": "max_concurrent_positions"}
            return
        snap = self._refresh_sizing_meta()
        free = float(snap.get("free", 0.0))
        instrument = None
        try:
            instrument = self.cache.instrument(self.iid_by_sym[sym])
        except Exception:
            instrument = None
        sizing = calc_sizing(free, sig["close"], sig["atr"], self.p, st["spec"], instrument=instrument)
        self.counters["sizing_attempts"] += 1
        if not sizing["ok"]:
            self.counters["sizing_skipped"] += 1
            st["last_skip"] = {
                "ts_ms": ts_ms, "reason": sizing["reason"],
                "free_usdt": free, "close": sig["close"], "atr": sig["atr"],
                "sizing_mode": SIZING_MODE_NAME,
            }
            self.flog.warning(
                f"skip {sym} entry: sizing {sizing['reason']} free={free:.4f} "
                f"close={sig['close']} atr={sig['atr']:.6f} mode={SIZING_MODE_NAME}"
            )
            return
        d = int(sig["direction"])
        spec = st["spec"]
        px = calc_entry_price(sig["close"], d, sig["atr"], self.p, spec)
        side = OrderSide.BUY if d == 1 else OrderSide.SELL
        cid = self._new_order_id(sym, "ENTRY")
        order = self.order_factory.limit(
            instrument_id=self.iid_by_sym[sym],
            order_side=side,
            quantity=self._qty_obj(sizing["qty"], spec),
            price=self._px_obj(px, spec),
            time_in_force=TimeInForce.GTC,
            reduce_only=False,
            tags=["ENTRY"],
            client_order_id=cid,
        )
        self.submit_order(order)
        st["pending"] = {
            "order_id": str(cid),
            "direction": d,
            "price": px,
            "qty": sizing["qty"],
            "qty_tp1": sizing["qty_tp1"],
            "qty_tp2": sizing["qty_tp2"],
            "sl_dist": sizing["sl_dist"],
            "atr": sig["atr"],
            "score": sig["score"],
            "u": sig["u"],
            "c": sig["C"],
            "signal_ts_ms": ts_ms,
            "bars": 0,
            "filled_qty": 0.0,
            "avg_px": 0.0,
            "entry_fee": 0.0,
            "sizing_mode": SIZING_MODE_NAME,
        }
        self.counters["entries_submitted"] += 1
        self.flog.info(
            f"ENTRY_SUBMIT {sym} dir={'long' if d == 1 else 'short'} px={px} qty={sizing['qty']} "
            f"tp1_qty={sizing['qty_tp1']} tp2_qty={sizing['qty_tp2']} sl_dist={sizing['sl_dist']:.6f} "
            f"free={free:.4f} src={snap.get('source')} cid={cid}"
        )

    def _cancel_pending_entry(self, sym: str, reason: str) -> None:
        st = self.sym_states[sym]
        pend = st["pending"]
        if pend is None:
            return
        order = self._order_obj(pend.get("order_id"))
        if order is not None and getattr(order, "is_open", False):
            try:
                self.cancel_order(order)
            except Exception as exc:  # noqa: BLE001
                self.flog.warning(f"cancel pending {sym} error: {type(exc).__name__}: {exc}")
        # If nothing filled, clear immediately; if partial filled, pos exists and
        # the cancel event clears pending.
        if float(pend.get("filled_qty", 0.0)) <= 1e-12 and st["pos"] is None:
            st["pending"] = None
        self.counters["entries_canceled"] += 1
        self.flog.info(f"ENTRY_CANCEL {sym} reason={reason} cid={pend.get('order_id')}")

    # ---------------- quote monitoring ----------------
    def on_quote_tick(self, tick) -> None:
        sym = self.sym_by_iid.get(str(tick.instrument_id))
        if sym is None:
            sym = raw_symbol_from_instrument_id(tick.instrument_id)
        st = self.sym_states.get(sym)
        if st is None:
            return
        try:
            bid = float(tick.bid_price.as_double())
            ask = float(tick.ask_price.as_double())
            ts_ms = int(tick.ts_event // 1_000_000)
        except Exception:
            return
        st["last_quote"] = {"bid": bid, "ask": ask, "ts_ms": ts_ms}
        if st["pos"] is None or st["pos"].get("closed"):
            return
        with self._state_lock:
            changed = self._monitor_position(sym, bid=bid, ask=ask, quote_ts_ms=ts_ms)
            if changed:
                self._write_state()

    # ---------------- position monitoring / exits ----------------
    def _monitor_position(self, sym: str, bid: float | None = None, ask: float | None = None,
                          high: float | None = None, low: float | None = None,
                          bar_ts_ms: int | None = None,
                          quote_ts_ms: int | None = None) -> bool:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("closed"):
            return False
        changed = False
        d = int(pos["direction"])
        if quote_ts_ms is not None and quote_ts_ms < int(pos["entry_ts_ms"]):
            return False  # stale quote predating the entry fill
        bar_after_entry = (
            bar_ts_ms is not None
            and int(bar_ts_ms) - BAR_MS >= int(pos["entry_ts_ms"])
        )

        # TP2: MARKET reduce-only when quote (or bar backstop) reaches TP2.
        if not pos.get("tp2_submitted"):
            hit = False
            if quote_ts_ms is not None:
                px = bid if d == 1 else ask
                if px is not None and tp2_reached(d, px, float(pos["tp2"])):
                    hit = True
            if not hit and bar_after_entry:
                if d == 1 and high is not None and high >= float(pos["tp2"]):
                    hit = True
                if d == -1 and low is not None and low <= float(pos["tp2"]):
                    hit = True
            if hit:
                qty = tp2_close_qty(pos)
                if qty > 1e-12:
                    self._submit_tp2_market(sym, qty)
                    changed = True

        # Exit policy A: after TP1 filled and price trades strictly beyond TP1,
        # arm a reduce-only STOP_MARKET at TP1 for the remaining quantity.
        if (pos.get("tp1_filled") and not pos.get("fallback_armed")
                and not pos.get("fallback_order_id")):
            arm = False
            if quote_ts_ms is not None and bid is not None and ask is not None:
                mid = (bid + ask) / 2.0
                if tp1_beyond(d, mid, float(pos["tp1"])):
                    arm = True
            if not arm and bar_after_entry:
                if d == 1 and high is not None and high > float(pos["tp1"]):
                    arm = True
                if d == -1 and low is not None and low < float(pos["tp1"]):
                    arm = True
            if arm:
                self._submit_tp1_fallback(sym)
                changed = True
        return changed

    def _submit_tp2_market(self, sym: str, qty: float) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("tp2_submitted") or pos.get("closed"):
            return
        spec = st["spec"]
        cid = self._new_order_id(sym, "TP2_MARKET")
        try:
            order = submit_tp2_market_order(
                self.order_factory,
                self.iid_by_sym[sym],
                int(pos["direction"]),
                self._qty_obj(qty, spec),
                client_order_id=cid,
            )
            pos["tp2_submitted"] = True
            pos["tp2_order_id"] = str(cid)
            pos["tp2_submit_ts_ms"] = int(time.time() * 1000)
            pos["tp2_trigger_qty"] = qty
            self.submit_order(order)
            self.counters["tp2_market_submitted"] += 1
            self.flog.info(
                f"TP2_MARKET {sym} dir={'long' if pos['direction'] == 1 else 'short'} "
                f"qty={qty} tp2={pos['tp2']} order_type=MARKET reduce_only=True cid={cid}"
            )
        except Exception as exc:  # noqa: BLE001
            pos["tp2_submitted"] = False
            pos["tp2_order_id"] = None
            self.flog.error(f"TP2_MARKET submit error {sym}: {type(exc).__name__}: {exc}")

    def _submit_tp1_fallback(self, sym: str) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("fallback_order_id") or pos.get("closed"):
            return
        qty = float(pos["qty_remaining"])
        if qty <= 1e-12:
            return
        spec = st["spec"]
        cid = self._new_order_id(sym, "TP1_FALLBACK")
        try:
            order = self.order_factory.stop_market(
                instrument_id=self.iid_by_sym[sym],
                order_side=self._closing_side(int(pos["direction"])),
                quantity=self._qty_obj(qty, spec),
                trigger_price=self._px_obj(float(pos["tp1"]), spec),
                reduce_only=True,
                tags=["TP1_FALLBACK"],
                client_order_id=cid,
            )
            pos["fallback_armed"] = True
            pos["fallback_order_id"] = str(cid)
            self.submit_order(order)
            self.counters["tp1_fallback_submitted"] += 1
            self.flog.info(
                f"TP1_FALLBACK {sym} qty={qty} trigger={pos['tp1']} cid={cid} (STOP_MARKET reduce_only)"
            )
            # Cancel any unfilled portion of the TP1 limit to avoid double exits.
            tp1_cid = pos.get("tp1_order_id")
            tp1_order = self._order_obj(tp1_cid)
            if tp1_order is not None and getattr(tp1_order, "is_open", False):
                try:
                    self.cancel_order(tp1_order)
                except Exception:
                    pass
        except Exception as exc:  # noqa: BLE001
            pos["fallback_armed"] = False
            pos["fallback_order_id"] = None
            self.flog.error(f"TP1_FALLBACK submit error {sym}: {type(exc).__name__}: {exc}")

    def _submit_sl_order(self, sym: str) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("closed"):
            return
        spec = st["spec"]
        desired_qty = float(pos["qty_remaining"] if pos.get("tp1_filled") else pos["qty_total"])
        desired_qty = max(desired_qty, 0.0)
        if desired_qty <= 1e-12:
            return
        cid = self._new_order_id(sym, "SL")
        try:
            order = self.order_factory.stop_market(
                instrument_id=self.iid_by_sym[sym],
                order_side=self._closing_side(int(pos["direction"])),
                quantity=self._qty_obj(desired_qty, spec),
                trigger_price=self._px_obj(float(pos["sl"]), spec),
                reduce_only=True,
                tags=["SL"],
                client_order_id=cid,
            )
            pos["sl_order_id"] = str(cid)
            pos["sl_submit_ts_ms"] = int(time.time() * 1000)
            self.submit_order(order)
            self.flog.info(
                f"SL_SUBMIT {sym} qty={desired_qty} trigger={pos['sl']} cid={cid} (STOP_MARKET reduce_only)"
            )
        except Exception as exc:  # noqa: BLE001
            pos["sl_order_id"] = None
            self.flog.error(f"SL submit error {sym}: {type(exc).__name__}: {exc}")

    def _submit_protective_orders(self, sym: str) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("closed"):
            return
        spec = st["spec"]
        if not pos.get("sl_order_id"):
            self._submit_sl_order(sym)
        if float(pos.get("qty_tp1", 0.0)) > 1e-12 and not pos.get("tp1_filled") and not pos.get("tp1_order_id"):
            cid = self._new_order_id(sym, "TP1")
            try:
                order = self.order_factory.limit(
                    instrument_id=self.iid_by_sym[sym],
                    order_side=self._closing_side(int(pos["direction"])),
                    quantity=self._qty_obj(float(pos["qty_tp1"]), spec),
                    price=self._px_obj(float(pos["tp1"]), spec),
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                    tags=["TP1"],
                    client_order_id=cid,
                )
                pos["tp1_order_id"] = str(cid)
                self.submit_order(order)
                self.flog.info(
                    f"TP1_LIMIT {sym} qty={pos['qty_tp1']} price={pos['tp1']} cid={cid} (LIMIT reduce_only)"
                )
            except Exception as exc:  # noqa: BLE001
                pos["tp1_order_id"] = None
                self.flog.error(f"TP1 submit error {sym}: {type(exc).__name__}: {exc}")

    def _ensure_sl_order(self, sym: str) -> None:
        """Retry a missing/rejected SL stop; never duplicate a live order."""
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("closed"):
            return
        cid = pos.get("sl_order_id")
        if cid and self._order_is_open(cid):
            return
        # Give the initial submit/rejection event time to arrive.
        submitted_ms = int(pos.get("sl_submit_ts_ms") or 0)
        now_ms = int(time.time() * 1000)
        if cid and submitted_ms and now_ms - submitted_ms < 30_000:
            order = self._order_obj(cid)
            if order is None:
                return  # accepted/pending in flight
            try:
                if order.is_open:
                    return
            except Exception:
                return
        if cid:
            order = self._order_obj(cid)
            if order is not None and getattr(order, "is_open", False):
                return
        if now_ms - int(st.get("sl_retry_ts") or 0) < 15_000:
            return
        st["sl_retry_ts"] = time.time()
        self.flog.error(f"SL_MISSING {sym} pos open without live SL; resubmitting protective stop")
        pos["sl_order_id"] = None
        self._submit_sl_order(sym)

    # ---------------- fills ----------------
    def on_order_filled(self, event) -> None:
        with self._state_lock:
            cid = str(event.client_order_id)
            role = self.order_roles.get(cid) or self._role_from_cid(cid) or "UNKNOWN"
            sym = self.sym_by_iid.get(str(event.instrument_id)) or raw_symbol_from_instrument_id(event.instrument_id)
            st = self.sym_states.get(sym)
            if st is None:
                return
            ts_ms = int(event.ts_event // 1_000_000)
            try:
                px = float(event.last_px.as_double())
                qty = float(event.last_qty.as_double())
                fee = float(event.commission.as_double())
            except Exception:
                px = float(event.last_px)
                qty = float(event.last_qty)
                fee = float(event.commission) if event.commission is not None else 0.0
            liq = event.liquidity_side
            fill_rec = {
                "ts_ms": ts_ms, "symbol": sym, "role": role, "cid": cid,
                "px": px, "qty": qty, "fee": fee,
                "order_type": getattr(getattr(event, "order_type", None), "name", str(getattr(event, "order_type", ""))),
                "liquidity_side": getattr(liq, "name", str(liq)),
            }
            self.recent_fills.append(fill_rec)
            self.recent_fills = self.recent_fills[-100:]
            if role == "ENTRY":
                self._on_entry_fill(sym, cid, px, qty, fee, ts_ms)
            elif role in EXIT_ROLES:
                self._on_exit_fill(sym, role, cid, px, qty, fee, ts_ms)
            else:
                self.flog.warning(f"fill for unknown role {role} cid={cid} {sym} qty={qty} px={px}")
            self._write_state()

    def _on_entry_fill(self, sym: str, cid: str, px: float, qty: float, fee: float, ts_ms: int) -> None:
        st = self.sym_states[sym]
        pend = st["pending"]
        if pend is None or str(pend.get("order_id")) != cid:
            self.flog.warning(f"entry fill without pending metadata {sym} cid={cid} qty={qty} px={px}")
            return
        old_qty = float(pend.get("filled_qty", 0.0))
        new_qty = round(old_qty + qty, 10)
        old_avg = float(pend.get("avg_px", 0.0))
        avg = (old_avg * old_qty + px * qty) / max(new_qty, 1e-12)
        pend["filled_qty"] = new_qty
        pend["avg_px"] = avg
        pend["entry_fee"] = float(pend.get("entry_fee", 0.0)) + fee
        if st["pos"] is None:
            self._create_position_from_entry(sym, avg, ts_ms)
            self.counters["entries_filled"] += 1
        else:
            self._increase_position_from_entry(sym, qty, fee, avg, ts_ms)
        order = self._order_obj(cid)
        leaves = None
        if order is not None:
            try:
                leaves = float(order.leaves_qty.as_double())
            except Exception:
                leaves = None
        planned = float(pend.get("qty", 0.0))
        complete = (new_qty >= planned - 1e-12) or (leaves is not None and leaves <= 1e-12)
        if complete:
            st["pending"] = None

    def _create_position_from_entry(self, sym: str, entry_px: float, ts_ms: int) -> None:
        st = self.sym_states[sym]
        pend = st["pending"]
        spec = st["spec"]
        d = int(pend["direction"])
        qtotal = round(float(pend["filled_qty"]), 10)
        q1, q2 = split_exit_qty(qtotal, spec, float(self.p.tp1_fraction))
        if abs((q1 + q2) - qtotal) > 1e-9:
            qtotal = round(q1 + q2, 10)
        sl_dist = float(pend["sl_dist"])
        sl, tp1, tp2 = calc_levels(entry_px, d, sl_dist, self.p, spec)
        pos = {
            "symbol": sym, "direction": d, "entry_px": entry_px,
            "entry_ts_ms": ts_ms, "signal_ts_ms": int(pend["signal_ts_ms"]),
            "qty_total": qtotal, "qty_remaining": qtotal,
            "qty_tp1": q1, "qty_tp2": q2, "qty_tp1_filled": 0.0,
            "sl": sl, "tp1": tp1, "tp2": tp2, "r_dist": sl_dist,
            "atr_signal": float(pend["atr"]), "score": float(pend["score"]),
            "u": float(pend["u"]), "c": float(pend["c"]),
            "entry_fee": float(pend.get("entry_fee", 0.0)),
            "fees": float(pend.get("entry_fee", 0.0)),
            "gross": 0.0, "legs": [],
            "tp1_filled": False, "tp1_fill_ts_ms": None,
            "tp2_submitted": False, "tp2_order_id": None,
            "tp2_submit_ts_ms": None, "tp2_fill_ts_ms": None, "tp2_trigger_qty": 0.0,
            "fallback_armed": False, "fallback_order_id": None,
            "sl_order_id": None, "tp1_order_id": None,
            "closed": False, "hydrated": False,
            "sizing_mode": SIZING_MODE_NAME,
        }
        st["pos"] = pos
        self.flog.info(
            f"ENTRY_FILLED {sym} dir={'long' if d == 1 else 'short'} qty={qtotal} px={entry_px} "
            f"sl={sl} tp1={tp1} tp2={tp2} qty_tp1={q1} qty_tp2={q2}"
        )
        self._submit_protective_orders(sym)

    def _increase_position_from_entry(self, sym: str, add_qty: float, fee: float,
                                      avg_px: float, ts_ms: int) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        spec = st["spec"]
        if pos is None:
            return
        d = int(pos["direction"])
        new_total = round(float(pos["qty_total"]) + add_qty, 10)
        pos["qty_total"] = new_total
        pos["qty_remaining"] = round(float(pos["qty_remaining"]) + add_qty, 10)
        pos["entry_px"] = avg_px
        pos["fees"] = float(pos.get("fees", 0.0)) + fee
        pos["entry_fee"] = float(pos.get("entry_fee", 0.0)) + fee
        q1, q2 = split_exit_qty(new_total, spec, float(self.p.tp1_fraction))
        if pos.get("tp1_filled"):
            q1_open = 0.0
            q2 = max(0.0, round(new_total - float(pos.get("qty_tp1_filled", 0.0)), 10))
        else:
            q1_open = q1
        pos["qty_tp1"] = q1 if not pos.get("tp1_filled") else float(pos.get("qty_tp1", 0.0))
        pos["qty_tp2"] = q2
        sl, tp1, tp2 = calc_levels(avg_px, d, float(pos["r_dist"]), self.p, spec)
        pos.update(sl=sl, tp1=tp1, tp2=tp2)
        self.flog.info(
            f"ENTRY_ADD {sym} add_qty={add_qty} total={new_total} avg={avg_px} "
            f"levels sl={sl} tp1={tp1} tp2={tp2}"
        )
        # Amend existing protective orders for the increased quantity/levels.
        sl_order = self._order_obj(pos.get("sl_order_id"))
        if sl_order is not None and getattr(sl_order, "is_open", False):
            try:
                sl_qty = pos["qty_remaining"] if pos.get("tp1_filled") else new_total
                self.modify_order(sl_order, quantity=self._qty_obj(sl_qty, spec),
                                  trigger_price=self._px_obj(sl, spec))
            except Exception as exc:  # noqa: BLE001
                self.flog.error(f"SL modify error {sym}: {type(exc).__name__}: {exc}")
        if not pos.get("tp1_filled") and q1_open > 1e-12:
            tp1_order = self._order_obj(pos.get("tp1_order_id"))
            if tp1_order is not None and getattr(tp1_order, "is_open", False):
                try:
                    self.modify_order(tp1_order, quantity=self._qty_obj(q1_open, spec),
                                      price=self._px_obj(tp1, spec))
                except Exception as exc:  # noqa: BLE001
                    self.flog.error(f"TP1 modify error {sym}: {type(exc).__name__}: {exc}")
        elif pos.get("tp1_order_id") is None and not pos.get("tp1_filled"):
            self._submit_protective_orders(sym)

    def _on_exit_fill(self, sym: str, role: str, cid: str, px: float, qty: float,
                      fee: float, ts_ms: int) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("closed"):
            self.counters["orphan_exit_fills"] += 1
            self.flog.warning(f"orphan exit fill {sym} role={role} cid={cid} qty={qty} px={px}")
            return
        d = int(pos["direction"])
        reason = {
            "SL": "STOP_LOSS", "TP1": "TP1", "TP2_MARKET": "TP2_MARKET",
            "TP1_FALLBACK": "TP1_FALLBACK",
        }.get(role, role)
        gross = (px - float(pos["entry_px"])) * qty * d
        leg = {
            "ts_ms": ts_ms, "role": role, "reason": reason, "px": px, "qty": qty,
            "gross_pnl": round(gross, 8), "fee": fee,
            "net_pnl": round(gross - fee, 8), "cid": cid,
        }
        pos["legs"].append(leg)
        pos["gross"] = float(pos.get("gross", 0.0)) + gross
        pos["fees"] = float(pos.get("fees", 0.0)) + fee
        pos["qty_remaining"] = max(0.0, round(float(pos["qty_remaining"]) - qty, 10))
        if role == "TP1":
            pos["tp1_filled"] = True
            pos["qty_tp1_filled"] = round(float(pos.get("qty_tp1_filled", 0.0)) + qty, 10)
            if pos.get("tp1_fill_ts_ms") is None:
                pos["tp1_fill_ts_ms"] = ts_ms
        if role == "TP2_MARKET":
            pos["tp2_fill_ts_ms"] = ts_ms
        if pos["qty_remaining"] > 1e-12:
            self._sync_sl_qty(sym)
        self.exit_counts[reason] = self.exit_counts.get(reason, 0) + 1
        self.flog.info(
            f"EXIT_FILL {sym} role={role} reason={reason} px={px} qty={qty} "
            f"remaining={pos['qty_remaining']} net_leg={gross - fee:.6f}"
        )
        if pos["qty_remaining"] <= 1e-9:
            self._finalize_round(sym, ts_ms, reason)

    def _sync_sl_qty(self, sym: str) -> None:
        """After a partial exit, shrink the remaining reduce-only SL quantity."""
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None or pos.get("closed"):
            return
        remaining = float(pos.get("qty_remaining", 0.0))
        sl_order = self._order_obj(pos.get("sl_order_id"))
        if sl_order is None or not getattr(sl_order, "is_open", False):
            return
        try:
            current = float(sl_order.quantity.as_double())
            if abs(current - remaining) <= 1e-12:
                return
            self.modify_order(sl_order, quantity=self._qty_obj(remaining, st["spec"]))
            self.flog.info(f"SL_QTY_SYNC {sym} qty {current} -> {remaining}")
        except Exception as exc:  # noqa: BLE001
            self.flog.warning(f"SL qty sync error {sym}: {type(exc).__name__}: {exc}")

    def _finalize_round(self, sym: str, ts_ms: int, outcome: str) -> None:
        st = self.sym_states[sym]
        pos = st["pos"]
        if pos is None:
            return
        pos["closed"] = True
        net = float(pos.get("gross", 0.0)) - float(pos.get("fees", 0.0))
        win = net > 0
        r_net = net / (float(pos["r_dist"]) * float(pos["qty_total"])) if pos["r_dist"] > 0 and pos["qty_total"] > 0 else 0.0
        round_rec = {
            "symbol": sym,
            "direction": "long" if int(pos["direction"]) == 1 else "short",
            "signal_ts_ms": pos.get("signal_ts_ms"), "entry_ts_ms": pos.get("entry_ts_ms"),
            "exit_ts_ms": ts_ms, "entry_px": pos.get("entry_px"),
            "qty_total": pos.get("qty_total"), "qty_tp1": pos.get("qty_tp1"),
            "qty_tp2": pos.get("qty_tp2"), "sl": pos.get("sl"),
            "tp1": pos.get("tp1"), "tp2": pos.get("tp2"), "r_dist": pos.get("r_dist"),
            "gross_pnl": round(float(pos.get("gross", 0.0)), 8),
            "fees": round(float(pos.get("fees", 0.0)), 8),
            "net_pnl": round(net, 8), "r_net": round(r_net, 8),
            "win": win, "outcome": outcome,
            "legs": "+".join(str(l.get("reason")) for l in pos.get("legs", [])),
            "hydrated": bool(pos.get("hydrated")),
        }
        self.recent_rounds.append(round_rec)
        self.recent_rounds = self.recent_rounds[-100:]
        self.counters["rounds_closed"] += 1
        if win:
            self.counters["wins"] += 1
            st["consec_losses"] = 0
        else:
            self.counters["losses"] += 1
            st["consec_losses"] += 1
            if st["consec_losses"] >= int(self.p.max_loss_streak):
                st["cooldown"] = int(self.p.cooldown_bars)
                st["consec_losses"] = 0
                st["cooldown_set_ts"] = ts_ms
        self.flog.info(
            f"ROUND_CLOSE {sym} outcome={outcome} net={net:.6f} win={win} "
            f"consec_losses={st['consec_losses']} cooldown={st['cooldown']}"
        )
        # Clear position before cancelling children so cancel callbacks are ignored.
        st["pos"] = None
        self._cancel_all_open(sym)

    def _cancel_all_open(self, sym: str) -> None:
        iid = self.iid_by_sym[sym]
        try:
            orders = self.cache.orders_open(venue=self.venue(self.venue_name), instrument_id=iid)
        except Exception:
            orders = []
        for order in list(orders):
            try:
                if getattr(order, "strategy_id", None) is not None and str(order.strategy_id) != str(self.id):
                    continue
            except Exception:
                pass
            role = self.order_roles.get(str(order.client_order_id)) or self._role_from_cid(str(order.client_order_id))
            if role not in ("ENTRY",) + EXIT_ROLES:
                continue
            try:
                self.cancel_order(order)
            except Exception as exc:  # noqa: BLE001
                self.flog.warning(f"cancel {sym} {order.client_order_id} error: {type(exc).__name__}")
        st = self.sym_states[sym]
        if st["pending"] is not None:
            st["pending"] = None

    # ---------------- order lifecycle events ----------------
    def on_order_canceled(self, event) -> None:
        with self._state_lock:
            cid = str(event.client_order_id)
            role = self.order_roles.get(cid) or self._role_from_cid(cid) or "UNKNOWN"
            sym = self.sym_by_iid.get(str(event.instrument_id)) or raw_symbol_from_instrument_id(event.instrument_id)
            st = self.sym_states.get(sym)
            if st is None:
                return
            self.flog.info(f"ORDER_CANCELED {sym} role={role} cid={cid}")
            if role == "ENTRY" and st["pending"] is not None and str(st["pending"].get("order_id")) == cid:
                st["pending"] = None
            elif role == "TP2_MARKET" and st["pos"] is not None and str(st["pos"].get("tp2_order_id")) == cid:
                if not st["pos"].get("closed"):
                    st["pos"]["tp2_submitted"] = False
                    st["pos"]["tp2_order_id"] = None
                    self.flog.warning(f"TP2_MARKET canceled with position open {sym}; will retrigger on next quote")
            elif role == "TP1_FALLBACK" and st["pos"] is not None and str(st["pos"].get("fallback_order_id")) == cid:
                if not st["pos"].get("closed"):
                    st["pos"]["fallback_order_id"] = None
                    st["pos"]["fallback_armed"] = False
            elif role == "SL" and st["pos"] is not None and str(st["pos"].get("sl_order_id")) == cid:
                if not st["pos"].get("closed"):
                    st["pos"]["sl_order_id"] = None
                    self.flog.error(f"SL canceled while position open {sym}; heartbeat will resubmit")
            elif role == "TP1" and st["pos"] is not None and str(st["pos"].get("tp1_order_id")) == cid:
                st["pos"]["tp1_order_id"] = None
            self._write_state()

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_order_rejected(self, event) -> None:
        with self._state_lock:
            cid = str(event.client_order_id)
            role = self.order_roles.get(cid) or self._role_from_cid(cid) or "UNKNOWN"
            sym = self.sym_by_iid.get(str(event.instrument_id)) or raw_symbol_from_instrument_id(event.instrument_id)
            reason = str(getattr(event, "reason", "rejected"))
            self.counters["rejections"] += 1
            self.flog.error(f"ORDER_REJECTED {sym} role={role} cid={cid} reason={reason}")
            st = self.sym_states.get(sym)
            if st is not None:
                if role == "ENTRY" and st["pending"] is not None and str(st["pending"].get("order_id")) == cid:
                    st["pending"] = None
                elif st["pos"] is not None:
                    pos = st["pos"]
                    if role == "SL" and str(pos.get("sl_order_id")) == cid:
                        pos["sl_order_id"] = None
                        pos["sl_submit_ts_ms"] = 0
                        self.flog.error(f"SL rejected {sym}; heartbeat will resubmit")
                    elif role == "TP1" and str(pos.get("tp1_order_id")) == cid:
                        pos["tp1_order_id"] = None
                    elif role == "TP2_MARKET" and str(pos.get("tp2_order_id")) == cid:
                        pos["tp2_submitted"] = False
                        pos["tp2_order_id"] = None
                    elif role == "TP1_FALLBACK" and str(pos.get("fallback_order_id")) == cid:
                        pos["fallback_armed"] = False
                        pos["fallback_order_id"] = None
            self._write_state()

    # ---------------- position events (reconciliation) ----------------
    def on_position_opened(self, event) -> None:
        self._handle_position_event(event, "opened")

    def on_position_changed(self, event) -> None:
        self._handle_position_event(event, "changed")

    def on_position_closed(self, event) -> None:
        sym = self.sym_by_iid.get(str(event.instrument_id)) or raw_symbol_from_instrument_id(event.instrument_id)
        self.flog.info(f"POSITION_CLOSED {sym} (reconciliation/platform event)")

    def _handle_position_event(self, event, kind: str) -> None:
        sym = self.sym_by_iid.get(str(event.instrument_id)) or raw_symbol_from_instrument_id(event.instrument_id)
        st = self.sym_states.get(sym)
        if st is None:
            return
        if st["pos"] is not None:
            return  # already tracked locally
        try:
            qty = float(event.quantity.as_double())
        except Exception:
            qty = 0.0
        if qty <= 0:
            return
        # Unexpected external/untracked position: never place duplicate orders.
        st["blocked_uncertain"] = True
        self.counters["uncertain_positions"] += 1
        self.flog.error(
            f"UNTRACKED_POSITION {sym} qty={qty} kind={kind}; blocking new entries "
            f"and preserving existing venue orders"
        )
        if self.cfg.flatten_uncertain:
            self._flatten_uncertain(sym, qty, direction=1 if getattr(event, "is_long", False) else -1)
        self._write_state()

    def _flatten_uncertain(self, sym: str, qty: float, direction: int) -> None:
        """Explicit opt-in safe path: reduce-only MARKET close of untracked pos."""
        try:
            spec = self.sym_states[sym]["spec"]
            cid = self._new_order_id(sym, "TP2_MARKET")  # handled only as MARKET reduce-only
            side = OrderSide.SELL if direction == 1 else OrderSide.BUY
            order = self.order_factory.market(
                instrument_id=self.iid_by_sym[sym],
                order_side=side,
                quantity=self._qty_obj(qty, spec),
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
                tags=["RECONCILE_FLATTEN"],
                client_order_id=cid,
            )
            self.submit_order(order)
            self.counters["reconciliation_actions"] += 1
            self.flog.warning(f"RECONCILE_FLATTEN {sym} submitted reduce-only MARKET qty={qty} cid={cid}")
        except Exception as exc:  # noqa: BLE001
            self.flog.error(f"RECONCILE_FLATTEN error {sym}: {type(exc).__name__}: {exc}")

    # ---------------- restart hydration ----------------
    def _read_previous_state(self) -> dict:
        try:
            if self.runtime_path.exists():
                data = json.loads(self.runtime_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def _hydrate_on_start(self) -> None:
        """Safely adopt existing positions/orders; never duplicate orders."""
        if self._hydrated_on_start:
            return
        self._hydrated_on_start = True
        prev = self._load_previous_state or {}
        prev_positions = prev.get("positions") if isinstance(prev.get("positions"), dict) else {}
        prev_pending = prev.get("pending") if isinstance(prev.get("pending"), dict) else {}

        # Direct REST snapshot (works before the Nautilus venues connect).
        rest_positions = {}
        data = self._rest_get("/v5/position/list", {"category": "linear", "settleCoin": "USDT", "limit": "200"})
        if data:
            for row in (data.get("result") or {}).get("list") or []:
                sym = str(row.get("symbol", "")).upper()
                if sym in self.sym_states:
                    rest_positions[sym] = row
        rest_orders_by_sym: dict[str, list[dict]] = {}
        rest_orders_ok: dict[str, bool] = {}
        for sym in self.sym_states:
            odata = self._rest_get("/v5/order/realtime", {
                "category": "linear", "symbol": sym, "limit": "50",
            })
            rest_orders_ok[sym] = odata is not None
            if odata:
                rows = (odata.get("result") or {}).get("list") or []
                rest_orders_by_sym[sym] = [r for r in rows if isinstance(r, dict)]

        for sym, st in self.sym_states.items():
            pos_row = rest_positions.get(sym)
            size = 0.0
            side = ""
            avg_px = 0.0
            if pos_row:
                try:
                    size = abs(float(pos_row.get("size") or 0.0))
                    side = str(pos_row.get("side") or "")
                    avg_px = float(pos_row.get("avgPrice") or 0.0)
                except (TypeError, ValueError):
                    size = 0.0
            if size > 1e-12:
                prev_pos = prev_positions.get(sym)
                orders = rest_orders_by_sym.get(sym, [])
                self._hydrate_existing_position(sym, size, side, avg_px, prev_pos,
                                                orders, orders_ok=rest_orders_ok.get(sym, False))
            elif prev_pending and sym in prev_pending:
                # Entry order may still be resting at the venue.
                pp = prev_pending[sym]
                link = str(pp.get("order_id", ""))
                found = None
                for row in rest_orders_by_sym.get(sym, []):
                    if str(row.get("orderLinkId", "")) == link:
                        found = row
                        break
                if found is not None:
                    pp["bars"] = int(pp.get("bars", 0))
                    pp["filled_qty"] = float(pp.get("filled_qty", 0.0))
                    pp["avg_px"] = float(pp.get("avg_px", 0.0))
                    pp["entry_fee"] = float(pp.get("entry_fee", 0.0))
                    st["pending"] = pp
                    self.order_roles[link] = "ENTRY"
                    self.flog.warning(f"HYDRATE_PENDING {sym} cid={link} adopted resting entry limit")
                else:
                    self.flog.info(f"HYDRATE_PENDING {sym} previous entry {link} no longer open")

    def _hydrate_existing_position(self, sym: str, size: float, side: str,
                                   avg_px: float, prev_pos: dict | None,
                                   rest_orders: list[dict], orders_ok: bool = True) -> None:
        st = self.sym_states[sym]
        spec = st["spec"]
        direction = 1 if str(side).lower() in ("buy", "long") else (-1 if str(side).lower() in ("sell", "short") else 0)
        if direction == 0:
            st["blocked_uncertain"] = True
            self.flog.error(f"HYDRATE_UNCERTAIN {sym}: unknown position side={side!r}")
            return
        sl_row = None
        tp1_row = None
        for row in rest_orders:
            if str(row.get("reduceOnly", "")).lower() not in ("true", "1"):
                continue
            otype = str(row.get("orderType", ""))
            stop_type = str(row.get("stopOrderType", ""))
            link = str(row.get("orderLinkId", ""))
            role = self._role_from_cid(link)
            if role == "SL" or "Stop" in stop_type or (otype == "Market" and row.get("triggerPrice")):
                if role in (None, "SL"):
                    sl_row = row
            elif role == "TP1" or (otype == "Limit" and row.get("price")):
                if role in (None, "TP1"):
                    tp1_row = row
        # Trust previous runtime_state metadata only when the exchange position is
        # consistent with it; otherwise refuse to place new orders.
        if isinstance(prev_pos, dict) and int(prev_pos.get("direction", 0)) == direction:
            try:
                prev_remaining = float(prev_pos.get("qty_remaining", 0.0))
                prev_tp1 = float(prev_pos.get("qty_tp1", 0.0))
                tp1_filled_now = bool(prev_pos.get("tp1_filled"))
                if not tp1_filled_now and prev_tp1 > 0 and abs(size - (prev_remaining - prev_tp1)) <= max(1e-9, prev_tp1 * 1e-6):
                    tp1_filled_now = True
                consistent = (
                    abs(size - prev_remaining) <= max(1e-9, prev_remaining * 1e-6)
                    or (tp1_filled_now and abs(size - (prev_remaining - prev_tp1)) <= max(1e-9, prev_tp1 * 1e-6))
                )
            except (TypeError, ValueError):
                consistent = False
            if consistent:
                pos = dict(prev_pos)
                pos["entry_px"] = avg_px if avg_px > 0 else float(pos.get("entry_px", 0.0))
                pos["qty_remaining"] = round(size, 10)
                pos["qty_total"] = round(float(pos.get("qty_total", size)), 10)
                pos["tp1_filled"] = bool(tp1_filled_now)
                pos["legs"] = list(pos.get("legs") or [])
                pos["closed"] = False
                pos["hydrated"] = True
                pos["tp2_order_id"] = None
                pos["tp2_submitted"] = False
                pos["fallback_armed"] = bool(pos.get("fallback_order_id"))
                # Re-link order ids from the live open orders. If the venue
                # order query failed, keep previous ids and never resubmit.
                if orders_ok:
                    pos["sl_order_id"] = str(sl_row.get("orderLinkId")) if sl_row else None
                    pos["tp1_order_id"] = None if tp1_filled_now else (
                        str(tp1_row.get("orderLinkId")) if tp1_row else None
                    )
                else:
                    pos["sl_order_id"] = pos.get("sl_order_id")
                    pos["tp1_order_id"] = None if tp1_filled_now else pos.get("tp1_order_id")
                pos["fallback_order_id"] = None
                for row in rest_orders:
                    link = str(row.get("orderLinkId", ""))
                    role = self._role_from_cid(link)
                    if role:
                        self.order_roles[link] = role
                    if role == "TP1_FALLBACK":
                        pos["fallback_order_id"] = link
                        pos["fallback_armed"] = True
                if pos.get("tp1_order_id") == "":
                    pos["tp1_order_id"] = None
                st["pos"] = pos
                st["hydrated"] = True
                self.counters["hydrated_positions"] += 1
                self.flog.warning(
                    f"HYDRATE_POSITION {sym} from prev state: dir={direction} size={size} "
                    f"entry={pos['entry_px']} sl={pos['sl']} tp1={pos['tp1']} tp2={pos['tp2']} "
                    f"tp1_filled={pos['tp1_filled']} sl_order={pos['sl_order_id']}"
                )
                if not orders_ok:
                    self.flog.warning(
                        f"HYDRATE_ORDERS_UNAVAILABLE {sym}: adopted previous state without "
                        f"re-linking or resubmitting orders (no duplicates)"
                    )
                    return
                if pos["sl_order_id"] is None:
                    # Position open without a live SL: resubmit at the known level.
                    self.flog.error(f"HYDRATE_SL_MISSING {sym}; resubmitting SL at {pos['sl']}")
                    self._submit_sl_order(sym)
                elif not pos.get("tp1_filled") and pos.get("tp1_order_id") is None and float(pos.get("qty_tp1", 0.0)) > 1e-12:
                    # TP1 limit absent although position size is unchanged: resubmit it.
                    self.flog.warning(f"HYDRATE_TP1_MISSING {sym}; resubmitting TP1 limit")
                    self._submit_protective_orders(sym)
                return
        # No consistent metadata: try geometric recovery from SL + TP1 orders.
        sl_px = None
        tp1_px = None
        try:
            if sl_row and sl_row.get("triggerPrice"):
                sl_px = float(sl_row["triggerPrice"])
            if tp1_row and tp1_row.get("price"):
                tp1_px = float(tp1_row["price"])
        except (TypeError, ValueError):
            sl_px = tp1_px = None
        if sl_px is not None and avg_px > 0 and (
            (direction == 1 and sl_px < avg_px) or (direction == -1 and sl_px > avg_px)
        ):
            sl_dist = abs(avg_px - sl_px)
            sl = round(sl_px, int(spec["price_precision"]))
            tp1 = tp1_px if tp1_px is not None else round(
                avg_px + direction * float(self.p.tp1_r) * sl_dist, int(spec["price_precision"]))
            tp2 = round(avg_px + direction * float(self.p.tp2_r) * sl_dist, int(spec["price_precision"]))
            tp1_filled = tp1_row is None and size < max(float(spec["min_qty"]) * 1.5, 1e-12)
            # If TP1 order is absent we cannot tell whether it filled; stay safe.
            if tp1_row is None:
                st["pos"] = {
                    "symbol": sym, "direction": direction, "entry_px": avg_px,
                    "entry_ts_ms": int(time.time() * 1000), "signal_ts_ms": 0,
                    "qty_total": size, "qty_remaining": size,
                    "qty_tp1": 0.0, "qty_tp2": size, "qty_tp1_filled": 0.0,
                    "sl": sl, "tp1": tp1, "tp2": tp2, "r_dist": sl_dist,
                    "entry_fee": 0.0, "fees": 0.0, "gross": 0.0, "legs": [],
                    "tp1_filled": False, "tp1_fill_ts_ms": None,
                    "tp2_submitted": False, "tp2_order_id": None, "tp2_fill_ts_ms": None,
                    "fallback_armed": False, "fallback_order_id": None,
                    "sl_order_id": str(sl_row.get("orderLinkId")) if sl_row else None,
                    "tp1_order_id": None, "closed": False, "hydrated": True,
                }
                st["pos"]["qty_tp1"], st["pos"]["qty_tp2"] = split_exit_qty(
                    size, self.sym_states[sym]["spec"], float(self.p.tp1_fraction))
                st["pos"]["tp2_submitted"] = False
                self.counters["hydrated_positions"] += 1
                self.flog.warning(
                    f"HYDRATE_POSITION {sym} from geometry SL/TP1: dir={direction} size={size} "
                    f"entry={avg_px} sl={sl} tp1={tp1} tp2={tp2} (TP1 order absent; no new orders)"
                )
                return
            else:
                q1 = 0.0
                try:
                    q1 = float(tp1_row.get("qty") or 0.0)
                except (TypeError, ValueError):
                    q1 = 0.0
                q1 = min(max(q1, float(spec["min_qty"])), size)
                q2 = max(0.0, round(size - q1, int(spec["size_precision"])))
                st["pos"] = {
                    "symbol": sym, "direction": direction, "entry_px": avg_px,
                    "entry_ts_ms": int(time.time() * 1000), "signal_ts_ms": 0,
                    "qty_total": size, "qty_remaining": size,
                    "qty_tp1": q1, "qty_tp2": q2, "qty_tp1_filled": 0.0,
                    "sl": sl, "tp1": tp1, "tp2": tp2, "r_dist": sl_dist,
                    "entry_fee": 0.0, "fees": 0.0, "gross": 0.0, "legs": [],
                    "tp1_filled": False, "tp1_fill_ts_ms": None,
                    "tp2_submitted": False, "tp2_order_id": None, "tp2_fill_ts_ms": None,
                    "fallback_armed": False, "fallback_order_id": None,
                    "sl_order_id": str(sl_row.get("orderLinkId")) if sl_row else None,
                    "tp1_order_id": str(tp1_row.get("orderLinkId")) if tp1_row else None,
                    "closed": False, "hydrated": True,
                }
                self.counters["hydrated_positions"] += 1
                for row in rest_orders:
                    link = str(row.get("orderLinkId", ""))
                    role = self._role_from_cid(link)
                    if role:
                        self.order_roles[link] = role
                self.flog.warning(
                    f"HYDRATE_POSITION {sym} from geometry: dir={direction} size={size} "
                    f"entry={avg_px} sl={sl} tp1={tp1} tp2={tp2} qty_tp1={q1} qty_tp2={q2}"
                )
                return
        # Unrecoverable: block and optionally flatten only via explicit flag.
        st["blocked_uncertain"] = True
        self.counters["uncertain_positions"] += 1
        self.flog.error(
            f"HYDRATE_UNCERTAIN {sym}: position size={size} side={side} avg={avg_px} "
            f"orders={len(rest_orders)}; blocked new entries, no orders placed"
        )
        if self.cfg.flatten_uncertain:
            self._flatten_uncertain(sym, size, direction)

    # ---------------- heartbeat / runtime state ----------------
    def _on_heartbeat(self, event) -> None:
        if self._stopping:
            return
        try:
            with self._state_lock:
                self._heartbeat_count += 1
                for sym in self.symbols:
                    self._ensure_sl_order(sym)
                self._reconcile_orphan_orders()
                snap = self._refresh_sizing_meta()
                now = time.time()
                if now - self._last_equity_append_ts >= 55.0:
                    self._last_equity_append_ts = now
                    append_jsonl(self.equity_path, {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "ts_ms": int(now * 1000),
                        "eq": float(snap.get("total", 0.0) or snap.get("free", 0.0)),
                        "free": float(snap.get("free", 0.0)),
                        "positions": sum(1 for s in self.sym_states.values() if s["pos"] is not None),
                        "source": snap.get("source"),
                    })
                self._write_state()
                self.flog.info(
                    f"heartbeat #{self._heartbeat_count} free_usdt={snap.get('free', 0.0):.4f} "
                    f"source={snap.get('source')} positions={sum(1 for s in self.sym_states.values() if s['pos'] is not None)} "
                    f"pending={sum(1 for s in self.sym_states.values() if s['pending'] is not None)}"
                )
        except Exception as exc:  # noqa: BLE001
            self.flog.error(f"heartbeat error: {type(exc).__name__}: {exc}")

    def _reconcile_orphan_orders(self) -> None:
        """Cancel/adopt orders discovered by reconciliation after restart."""
        for sym in self.symbols:
            st = self.sym_states[sym]
            try:
                orders = self.cache.orders_open(venue=self.venue(self.venue_name),
                                                instrument_id=self.iid_by_sym[sym])
            except Exception:
                continue
            for order in list(orders):
                cid = str(order.client_order_id)
                role = self.order_roles.get(cid) or self._role_from_cid(cid)
                if role:
                    if role == "ENTRY" and st["pending"] is None and st["pos"] is None:
                        self.flog.warning(f"RECONCILE cancel orphan ENTRY {sym} cid={cid}")
                        try:
                            self.cancel_order(order)
                        except Exception:
                            pass
                    elif role in EXIT_ROLES and st["pos"] is None:
                        self.flog.warning(f"RECONCILE cancel orphan {role} {sym} cid={cid}")
                        try:
                            self.cancel_order(order)
                        except Exception:
                            pass
                    continue
                tags = list(getattr(order, "tags", []) or [])
                tag_role = next((t for t in tags if t in ("ENTRY",) + EXIT_ROLES), None)
                if tag_role:
                    self.order_roles[cid] = tag_role
                elif getattr(order, "is_reduce_only", False) and st["pos"] is None:
                    self.flog.warning(f"RECONCILE cancel untagged reduce-only {sym} cid={cid}")
                    try:
                        self.cancel_order(order)
                    except Exception:
                        pass

    def _serialize_pos(self, pos: dict) -> dict:
        out = {k: v for k, v in pos.items() if k != "legs"}
        out["legs"] = [dict(x) for x in pos.get("legs", [])]
        return out

    def _write_state(self) -> None:
        with self._state_lock:
            now = datetime.now(timezone.utc)
            positions = {}
            pending = {}
            symbols = {}
            last_bar_ts = None
            for sym, st in self.sym_states.items():
                f = st.get("last_features") or {}
                symbols[sym] = {
                    "symbol": sym,
                    "instrument_id": str(self.iid_by_sym[sym]),
                    "ready": bool(st["feats"].ready),
                    "bars_seen": int(st["feats"].bars_seen),
                    "last_bar_ts": st["last_bar_ts"],
                    "last_close": st["last_close"],
                    "atr": f.get("atr"),
                    "score_long": f.get("score_long"),
                    "score_short": f.get("score_short"),
                    "u": f.get("u"),
                    "C": f.get("C"),
                    "cooldown": int(st["cooldown"]),
                    "consec_losses": int(st["consec_losses"]),
                    "blocked_uncertain": bool(st["blocked_uncertain"]),
                    "hydrated": bool(st.get("hydrated")),
                    "pending": st["pending"] is not None,
                    "in_position": st["pos"] is not None,
                    "last_skip": st.get("last_skip"),
                    "last_quote": st.get("last_quote"),
                }
                if st["pos"] is not None:
                    positions[sym] = self._serialize_pos(st["pos"])
                if st["pending"] is not None:
                    pending[sym] = dict(st["pending"])
                ts = st["last_bar_ts"]
                if ts is not None and (last_bar_ts is None or int(ts) > int(last_bar_ts)):
                    last_bar_ts = int(ts)
            params_dict = self.p.to_dict()
            params_dict["params_hash"] = self.p.hash()
            state = {
                "version": APP_VERSION,
                "params_version": self.p.version,
                "params": params_dict,
                "positions": positions,
                "pending": pending,
                "counters": {
                    **self.counters,
                    "exit_counts": dict(self.exit_counts),
                    "active_positions": len(positions),
                    "active_pending": len(pending),
                },
                "last_bar_ts": last_bar_ts,
                "last_bar_ts_utc": (
                    datetime.fromtimestamp(last_bar_ts / 1000.0, tz=timezone.utc).isoformat()
                    if last_bar_ts else None
                ),
                "sizing_mode": SIZING_MODE_NAME,
                "tp2_execution_mode": TP2_EXECUTION_MODE,
                "account_mode": self.cfg.account_mode,
                "environment": "DEMO" if self.cfg.demo else "MAINNET",
                "sizing": dict(self.sizing_meta),
                "symbols": symbols,
                "recent_rounds": self.recent_rounds[-20:],
                "recent_fills": self.recent_fills[-30:],
                "recent_signals": self.recent_signals[-20:],
                "order_roles": dict(self.order_roles),
                "updated_at": now.isoformat(),
                "updated_at_ms": int(now.timestamp() * 1000),
                "heartbeat_count": self._heartbeat_count,
                "strategy_id": str(getattr(self, "id", "")),
            }
            atomic_write_json(self.runtime_path, state)


# ---------------------------------------------------------------------------
# Node build / CLI
# ---------------------------------------------------------------------------

def build_node_config(api_key: str, api_secret: str, demo: bool, log_dir: Path,
                      strategy_cfg: SMCBybitLiveConfig) -> TradingNodeConfig:
    instrument_ids = frozenset(nautilus_instrument_id(s) for s in specs.SYMBOLS)
    provider_cfg = InstrumentProviderConfig(load_ids=instrument_ids)
    routing = RoutingConfig(venues=frozenset({"BYBIT"}))
    data_cfg = BybitDataClientConfig(
        api_key=api_key,
        api_secret=api_secret,
        product_types=[BybitProductType.LINEAR],
        demo=demo,
        testnet=False,
        instrument_provider=provider_cfg,
        routing=routing,
        bars_timestamp_on_close=True,
        recv_window_ms=10_000,
    )
    exec_kwargs = dict(
        api_key=api_key,
        api_secret=api_secret,
        product_types=[BybitProductType.LINEAR],
        demo=demo,
        testnet=False,
        instrument_provider=provider_cfg,
        routing=routing,
        use_gtd=False,
        recv_window_ms=10_000,
    )
    if demo:
        # Bybit demo private/trade WS endpoints; factory uses testnet flag only.
        exec_kwargs["base_url_ws_private"] = "wss://stream-demo.bybit.com/v5/private"
        exec_kwargs["base_url_ws_trade"] = "wss://stream-demo.bybit.com/v5/trade"
    exec_cfg = BybitExecClientConfig(**exec_kwargs)
    return TradingNodeConfig(
        trader_id=TraderId("SMC-V5-001"),
        environment=Environment.LIVE,
        data_clients={"BYBIT": data_cfg},
        exec_clients={"BYBIT": exec_cfg},
        logging=LoggingConfig(
            log_level="INFO",
            log_level_file="INFO",
            log_directory=str(log_dir),
            log_file_name="nautilus.log",
            log_colors=False,
        ),
        exec_engine=LiveExecEngineConfig(
            reconciliation=True,
            open_check_interval_secs=10.0,
        ),
    )


def patch_bybit_zero_balance_wallet() -> None:
    """Make Nautilus Bybit tolerate an empty UNIFIED wallet.

    A mainnet account with zero equity returns ``coin: []`` from
    ``/v5/account/wallet-balance``. Nautilus 1.221's
    ``BybitExecutionClient._update_account_state`` then emits no account state
    and startup reconciliation times out. Inject a zero USDT balance row so the
    engine can reconcile (and our strategy still skips orders because free=0).
    """
    if not NAUTILUS_AVAILABLE:
        return
    try:
        from nautilus_trader.adapters.bybit.http.account import BybitAccountHttpAPI
        from nautilus_trader.adapters.bybit.schemas.account.balance import BybitCoinBalance
    except Exception:
        return
    if getattr(BybitAccountHttpAPI, "_smc_zero_balance_patched", False):
        return
    _orig = BybitAccountHttpAPI.query_wallet_balance

    async def _patched(self, coin=None):
        balances, ts_event = await _orig(self, coin=coin)
        for wallet in balances or []:
            if not getattr(wallet, "coin", None):
                wallet.coin = [BybitCoinBalance(
                    availableToBorrow="0", bonus="0", accruedInterest="0",
                    availableToWithdraw="0", totalOrderIM="0", equity="0",
                    usdValue="0", borrowAmount="0", totalPositionMM="0",
                    totalPositionIM="0", walletBalance="0", unrealisedPnl="0",
                    cumRealisedPnl="0", locked="0", collateralSwitch=False,
                    marginCollateral=False, coin="USDT",
                )]
        return balances, ts_event

    BybitAccountHttpAPI.query_wallet_balance = _patched
    BybitAccountHttpAPI._smc_zero_balance_patched = True


def patch_bybit_order_history_smpgroup() -> None:
    """Coerce Bybit order-history smpGroup strings to int for Nautilus 1.221.

    Bybit Demo returns ``smpGroup`` as a JSON string on some historic orders
    while Nautilus 1.221's ``BybitOrder`` msgspec struct expects an int, which
    breaks execution-state reconciliation at startup. Retry the decode after
    normalising ``result.list[].smpGroup`` to an int.
    """
    if not NAUTILUS_AVAILABLE:
        return
    try:
        from nautilus_trader.adapters.bybit.endpoints.trade.order_history import (
            BybitOrderHistoryEndpoint,
        )
    except Exception:
        return
    if getattr(BybitOrderHistoryEndpoint, "_smc_smpgroup_patched", False):
        return

    async def _patched(self, params):
        from nautilus_trader.core.nautilus_pyo3 import HttpMethod
        raw = await self._method(HttpMethod.GET, params)
        try:
            return self._get_resp_decoder.decode(raw)
        except Exception:
            try:
                import json as _json
                obj = _json.loads(raw)
                for item in (obj.get("result") or {}).get("list") or []:
                    v = item.get("smpGroup")
                    if isinstance(v, str):
                        item["smpGroup"] = int(v) if v.strip().lstrip("-").isdigit() else 0
                return self._get_resp_decoder.decode(_json.dumps(obj).encode())
            except Exception:
                raise RuntimeError(
                    f"Failed to decode response from {self.url_path}: {raw.decode()}",
                )

    BybitOrderHistoryEndpoint.get = _patched
    BybitOrderHistoryEndpoint._smc_smpgroup_patched = True


def patch_bybit_demo_fee_rate() -> None:
    """Provide the published Bybit fee schedule when Demo rejects fee-rate.

    Bybit Demo Trading rejects ``/v5/account/fee-rate`` (retCode 10001), while
    Nautilus 1.221 loads instruments through ``fetch_fee_rate``. Falling back
    to the documented linear-perpetual maker/taker schedule (2.0 / 5.5 bps)
    lets the provider build the four instruments without silently using zero
    fees. The fallback is used only on error or empty responses.
    """
    if not NAUTILUS_AVAILABLE:
        return
    try:
        from nautilus_trader.adapters.bybit.http.account import BybitAccountHttpAPI
        from nautilus_trader.adapters.bybit.schemas.account.fee_rate import BybitFeeRate
    except Exception:
        return
    if getattr(BybitAccountHttpAPI, "_smc_demo_fee_patched", False):
        return
    _orig = BybitAccountHttpAPI.fetch_fee_rate
    _fallback = [
        BybitFeeRate(symbol="BTCUSDT", takerFeeRate="0.00055", makerFeeRate="0.0002", baseCoin="BTC"),
        BybitFeeRate(symbol="ETHUSDT", takerFeeRate="0.00055", makerFeeRate="0.0002", baseCoin="ETH"),
        BybitFeeRate(symbol="BNBUSDT", takerFeeRate="0.00055", makerFeeRate="0.0002", baseCoin="BNB"),
    ]

    async def _patched(self, product_type, symbol=None, base_coin=None):
        try:
            result = await _orig(self, product_type, symbol=symbol, base_coin=base_coin)
            if result:
                return result
        except Exception:  # noqa: BLE001
            # Demo rejects fee-rate (sometimes with an empty BybitError).
            pass
        return list(_fallback)

    BybitAccountHttpAPI.fetch_fee_rate = _patched
    BybitAccountHttpAPI._smc_demo_fee_patched = True


def patch_bybit_demo_coin_info() -> None:
    """Fallback for Bybit Demo rejecting ``/v5/asset/coin/query-info``.

    Nautilus 1.221's BybitInstrumentProvider calls ``fetch_coin_info`` before
    loading instruments. Demo Trading returns retCode 10032 ("Demo trading are
    not supported.") for that endpoint. USDT and the four base coins are
    built-in Nautilus currencies, so a minimal fallback list is sufficient.
    """
    if not NAUTILUS_AVAILABLE:
        return
    try:
        from nautilus_trader.adapters.bybit.http.asset import BybitAssetHttpAPI
        from nautilus_trader.adapters.bybit.schemas.asset.coin_info import BybitCoinInfo
    except Exception:
        return
    if getattr(BybitAssetHttpAPI, "_smc_demo_coin_patched", False):
        return
    _orig = BybitAssetHttpAPI.fetch_coin_info

    async def _patched(self, coin=None):
        try:
            result = await _orig(self, coin=coin)
            if result:
                return result
        except Exception:  # noqa: BLE001
            # Demo rejects coin-info (retCode 10032 or empty BybitError).
            pass
        return [
            BybitCoinInfo(name=c, coin=c, remainAmount="0", chains=[])
            for c in ("USDT", "BTC", "ETH", "BNB")
        ]

    BybitAssetHttpAPI.fetch_coin_info = _patched
    BybitAssetHttpAPI._smc_demo_coin_patched = True


def patch_bybit_demo_public_ws() -> None:
    """Bybit Demo has no public market-data WS on stream-demo (404).

    Demo REST/private WS use api-demo / stream-demo, but public market data
    remains on ``wss://stream.bybit.com/v5/public/*``. Nautilus 1.221's URL
    helper maps demo to stream-demo for public too, causing HTTP 404. Patch the
    helper before building the node so the public data client uses mainnet
    public market data while execution stays on Demo.
    """
    if not NAUTILUS_AVAILABLE:
        return
    try:
        import nautilus_trader.adapters.bybit.common.urls as bybit_urls
        import nautilus_trader.adapters.bybit.factories as bybit_factories
    except Exception:
        return
    if getattr(bybit_urls, "_smc_demo_public_ws_patched", False):
        return
    _orig = bybit_urls.get_ws_base_url_public

    def _patched(product_type, is_demo, is_testnet):
        if is_demo and not is_testnet:
            return _orig(product_type, is_demo=False, is_testnet=False)
        return _orig(product_type, is_demo=is_demo, is_testnet=is_testnet)

    bybit_urls.get_ws_base_url_public = _patched
    bybit_factories.get_ws_base_url_public = _patched
    bybit_urls._smc_demo_public_ws_patched = True


def make_strategy_config(log_dir: Path, demo: bool, base_url: str,
                         flatten_uncertain: bool) -> SMCBybitLiveConfig:
    iids = [nautilus_instrument_id(s) for s in specs.SYMBOLS]
    return SMCBybitLiveConfig(
        order_id_tag="001",
        oms_type="NETTING",
        external_order_claims=iids,
        log_events=False,
        log_commands=False,
        log_dir=str(log_dir),
        account_mode="demo" if demo else "mainnet",
        demo=demo,
        base_url=base_url,
        flatten_uncertain=flatten_uncertain,
    )


def run_selftest() -> int:
    """Offline config/build check; no network connect and no orders."""
    if not NAUTILUS_AVAILABLE:
        print(json.dumps({"ok": False, "error": f"nautilus import failed: {_NAUTILUS_IMPORT_ERROR}"}))
        return 1
    import tempfile
    with tempfile.TemporaryDirectory(prefix="smc-v5-selftest-") as tmp:
        log_dir = Path(tmp)
        p = baseline_params(tp2_fill_mode="market")
        spec = specs.INSTRUMENT_SPECS["BTCUSDT"]
        sz = calc_sizing(1000.0, 50000.0, 500.0, p, spec)
        assert sz["ok"] and sz["sizing_mode"] == SIZING_MODE
        assert sz["qty"] > 0 and abs((sz["qty_tp1"] + sz["qty_tp2"]) - sz["qty"]) < 1e-9
        bars = parse_closed_klines(
            [[str(int(time.time() * 1000) - BAR_MS * (i + 1) - 1000), "1", "2", "0.5", "1.5", "10"]
             for i in range(300)],
            now_ms=int(time.time() * 1000),
        )
        assert len(bars) == 300
        strategy = SMCBybitLiveStrategy(make_strategy_config(log_dir, False, "https://api.bybit.com", False))
        strategy.seed_warmup({"BTCUSDT": bars})
        assert strategy.sym_states["BTCUSDT"]["feats"].ready
        # Build node offline with placeholder credentials (no connect, no orders).
        cfg = build_node_config("selftest-key", "selftest-secret", False, log_dir,
                                make_strategy_config(log_dir, False, "https://api.bybit.com", False))
        node = TradingNode(config=cfg)
        node.add_data_client_factory("BYBIT", BybitLiveDataClientFactory)
        node.add_exec_client_factory("BYBIT", BybitLiveExecClientFactory)
        built = False
        build_error = None
        try:
            node.build()
            built = bool(node.is_built)
        except Exception as exc:  # noqa: BLE001
            build_error = f"{type(exc).__name__}: {exc}"
            if build_error and ("selftest" in build_error.lower() and "KEY" in build_error):
                build_error = "redacted credential error"
        result = {
            "ok": bool(built or build_error is None),
            "nautilus_version": nautilus_trader.__version__,
            "node_config_ok": True,
            "node_built": built,
            "build_error": build_error,
            "live_api": "TradingNode + BybitLiveDataClientFactory/BybitLiveExecClientFactory",
            "symbols": specs.SYMBOLS,
            "sizing_mode": sz["sizing_mode"],
            "tp2_execution_mode": TP2_EXECUTION_MODE,
            "warmup_bars": len(bars),
            "features_ready": bool(strategy.sym_states["BTCUSDT"]["feats"].ready),
            "no_network_connect": True,
            "no_orders_submitted": True,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 1


def run_once(log_dir: Path, base_url: str, account_mode: str, demo: bool) -> int:
    """Safe single pass: public warmup + feature/sizing summary, no orders."""
    log = FileLog(log_dir / "strategy.log")
    log.info(f"--once start {APP_VERSION} account_mode={account_mode} sizing={SIZING_MODE_NAME}")
    warmup = warmup_all_symbols(base_url, specs.SYMBOLS, limit=300, retries=2, log=log)
    p = baseline_params(tp2_fill_mode="market")
    key = os.environ.get("BYBIT_API_KEY", "").strip()
    secret = os.environ.get("BYBIT_API_SECRET", "").strip()
    free = 0.0
    source = "no_keys"
    if key and secret:
        try:
            data = signed_get_json(base_url, key, secret, "/v5/account/wallet-balance",
                                   {"accountType": "UNIFIED", "coin": "USDT"})
            if int(data.get("retCode", -1)) == 0:
                rows = (data.get("result") or {}).get("list") or []
                account = rows[0] if rows else {}
                coins = account.get("coin") or []
                coin = next((c for c in coins if str(c.get("coin", "")).upper() == "USDT"), {})
                free = float(coin.get("totalAvailableBalance") or coin.get("availableToBalance")
                             or coin.get("walletBalance") or 0.0)
                source = "bybit_rest_wallet"
        except Exception as exc:  # noqa: BLE001
            log.warning(f"--once wallet check error: {type(exc).__name__}: {exc}")
    symbols_state = {}
    positions = {}
    for sym in specs.SYMBOLS:
        st_seed = {
            "symbol": sym, "instrument_id": str(nautilus_instrument_id(sym)),
            "spec": dict(specs.INSTRUMENT_SPECS[sym]),
            "feats": IncrementalSMC(pullback_mult=p.pullback_mult, atr_fast=p.atr_fast,
                                    atr_slow=p.atr_slow, ema_fast=p.ema_fast, ema_slow=p.ema_slow,
                                    vol_sma=p.vol_sma, ema_trend=p.ema_trend),
            "last_bar_ts": None, "last_close": None, "last_features": {},
        }
        for b in warmup.get(sym, []):
            st_seed["feats"].update(b["open"], b["high"], b["low"], b["close"], b["volume"])
            st_seed["last_bar_ts"] = b["ts_ms"]
            st_seed["last_close"] = b["close"]
        feat = st_seed["feats"].compute() if st_seed["feats"].bars_seen else {}
        sig = decide_signal(feat, p, sym) if feat else {}
        sz = calc_sizing(free, feat.get("close", 0.0), feat.get("atr", 0.0), p, st_seed["spec"]) if feat else {}
        symbols_state[sym] = {
            "ready": bool(st_seed["feats"].ready),
            "bars_seen": int(st_seed["feats"].bars_seen),
            "last_bar_ts": st_seed["last_bar_ts"],
            "last_close": st_seed["last_close"],
            "atr": feat.get("atr"), "score_long": feat.get("score_long"),
            "score_short": feat.get("score_short"), "u": feat.get("u"), "C": feat.get("C"),
            "signal": sig, "sizing_preview": sz,
        }
    params_dict = p.to_dict()
    params_dict["params_hash"] = p.hash()
    state = {
        "version": APP_VERSION,
        "params_version": p.version,
        "params": params_dict,
        "positions": positions,
        "pending": {},
        "counters": {"mode": "once", "exit_counts": {}, "active_positions": 0, "active_pending": 0},
        "last_bar_ts": max([v["last_bar_ts"] for v in symbols_state.values() if v["last_bar_ts"]] or [0]) or None,
        "sizing_mode": SIZING_MODE_NAME,
        "tp2_execution_mode": TP2_EXECUTION_MODE,
        "account_mode": account_mode,
        "environment": "DEMO" if demo else "MAINNET",
        "sizing": {"free_usdt": free, "total_usdt": free, "source": source,
                   "sizing_mode": SIZING_MODE_NAME, "ts": datetime.now(timezone.utc).isoformat()},
        "symbols": symbols_state,
        "recent_rounds": [], "recent_fills": [], "recent_signals": [], "order_roles": {},
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_at_ms": int(time.time() * 1000),
        "heartbeat_count": 0,
    }
    atomic_write_json(log_dir / "runtime_state.json", state)
    log.info(f"--once complete warmup_ok={sum(1 for v in symbols_state.values() if v['ready'])}/4 free_usdt={free} source={source} (no orders)")
    print(json.dumps({
        "ok": True, "mode": "once", "sizing_mode": SIZING_MODE_NAME,
        "tp2_execution_mode": TP2_EXECUTION_MODE, "account_mode": account_mode,
        "free_usdt": free, "source": source,
        "symbols": {s: {"ready": v["ready"], "bars": v["bars_seen"], "close": v["last_close"]}
                    for s, v in symbols_state.items()},
        "runtime_state": str(log_dir / "runtime_state.json"),
    }, ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SMC v5 Bybit live strategy (NautilusTrader 1.221)")
    parser.add_argument("--selftest", action="store_true", help="offline config/build check; no network/orders")
    parser.add_argument("--once", action="store_true", help="one warmup + feature/sizing pass; no orders")
    parser.add_argument("--log-dir", default=os.environ.get("SMC_LOG_DIR", "/opt/smc-v5/logs"))
    args = parser.parse_args(argv)
    log_dir = Path(args.log_dir)

    if args.selftest:
        if not NAUTILUS_AVAILABLE:
            print(json.dumps({"ok": False, "error": str(_NAUTILUS_IMPORT_ERROR)}))
            return 1
        return run_selftest()

    demo = os.environ.get("BYBIT_DEMO", "0").strip().lower() in ("1", "true", "yes", "on")
    account_mode = "demo" if demo else "mainnet"
    base_url = os.environ.get("BYBIT_BASE_URL", "").strip() or (
        "https://api-demo.bybit.com" if demo else "https://api.bybit.com"
    )
    bybit_env = os.environ.get("BYBIT_ENV", "live").strip().lower()

    if args.once:
        log_dir.mkdir(parents=True, exist_ok=True)
        return run_once(log_dir, base_url, account_mode, demo)

    if not NAUTILUS_AVAILABLE:
        print(f"nautilus_trader import failed: {_NAUTILUS_IMPORT_ERROR}", file=sys.stderr)
        return 1
    api_key = os.environ.get("BYBIT_API_KEY", "").strip()
    api_secret = os.environ.get("BYBIT_API_SECRET", "").strip()
    if not api_key or not api_secret:
        print("BYBIT_API_KEY / BYBIT_API_SECRET are required for live mode", file=sys.stderr)
        return 2
    log_dir.mkdir(parents=True, exist_ok=True)
    flog = FileLog(log_dir / "strategy.log")
    patch_bybit_zero_balance_wallet()
    patch_bybit_demo_fee_rate()
    patch_bybit_demo_coin_info()
    patch_bybit_demo_public_ws()
    patch_bybit_order_history_smpgroup()
    flog.info("zero-balance wallet + demo fee-rate/coin-info/public-WS/smpGroup compatibility patches installed")
    flog.info(
        f"starting {APP_VERSION} nautilus={nautilus_trader.__version__} "
        f"account_mode={account_mode} bybit_env={bybit_env} sizing={SIZING_MODE_NAME} tp2={TP2_EXECUTION_MODE}"
    )
    flatten_uncertain = os.environ.get("SMC_FLATTEN_UNCERTAIN", "0").strip() in ("1", "true", "yes")

    # Warmup from public REST before the node starts.
    warmup = warmup_all_symbols(base_url, specs.SYMBOLS, limit=300, retries=3, log=flog)

    strategy_cfg = make_strategy_config(log_dir, demo, base_url, flatten_uncertain)
    strategy = SMCBybitLiveStrategy(strategy_cfg)
    strategy.seed_warmup(warmup)

    node_cfg = build_node_config(api_key, api_secret, demo, log_dir, strategy_cfg)
    node = TradingNode(config=node_cfg)
    node.add_data_client_factory("BYBIT", BybitLiveDataClientFactory)
    node.add_exec_client_factory("BYBIT", BybitLiveExecClientFactory)
    node.build()
    node.trader.add_strategy(strategy)

    stopping = {"requested": False}

    def _handle_signal(signum, frame):  # noqa: ARG001
        if stopping["requested"]:
            return
        stopping["requested"] = True
        strategy._stopping = True
        flog.warning(f"signal {signum} received; stopping gracefully")
        try:
            strategy._write_state()
        except Exception:
            pass
        try:
            node.stop()
        except Exception as exc:  # noqa: BLE001
            flog.error(f"node.stop error: {type(exc).__name__}: {exc}")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    try:
        node.run(raise_exception=False)
    finally:
        try:
            node.dispose()
        except Exception:
            pass
        flog.info("shutdown complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
