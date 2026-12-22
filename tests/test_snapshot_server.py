import hashlib
import hmac
import json
import threading
import urllib.error
import urllib.request

import pytest

from dashboard import snapshot_server as sv


def _fake_urlopen_factory(calls):
    def fake(req, timeout=12.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append({"url": url, "headers": dict(req.header_items())})
        if "/v5/account/wallet-balance" in url:
            return {
                "retCode": 0,
                "result": {"list": [{
                    "accountType": "UNIFIED",
                    "totalEquity": "0",
                    "totalAvailableBalance": "0",
                    "coin": [{"coin": "USDT", "equity": "0", "walletBalance": "0",
                              "availableToWithdraw": "0", "unrealisedPnl": "0", "usdValue": "0"}],
                }]},
            }
        if "/v5/position/list" in url:
            return {"retCode": 0, "result": {"list": []}}
        if "/v5/order/realtime" in url:
            return {"retCode": 0, "result": {"list": [{
                "orderId": "oid-1", "orderLinkId": "SMC5-BTCUSDT-T2M-x-01",
                "symbol": "BTCUSDT", "side": "Sell", "orderType": "Market",
                "price": "", "qty": "0.01", "triggerPrice": "",
                "reduceOnly": True, "orderStatus": "New", "timeInForce": "GTC",
                "createdTime": "1700000000000",
            }]}}
        if "/v5/execution/list" in url:
            return {"retCode": 0, "result": {"list": [{
                "execId": "e1", "orderId": "oid-1", "orderLinkId": "SMC5-BTCUSDT-T2M-x-01",
                "symbol": "BTCUSDT", "side": "Sell", "orderType": "Market",
                "stopOrderType": "UNKNOWN", "execPrice": "50000", "execQty": "0.01",
                "execFee": "0.275", "closedPnl": "12.5", "closedSize": "0.01",
                "execType": "Trade", "execTime": "1700000100000", "isMaker": False,
                "feeRate": "0.00055",
            }]}}
        raise AssertionError("unexpected URL " + url)

    return fake


def test_bybit_sign_matches_hmac_sha256_timestamp_key_recv_window_query():
    ts = "1700000000000"
    key = "test-key"
    secret = "test-secret"
    recv = sv.RECV_WINDOW
    query = "accountType=UNIFIED&coin=USDT"
    expected = hmac.new(
        secret.encode(), f"{ts}{key}{recv}{query}".encode(), hashlib.sha256
    ).hexdigest()
    assert sv.bybit_sign(key, secret, ts, recv, query) == expected

    url, headers = sv.build_signed_headers(
        "/v5/account/wallet-balance", {"coin": "USDT", "accountType": "UNIFIED"},
        api_key=key, api_secret=secret, timestamp=ts,
    )
    assert "/v5/account/wallet-balance" in url
    assert "accountType=UNIFIED&coin=USDT" in url
    assert headers["X-BAPI-API-KEY"] == key
    assert headers["X-BAPI-TIMESTAMP"] == ts
    assert headers["X-BAPI-RECV-WINDOW"] == recv
    assert headers["X-BAPI-SIGN"] == expected


def test_signed_get_uses_headers_and_checks_retcode(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sv, "API_KEY", "k")
    monkeypatch.setattr(sv, "API_SECRET", "s")
    monkeypatch.setattr(sv, "BASE_URL", "https://api.bybit.com")
    monkeypatch.setattr(sv, "urlopen_json", _fake_urlopen_factory(calls))
    result = sv.signed_get("/v5/account/wallet-balance", {"accountType": "UNIFIED", "coin": "USDT"})
    assert result["list"][0]["accountType"] == "UNIFIED"
    assert len(calls) == 1
    h = {k.lower(): v for k, v in calls[0]["headers"].items()}
    assert h["X-BAPI-API-KEY".lower()] == "k"
    assert h["X-BAPI-SIGN".lower()]
    assert h["X-BAPI-TIMESTAMP".lower()]


def _start_server():
    server = sv.make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode())


def test_endpoints_shape_with_mocked_bybit_http(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sv, "API_KEY", "k")
    monkeypatch.setattr(sv, "API_SECRET", "s")
    monkeypatch.setattr(sv, "DEMO", False)
    monkeypatch.setattr(sv, "TOKEN", "")
    monkeypatch.setattr(sv, "BASE_URL", "https://api.bybit.com")
    monkeypatch.setattr(sv, "urlopen_json", _fake_urlopen_factory(calls))
    monkeypatch.setattr(sv, "SMC_LOG_DIR", tmp_path)
    monkeypatch.setattr(sv, "RUNTIME_PATH", tmp_path / "runtime_state.json")
    monkeypatch.setattr(sv, "HISTORY_PATH", tmp_path / "equity_history.jsonl")
    (tmp_path / "runtime_state.json").write_text(json.dumps({
        "version": "smc-v5-bybit-live-1.0.0", "sizing_mode": "usdt_notional_to_base_qty_v1",
        "positions": {}, "pending": {}, "params": {"tp1_r": 1.5},
    }), encoding="utf-8")
    (tmp_path / "equity_history.jsonl").write_text(
        json.dumps({"ts": "2026-12-22T00:00:00+00:00", "eq": 100.0}) + "\n" +
        json.dumps({"ts": "2026-12-22T00:01:00+00:00", "eq": 90.0}) + "\n",
        encoding="utf-8",
    )
    sv._STATUS_CACHE.update(ts=0.0, body=None, status=200)
    server, port = _start_server()
    try:
        code, health = _get(port, "/health")
        assert code == 200 and health["ok"] is True and health["read_only"] is True

        code, status = _get(port, "/status")
        assert code == 200
        assert status["account"]["environment"] == "MAINNET"
        assert status["account"]["zero_balance"] is True
        assert status["wallet"]["totalEquity"] == 0.0
        assert len(status["orders"]) == 1 and status["orders"][0]["reduceOnly"] is True
        assert len(status["fills"]) == 1
        assert status["counts"]["fills"] == 1

        code, runtime = _get(port, "/runtime")
        assert code == 200 and runtime["sizing_mode"] == "usdt_notional_to_base_qty_v1"

        code, history = _get(port, "/history")
        assert code == 200 and history["count"] == 2
        assert history["initial"] == 100.0 and history["current"] == 90.0
        assert history["max_drawdown"] == pytest.approx(-0.1)

        code, daily = _get(port, "/daily")
        assert code == 200 and daily["source"] == "bybit_execution_list"
        assert daily["total"]["fills"] == 1
        assert daily["total"]["realized_pnl"] == pytest.approx(12.5)
        assert daily["total"]["fees"] == pytest.approx(0.275)
        assert daily["total"]["net_pnl"] == pytest.approx(12.225)
        assert daily["days"][0]["date"] == "2023-11-14"  # 1700000100000 ms UTC

        # Every upstream Bybit call is a read-only GET path; no order create/cancel.
        assert calls, "expected mocked Bybit calls"
        for call in calls:
            url = call["url"]
            assert "/v5/order/create" not in url
            assert "/v5/order/cancel" not in url
            assert "/v5/order/amend" not in url
            assert any(allowed in url for allowed in (
                "/v5/account/wallet-balance", "/v5/position/list",
                "/v5/order/realtime", "/v5/execution/list")) == True
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_leverages_and_tickers(monkeypatch):
    import urllib.parse

    def fake(req, timeout=12.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/v5/position/list" in url:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            sym = (qs.get("symbol") or [""])[0]
            return {"retCode": 0, "result": {"list": [
                {"symbol": sym, "size": "0", "leverage": "10"},
            ]}}
        if "/v5/market/tickers" in url:
            rows = []
            for sym, price in [("BNBUSDT", "600"), ("BTCUSDT", "50000"),
                               ("ETHUSDT", "3000"), ("SOLUSDT", "100")]:
                rows.append({
                    "symbol": sym, "lastPrice": price, "price24hPcnt": "0.0123",
                    "highPrice24h": "51000", "lowPrice24h": "49000",
                    "turnover24h": "1000",
                })
            return {"retCode": 0, "result": {"list": rows}}
        raise AssertionError("unexpected URL " + url)

    monkeypatch.setattr(sv, "API_KEY", "k")
    monkeypatch.setattr(sv, "API_SECRET", "s")
    monkeypatch.setattr(sv, "urlopen_json", fake)
    sv._LEVERAGE_CACHE.update(ts=0.0, data={}, errors={})
    sv._TICKERS_CACHE.update(ts=0.0, body=None)

    levers, errors = sv.fetch_leverages(force=True)
    assert levers == {s: 10.0 for s in sv._LEVERAGE_SYMBOLS}
    assert errors == {}

    tickers = sv.build_tickers()
    assert len(tickers["items"]) == 4
    btc = next(x for x in tickers["items"] if x["instId"] == "BTCUSDT")
    assert btc["last"] == 50000.0
    assert btc["changePct"] == pytest.approx(1.23)


def test_token_auth_and_read_only_methods(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sv, "API_KEY", "k")
    monkeypatch.setattr(sv, "API_SECRET", "s")
    monkeypatch.setattr(sv, "TOKEN", "secret-token")
    monkeypatch.setattr(sv, "DEMO", True)
    monkeypatch.setattr(sv, "BASE_URL", "https://api-demo.bybit.com")
    monkeypatch.setattr(sv, "urlopen_json", _fake_urlopen_factory(calls))
    sv._STATUS_CACHE.update(ts=0.0, body=None, status=200)
    server, port = _start_server()
    try:
        code, health = _get(port, "/health")
        assert code == 200 and health["environment"] == "DEMO"

        with pytest.raises(urllib.error.HTTPError) as exc:
            _get(port, "/status")
        assert exc.value.code == 401

        code, status = _get(port, "/status", headers={"Authorization": "Bearer secret-token"})
        assert code == 200 and status["account"]["mode"] == "demo"

        req = urllib.request.Request(f"http://127.0.0.1:{port}/status", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc2:
            urllib.request.urlopen(req, timeout=5)
        assert exc2.value.code == 405
    finally:
        server.shutdown()
        server.server_close()
