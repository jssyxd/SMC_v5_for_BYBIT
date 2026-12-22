import json
import time

from deploy import monitor


def test_restart_limiter_min_interval_and_hourly_cap():
    lim = monitor.RestartLimiter(max_per_hour=2, min_interval=120.0)
    t0 = 1_700_000_000.0
    ok, _ = lim.allow("svc", now=t0)
    assert ok is True
    ok, why = lim.allow("svc", now=t0 + 60)
    assert ok is False and "min_interval" in why
    ok, _ = lim.allow("svc", now=t0 + 121)
    assert ok is True
    ok, why = lim.allow("svc", now=t0 + 400)
    assert ok is False and "max_per_hour" in why
    ok, _ = lim.allow("svc", now=t0 + 3700)
    assert ok is True


def test_log_scanner_finds_only_new_error_lines(tmp_path):
    path = tmp_path / "strategy.log"
    path.write_text("INFO heartbeat\n", encoding="utf-8")
    scanner = monitor.LogScanner(path)
    path.write_text("INFO heartbeat\nERROR ORDER_REJECTED x\nINFO ok\n", encoding="utf-8")
    errors = scanner.scan()
    assert len(errors) == 1 and "ORDER_REJECTED" in errors[0]
    assert scanner.scan() == []


def test_check_runtime_missing_stale_and_blocked(tmp_path):
    info, bugs = monitor.check_runtime(tmp_path)
    assert info["exists"] is False and any(b["kind"] == "runtime_missing" for b in bugs)

    state = {
        "updated_at_ms": int((time.time() - 3600) * 1000),
        "version": "x", "sizing_mode": "usdt_notional_to_base_qty_v1",
        "symbols": {"BTCUSDT": {"blocked_uncertain": True}},
        "positions": {}, "pending": {},
    }
    (tmp_path / "runtime_state.json").write_text(json.dumps(state), encoding="utf-8")
    info, bugs = monitor.check_runtime(tmp_path)
    kinds = {b["kind"] for b in bugs}
    assert info["exists"] is True
    assert "runtime_stale" in kinds and "blocked_uncertain" in kinds
