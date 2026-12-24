"""Clean-v1 contract tests: pack windows, 3-symbol universe, fail-closed benchmark."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AR = ROOT / "autoresearch"
for p in (str(ROOT), str(ROOT / "bybit_lab"), str(AR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import windows  # noqa: E402
from smc import params, specs  # noqa: E402
from smc.params import baseline_params  # noqa: E402

D = date(2026, 12, 24)
# T = D 10:30 local (02:30 UTC), latest fully closed 15m bar.
T_CLOSE_MS = 1798079400000  # 2026-12-24T02:30:00Z


def _day_ms(offset: int) -> int:
    return windows.local_day_start_ms(D, offset)


# --- universe ---------------------------------------------------------------


def test_three_symbol_universe_only():
    removed = "SOL" + "USDT"
    assert specs.SYMBOLS == ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
    assert set(specs.INSTRUMENT_SPECS) == {"BTCUSDT", "ETHUSDT", "BNBUSDT"}
    assert removed not in specs.INSTRUMENT_SPECS
    p = baseline_params()
    assert set(p.min_score) == {"BTCUSDT", "ETHUSDT", "BNBUSDT"}
    assert p.max_concurrent_positions == 3


def test_risk_overlay_and_port_strategy_caps():
    from risk_overlay import RiskConfig
    cfg = RiskConfig()
    assert cfg.max_positions == 3
    assert cfg.max_aggregate_open_risk_pct == 3.0
    assert cfg.risk_per_trade_pct == 1.0
    import port_strategy
    removed = "SOL" + "USDT"
    assert port_strategy.MIN_SCORE == {"BTCUSDT": 60.0, "ETHUSDT": 60.0, "BNBUSDT": 60.0}
    assert all(w[0] != removed for w in port_strategy.DEFAULT_WINDOWS)


# --- pack time windows ------------------------------------------------------


def test_pack_window_boundaries_and_weights():
    pack = windows.pack_windows(T_CLOSE_MS, D)
    ws = pack["windows"]
    assert pack["cycle_date_local"] == "2026-12-24"
    assert ws["W_m1"]["start_ms"] == _day_ms(-62)
    assert ws["W_m1"]["end_ms"] == _day_ms(-32)
    assert ws["W_m2"]["start_ms"] == _day_ms(-122)
    assert ws["W_m2"]["end_ms"] == _day_ms(-62)
    assert ws["W_1y"]["start_ms"] == _day_ms(-487)
    assert ws["W_1y"]["end_ms"] == _day_ms(-122)
    assert ws["W_2y"]["start_ms"] == _day_ms(-1217)
    assert ws["W_2y"]["end_ms"] == _day_ms(-487)
    assert ws["W_25y"]["start_ms"] == _day_ms(-1882)
    assert ws["W_25y"]["end_ms"] == _day_ms(-1217)
    assert ws["VALIDATION"]["start_ms"] == _day_ms(-32)
    assert ws["VALIDATION"]["end_ms"] == _day_ms(-3)
    assert ws["HOLDOUT"]["start_ms"] == _day_ms(-2)
    assert ws["HOLDOUT"]["end_ms"] == T_CLOSE_MS
    assert {n: ws[n]["weight"] for n in ("W_m1", "W_m2", "W_1y", "W_2y", "W_25y")} == {
        "W_m1": 1.00, "W_m2": 0.50, "W_1y": 0.10, "W_2y": 0.05, "W_25y": 0.02}
    assert ws["VALIDATION"]["weight"] == 0.0
    assert ws["HOLDOUT"]["weight"] == 0.0


def test_holdout_is_the_last_two_local_days_and_never_trains():
    pack = windows.pack_windows(T_CLOSE_MS, D)
    hold = pack["windows"]["HOLDOUT"]
    assert hold["start_ms"] == _day_ms(-2)
    assert hold["end_ms"] == T_CLOSE_MS
    heavy = windows.weighted_window_list(pack)
    # no training window overlaps validation or holdout; windows are contiguous/ordered
    assert [w[0] for w in heavy] == ["W_25y", "W_2y", "W_1y", "W_m2", "W_m1"]
    for i in range(len(heavy) - 1):
        assert heavy[i][2] == heavy[i + 1][1]
    assert heavy[-1][2] == _day_ms(-32) == pack["windows"]["VALIDATION"]["start_ms"]
    assert pack["windows"]["VALIDATION"]["end_ms"] < hold["start_ms"]


def test_pack_windows_rejects_close_after_cutoff():
    after_cutoff = windows.cutoff_ms(D) + windows.BAR_MS
    with pytest.raises(ValueError):
        windows.pack_windows(after_cutoff, D)


def test_port_strategy_weight_is_zero_outside_weighted_windows():
    import port_strategy
    pack = port_strategy.configure_pack_windows(T_CLOSE_MS, D)
    ws = pack["windows"]
    assert port_strategy._window_weight(ws["W_m1"]["start_ms"]) == 1.00
    assert port_strategy._window_weight(ws["W_m1"]["end_ms"] - 1) == 1.00
    assert port_strategy._window_weight(ws["W_m1"]["end_ms"]) == 0.0
    assert port_strategy._window_weight(ws["VALIDATION"]["start_ms"]) == 0.0
    assert port_strategy._window_weight(ws["VALIDATION"]["end_ms"] - 1) == 0.0
    assert port_strategy._window_weight(ws["HOLDOUT"]["start_ms"]) == 0.0
    assert port_strategy._window_weight(ws["HOLDOUT"]["end_ms"] - 1) == 0.0
    assert port_strategy.WINDOW_MAX == ws["VALIDATION"]["end_ms"]
    port_strategy.configure_windows()  # restore anchor defaults


def test_sealed12m_uses_pack_weights_and_sealed_holdout():
    import realism
    w = realism.sealed12m_windows(T_CLOSE_MS)
    ws = w["windows"]
    assert ws["HOLDOUT"]["start_ms"] == w["C_holdout_start_ms"]
    assert ws["HOLDOUT"]["end_ms"] == ws["RELEASE"]["start_ms"]
    assert ws["RELEASE"]["end_ms"] == T_CLOSE_MS
    for name, weight in windows.STAGE_WEIGHTS:
        assert ws[name]["weight"] == pytest.approx(weight)


# --- fail-closed benchmark ---------------------------------------------------


def test_benchmark_missing_file_is_invalid(tmp_path):
    import bench_recent
    out = bench_recent.benchmark_metrics(tmp_path / "nope.json")
    assert out["status"] == "INVALID_BENCHMARK"
    assert out["reason"] == "missing_file"
    assert out["trades"] is None


def test_benchmark_zero_trades_is_invalid(tmp_path):
    import bench_recent
    p = tmp_path / "champ.json"
    p.write_text('{"overall_oos": {"trades": 0, "net_pnl": 0.0, "turnover_return_pct": 0.0}}',
                 encoding="utf-8")
    out = bench_recent.benchmark_metrics(p)
    assert out["status"] == "INVALID_BENCHMARK"
    assert out["reason"] == "no_trades_or_missing_fields"


def test_benchmark_unreadable_json_is_invalid(tmp_path):
    import bench_recent
    p = tmp_path / "champ.json"
    p.write_text("{not json", encoding="utf-8")
    out = bench_recent.benchmark_metrics(p)
    assert out["status"] == "INVALID_BENCHMARK"
    assert out["reason"].startswith("unreadable")


def test_benchmark_valid_and_compare_never_defaults_zero(tmp_path, monkeypatch):
    import bench_recent
    p = tmp_path / "champ.json"
    p.write_text('{"overall_oos": {"trades": 30, "net_pnl": -10.0, "turnover_return_pct": 0.05}}',
                 encoding="utf-8")
    out = bench_recent.benchmark_metrics(p)
    assert out["status"] == "OK" and out["trades"] == 30
    assert out["turnover_return_pct"] == pytest.approx(0.05)

    monkeypatch.setattr(bench_recent, "CHAMPION_SUMMARY_JSON", tmp_path / "missing.json")
    cmp_missing = bench_recent.compare_to_benchmark(
        {"turnover_return_pct": 1.0, "net_pnl": 100.0})
    assert cmp_missing["benchmark_valid"] is False
    assert cmp_missing["beats_champion"] is None

    monkeypatch.setattr(bench_recent, "CHAMPION_SUMMARY_JSON", p)
    cmp_ok = bench_recent.compare_to_benchmark(
        {"turnover_return_pct": 0.10, "net_pnl": 100.0})
    assert cmp_ok["benchmark_valid"] is True
    assert cmp_ok["beats_champion"] is True
