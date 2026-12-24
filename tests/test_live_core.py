import json

from nautilus_trader.common.component import TestClock
from nautilus_trader.common.factories import OrderFactory
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId, StrategyId, TraderId
from nautilus_trader.model.objects import Quantity

from live.bybit_smc_v5_live import (
    SMCBybitLiveStrategy,
    make_strategy_config,
    nautilus_instrument_id,
    parse_closed_klines,
    submit_tp2_market_order,
)
from live.smc_core import (
    BAR_MS,
    SIZING_MODE,
    advance_pending_bars,
    calc_entry_price,
    calc_sizing,
    is_new_closed_bar,
    split_exit_qty,
    tp2_reached,
)
from smc import specs
from smc.params import baseline_params


def test_tp2_order_path_is_market_reduce_only_not_limit():
    clock = TestClock()
    factory = OrderFactory(TraderId("SMC-V5-001"), StrategyId("SMC-V5-001-001"), clock)
    iid = InstrumentId.from_str("BTCUSDT-LINEAR.BYBIT")
    qty = Quantity.from_str("0.010")
    cid = ClientOrderId("SMC5-BTCUSDT-T2M-test-01")

    long_order = submit_tp2_market_order(factory, iid, 1, qty, client_order_id=cid)
    assert long_order.order_type == OrderType.MARKET
    assert long_order.is_reduce_only
    assert long_order.side == OrderSide.SELL
    assert list(long_order.tags) == ["TP2_MARKET"]

    short_order = submit_tp2_market_order(factory, iid, -1, qty)
    assert short_order.order_type == OrderType.MARKET
    assert short_order.is_reduce_only
    assert short_order.side == OrderSide.BUY

    # Also prove the strategy path calls the MARKET helper and never order_factory.limit.
    calls = []

    class FakeOrder:
        pass

    class RecordingFactory:
        def market(self, **kwargs):
            calls.append(("market", kwargs))
            return FakeOrder()

        def limit(self, **kwargs):
            calls.append(("limit", kwargs))
            return FakeOrder()

    class FakeStrategy:
        order_factory = RecordingFactory()
        sym_states = {"BTCUSDT": {
            "symbol": "BTCUSDT",
            "instrument_id": iid,
            "spec": dict(specs.INSTRUMENT_SPECS["BTCUSDT"]),
            "pos": {
                "direction": 1, "qty_remaining": 0.01, "qty_tp2": 0.01,
                "tp2": 51000.0, "tp2_submitted": False, "tp2_order_id": None,
                "closed": False,
            },
        }}
        iid_by_sym = {"BTCUSDT": iid}
        order_roles = {}
        counters = {"tp2_market_submitted": 0}
        flog = type("L", (), {"info": staticmethod(lambda *a, **k: None),
                              "error": staticmethod(lambda *a, **k: None)})()
        submitted = []

        def _new_order_id(self, sym, role):
            return ClientOrderId(f"SMC5-{sym}-T2M-test-02")

        def _qty_obj(self, qty, spec):
            return Quantity.from_str(f"{qty:.{spec['size_precision']}f}")

        def submit_order(self, order):
            self.submitted.append(order)

    fake = FakeStrategy()
    SMCBybitLiveStrategy._submit_tp2_market(fake, "BTCUSDT", 0.01)
    assert [c[0] for c in calls] == ["market"]
    assert calls[0][1]["reduce_only"] is True
    assert len(fake.submitted) == 1
    assert fake.sym_states["BTCUSDT"]["pos"]["tp2_submitted"] is True


def test_sizing_usdt_base_qty_floors_to_qty_step_and_min_qty():
    p = baseline_params(tp2_fill_mode="market")
    btc = specs.INSTRUMENT_SPECS["BTCUSDT"]

    # risk_budget = 1000 * 1% = 10 USDT; sl_dist = max(500*1.5, 50000*0.5%) = 750
    # risk_qty = 10 / 750 = 0.013333...; margin_qty = 1000*0.9*3/50000 = 0.054
    # floor to BTC qtyStep 0.001 -> 0.013 base BTC
    sz = calc_sizing(1000.0, 50000.0, 500.0, p, btc)
    assert sz["ok"] is True
    assert sz["sizing_mode"] == SIZING_MODE == "usdt_notional_to_base_qty_v1"
    assert sz["qty"] == 0.013
    assert sz["qty"] % btc["size_increment"] == 0 or abs(sz["qty"] - round(sz["qty"] / btc["size_increment"]) * btc["size_increment"]) < 1e-9
    assert sz["qty"] >= btc["min_qty"]
    assert sz["qty"] * 50000.0 >= btc["min_notional"]
    assert abs((sz["qty_tp1"] + sz["qty_tp2"]) - sz["qty"]) < 1e-12
    assert sz["qty_tp1"] == 0.003  # 30% of 0.013 floored to step
    assert sz["qty_tp2"] == 0.010

    # Below minQty must skip, never max(1, contracts)
    tiny = calc_sizing(10.0, 50000.0, 500.0, p, btc)
    assert tiny["ok"] is False
    assert tiny["reason"] == "below_min_qty"
    assert tiny["qty"] == 0.0

    # Fractional base-asset quantity on BNB: 100 USDT, close=100, atr=0.5
    # sl_dist=0.75, risk_qty=1.333, floor qtyStep 0.01 -> 1.33 BNB (not an integer contract count)
    bnb = specs.INSTRUMENT_SPECS["BNBUSDT"]
    bnb_sz = calc_sizing(100.0, 100.0, 0.5, p, bnb)
    assert bnb_sz["ok"] is True
    assert bnb_sz["qty"] == 1.33
    assert abs(bnb_sz["qty"] - round(bnb_sz["qty"] / bnb["size_increment"]) * bnb["size_increment"]) < 1e-9

    # minNotional enforcement
    custom = dict(btc)
    custom["min_notional"] = 1000.0
    notional_skip = calc_sizing(1000.0, 50000.0, 500.0, p, custom)
    assert notional_skip["ok"] is False
    assert notional_skip["reason"] == "below_min_notional"

    # Zero balance (mainnet observation state) never sizes
    zero = calc_sizing(0.0, 50000.0, 500.0, p, btc)
    assert zero["ok"] is False
    assert zero["reason"] == "insufficient_free_equity"


def test_sizing_all_symbols_step_aligned_and_risk_bounded():
    p = baseline_params(tp2_fill_mode="market")
    for sym in specs.SYMBOLS:
        spec = specs.INSTRUMENT_SPECS[sym]
        sz = calc_sizing(10000.0, 100.0, 0.5, p, spec)
        if not sz["ok"]:
            continue
        step = spec["size_increment"]
        assert abs(sz["qty"] - round(sz["qty"] / step) * step) < 1e-7
        assert sz["qty_tp1"] >= 0 and sz["qty_tp2"] >= 0
        assert abs((sz["qty_tp1"] + sz["qty_tp2"]) - sz["qty"]) < 1e-7
        # Risk budget bound: qty * sl_dist <= risk_budget + one step rounding
        assert sz["qty"] * sz["sl_dist"] <= sz["risk_budget"] + step * sz["sl_dist"] + 1e-9


def test_no_same_bar_entry_and_pending_expiry():
    t = 1_700_000_000_000
    assert is_new_closed_bar(None, t) is True
    assert is_new_closed_bar(t, t) is False  # duplicate/same bar ignored
    assert is_new_closed_bar(t, t + BAR_MS) is True

    pending = {"order_id": "x", "signal_ts_ms": t, "bars": 0, "direction": 1}
    # Same timestamp as the signal bar must not advance or expire the pending entry.
    same, expired = advance_pending_bars(pending, t, 3)
    assert same is pending and expired is False and pending["bars"] == 0
    # Subsequent closed bars count 1, 2, 3; expiry occurs at the end of bar +3.
    _, expired = advance_pending_bars(pending, t + BAR_MS, 3)
    assert expired is False and pending["bars"] == 1
    _, expired = advance_pending_bars(pending, t + 2 * BAR_MS, 3)
    assert expired is False and pending["bars"] == 2
    _, expired = advance_pending_bars(pending, t + 3 * BAR_MS, 3)
    assert expired is True and pending["bars"] == 3

    # Entry is a passive limit offset away from the signal close (never marketable).
    p = baseline_params(tp2_fill_mode="market")
    spec = specs.INSTRUMENT_SPECS["BTCUSDT"]
    long_px = calc_entry_price(50000.0, 1, 100.0, p, spec)
    short_px = calc_entry_price(50000.0, -1, 100.0, p, spec)
    assert long_px < 50000.0 and long_px == 49980.0
    assert short_px > 50000.0 and short_px == 50020.0
    assert tp2_reached(1, 50000.0, 50000.0) is True
    assert tp2_reached(-1, 49999.9, 50000.0) is True
    assert tp2_reached(1, 49999.9, 50000.0) is False


def test_parse_closed_klines_closed_only_sorted_deduped():
    now = 1_700_000_000_000
    rows = [
        [str(now - 1000), "1", "2", "0.5", "1.5", "10"],          # forming (not closed)
        [str(now - BAR_MS - 1000), "1", "2", "0.5", "1.6", "11"],  # closed
        [str(now - BAR_MS - 1000), "9", "9", "9", "9", "9"],       # duplicate
        [str(now - 2 * BAR_MS - 1000), "1", "2", "0.5", "1.4", "12"],  # older closed
    ]
    bars = parse_closed_klines(rows, now_ms=now, limit=300)
    assert len(bars) == 2
    assert bars[0]["start_ms"] < bars[1]["start_ms"]
    assert [b["close"] for b in bars] == [1.4, 1.6]
    # ts_ms is the bar close timestamp matching live bar ts_event
    assert bars[-1]["ts_ms"] == bars[-1]["start_ms"] + BAR_MS


def test_runtime_state_json_atomic_shape_and_params(tmp_path):
    cfg = make_strategy_config(tmp_path, False, "https://api.bybit.com", False)
    st = SMCBybitLiveStrategy(cfg)
    bars = []
    base = 1_700_000_000_000
    for i in range(300):
        start = base + i * BAR_MS
        px = 50000.0 + i
        bars.append({
            "ts_ms": start + BAR_MS, "start_ms": start,
            "open": px, "high": px + 10, "low": px - 10, "close": px + 1, "volume": 100.0,
        })
    st.seed_warmup({"BTCUSDT": bars})
    st._write_state()

    path = tmp_path / "runtime_state.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("version", "params", "positions", "pending", "counters",
                "last_bar_ts", "sizing_mode", "account_mode"):
        assert key in data
    assert data["sizing_mode"] == "usdt_notional_to_base_qty_v1"
    assert data["tp2_execution_mode"] == "MARKET_REDUCE_ONLY"
    assert data["account_mode"] == "mainnet"
    assert data["last_bar_ts"] == bars[-1]["ts_ms"]
    p = data["params"]
    assert p["tp1_r"] == 1.5 and p["tp2_r"] == 2.0 and p["tp1_fraction"] == 0.30
    assert p["sl_atr_mult"] == 1.5 and p["sl_floor_pct"] == 0.005
    assert p["risk_pct"] == 0.01 and p["max_pending_bars"] == 3
    assert p["cooldown_bars"] == 48 and p["max_concurrent_positions"] == 3
    assert p["entry_offset_atr"] == 0.20
    assert p["tp2_fill_mode"] == "market"
    assert data["symbols"]["BTCUSDT"]["ready"] is True
    assert data["symbols"]["BTCUSDT"]["bars_seen"] == 300
    # no leftover temp file from atomic replace
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
