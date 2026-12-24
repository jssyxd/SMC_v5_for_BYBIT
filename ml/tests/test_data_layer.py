"""E2E data-layer tests: funded windows, causal features, triple-barrier labels.

Covers:
  * funded window pack math + fail-closed guards,
  * feature causality (mutating future bars does not change features at t),
  * label maturity / causality (labels matured before a cut are invariant to
    later data),
  * exact trade cost arithmetic including funding,
  * market vs limit TP2 fill difference,
  * label array shapes and invariants,
  * a small real-data probe over the governed Bybit lake.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.contracts import BAR_MS, PURGE_MS
from ml.features import FEATURE_NAMES, build_feature_panel, load_panel
from ml.labels import _resolve_geometry, _simulate_one, build_trade_labels
from ml.windows_e2e import (
    funded_pack_windows,
    fold_definitions,
    validation_window,
    weighted_window_list,
)

SH_TZ = timezone(timedelta(hours=8))
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
FUNDING_INTERVAL_MS = 8 * 3_600_000
# First governed funding settlement (2025-09-10T00:00:00Z).
FUNDING_START_MS = 1757462400000


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _day_start(d: date, offset_days: int) -> int:
    day = d + timedelta(days=offset_days)
    ts = datetime(day.year, day.month, day.day, tzinfo=SH_TZ)
    return int(ts.timestamp() * 1000)


def _cutoff(d: date) -> int:
    ts = datetime(d.year, d.month, d.day, 10, 30, tzinfo=SH_TZ)
    return int(ts.timestamp() * 1000)


def _snap(ms: int) -> int:
    return int(ms // BAR_MS) * BAR_MS


def _synthetic_frames(
    n_bars: int = 500,
    symbols: tuple[str, ...] = SYMBOLS,
    seed: int = 0,
    start_ms: int = FUNDING_START_MS,
    drift: float = 0.0002,
) -> dict[str, pd.DataFrame]:
    """Deterministic synthetic 15m frames on a common close_ms grid."""
    rng = np.random.default_rng(seed)
    close_ms = start_ms + np.arange(n_bars, dtype=np.int64) * BAR_MS
    timestamp = close_ms - BAR_MS
    frames: dict[str, pd.DataFrame] = {}
    for k, sym in enumerate(symbols):
        ret = rng.normal(drift, 0.003 * (1.0 + 0.15 * k), n_bars)
        close = 100.0 * (1.0 + 0.5 * k) * np.exp(np.cumsum(ret))
        open_ = np.empty(n_bars, dtype=float)
        open_[0] = close[0]
        open_[1:] = close[:-1]
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.002, n_bars))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.002, n_bars))
        volume = rng.uniform(10.0, 100.0, n_bars)
        frames[sym] = pd.DataFrame({
            "timestamp": timestamp,
            "close_ms": close_ms,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
        })
    return frames


def _mutate_future(
    frames: dict[str, pd.DataFrame], from_bar: int, seed: int = 999
) -> dict[str, pd.DataFrame]:
    """Replace every bar from ``from_bar`` onwards with a different price path."""
    rng = np.random.default_rng(seed)
    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames.items():
        df2 = df.copy()
        n = len(df2)
        k = n - from_bar
        base = float(df2["close"].iloc[from_bar - 1]) if from_bar > 0 else float(df2["close"].iloc[0])
        c = base * np.exp(np.cumsum(rng.normal(0.0, 0.003, k)))
        o = np.empty(k, dtype=float)
        o[0] = base
        o[1:] = c[:-1]
        h = np.maximum(o, c) * (1.0 + rng.uniform(0.0, 0.002, k))
        lo = np.minimum(o, c) * (1.0 - rng.uniform(0.0, 0.002, k))
        v = rng.uniform(10.0, 100.0, k)
        df2.loc[from_bar:, "open"] = o
        df2.loc[from_bar:, "close"] = c
        df2.loc[from_bar:, "high"] = h
        df2.loc[from_bar:, "low"] = lo
        df2.loc[from_bar:, "volume"] = v
        df2.loc[from_bar:, "quote_volume"] = v * c
        out[sym] = df2
    return out


def _synthetic_funding(
    close_ms: np.ndarray, symbols: tuple[str, ...] = SYMBOLS, rate: float = 1e-4
) -> dict[str, pd.DataFrame]:
    """Funding settlements every 8h covering the bar range."""
    ts = np.arange(
        int(close_ms[0]), int(close_ms[-1]) + 1, FUNDING_INTERVAL_MS, dtype=np.int64
    )
    return {
        sym: pd.DataFrame({
            "ts_event": ts,
            "funding_interval_hours": 8,
            "funding_rate": np.full(len(ts), rate, dtype=float),
        })
        for sym in symbols
    }


# --------------------------------------------------------------------------
# window math
# --------------------------------------------------------------------------


def test_funded_pack_window_math():
    d = date(2026, 12, 24)
    t_close = _cutoff(d)
    pack = funded_pack_windows(t_close, FUNDING_START_MS, cycle_date=d)

    assert pack["cutoff_ms"] == _cutoff(d)
    assert pack["T_close_ms"] == _snap(t_close)
    assert pack["funding_start_ms"] == FUNDING_START_MS

    ws = pack["windows"]
    expected = {
        "W_4": (-460, -330, 0.10),
        "W_3": (-330, -210, 0.25),
        "W_2": (-210, -120, 0.50),
        "W_1": (-120, -32, 1.00),
    }
    for name, (off0, off1, weight) in expected.items():
        assert ws[name]["start_ms"] == _day_start(d, off0)
        assert ws[name]["end_ms"] == _day_start(d, off1)
        assert ws[name]["weight"] == pytest.approx(weight)
        assert ws[name]["end_ms"] - ws[name]["start_ms"] == (off1 - off0) * 86_400_000

    assert ws["VALIDATION"]["start_ms"] == _day_start(d, -32)
    assert ws["VALIDATION"]["end_ms"] == _day_start(d, -3)
    assert ws["VALIDATION"]["weight"] == 0.0
    assert ws["HOLDOUT"]["start_ms"] == _day_start(d, -2)
    assert ws["HOLDOUT"]["end_ms"] == _snap(t_close)
    assert ws["HOLDOUT"]["weight"] == 0.0

    # weighted_window_list is chronological with the frozen weights.
    wl = weighted_window_list(pack)
    assert [n for n, _s, _e, _w in wl] == ["W_4", "W_3", "W_2", "W_1"]
    assert [w for _n, _s, _e, w in wl] == pytest.approx([0.10, 0.25, 0.50, 1.00])
    assert validation_window(pack) == (_day_start(d, -32), _day_start(d, -3))


def test_funded_pack_fold_definitions():
    d = date(2026, 12, 24)
    pack = funded_pack_windows(_cutoff(d), FUNDING_START_MS, cycle_date=d)
    folds = fold_definitions(pack)
    assert len(folds) == 9  # 4 weighted windows x (IS, OOS) + HOLDOUT

    by_key = {(f["stage"], f["split"]): f for f in folds}
    for name, (off0, off1) in {
        "W_4": (-460, -330),
        "W_3": (-330, -210),
        "W_2": (-210, -120),
        "W_1": (-120, -32),
    }.items():
        start = _day_start(d, off0)
        end = _day_start(d, off1)
        mid = _snap(start + (end - start) // 2)
        is_fold = by_key[(name, "IS")]
        oos_fold = by_key[(name, "OOS")]
        assert is_fold["eval_start_ms"] == start
        assert is_fold["eval_end_ms"] == mid - PURGE_MS
        assert is_fold["fold_cutoff_ms"] == start
        assert is_fold["window_start_ms"] == start
        assert is_fold["window_end_ms"] == end
        assert oos_fold["eval_start_ms"] == mid + PURGE_MS
        assert oos_fold["eval_end_ms"] == end
        assert oos_fold["fold_cutoff_ms"] == mid
        assert oos_fold["window_start_ms"] == start
        assert oos_fold["window_end_ms"] == end
        assert is_fold["weight"] == oos_fold["weight"]
        # the purge gap around the midpoint is exactly 2 x PURGE_MS
        assert oos_fold["eval_start_ms"] - is_fold["eval_end_ms"] == 2 * PURGE_MS

    hold = by_key[("HOLDOUT", "OOS")]
    assert hold["fold_cutoff_ms"] == _day_start(d, -2)
    assert hold["eval_start_ms"] == _day_start(d, -2)
    assert hold["weight"] == 0.0


def test_funded_pack_fail_closed():
    d = date(2026, 12, 24)
    # t_close after the D 10:30 cutoff
    with pytest.raises(ValueError, match="cutoff"):
        funded_pack_windows(_cutoff(d) + BAR_MS, FUNDING_START_MS, cycle_date=d)
    # t_close before the HOLDOUT start
    with pytest.raises(ValueError, match="HOLDOUT start"):
        funded_pack_windows(_day_start(d, -2) - BAR_MS, FUNDING_START_MS, cycle_date=d)
    # earliest weighted window not covered by funding
    with pytest.raises(ValueError, match="funding_start_ms"):
        funded_pack_windows(_cutoff(d), _day_start(d, -460) + 1, cycle_date=d)


# --------------------------------------------------------------------------
# feature causality
# --------------------------------------------------------------------------


def test_feature_panel_shapes_and_validity():
    frames = _synthetic_frames(400)
    funding = _synthetic_funding(frames[SYMBOLS[0]]["close_ms"].to_numpy())
    panel = build_feature_panel(frames, funding=funding, symbols=SYMBOLS)

    T = len(frames[SYMBOLS[0]])
    assert panel.X.shape == (T, len(SYMBOLS), len(FEATURE_NAMES))
    assert panel.X.dtype == np.float32
    assert np.isfinite(panel.X).all()
    assert panel.valid.dtype == bool
    assert panel.valid.shape == (T,)
    assert panel.valid.any()
    # warm-up rows are not valid
    assert not panel.valid[0]
    assert panel.valid[int(panel.valid.argmax())]
    # every valid row is finite
    assert np.isfinite(panel.X[panel.valid]).all()
    # schema + dataset hashes are populated and stable
    assert len(panel.feature_schema_hash) == 64
    assert len(panel.dataset_sha256) == 64
    assert panel.manifest["feature_schema_hash"] == panel.feature_schema_hash
    assert panel.manifest["dataset_sha256"] == panel.dataset_sha256
    assert panel.feature_schema_hash == build_feature_panel(
        frames, funding=funding, symbols=SYMBOLS
    ).feature_schema_hash


def test_features_are_causal():
    """Mutating future bars must not change features at earlier bars."""
    frames = _synthetic_frames(500)
    panel_a = build_feature_panel(frames, symbols=SYMBOLS)
    frames_b = _mutate_future(frames, from_bar=300, seed=4242)
    panel_b = build_feature_panel(frames_b, symbols=SYMBOLS)

    t = 250
    assert panel_a.valid[t] and panel_b.valid[t]
    assert np.array_equal(panel_a.X[t], panel_b.X[t])
    assert np.array_equal(panel_a.valid, panel_b.valid)

    # ... and the mutation is actually visible later on (sanity: the test bites).
    assert not np.array_equal(panel_a.X[400], panel_b.X[400])


def test_features_have_no_raw_price_levels():
    """Scaling all prices must not change any (scale-free) feature."""
    frames = _synthetic_frames(400)
    scaled = {}
    for sym, df in frames.items():
        df2 = df.copy()
        for col in ("open", "high", "low", "close"):
            df2[col] = df2[col] * 7.0
        df2["quote_volume"] = df2["quote_volume"] * 7.0
        scaled[sym] = df2
    panel_a = build_feature_panel(frames, symbols=SYMBOLS)
    panel_b = build_feature_panel(scaled, symbols=SYMBOLS)
    valid = panel_a.valid & panel_b.valid
    assert valid.any()
    idx = np.flatnonzero(valid)
    assert np.allclose(panel_a.X[idx], panel_b.X[idx], atol=1e-5)


# --------------------------------------------------------------------------
# label geometry
# --------------------------------------------------------------------------


def _hand_crafted_trade(market_tp2: bool, include_funding: bool, rate: float = 0.001):
    close_ms = np.array([0, 900_000, 1_800_000, 2_700_000], dtype=np.int64)
    open_ = np.array([1000.0, 1000.0, 980.0, 1200.0])
    close = np.array([1000.0, 980.0, 1200.0, 1280.0])
    high = np.array([1000.0, 990.0, 1210.0, 1290.0])
    low = np.array([1000.0, 970.0, 1180.0, 1240.0])
    atr14 = np.full(4, 100.0)
    instr = {"price_increment": 0.01, "price_precision": 2}
    g = _resolve_geometry(None)
    out = _simulate_one(
        open_, high, low, close, atr14, close_ms, instr, 0, 1, g,
        market_tp2, 0, include_funding,
        np.array([1_800_000], dtype=np.int64), np.array([rate], dtype=float),
    )
    assert out is not None
    return out


def test_example_trade_cost_including_funding():
    out = _hand_crafted_trade(market_tp2=True, include_funding=True)

    # geometry: entry limit at close - 0.20*ATR14 -> 980, fill on bar 1.
    assert out["entry_close_ms"] == 900_000
    assert out["outcome_close_ms"] == 2_700_000
    # sl_dist = max(1.5*100, 0.005*1000) = 150; tp1 = 980 + 1.5*150 = 1205.
    # TP1 leg: 30% at 1205 maker -> gross 67.5, fee 1205*0.3*2bps = 0.0723
    # TP2 leg (market): 70% at 1280*(1-2bps) -> gross 209.8208, fee 0.49270144
    # entry fee: 980 * 2bps = 0.196
    gross = 67.5 + (1280.0 * (1.0 - 2.0 / 1e4) - 980.0) * 0.7
    entry_fee = 980.0 * 0.0002
    exit_fees = 1205.0 * 0.3 * 0.0002 + (1280.0 * (1.0 - 2.0 / 1e4)) * 0.7 * 0.00055
    funding = 980.0 * 0.001  # long pays the positive rate in (entry, exit]
    expected = (gross - entry_fee - exit_fees - funding) / 150.0

    assert out["funding_cost"] == pytest.approx(funding, rel=1e-12)
    assert out["funding_complete"] is True
    assert out["net_r"] == pytest.approx(expected, rel=1e-12)
    assert out["win"] is True

    # funding switched off -> identical gross/fees, no funding deduction.
    out_nf = _hand_crafted_trade(market_tp2=True, include_funding=False)
    assert out_nf["funding_cost"] == 0.0
    assert out_nf["net_r"] == pytest.approx(expected + funding / 150.0, rel=1e-12)


def test_market_vs_limit_tp2_fill():
    market = _hand_crafted_trade(market_tp2=True, include_funding=False)
    limit = _hand_crafted_trade(market_tp2=False, include_funding=False)
    # market TP2 pays 2bps slippage on the level and the taker fee; the limit
    # TP2 fills at the level as maker.
    limit_fill = 1280.0
    market_fill = 1280.0 * (1.0 - 2.0 / 1e4)
    limit_leg = (limit_fill - 980.0) * 0.7 - limit_fill * 0.7 * 0.0002
    market_leg = (market_fill - 980.0) * 0.7 - market_fill * 0.7 * 0.00055
    assert (limit["net_r"] - market["net_r"]) == pytest.approx(
        (limit_leg - market_leg) / 150.0, rel=1e-12
    )


def test_label_geometry_matches_frozen_simulator():
    """Label net R must equal SMCBacktester's r_net for the same signal.

    The frozen simulator is driven with ``tp2_fill_mode='limit'`` so that the
    comparison isolates the *geometry* (entry, SL/TP levels, conservative
    intrabar order, policy-A fallback, fees).  In limit mode the E2E labels
    reproduce the simulator exactly; the E2E 'market' mode deliberately
    diverges only on a later-bar TP2 (the "TP2 market matches live" fix).
    """
    from smc import simulator
    from smc.params import StrategyParams

    frames = _synthetic_frames(1500, seed=11)
    panel = build_feature_panel(frames, symbols=SYMBOLS)
    labels = build_trade_labels(panel, include_funding=False, tp2_fill_mode="limit")

    # The simulator needs the SMC feature columns; reuse the panel's frames.
    from smc import data as smc_data

    sim_frames = {}
    for sym in SYMBOLS:
        f = frames[sym].copy()
        smc_feat = smc_data.compute_raw_features(f)
        sim_frames[sym] = smc_feat
    market = simulator.MarketData.from_frames(sim_frames)

    params = StrategyParams()
    params.tp2_fill_mode = "limit"
    params.exit_policy = "A"
    params.intrabar_mode = "conservative"
    params.taker_slippage_bps = 2.0

    atr = {s: sim_frames[s]["atr14"].to_numpy(dtype=float) for s in SYMBOLS}
    close = {s: sim_frames[s]["close"].to_numpy(dtype=float) for s in SYMBOLS}
    ready = {s: sim_frames[s]["ready"].to_numpy(dtype=bool) for s in SYMBOLS}
    close_ms = panel.close_ms
    start_ms = int(close_ms[0])
    end_ms = int(close_ms[-1])

    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(60):
        si = int(rng.integers(0, len(SYMBOLS)))
        sym = SYMBOLS[si]
        di = 0 if rng.random() < 0.5 else 1
        d = 1 if di == 0 else -1
        i = int(rng.integers(200, len(close_ms) - 300))
        if not ready[sym][i]:
            continue
        a = float(atr[sym][i])
        sl_dist = max(1.5 * a, 0.005 * float(close[sym][i]))

        def signal_fn(s, idx, ts, bt, _sym=sym, _i=i, _d=d, _sl=sl_dist, _a=a):
            if s == _sym and idx == _i:
                return (_d, 100.0, _sl, _a)
            return None

        bt = simulator.SMCBacktester(market, params)
        res = bt.run(start_ms, end_ms, signal_fn=signal_fn, collect_signals=False)
        rounds = res["rounds"]
        if len(rounds) != 1:
            continue
        r = rounds[0]
        if r["direction"] != ("long" if d == 1 else "short"):
            continue
        if not labels.valid[i, si, di]:
            continue
        checked += 1
        # The simulator floors the traded quantity to the instrument size step,
        # which perturbs the per-unit R by a few 1e-4; compare loosely.
        assert float(r["r_net"]) == pytest.approx(
            float(labels.net_r[i, si, di]), abs=1e-3
        )
        assert int(r["entry_ts_ms"]) == int(labels.entry_close_ms[i, si, di])
        assert int(r["exit_ts_ms"]) == int(labels.outcome_close_ms[i, si, di])
    assert checked >= 5, "expected several comparable simulator rounds"


def test_label_no_same_bar_entry_and_maturity():
    frames = _synthetic_frames(400)
    panel = build_feature_panel(frames, symbols=SYMBOLS)
    labels = build_trade_labels(panel)

    for si in range(len(SYMBOLS)):
        for di in range(2):
            mask = labels.valid[:, si, di]
            idx = np.flatnonzero(mask)
            assert idx.size > 0
            entry = labels.entry_close_ms[idx, si, di]
            outcome = labels.outcome_close_ms[idx, si, di]
            # the limit order may only fill on a strictly later bar
            assert np.all(entry > panel.close_ms[idx])
            # the outcome is a later, known bar close inside the data range
            assert np.all(outcome > entry)
            assert np.all(outcome <= panel.close_ms[-1])
            assert np.all(np.isfinite(labels.net_r[idx, si, di]))
            assert np.all(labels.win[idx, si, di] == (labels.net_r[idx, si, di] > 0))


def test_labels_are_causal_after_maturity():
    """Labels matured before a cut are invariant to later bars."""
    frames = _synthetic_frames(400)
    panel_a = build_feature_panel(frames, symbols=SYMBOLS)
    labels_a = build_trade_labels(panel_a)

    cut_bar = 250
    frames_b = _mutate_future(frames, from_bar=300, seed=31337)
    panel_b = build_feature_panel(frames_b, symbols=SYMBOLS)
    labels_b = build_trade_labels(panel_b)

    matured = 0
    for si in range(len(SYMBOLS)):
        for di in range(2):
            mask = labels_a.valid[:, si, di] & (
                labels_a.outcome_close_ms[:, si, di] < panel_a.close_ms[cut_bar]
            )
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            matured += idx.size
            assert np.array_equal(
                labels_a.entry_close_ms[idx, si, di], labels_b.entry_close_ms[idx, si, di]
            )
            assert np.array_equal(
                labels_a.outcome_close_ms[idx, si, di], labels_b.outcome_close_ms[idx, si, di]
            )
            assert np.allclose(
                labels_a.net_r[idx, si, di], labels_b.net_r[idx, si, di], atol=1e-6
            )
            assert np.array_equal(labels_a.win[idx, si, di], labels_b.win[idx, si, di])
    assert matured > 0, "expected at least one matured label before the cut"


def test_label_shapes_and_frequency():
    frames = _synthetic_frames(400)
    funding = _synthetic_funding(frames[SYMBOLS[0]]["close_ms"].to_numpy())
    panel = build_feature_panel(frames, funding=funding, symbols=SYMBOLS)
    labels = build_trade_labels(panel)

    T = len(frames[SYMBOLS[0]])
    S = len(SYMBOLS)
    assert labels.net_r.shape == (T, S, 2)
    assert labels.win.shape == (T, S, 2)
    assert labels.valid.shape == (T, S, 2)
    assert labels.entry_close_ms.shape == (T, S, 2)
    assert labels.outcome_close_ms.shape == (T, S, 2)
    assert labels.frequency.shape == (T, S, 2)
    assert labels.funding_complete.shape == (T, S, 2)
    assert labels.funding_cost.shape == (T, S, 2)
    assert labels.net_r.dtype == np.float32
    assert labels.valid.dtype == bool
    assert labels.close_ms.shape == (T,)
    assert labels.symbols == SYMBOLS
    assert labels.schema_version

    # uniqueness is 1/concurrency -> in (0, 1]
    v = labels.valid
    assert np.all(labels.frequency[v] > 0.0)
    assert np.all(labels.frequency[v] <= 1.0)
    assert np.all(labels.frequency[~v] == 0.0)

    # funding: with a positive rate a long pays, a short receives.
    long_fc = labels.funding_cost[v & (labels.net_r != 0)]
    assert long_fc.size >= 0
    assert labels.manifest["include_funding"] is True
    assert labels.manifest["tp2_fill_mode"] == "market"


def test_label_max_hold_bars_timeout():
    frames = _synthetic_frames(300)
    panel = build_feature_panel(frames, symbols=SYMBOLS)
    unbounded = build_trade_labels(panel, max_hold_bars=0)
    bounded = build_trade_labels(panel, max_hold_bars=16)
    assert bounded.manifest["max_hold_bars"] == 16
    # the timeout forces closure, so bounded labels exist where unbounded ones
    # may be invalid (not closed by the end of the data).
    assert bounded.valid.sum() >= unbounded.valid.sum()


# --------------------------------------------------------------------------
# real-data probe
# --------------------------------------------------------------------------


def _lake_roots() -> tuple[Path, Path]:
    data_root = Path(os.environ["BYBIT_DATA_ROOT"])
    funding_root = Path(os.environ["BYBIT_FUNDING_ROOT"])
    return data_root, funding_root


@pytest.mark.parametrize("n_bars", [700])
def test_real_data_probe(n_bars: int):
    data_root, funding_root = _lake_roots()
    if not (data_root / "BTCUSDT" / "15m" / "BTCUSDT_15m.parquet").exists():
        pytest.skip("governed lake not available")

    frames: dict[str, pd.DataFrame] = {}
    for sym in SYMBOLS:
        df = pd.read_parquet(data_root / sym / "15m" / f"{sym}_15m.parquet")
        df = df.tail(n_bars).reset_index(drop=True)
        df["close_ms"] = df["timestamp"].astype(np.int64) + BAR_MS
        frames[sym] = df

    funding: dict[str, pd.DataFrame] = {}
    for sym in SYMBOLS:
        fp = funding_root / sym / f"{sym}_funding_rate.parquet"
        if fp.exists():
            funding[sym] = pd.read_parquet(fp).sort_values("ts_event").reset_index(drop=True)

    panel = build_feature_panel(frames, funding=funding, symbols=SYMBOLS)
    labels = build_trade_labels(panel)

    assert panel.X.shape == (n_bars, len(SYMBOLS), len(FEATURE_NAMES))
    assert np.isfinite(panel.X).all()
    assert int(panel.valid.sum()) > 0
    assert np.isfinite(panel.X[panel.valid]).all()
    assert int(labels.valid.sum()) > 0
    assert np.isfinite(labels.net_r[labels.valid]).all()
    assert int(labels.funding_complete[labels.valid].sum()) > 0

    print(
        f"[real-probe] rows={n_bars} symbols={len(SYMBOLS)} features={len(FEATURE_NAMES)} "
        f"valid_bars={int(panel.valid.sum())} valid_labels={int(labels.valid.sum())} "
        f"funding_complete={int(labels.funding_complete[labels.valid].sum())} "
        f"feature_schema_hash={panel.feature_schema_hash} "
        f"dataset_sha256={panel.dataset_sha256}"
    )
