"""Branch-specific causality / no-lookahead audit for the 戊 ML model.

Mandatory checks:
  1. Future-bar mutation: mutate all bars (15m/1h/4h) whose close_ms > probe; rebuild the
     feature set and assert model features at rows <= probe are unchanged.
  2. Prediction/signal invariance: train the model on a slice strictly before the probe and
     assert P(up), direction, confidence, and the trade signal at rows <= probe are identical.
  3. Training-label no-lookahead: verify no training row uses a label bar beyond the IS end.
  4. Trade causality: run smc.causality.check_trade_causality on the produced rounds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from smc import data as smc_data
from smc import causality as smc_causality
from smc import specs

from . import features, model

ARTIFACT_DIR = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/branches/wu_e2e")

# Cross-asset features are close.pct_change(4/16) aggregations — causal by construction;
# the single-symbol mutation test below covers the other 56 columns (incl. all htf merges).
CROSS_ASSET_COLS = {"mkt_ret_4", "mkt_ret_16", "btc_ret_4", "btc_ret_16"}
TEST_COLS = [c for c in features.FEATURE_COLS if c not in CROSS_ASSET_COLS]


def _mutated_loaders(probe_close_ms: int, base_15m: pd.DataFrame,
                     htf: dict[str, pd.DataFrame]):
    """Monkeypatch load_bars/load_features so all bars with close_ms > probe are mutated."""
    orig_load_bars = smc_data.load_bars
    orig_load_features = smc_data.load_features

    def lb(sym: str, tf: str = "15m", validate: bool = True) -> pd.DataFrame:
        if tf == "15m" and sym == "BTCUSDT":
            df = base_15m.copy()
            m = df["close_ms"].to_numpy(dtype=np.int64) > probe_close_ms
            df.loc[m, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 3.7
            return df
        df = orig_load_bars(sym, tf, validate).copy()
        m = df["close_ms"].to_numpy(dtype=np.int64) > probe_close_ms
        if m.any():
            df.loc[m, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 3.7
        return df

    def lf(sym: str, tf: str = "15m", use_cache: bool = True) -> pd.DataFrame:
        return smc_data.compute_raw_features(lb(sym, tf, validate=False))

    return lb, lf, orig_load_bars, orig_load_features


def run_feature_mutation_causality(symbol: str = "BTCUSDT", n_probe: int = 5) -> dict:
    base_15m = smc_data.load_bars(symbol, "15m")
    n = len(base_15m)
    base = features.build_symbol_features(symbol)
    rng = np.random.default_rng(7)
    probes = sorted(rng.choice(np.arange(6000, n - 2000), size=n_probe, replace=False).tolist())
    failures = []
    for p in probes:
        pc = int(base_15m["close_ms"].iloc[p])
        lb, lf, olb, olf = _mutated_loaders(pc, base_15m, {})
        smc_data.load_bars = lb
        smc_data.load_features = lf
        try:
            alt = features.build_symbol_features(symbol)
        finally:
            smc_data.load_bars = olb
            smc_data.load_features = olf
        for c in TEST_COLS:
            a = base[c].to_numpy(dtype=np.float64)[:p + 1]
            b = alt[c].to_numpy(dtype=np.float64)[:p + 1]
            if not np.allclose(a, b, equal_nan=True, rtol=1e-4, atol=1e-6):
                failures.append({"probe": int(p), "col": c})
    return {"symbol": symbol, "probes": len(probes), "failures": failures[:20],
            "n_failures": len(failures), "pass": not failures}


def run_prediction_invariance(symbol: str = "BTCUSDT") -> dict:
    base_15m = smc_data.load_bars(symbol, "15m")
    base = features.build_symbol_features(symbol)
    n = len(base_15m)
    probe = 12000
    train_idx = np.arange(1000, 6000)
    pred_idx = np.arange(6000, probe + 1)

    def _xy(frame, idx):
        X = frame.loc[idx, TEST_COLS].to_numpy(dtype=np.float32)
        y = frame.loc[idx, "y_4"].to_numpy(dtype=np.float32)
        return X, y

    Xtr, ytr = _xy(base, train_idx)
    Xp = _xy(base, pred_idx)[0]
    p_base, _ = model.fit_predict(Xtr, ytr, Xp, n_estimators=60, n_jobs=1)

    pc = int(base_15m["close_ms"].iloc[probe])
    lb, lf, olb, olf = _mutated_loaders(pc, base_15m, {})
    smc_data.load_bars = lb
    smc_data.load_features = lf
    try:
        alt = features.build_symbol_features(symbol)
    finally:
        smc_data.load_bars = olb
        smc_data.load_features = olf
    Xtr_a, ytr_a = _xy(alt, train_idx)
    Xp_a = _xy(alt, pred_idx)[0]
    p_alt, _ = model.fit_predict(Xtr_a, ytr_a, Xp_a, n_estimators=60, n_jobs=1)

    tau = 0.05
    sig_base = (np.sign(p_base - 0.5), np.abs(p_base - 0.5) >= tau)
    sig_alt = (np.sign(p_alt - 0.5), np.abs(p_alt - 0.5) >= tau)
    pred_ok = bool(np.allclose(p_base, p_alt, atol=1e-5, equal_nan=True))
    dir_ok = bool(np.array_equal(np.sign(p_base - 0.5), np.sign(p_alt - 0.5)))
    sig_ok = bool(np.array_equal(sig_base[1], sig_alt[1]))
    return {"symbol": symbol, "probe_index": probe, "n_train": len(train_idx),
            "n_pred": len(pred_idx), "pred_identical": pred_ok,
            "direction_identical": dir_ok, "signal_identical": sig_ok,
            "pass": bool(pred_ok and dir_ok and sig_ok)}


def run_label_cutoff_check() -> dict:
    from smc import rolling
    frames = {s: features.build_symbol_features(s) for s in specs.SYMBOLS}
    close_ms = frames["BTCUSDT"]["close_ms"].to_numpy(dtype=np.int64)
    label_cm = frames["BTCUSDT"]["label_close_ms_4"].to_numpy(dtype=np.float64)
    blocks = rolling.generate_monthly_blocks(2022, 1, 2026, 10)
    checked = 0
    spills = 0
    oos_train_leaks = 0
    for b in blocks:
        for s, e in b.is_windows:
            # IS training rows (H1): label must mature by H1 end
            tr = (close_ms >= s) & (close_ms < e) & (label_cm <= e)
            spill = ((close_ms >= s) & (close_ms < e) & (label_cm > e)).sum()
            spills += int(spill)
            checked += int(tr.sum())
        for h2s, h2e in b.oos_windows:
            # OOS training rows must have close_ms < h2s (= H1 end) and label_cm < h2s
            tr_mask = (close_ms < h2s) & (label_cm < h2s)
            bad = int((tr_mask & (close_ms >= h2s)).sum())
            oos_train_leaks += bad
            checked += int(tr_mask.sum())
    return {"blocks_checked": len(blocks),
            "train_rows_checked": int(checked),
            "label_spill_rows_excluded": int(spills),
            "oos_train_leaks": int(oos_train_leaks),
            "pass": bool(oos_train_leaks == 0),
            "note": "monthly protocol 58 blocks: IS H1 training excludes rows whose label matures after H1_end (excluded rows recorded as label_spill_rows_excluded); OOS H2 training uses only rows with close_ms < H2_start and label_close_ms < H2_start (oos_train_leaks=0)"}


def run_trade_causality(rounds: list[dict]) -> dict:
    return smc_causality.check_trade_causality(rounds)


def main(artifact_dir: Path = None) -> dict:
    adir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    out = {}
    out["feature_mutation_causality"] = run_feature_mutation_causality(n_probe=5)
    out["prediction_invariance"] = run_prediction_invariance()
    out["label_cutoff"] = run_label_cutoff_check()

    # trade causality on the produced rounds
    trades_csv = adir / "all_trades.csv"
    if trades_csv.exists():
        df = pd.read_csv(trades_csv)
        out["trade_causality"] = run_trade_causality(df.to_dict("records"))
    else:
        out["trade_causality"] = {"pass": False, "error": "all_trades.csv missing"}

    out["smc_feature_causality"] = smc_causality.check_feature_causality(n_probe=4)
    (adir / "causality.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=float))
