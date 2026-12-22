#!/usr/bin/env python3
"""Minimal quant-research-stack prototype for bybit_lab (read-only on smc/).

Subcommands
-----------
export-qlib  Convert Bybit 15m OHLCV parquet to Qlib .bin layout (format only).
verify-qlib  Read the exported .bin files back and compare with source parquet.
mc-gate      Block-bootstrap Monte Carlo on an existing trades CSV.
factor-gate  Causal factor screen with label-maturity purge/embargo + net EV LCB.
all          Run everything and write proto_results.json.

Qlib layout (verified against microsoft/qlib scripts/dump_bin.py):
  calendars/15m.txt                       one "YYYY-MM-DD HH:MM:SS" line per bar
  instruments/all.txt                     SYMBOL \t start \t end (tab separated)
  features/<sym>/<field>.15m.bin          float32: [start_index] + values
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smc import data as smc_data  # noqa: E402

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
FIELDS = ["open", "high", "low", "close", "volume", "factor"]
BAR_MS = 15 * 60 * 1000
H = 4
FEE_PER_SIDE = 0.00055 + 0.0002  # taker 5.5 bps + 2 bps adverse slippage assumption
DAY = 86_400_000
SHARED = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/quant_stack")


# --------------------------------------------------------------------------- qlib
def export_qlib(out_dir: Path, start_ms: int | None = None, end_ms: int | None = None) -> dict:
    frames = {s: smc_data.load_bars(s, "15m") for s in SYMBOLS}
    base_ts = frames[SYMBOLS[0]]["timestamp"].to_numpy(dtype=np.int64)
    for s, df in frames.items():
        if not np.array_equal(df["timestamp"].to_numpy(dtype=np.int64), base_ts):
            raise ValueError(f"{s}: 15m timestamp grid mismatch")
    keep = np.ones(len(base_ts), dtype=bool)
    if start_ms is not None:
        keep &= base_ts >= start_ms
    if end_ms is not None:
        keep &= base_ts < end_ms
    ts = base_ts[keep]
    cal = [pd.Timestamp(int(t), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S") for t in ts]
    (out_dir / "calendars").mkdir(parents=True, exist_ok=True)
    (out_dir / "instruments").mkdir(parents=True, exist_ok=True)
    (out_dir / "calendars" / "15m.txt").write_text("\n".join(cal) + "\n", encoding="utf-8")
    inst_lines = []
    for s in SYMBOLS:
        df = frames[s]
        d = df.loc[keep]
        fdir = out_dir / "features" / s.lower()
        fdir.mkdir(parents=True, exist_ok=True)
        for f in FIELDS:
            vals = np.ones(len(d), dtype=np.float32) if f == "factor" else d[f].to_numpy(dtype=np.float32)
            np.hstack([np.float32(0.0), vals]).astype("<f").tofile(fdir / f"{f}.15m.bin")
        inst_lines.append(f"{s.upper()}\t{cal[0]}\t{cal[-1]}")
    (out_dir / "instruments" / "all.txt").write_text("\n".join(inst_lines) + "\n", encoding="utf-8")
    return {"out_dir": str(out_dir), "bars": int(len(ts)), "symbols": SYMBOLS,
            "fields": FIELDS, "calendar_first": cal[0], "calendar_last": cal[-1]}


def verify_qlib(qdir: Path) -> dict:
    from smc import specs
    cal = (qdir / "calendars" / "15m.txt").read_text(encoding="utf-8").splitlines()
    inst = [ln.split("\t") for ln in (qdir / "instruments" / "all.txt").read_text().splitlines()]
    report = {"calendar_bars": len(cal), "instruments": [], "checks": {}}
    ok = True
    for sym, s0, s1 in inst:
        df = smc_data.load_bars(sym, "15m")
        if len(df) != len(cal):
            ok = False
        fdir = qdir / "features" / sym.lower()
        max_diff = 0.0
        for f in FIELDS:
            arr = np.fromfile(fdir / f"{f}.15m.bin", dtype="<f4")
            if arr[0] != 0.0 or len(arr) != len(cal) + 1:
                ok = False
            if f == "factor":
                ref = np.ones(len(cal), dtype=np.float32)
            else:
                ref = df[f].to_numpy(dtype=np.float32)
            max_diff = max(max_diff, float(np.max(np.abs(arr[1:] - ref))))
        report["instruments"].append({"symbol": sym, "start": s0, "end": s1, "max_abs_diff": max_diff})
        if max_diff != 0.0:
            ok = False
    report["checks"]["bin_format_and_values_match_source"] = ok
    report["qlib_runtime_tested"] = False  # pyqlib not installed; format-level verification only
    return report


# --------------------------------------------------------------------------- monte carlo
def _block_array(df: pd.DataFrame, by: str = "month") -> list[np.ndarray]:
    if by == "month":
        key = pd.to_datetime(df["exit_ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
    else:
        key = df.get("block", pd.Series(range(len(df))))
    return [g["net_pnl"].to_numpy(dtype=float) for _, g in df.groupby(key, sort=True)]


def mc_gate(trades_csv: Path, n_boot: int = 2000, seed: int = 7,
            initial_equity: float = 100_000.0, block: str = "month") -> dict:
    df = pd.read_csv(trades_csv)
    blocks = _block_array(df, block)
    if not blocks:
        raise ValueError("no blocks in trades csv")
    rng = np.random.default_rng(seed)
    nb = len(blocks)
    net = df["net_pnl"].to_numpy(dtype=float)
    obs_eq = initial_equity + np.cumsum(net)
    obs_peak = np.maximum.accumulate(np.concatenate([[initial_equity], obs_eq]))
    obs_dd = obs_peak - np.concatenate([[initial_equity], obs_eq])
    obs_max_dd_pct = float((obs_dd / np.maximum(obs_peak, 1e-9)).max())

    totals = np.empty(n_boot)
    mdd_pct = np.empty(n_boot)
    ruin = 0
    eq_floor = 0
    for i in range(n_boot):
        idx = rng.integers(0, nb, size=nb)
        sample = np.concatenate([blocks[j] for j in idx])
        eq = initial_equity + np.cumsum(sample)
        if eq.min() <= 0.0:
            ruin += 1
            eq_floor += 1
        peak = np.maximum.accumulate(np.concatenate([[initial_equity], eq]))
        dd = peak - np.concatenate([[initial_equity], eq])
        mdd_pct[i] = float((dd / np.maximum(peak, 1e-9)).max())
        totals[i] = float(sample.sum())

    # block bootstrap distribution of mean net expectancy per trade
    b_sums = np.array([b.sum() for b in blocks])
    b_counts = np.array([len(b) for b in blocks])
    idx_all = rng.integers(0, nb, size=(n_boot, nb))
    mean_exp = b_sums[idx_all].sum(axis=1) / b_counts[idx_all].sum(axis=1)
    mean_se = float(net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 1 else 0.0
    return {
        "trades": int(len(net)), "blocks": int(nb), "block_size": block,
        "n_boot": int(n_boot), "seed": seed,
        "observed_total_net_pnl": float(net.sum()),
        "observed_net_expectancy": float(net.mean()),
        "observed_max_drawdown_pct": obs_max_dd_pct,
        "mc_total_net_pnl_p05_p50_p95": [float(np.percentile(totals, 5)),
                                         float(np.percentile(totals, 50)),
                                         float(np.percentile(totals, 95))],
        "mc_p_total_net_le_0": float(np.mean(totals <= 0.0)),
        "mc_max_drawdown_pct_p50_p95": [float(np.percentile(mdd_pct, 50)),
                                        float(np.percentile(mdd_pct, 95))],
        "mc_p_drawdown_gt_50pct": float(np.mean(mdd_pct > 0.5)),
        "mc_ruin_prob_equity_le_0_under_fixed_sizing": float(ruin / n_boot),
        "net_expectancy_normal_lcb95": float(net.mean() - 1.96 * mean_se),
        "net_expectancy_bootstrap_lcb95_p05": float(np.percentile(mean_exp, 5)),
        "net_expectancy_bootstrap_lcb95_p025": float(np.percentile(mean_exp, 2.5)),
        "note": ("Additive fixed-size PnL (matches smc.metrics.round_metrics); "
                 "ruin is indicative only because 1%-of-equity sizing would shrink size as equity falls."),
    }


# --------------------------------------------------------------------------- factor gate
def _symbol_frame(sym: str) -> pd.DataFrame:
    df = smc_data.load_bars(sym, "15m")
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    volume = df["volume"].to_numpy(dtype=float)
    s = pd.Series
    c, v = s(close), s(volume)
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    rng = (s(high) - s(low)) / c
    clv = (2 * c - s(high) - s(low)) / (s(high) - s(low)).replace(0, np.nan)
    out = pd.DataFrame({
        "timestamp": df["timestamp"].to_numpy(dtype=np.int64),
        "close_ms": df["close_ms"].to_numpy(dtype=np.int64),
        "close": close,
        "ret1": c.pct_change(),
        "mom4": c.pct_change(4),
        "ema_gap": ema20 / ema50 - 1.0,
        "volz": (v - v.rolling(96).mean()) / v.rolling(96).std().replace(0, np.nan),
        "range": rng,
        "clv": clv,
        "fwd1": c.shift(-2) / c.shift(-1) - 1.0,  # entry next-close t+1, exit t+2
        "fwd4": c.shift(-(H + 1)) / c.shift(-1) - 1.0,  # H=4 held after t+1 entry
        "label_close_ms": df["close_ms"].to_numpy(dtype=np.int64) + (H + 1) * BAR_MS,
    })
    out["symbol"] = sym
    return out


def _monthly_block_stats(vals: np.ndarray, months: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-calendar-month unique labels, sums and counts (ordered by month)."""
    uniq, inv = np.unique(months, return_inverse=True)
    sums = np.bincount(inv, weights=vals, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    return uniq, sums, counts


def _block_lcb(sums: np.ndarray, counts: np.ndarray, rng: np.random.Generator,
               n_boot: int = 400, q: float = 0.05) -> float:
    """Block bootstrap (month blocks, resampled with replacement) LCB of pooled mean."""
    nb = len(sums)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.percentile(means, 100 * q))


def factor_gate(is_start="2022-01-01", is_end="2023-12-31", oos_start="2024-01-01",
                oos_end="2025-12-31", n_boot=400, seed=11) -> dict:
    to_ms = lambda d: int(pd.Timestamp(d, tz="UTC").value // 10**6)
    is_s, is_e, oos_s, oos_e = map(to_ms, [is_start, is_end, oos_start, oos_end])
    frames = [_symbol_frame(s) for s in SYMBOLS]
    factors = ["ret1", "mom4", "ema_gap", "volz", "range", "clv"]

    maturity = {"train_label_after_oos_start": 0, "test_label_after_oos_end": 0,
                "train_rows": 0, "test_rows": 0}
    # masks / prep split per symbol
    prepped = []
    for df in frames:
        ts = df["timestamp"].to_numpy(dtype=np.int64)
        lcm = df["label_close_ms"].to_numpy(dtype=np.int64)
        is_mask = (ts >= is_s) & (ts < is_e)
        oos_mask = (ts >= oos_s) & (ts < oos_e)
        train_ok = is_mask & (lcm <= oos_s)
        test_ok = oos_mask & (lcm <= oos_e + (H + 1) * BAR_MS)
        maturity["train_label_after_oos_start"] += int((is_mask & ~(lcm <= oos_s)).sum())
        maturity["test_label_after_oos_end"] += int((oos_mask & ~(lcm <= oos_e + (H + 1) * BAR_MS)).sum())
        maturity["train_rows"] += int(train_ok.sum())
        maturity["test_rows"] += int(test_ok.sum())
        months = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
        prepped.append({
            "df": df, "train": train_ok, "test": test_ok, "months": months,
            "fwd1": df["fwd1"].fillna(0.0).to_numpy(dtype=float),
            "fwd4": df["fwd4"].to_numpy(dtype=float),
        })

    out_rows = []
    rng = np.random.default_rng(seed)
    for f in factors:
        is_sums, is_cnts, oos_sums, oos_cnts = [], [], [], []
        is_ic, oos_ic, turn_stats, is_mean_parts, oos_mean_parts = [], [], [], [], []
        for p in prepped:
            df = p["df"]
            x = df[f]
            z = (x - x.rolling(96, min_periods=96).mean()) / x.rolling(96, min_periods=96).std().replace(0, np.nan)
            z_arr = z.to_numpy(dtype=float)
            ok = np.isfinite(z_arr)
            pos = np.sign(np.nan_to_num(z_arr, nan=0.0))
            turn = np.abs(np.diff(pos, prepend=0.0))
            net = pos * p["fwd1"] - turn * FEE_PER_SIDE
            tr = p["train"] & ok
            te = p["test"] & ok
            # Spearman IC vs executable H=4 label on each split
            if tr.sum() > 100:
                is_ic.append(float(spearmanr(z_arr[tr], p["fwd4"][tr]).statistic))
            if te.sum() > 100:
                oos_ic.append(float(spearmanr(z_arr[te], p["fwd4"][te]).statistic))
            turn_stats.append(float(turn[tr].mean()) if tr.any() else np.nan)
            if tr.any():
                m, s, c = _monthly_block_stats(net[tr], p["months"][tr])
                is_sums.append((m, s, c))
                is_mean_parts.append(net[tr])
            if te.any():
                m, s, c = _monthly_block_stats(net[te], p["months"][te])
                oos_sums.append((m, s, c))
                oos_mean_parts.append(net[te])

        def pooled_lcb(parts, mean_parts):
            if not parts:
                return np.nan, np.nan
            all_months = np.unique(np.concatenate([m for m, _, _ in parts]))
            sums = np.zeros(len(all_months))
            cnts = np.zeros(len(all_months))
            for m, s, c in parts:
                pos = np.searchsorted(all_months, m)
                sums[pos] += s
                cnts[pos] += c
            vals = np.concatenate(mean_parts)
            return float(vals.mean()), _block_lcb(sums, cnts, rng, n_boot=n_boot)

        is_net, is_lcb = pooled_lcb(is_sums, is_mean_parts)
        oos_net, oos_lcb = pooled_lcb(oos_sums, oos_mean_parts)
        out_rows.append({
            "factor": f,
            "is_net_per_bar": is_net, "oos_net_per_bar": oos_net,
            "is_net_lcb95": is_lcb, "oos_net_lcb95": oos_lcb,
            "is_ann_pct_equal_weight_4sym": float(is_net * (365 * 24 * 4) * 100),
            "oos_ann_pct_equal_weight_4sym": float(oos_net * (365 * 24 * 4) * 100),
            "is_ic_h4_mean": float(np.nanmean(is_ic)) if is_ic else np.nan,
            "oos_ic_h4_mean": float(np.nanmean(oos_ic)) if oos_ic else np.nan,
            "avg_turnover_per_bar": float(np.nanmean(turn_stats)),
            "pass_gate_is_and_oos_lcb_gt_0": bool(is_lcb > 0 and oos_lcb > 0),
        })
    sel = max(out_rows, key=lambda r: r["is_net_lcb95"] if np.isfinite(r["is_net_lcb95"]) else -9)
    return {
        "protocol": {
            "H": H, "fee_per_side": FEE_PER_SIDE, "warmup_bars": 96,
            "is": [is_start, is_end], "oos": [oos_start, oos_end],
            "label_maturity_rule": "label_close_ms = close_ms[t] + (H+1)*BAR_MS; train kept only if label_close_ms <= oos_start_ms",
            "embargo": "last H+1 bars of IS purged (label matures after oos_start)",
            "execution": "signal at close t, entry at close t+1, 1-bar hold for net EV; IC label is H=4 return after t+1 entry",
        },
        "maturity_gate": maturity,
        "factors": out_rows,
        "selected_on_is": sel["factor"],
        "selected_oos_verdict": {
            "oos_net_lcb95": sel["oos_net_lcb95"],
            "passes_oos_net_lcb_gt_0": bool(sel["oos_net_lcb95"] > 0),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export-qlib", "verify-qlib", "mc-gate", "factor-gate", "all"])
    ap.add_argument("--out", default=str(SHARED / "qlib_data"))
    ap.add_argument("--trades", default="/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/baseline_monthly/oos_trades.csv")
    ap.add_argument("--result", default=str(SHARED / "proto_results.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    res = {}
    if args.cmd in ("export-qlib", "all"):
        res["qlib_export"] = export_qlib(Path(args.out))
    if args.cmd in ("verify-qlib", "all"):
        res["qlib_verify"] = verify_qlib(Path(args.out))
    if args.cmd in ("mc-gate", "all"):
        res["mc_gate_oos"] = mc_gate(Path(args.trades), n_boot=args.n_boot)
    if args.cmd in ("factor-gate", "all"):
        res["factor_gate"] = factor_gate()
    if args.cmd == "all":
        Path(args.result).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
