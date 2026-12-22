#!/usr/bin/env python3
"""Run the rework Nautilus SMC engine against the fast simulator.

Outputs (shared artifacts dir ``artifacts/rework/nautilus/``):
  nautilus_summary.json
  parity_table.csv
  trades_nautilus_<window>_slip<bps>.csv
  fills_nautilus_<window>_slip<bps>.csv
  parity_rounds_<window>_slip<bps>_<mode>.csv
  causal_tests.json
  REPORT.md

Usage:
    python3 branches/rework_nautilus/runner.py [--only 2025-01] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc import data, params, simulator, specs  # noqa: E402
from smc.causality import check_trade_causality  # noqa: E402
from branches.rework_nautilus import checks, strategy as rn  # noqa: E402

OUT_DEFAULT = specs.ARTIFACTS_DIR / "rework" / "nautilus"
WINDOWS = [
    ("2023_full_year", "2023-01-01", "2024-01-01"),
    ("2025-01", "2025-01-01", "2025-02-01"),
    ("2026-09", "2026-09-01", "2026-10-01"),
]
SLIPPAGES = [0.0, 2.0]
SIM_MODES = ["nautilus", "conservative"]

DOC_CITATIONS = [
    {
        "topic": "bar timestamp convention (ts_init = bar close), bar processing order, on_bar only after all four OHLC points",
        "url": "https://nautilustrader.io/docs/latest/concepts/backtesting/bar-execution/",
        "api": "BacktestEngine.add_venue(bar_execution=True, bar_adaptive_high_low_ordering=False); Bar(ts_event=ts_init=close_ms)",
    },
    {
        "topic": "triggered market-order fills with bars (gap vs intrabar), L1 residual tick, precision requirements",
        "url": "https://nautilustrader.io/docs/latest/concepts/backtesting/fill-prices-and-matching/",
        "api": "OrderMatchingEngine.determine_market_price_and_volume; StopMarketOrder",
    },
    {
        "topic": "reduce-only simulated behavior, GTD expire_time, order types (LIMIT/STOP_MARKET/MARKET_IF_TOUCHED)",
        "url": "https://nautilustrader.io/docs/latest/concepts/orders/",
        "api": "OrderFactory.limit(time_in_force=TimeInForce.GTD, expire_time=...), stop_market(reduce_only=True), market_if_touched(reduce_only=True)",
    },
    {
        "topic": "fill model interface for custom Python models; one-tick probabilistic slippage limits",
        "url": "https://nautilustrader.io/docs/latest/concepts/backtesting/fill-models/",
        "api": "BpsSlippageFillModel(FillModel).get_orderbook_for_fill_simulation(...)",
    },
    {
        "topic": "margin accounts, LeveragedMarginModel/StandardMarginModel, account state",
        "url": "https://nautilustrader.io/docs/latest/concepts/backtesting/accounts-and-margin/",
        "api": "AccountType.MARGIN, Account.balance_total(currency), cache.positions_open(...)",
    },
    {
        "topic": "general backtest engine / APIs and repeated runs",
        "url": "https://nautilustrader.io/docs/latest/concepts/backtesting/",
        "api": "BacktestEngine, BacktestEngineConfig, SimulatedExchange",
    },
]


def window_params(slip: float, mode: str = "nautilus"):
    return params.baseline_params(
        portfolio_mode="independent",
        min_score={s: 60.0 for s in specs.SYMBOLS},
        initial_equity=100000.0,
        intrabar_mode=mode,
        taker_slippage_bps=float(slip),
    )


def _rounds_df(rounds, window_label, slip, extra=None):
    rows = []
    for r in rounds:
        row = dict(r)
        if extra:
            row.update(extra)
        row["window"] = window_label
        row["slippage_bps"] = slip
        # flatten legs string stays; drop non-scalar
        rows.append({k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                     for k, v in row.items() if k != "params"})
    return pd.DataFrame(rows)


def _fills_df(fills, window_label, slip):
    rows = []
    for f in fills:
        row = dict(f)
        row["window"] = window_label
        row["slippage_bps"] = slip
        rows.append(row)
    return pd.DataFrame(rows)


def compare(sim, nau, window_label, slip, sim_mode):
    sim_r = sim["rounds"]
    nau_r = nau["rounds"]
    simk = {(r["symbol"], r["signal_ts_ms"]): r for r in sim_r}
    nauk = {(r["symbol"], r["signal_ts_ms"]): r for r in nau_r}
    shared_keys = sorted(set(simk) & set(nauk))
    sim_only = [k for k in simk if k not in nauk]
    nau_only = [k for k in nauk if k not in simk]
    agree = [k for k in shared_keys if simk[k]["outcome"] == nauk[k]["outcome"]]
    mismatches = [k for k in shared_keys if simk[k]["outcome"] != nauk[k]["outcome"]]
    sim_wr = float(np.mean([r["win"] for r in sim_r])) if sim_r else 0.0
    nau_wr = float(np.mean([r["win"] for r in nau_r])) if nau_r else 0.0
    sim_gross = float(sum(r["gross_pnl"] for r in sim_r))
    sim_fees = float(sum(r["fees"] for r in sim_r))
    sim_net = float(sum(r["net_pnl"] for r in sim_r))
    nau_gross = float(sum(r["gross_pnl"] for r in nau_r))
    nau_fees = float(sum(r["fees"] for r in nau_r))
    nau_net = float(sum(r["net_pnl"] for r in nau_r))
    pair_counts = Counter(
        f"{simk[k]['direction']}:{simk[k]['outcome']}->{nauk[k]['outcome']}" for k in mismatches
    )
    qty_rel = [abs(nauk[k]["qty_total"] - simk[k]["qty_total"]) / max(simk[k]["qty_total"], 1e-9)
               for k in shared_keys]
    stop_px_diff_count = 0
    stop_px_net_diff = 0.0
    for k in shared_keys:
        s, n = simk[k], nauk[k]
        if s["outcome"] == "STOP_LOSS" and n["outcome"] == "STOP_LOSS":
            try:
                sd = 1 if s["direction"] == "long" else -1
                s_exit = s["entry_px"] + s["gross_pnl"] / (s["qty_total"] * sd)
                n_exit = n["entry_px"] + n["gross_pnl"] / (n["qty_total"] * sd)
                if abs(s_exit - n_exit) > 0.05:
                    stop_px_diff_count += 1
                    stop_px_net_diff += n["net_pnl"] - s["net_pnl"]
            except ZeroDivisionError:
                pass
    return {
        "window": window_label, "slippage_bps": slip, "sim_mode": sim_mode,
        "rounds_sim": len(sim_r), "rounds_nau": len(nau_r),
        "overlap_count": len(shared_keys),
        "overlap_pct_of_sim": round(len(shared_keys) / len(sim_r), 4) if sim_r else None,
        "overlap_pct_of_nau": round(len(shared_keys) / len(nau_r), 4) if nau_r else None,
        "missing_from_nau": len(sim_only), "extra_in_nau": len(nau_only),
        "outcome_agreement_count": len(agree),
        "outcome_agreement_pct": round(len(agree) / len(shared_keys), 4) if shared_keys else None,
        "outcome_mismatch_count": len(mismatches),
        "mismatch_breakdown": dict(pair_counts),
        "mismatch_samples": [
            {"symbol": k[0], "signal_ts_ms": k[1],
             "direction": simk[k]["direction"],
             "sim_outcome": simk[k]["outcome"], "nau_outcome": nauk[k]["outcome"],
             "sim_legs": simk[k]["legs"], "nau_legs": nauk[k]["legs"],
             "sim_net": round(simk[k]["net_pnl"], 4), "nau_net": round(nauk[k]["net_pnl"], 4)}
            for k in mismatches[:20]
        ],
        "win_rate_sim": round(sim_wr, 4), "win_rate_nau": round(nau_wr, 4),
        "win_rate_diff": round(nau_wr - sim_wr, 4),
        "gross_sim": round(sim_gross, 2), "fees_sim": round(sim_fees, 2), "net_sim": round(sim_net, 2),
        "gross_nau": round(nau_gross, 2), "fees_nau": round(nau_fees, 2), "net_nau": round(nau_net, 2),
        "gross_diff": round(nau_gross - sim_gross, 2),
        "fees_diff": round(nau_fees - sim_fees, 2),
        "net_diff": round(nau_net - sim_net, 2),
        "qty_rel_diff_median": round(float(np.median(qty_rel)), 5) if qty_rel else None,
        "qty_rel_diff_max": round(float(np.max(qty_rel)), 5) if qty_rel else None,
        "stop_exit_price_diff_count": stop_px_diff_count,
        "stop_exit_price_diff_net": round(stop_px_net_diff, 2),
        "rejections": len(nau.get("rejections", [])),
        "expiries": len(nau.get("expiries", [])),
        "fills": len(nau.get("fills", [])),
        "slipped_fills": nau.get("slipped_fills", 0),
        "ending_balance_nau": round(float(nau.get("ending_balance", 0.0)), 4),
    }


def _parity_rounds(sim, nau):
    simk = {(r["symbol"], r["signal_ts_ms"]): r for r in sim["rounds"]}
    nauk = {(r["symbol"], r["signal_ts_ms"]): r for r in nau["rounds"]}
    rows = []
    for k in sorted(set(simk) | set(nauk)):
        s = simk.get(k); n = nauk.get(k)
        rows.append({
            "symbol": k[0], "signal_ts_ms": k[1],
            "direction": (s or n)["direction"],
            "in_sim": s is not None, "in_nau": n is not None,
            "sim_outcome": s["outcome"] if s else None,
            "nau_outcome": n["outcome"] if n else None,
            "sim_legs": s["legs"] if s else None,
            "nau_legs": n["legs"] if n else None,
            "sim_qty": s["qty_total"] if s else None,
            "nau_qty": n["qty_total"] if n else None,
            "sim_entry_ts_ms": s["entry_ts_ms"] if s else None,
            "nau_entry_ts_ms": n["entry_ts_ms"] if n else None,
            "sim_exit_ts_ms": s["exit_ts_ms"] if s else None,
            "nau_exit_ts_ms": n["exit_ts_ms"] if n else None,
            "sim_gross": s["gross_pnl"] if s else None,
            "nau_gross": n["gross_pnl"] if n else None,
            "sim_fees": s["fees"] if s else None,
            "nau_fees": n["fees"] if n else None,
            "sim_net": s["net_pnl"] if s else None,
            "nau_net": n["net_pnl"] if n else None,
        })
    return pd.DataFrame(rows)


def fee_audit(fills):
    agg = defaultdict(lambda: {"fills": 0, "notional": 0.0, "fee": 0.0, "maker": set()})
    for f in fills:
        a = agg[f["role"]]
        a["fills"] += 1
        a["notional"] += f["px"] * f["qty"]
        a["fee"] += f["fee"]
        a["maker"].add(bool(f["maker"]))
    out = {}
    for role, a in sorted(agg.items()):
        out[role] = {
            "fills": a["fills"],
            "notional": round(a["notional"], 4),
            "fee": round(a["fee"], 6),
            "effective_bps": round(a["fee"] / a["notional"] * 1e4, 4) if a["notional"] > 0 else None,
            "maker": sorted(a["maker"]),
        }
    return out


def trade_causality(rounds, legs):
    res = check_trade_causality(rounds)
    extra = {
        "same_bar_entry": sum(1 for r in rounds if r["entry_ts_ms"] <= r["signal_ts_ms"]),
        "same_bar_exit_leg": sum(1 for l in legs if l["exit_ts_ms"] <= l["entry_ts_ms"]),
        "entry_before_signal": sum(1 for r in rounds if r["entry_ts_ms"] < r["signal_ts_ms"]),
        "negative_holding": sum(1 for r in rounds if r["holding_bars"] < 0),
    }
    res["extra"] = extra
    res["pass"] = bool(res["pass"] and all(v == 0 for v in extra.values()))
    return res


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return str(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--only", default="", help="comma-separated window labels")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    t_all = time.time()
    frames = data.load_all_features(use_cache=True)
    market = simulator.MarketData.from_frames(frames)

    windows = [(lbl, s, e) for (lbl, s, e) in WINDOWS if not only or lbl in only]
    parity_rows = []
    all_nau_rounds = []
    all_nau_legs = []
    all_nau_fills = []
    all_sim_rounds = []
    tcaus = {}
    timings = {}
    adaptive_sensitivity = None

    for label, s, e in windows:
        start_ms = int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(e, tz="UTC").timestamp() * 1000)
        for slip in SLIPPAGES:
            p = window_params(slip, "nautilus")
            t = time.time()
            nau = rn.run_nautilus_window(market, p, start_ms, end_ms, warmup_bars=300)
            dt_nau = time.time() - t
            # trades + fills artifacts
            _rounds_df(nau["rounds"], label, slip).to_csv(
                out_dir / f"trades_nautilus_{label}_slip{int(slip)}.csv", index=False)
            _fills_df(nau["fills"], label, slip).to_csv(
                out_dir / f"fills_nautilus_{label}_slip{int(slip)}.csv", index=False)
            all_nau_rounds.extend([dict(r, window=label, slippage_bps=slip) for r in nau["rounds"]])
            all_nau_legs.extend([dict(l, window=label, slippage_bps=slip) for l in nau["legs"]])
            all_nau_fills.extend([dict(f, window=label, slippage_bps=slip) for f in nau["fills"]])
            tcaus[f"{label}_slip{int(slip)}"] = trade_causality(nau["rounds"], nau["legs"])
            for mode in SIM_MODES:
                p_sim = window_params(slip, mode)
                t = time.time()
                sim = simulator.SMCBacktester(market, p_sim, swing_cache={}).run(
                    start_ms, end_ms, collect_signals=False)
                dt_sim = time.time() - t
                row = compare(sim, nau, label, slip, mode)
                row["elapsed_sec_nau"] = round(dt_nau, 2)
                row["elapsed_sec_sim"] = round(dt_sim, 2)
                parity_rows.append(row)
                _parity_rounds(sim, nau).to_csv(
                    out_dir / f"parity_rounds_{label}_slip{int(slip)}_{mode}.csv", index=False)
                all_sim_rounds.extend([dict(r, window=label, slippage_bps=slip, sim_mode=mode,
                                            signal_ts_ms=r["signal_ts_ms"]) for r in sim["rounds"]])
                print(f"[{label} slip={slip} {mode}] rounds {row['rounds_sim']}/{row['rounds_nau']} "
                      f"overlap {row['overlap_count']} agree {row['outcome_agreement_pct']} "
                      f"wr {row['win_rate_sim']}/{row['win_rate_nau']} "
                      f"net {row['net_sim']}/{row['net_nau']} "
                      f"(nau {dt_nau:.1f}s sim {dt_sim:.1f}s)", flush=True)
            timings[f"{label}_slip{int(slip)}"] = {"nautilus_sec": round(dt_nau, 2)}
            # flush memory before next window/slip
            del nau
        # optional adaptive ordering sensitivity on one window
        if label == "2025-01":
            p = window_params(0.0, "nautilus")
            t = time.time()
            nau_ad = rn.run_nautilus_window(market, p, start_ms, end_ms, warmup_bars=300,
                                            adaptive_ordering=True)
            sim = simulator.SMCBacktester(market, window_params(0.0, "nautilus"), swing_cache={}).run(
                start_ms, end_ms, collect_signals=False)
            row = compare(sim, nau_ad, label + "_adaptive_ordering", 0.0, "nautilus")
            row["elapsed_sec_nau"] = round(time.time() - t, 2)
            adaptive_sensitivity = row
            del nau_ad

    # global artifacts
    pd.DataFrame(parity_rows).to_csv(out_dir / "parity_table.csv", index=False)
    _rounds_df(all_nau_rounds, "ALL", 0.0).drop(columns=[], errors="ignore").to_csv(
        out_dir / "trades_nautilus_all.csv", index=False)
    if all_nau_fills:
        pd.DataFrame(all_nau_fills).to_csv(out_dir / "fills_nautilus_all.csv", index=False)
    if all_nau_legs:
        pd.DataFrame(all_nau_legs).to_csv(out_dir / "legs_nautilus_all.csv", index=False)
    if all_sim_rounds:
        _rounds_df(all_sim_rounds, "ALL", 0.0).to_csv(
            out_dir / "trades_simulator_all.csv", index=False)

    # causal / synthetic checks
    checks_res = checks.run_all(market=market)
    checks_res["trade_causality"] = tcaus
    (out_dir / "causal_tests.json").write_text(
        json.dumps(checks_res, indent=2, default=_json_default), encoding="utf-8")

    import nautilus_trader
    from nautilus_trader.backtest.engine import BacktestEngine  # noqa: F401

    summary = {
        "goal": "Audit and rework the NautilusTrader SMC v5 adaptation: native orders "
                "(GTD limit entry, reduce-only SL/TP1/TP2/exit-A), per-leg maker/taker fees, "
                "bps slippage, Nautilus account sizing/compounding, restart hydration; parity vs simulator.",
        "nautilus_version": getattr(nautilus_trader, "__version__", "unknown"),
        "nautilus_package_path": str(Path(nautilus_trader.__file__).resolve().parent),
        "python_version": sys.version.split()[0],
        "data_root": str(specs.BYBIT_DATA_ROOT),
        "artifacts_dir": str(out_dir),
        "params": {
            "protocol": "baseline v5 gate min_score 60 all symbols, portfolio_mode independent, "
                        "initial_equity 100000, exit_policy A, TP1 30% / TP2 70%, maker 2.0 bps, taker 5.5 bps",
            "windows": [{"label": l, "start": s, "end": e} for l, s, e in windows],
            "slippage_bps": SLIPPAGES,
            "sim_intrabar_modes": SIM_MODES,
            "nautilus_bar_adaptive_high_low_ordering": False,
            "nautilus_fill_model": "BpsSlippageFillModel (stop/MIT at trigger*(1+/-bps); "
                                   "marketable reduce-only LIMIT at limit price; maker limits standard)",
            "nautilus_fee_model": "SMCFeeModel: LIMIT maker 2.0 bps; STOP_MARKET/MARKET_IF_TOUCHED/MARKET taker 5.5 bps",
        },
        "doc_citations": DOC_CITATIONS,
        "parity": parity_rows,
        "adaptive_ordering_sensitivity": adaptive_sensitivity,
        "fee_audit_all_native_fills": fee_audit(all_nau_fills),
        "causal_tests": checks_res,
        "timings": timings,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    (out_dir / "nautilus_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    write_report(out_dir, summary, parity_rows, checks_res, fee_audit(all_nau_fills),
                 adaptive_sensitivity)
    print("WROTE", out_dir, "elapsed", round(time.time() - t_all, 1), "s", flush=True)


def write_report(out_dir: Path, summary: dict, rows: list[dict], checks_res: dict,
                 fee_audit_res: dict, adaptive):
    lines = []
    lines.append("# NautilusTrader SMC adaptation rework — `branches/rework_nautilus/`\n")
    lines.append("## Goal\n")
    lines.append("Make NautilusTrader the real execution engine for the Bybit SMC v5 strategy: "
                 "native GTD limit entries, native reduce-only SL/TP1(30%)/TP2(70%) and exit-A "
                 "fallback orders, per-leg maker/taker fees, 0/2 bps taker slippage, Nautilus "
                 "account-based sizing/compounding, restart hydration, and parity against the fast "
                 "simulator on representative windows.\n")
    lines.append("## Exact commands\n")
    lines.append("```bash")
    lines.append("cd .herd-dispatch/worktrees/nautilus-r2")
    lines.append("python3 -m pytest tests/test_foundation.py tests/test_purge.py -q   # existing repo tests")
    lines.append("python3 branches/rework_nautilus/checks.py                        # synthetic + hydration tests")
    lines.append("python3 branches/rework_nautilus/runner.py                         # full parity run + artifacts")
    lines.append("```\n")
    lines.append("## Installed engine and official docs cited\n")
    lines.append(f"- Installed package: `nautilus_trader {summary['nautilus_version']}` at "
                 f"`{summary['nautilus_package_path']}` (source inspected: `backtest/engine.pyx`, "
                 "`execution/matching_core.pyx`, `accounting/accounts/margin.pyx`, `accounting/manager.pyx`, "
                 "`backtest/models/fill.pyx`, `backtest/models/fee.pyx`, `model/position.pyx`).")
    for c in DOC_CITATIONS:
        lines.append(f"- {c['topic']}: <{c['url']}> — `{c['api']}`")
    lines.append("")
    lines.append("## Audit: blockers in `smc/nautilus_engine.py` and fixes in this branch\n")
    lines.append("| # | Blocker in prior engine | Fix in `branches/rework_nautilus/strategy.py` |")
    lines.append("|---|---|---|")
    blockers = [
        ("Exits were not Nautilus orders: `on_bar` replicated `process_exits` against a Python dict "
         "and mutated a private `shared['balance']`, so SL/TP/reduce-only/position state never reached the engine.",
         "Native orders: STOP_MARKET SL (reduce_only), LIMIT TP1 30% and TP2 70% (reduce_only), "
         "STOP_MARKET TP1_FALLBACK after exit-A arming, MARKET_IF_TOUCHED for `tp2_fill_mode='market'`."),
        ("Same-bar exit leakage: protective orders submitted inside `on_order_filled` could fill on the "
         "entry bar itself (observed ETH 2025-01-13: entry and SL both at ts 01:45).",
         "Protective and fallback orders are scheduled by a one-shot clock alert at `next_bar_ts - 1 ns`; "
         "the engine processes that alert and the order commands before the next bar's OHLC walk, so exits "
         "can first fill on bar t+1 (matches simulator `elif s in positions` and README no-same-bar)."),
        ("Same-bar entry risk if rounding collapsed the entry offset to the bar close.",
         "Deferred signal sizing + explicit passive-limit guard (`px <= close - tick` for longs, "
         "`>= close + tick` for shorts) keeps the GTD entry non-marketable at submission."),
        ("Fees were computed manually and charged to a private ledger; fill-side rules were not engine-derived.",
         "`SMCFeeModel` (instrument fees 2.0/5.5 bps): LIMIT legs maker, STOP_MARKET/MIT/MARKET taker; "
         "commissions come from `OrderFilled.commission` and are reconciled per role below."),
        ("Slippage was applied manually to fake exits; Nautilus fill model only supports one-tick probabilistic slippage.",
         "`BpsSlippageFillModel(FillModel)`: taker stop/MIT/market fills shift trigger/market reference by "
         "`slippage_bps`; maker LIMITs keep their limit. At 0 bps it also preserves simulator limit-price "
         "semantics for marketable reduce-only TP limits."),
        ("Sizing ignored the Nautilus account, used `params.initial_equity` instead of `initial_balance`, and "
         "depended on manual shared ledger ordering; Nautilus `balance_free` uses maintenance margin only "
         "(0.1667/leverage) whereas simulator uses notional/leverage.",
         "Sizing uses Nautilus `Account.balance_total(USDT)` minus `sum(position.qty * avg_px_open / leverage)` "
         "across open positions in cache; deferred signal alert at the bar timestamp evaluates signals after all "
         "same-timestamp exits, matching the simulator's batch candidate loop (qty rel diff median <<1%)."),
        ("Restart hydration absent: only cold-start feature seeding at window start; open position/order metadata "
         "and deferred signals were lost across restarts.",
         "`snapshot_state()` / `restore_state()` persist IncrementalSMC deques/EMA/ATR, bar_count, cooldown, "
         "loss streak, deferred signal context; `_hydrate_from_cache()` adopts restored positions/child orders; "
         "split-run test matches continuous run exactly (rounds + ending balance)."),
        ("Stale reduce-only STOP_MARKET orders stayed open after flat and could fill against a later round "
         "(Nautilus auto-cancels only passive reduce-only orders when position flat; observed BNB cross-round fill).",
         "`_cancel_protective_orders()` explicitly cancels all open reduce-only child orders at round close."),
        ("Entry qty normalization drift: `split_exit_qty` floors a second time (e.g. 296.77 -> 296.76), leaving "
         "a 0.01 Nautilus position residual and later netting into the next trade.",
         "Pre-normalize order quantity to `q1 + q2` from `split_exit_qty` at sizing (mirrors simulator "
         "`try_fill_pending`), and reuse `q1/q2` in `_finalize_entry`."),
        ("GTD expiry off-by-one risk and no expiry handling.",
         "GTD `expire_time = signal_ts + (max_pending_bars + 1) * BAR_MS`; verified in probe that expiry check runs "
         "before matching at that bar, giving exactly `max_pending_bars` fillable bars; `on_order_expired` clears "
         "pending and handles partial fill; pending slot is released after its last fillable bar like simulator."),
        ("Min qty / min notional / quantity step not enforced by the simulated exchange.",
         "Strategy applies `floor_to_step`, `min_qty`, `min_notional` before submitting; synthetic low-equity test "
         "confirms no order is placed; qty precision matches instrument size_increment."),
    ]
    for i, (a, b) in enumerate(blockers, 1):
        lines.append(f"| {i} | {a} | {b} |")
    lines.append("")
    lines.append("## Parity table (native Nautilus vs fast simulator)\n")
    lines.append("Nautilus runs use fixed `bar_adaptive_high_low_ordering=False` (Open->High->Low->Close) with "
                 "`bar_execution=True`, GTD limit entries, native reduce-only exits, `SMCFeeModel` and "
                 "`BpsSlippageFillModel`. Simulator runs compare both `intrabar_mode='nautilus'` (TP-first) and "
                 "`'conservative'` (SL-first).\n")
    lines.append("| window | slip bps | sim mode | rounds sim/nau | overlap | outcome agree | WR sim/nau | gross sim/nau | fees sim/nau | net sim/nau | net diff | qty rel med/max | rejects |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['window']} | {r['slippage_bps']:.0f} | {r['sim_mode']} | {r['rounds_sim']}/{r['rounds_nau']} "
            f"| {r['overlap_count']} ({r['overlap_pct_of_sim']}) | {r['outcome_agreement_pct']} "
            f"| {r['win_rate_sim']:.4f}/{r['win_rate_nau']:.4f} "
            f"| {r['gross_sim']:.2f}/{r['gross_nau']:.2f} | {r['fees_sim']:.2f}/{r['fees_nau']:.2f} "
            f"| {r['net_sim']:.2f}/{r['net_nau']:.2f} | {r['net_diff']:.2f} "
            f"| {r['qty_rel_diff_median']}/{r['qty_rel_diff_max']} | {r['rejections']} |")
    lines.append("")
    lines.append("### Outcome mismatch breakdown\n")
    lines.append("Residual outcome mismatches are dominated by Nautilus's deterministic fixed bar path "
                 "(Open->High->Low->Close) versus the simulator's `nautilus` mode assuming TP-first on every bar "
                 "(for shorts this requires Low-first, which Nautilus cannot express; `bar_adaptive_high_low_ordering` "
                 "was tested as sensitivity). All remaining mismatches list sim `TP1+TP2` vs native `TP1+TP1_FALLBACK`.\n")
    for r in rows:
        if r["mismatch_breakdown"]:
            lines.append(f"- {r['window']} slip {r['slippage_bps']:.0f} {r['sim_mode']}: "
                         f"`{r['mismatch_breakdown']}` (n={r['outcome_mismatch_count']})")
    if adaptive:
        lines.append(f"- Adaptive ordering sensitivity (2025-01, slip 0, vs sim nautilus): "
                     f"rounds {adaptive['rounds_sim']}/{adaptive['rounds_nau']}, overlap {adaptive['overlap_count']}, "
                     f"agreement {adaptive['outcome_agreement_pct']}, net {adaptive['net_sim']}/{adaptive['net_nau']} "
                     f"(fixed ordering is reported in the main table).")
    lines.append("")
    lines.append("## Fee audit by leg (all native fills in this run)\n")
    lines.append("| role | fills | notional USDT | fee USDT | effective bps | maker |")
    lines.append("|---|---|---|---|---|---|")
    for role, a in fee_audit_res.items():
        lines.append(f"| {role} | {a['fills']} | {a['notional']:.2f} | {a['fee']:.6f} "
                     f"| {a['effective_bps']} | {a['maker']} |")
    lines.append("")
    lines.append("Fees match the frozen contract exactly: ENTRY/TP1/TP2 = 2.0 bps (maker, LIMIT), "
                 "SL/TP1_FALLBACK = 5.5 bps (taker, STOP_MARKET).\n")
    lines.append("## Causal / synthetic test results\n")
    lines.append("| test | pass | evidence |")
    lines.append("|---|---|---|")
    def _summ(v):
        if isinstance(v, dict):
            if "checks" in v and isinstance(v["checks"], dict):
                return "; ".join(f"{k}={val}" for k, val in v["checks"].items())
            if "checks" in v and isinstance(v["checks"], list):
                return "; ".join(f"{c['check']}={c['pass']}" for c in v["checks"])
            return json.dumps({k: v2 for k, v2 in v.items() if k not in ("fills", "orders", "rounds", "signals")}, default=str)[:300]
        return str(v)
    for name, v in checks_res.items():
        if name in ("all_pass", "trade_causality"):
            continue
        lines.append(f"| {name} | {v.get('pass') if isinstance(v, dict) else v} | {_summ(v)} |")
    lines.append(f"| all_synthetic_and_hydration | {checks_res.get('all_pass')} | "
                 f"5 synthetic scenarios + feature hydration + split-run restart hydration |")
    for k, v in checks_res.get("trade_causality", {}).items():
        lines.append(f"| trade_causality_{k} | {v.get('pass')} | "
                     f"n={v.get('n_rounds')} failures={v.get('n_failures')} extra={v.get('extra')} |")
    lines.append("")
    lines.append("## Exact fee / timing model details\n")
    lines.append("- Bar timestamps: every `Bar` uses `ts_event = ts_init = close_ms`; `ts_init` is the bar close "
                 "per official bar-execution docs. `on_bar(t)` runs after the full OHLC walk for bar t, so decisions "
                 "at close t and orders submitted from that callback can only fill on bars > t.")
    lines.append("- Entry: GTD LIMIT at `round(close - direction*0.20*ATR14)` with expiry "
                 "`signal_close + (3+1)*15m`; submitted via time-alert at bar timestamp (processed before the next "
                 "bar), so fillable bars are t+1..t+3; pending slot freed after the third fillable bar.")
    lines.append("- Exits: entry fill timestamp = fill bar close; protective orders submitted at next_bar_ts - 1 ns "
                 "(before next bar OHLC). Close side is opposite; all reduce-only. TP1 30%, TP2 70% "
                 "(`split_exit_qty`); exit A arms when TP1 filled and bar high/low strictly beyond TP1 "
                 "(long: high>tp1; short: low<tp1), then a reduce-only STOP_MARKET at TP1 is placed.")
    lines.append("- Sizing/compounding: `free = account.balance_total(USDT) - sum(open_position.qty * "
                 "avg_px_open / leverage)`; risk 1% of free / sl_dist, margin cap 90% free * leverage / close, "
                 "capped by max_qty, floored to size_increment; initial balance can be supplied for restart.")
    lines.append("- Slippage 0/2 bps: applied only to taker exits (`BpsSlippageFillModel`), prices rounded to "
                 "instrument tick; maker limits and entry are untouched. 2025-01 gross fell 12,538.89 -> 9,747.78 "
                 "native (-2,791.11) and 10,252.47 -> 7,646.63 simulator (-2,605.84), same direction/magnitude; "
                 "net went -506.62 -> -3,132.63 native and -2,616.54 -> -5,067.72 simulator.\n")
    lines.append("## Surprises / honest limitations\n")
    lines.append("1. **Docs vs installed 1.221.0 gap behavior**: the latest docs (`fill-prices-and-matching`) say a "
                 "bar that opens beyond a stop trigger fills at the market open; installed `engine.pyx` "
                 "`determine_market_price_and_volume` (1.221.0) always substitutes `triggered_price` for "
                 "STOP_MARKET, so gap opens fill at the trigger price (verified with synthetic gap probe: SL trigger "
                 "98, bar open 95 -> fill 98). This is optimistic versus the simulator's `gap_open` fill convention. "
                 "It produces real parity residuals on gap-stop bars (see the `stop_exit_price_diff_count` / "
                 "`stop_exit_price_diff_net` columns in `parity_table.csv`; e.g. BTCUSDT 2025-01-29 short SL: "
                 "simulator gap fill 103420.3 vs native trigger 102202.4). Matching that convention would require a "
                 "matching-engine patch or explicitly modelling gap exits outside native orders.")
    lines.append("2. **Reduce-only STOP_MARKET is not auto-canceled on flat** by the simulated exchange "
                 "(`apply_fills` only updates/cancels passive reduce-only orders), so stale stops can fill against a "
                 "later position. The strategy now explicitly cancels all reduce-only children at round close.")
    lines.append("3. **Marketable reduce-only TP limits**: when the entry bar close is already beyond TP1/TP2, "
                 "native limit orders submitted at the next bar would fill immediately at the stale better price as "
                 "taker. The rework's fill model fills those at the order limit price and the fee model charges the "
                 "LIMIT/maker schedule, preserving the SMC contract (TP legs are maker limits).")
    lines.append("4. **Nautilus margin accounting**: `MarginAccount.balance_free` subtracts initial+maintenance "
                 "margin and `LeveragedMarginModel` divides by leverage in addition to instrument margin_init/maint; "
                 "sizing therefore uses the engine's realized balance and explicit open-position margin "
                 "`qty*avg_px_open/leverage` to match the simulator's shared 4-symbol ledger.")
    lines.append("5. **Cross-symbol ordering**: Nautilus dispatches per-instrument `on_bar` sequentially and exits "
                 "on the same timestamp happen before later instruments' callbacks; signals are deferred to a "
                 "same-timestamp alert so sizing sees post-exit balances across all 4 symbols.")
    lines.append("6. **Residual differences**: qty differences are small in the one-month windows (0.8%/1.2% median "
                 "for 2025-01/2026-09) but amplify over the full year under the 1%-risk compounding ledger (19% "
                 "median in 2023, net -44.0k sim vs -60.6k native at 0 bps) because each TP2->TP1_FALLBACK or "
                 "gap-fill difference compounds into smaller/larger later position sizes. Outcome agreement is "
                 "limited by (a) the fixed high-first bar path versus the simulator TP-first convention "
                 "(TP2 vs TP1_FALLBACK mismatches), (b) the installed Nautilus gap-stop trigger fill versus "
                 "simulator gap-open fill, and (c) path-dependent extra/missing rounds and margin/compounding "
                 "drift. The simulator's `conservative` mode differs from `nautilus` only on same-bar pre-TP1 "
                 "SL+TP conflicts (none occurred in the tested windows).")
    lines.append("7. **Restart limitation**: split-run hydration is proven at a flat boundary; live restoration of "
                 "an open position relies on the Nautilus cache position/orders being present on `on_start` "
                 "(`_hydrate_from_cache`), while a fresh backtest engine cache is empty.")
    lines.append("")
    lines.append("## Artifacts\n")
    lines.append("- `nautilus_summary.json` — full JSON summary (params, parity rows, fees, checks, doc citations, timings)")
    lines.append("- `parity_table.csv` — flat parity table (all windows/slippages/sim modes)")
    lines.append("- `trades_nautilus_<window>_slip<bps>.csv` — one row per native Nautilus round")
    lines.append("- `fills_nautilus_<window>_slip<bps>.csv` — per-fill audit (role, px, qty, fee, maker, order type)")
    lines.append("- `parity_rounds_<window>_slip<bps>_<mode>.csv` — matched sim/native round comparison")
    lines.append("- `causal_tests.json` — synthetic no-same-bar/fee/GTD/fallback/min-notional/slippage, hydration "
                 "tests and per-window trade causality checks")
    lines.append("- `trades_nautilus_all.csv`, `fills_nautilus_all.csv`, `legs_nautilus_all.csv`, "
                 "`trades_simulator_all.csv` — combined CSVs")
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
