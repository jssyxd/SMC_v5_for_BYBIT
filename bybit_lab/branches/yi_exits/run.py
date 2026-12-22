#!/usr/bin/env python3
"""Branch 乙 (yi_exits) — exit mechanisms A/B/C/D on Bybit 15m rolling IS/OOS.

Protocol (no lookahead):
  * Freeze baseline IS-selected gate params (u_max / c_max / min_score) per 2-month
    block from artifacts/baseline/selected_params_by_block.json (selected on IS only).
  * For each exit policy, select ONLY the policy-specific params on IS:
      A, B: none.
      C:    trail_atr_mult in [0.5, 0.6, 0.7, 0.8]  (best net_expectancy_wilson_lb, >=20 IS trades)
      D:    structure_lookback in [2, 3]            (same objective)
  * Freeze the chosen config, evaluate OOS once.
  * Conservative intrabar (SL wins when SL and TP touch in one bar), batch portfolio.

Records per-round MFE/MAE and the post-TP1 price path, then reports TP2 hit rate and
how often policy A's "first return to TP1" exits early vs B/C/D on matched trades.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smc import causality, data, metrics, params, simulator, specs  # noqa: E402
import causality_test  # noqa: E402
import monthly  # noqa: E402

OUT = specs.ARTIFACTS_DIR / "branches" / "yi_exits_monthly"
BASELINE_SEL = specs.MAIN_LAB_ROOT / "artifacts" / "baseline_monthly" / "selected_params_by_block.json"

POLICIES = ("A", "B", "C", "D")
C_TRAIL_GRID = (0.5, 0.6, 0.7, 0.8)
D_LOOKBACK_GRID = (2, 3)
MIN_TRADES = 20
WIN_THRESHOLD = 0.60

_STATE: dict = {}


def load_frozen_gate() -> dict[str, dict]:
    d = json.loads(BASELINE_SEL.read_text(encoding="utf-8"))
    return {label: {"u_max": cfg["u_max"], "c_max": cfg["c_max"], "min_score": cfg["min_score"]}
            for label, cfg in d.items()}


def policy_configs(frozen: dict, policy: str) -> list:
    base = dict(u_max=frozen["u_max"], c_max=frozen["c_max"],
                min_score=frozen["min_score"], exit_policy=policy)
    if policy in ("A", "B"):
        return [params.baseline_params(**base)]
    if policy == "C":
        return [params.baseline_params(**base, trail_atr_mult=m) for m in C_TRAIL_GRID]
    if policy == "D":
        return [params.baseline_params(**base, structure_lookback=lb) for lb in D_LOOKBACK_GRID]
    raise ValueError(policy)


def _run_windows(bt, windows, cfg):
    rounds, legs = [], []
    for s, e in windows:
        bt.p = cfg
        res = bt.run(s, e, collect_signals=False)
        rounds.extend(res["rounds"])
        legs.extend(res["legs"])
    return rounds, legs


def evaluate_policy(block, frozen, policy, market, swing_cache) -> dict:
    cfgs = policy_configs(frozen, policy)
    bt = simulator.SMCBacktester(market, cfgs[0], swing_cache=swing_cache)
    if len(cfgs) == 1:
        cfg = cfgs[0]
        ir, il = _run_windows(bt, block.is_windows, cfg)
        orr, ol = _run_windows(bt, block.oos_windows, cfg)
        return {"config": cfg, "is_rounds": ir, "is_legs": il, "oos_rounds": orr, "oos_legs": ol,
                "is_metrics": metrics.round_metrics(ir), "oos_metrics": metrics.round_metrics(orr),
                "grid": []}
    grid_rows = []
    for cfg in cfgs:
        ir, _ = _run_windows(bt, block.is_windows, cfg)
        grid_rows.append({"cfg": cfg, "is_rounds": ir, "is_metrics": metrics.round_metrics(ir)})
    eligible = [g for g in grid_rows if g["is_metrics"]["trades"] >= MIN_TRADES] or grid_rows
    best = max(eligible, key=lambda g: (
        g["is_metrics"]["net_expectancy_wilson_lb"], g["is_metrics"]["net_pnl"], g["is_metrics"]["win_rate"]))
    cfg_best = best["cfg"]
    ir, il = _run_windows(bt, block.is_windows, cfg_best)   # re-run for legs
    orr, ol = _run_windows(bt, block.oos_windows, cfg_best)
    return {"config": cfg_best, "is_rounds": ir, "is_legs": il, "oos_rounds": orr, "oos_legs": ol,
            "is_metrics": best["is_metrics"], "oos_metrics": metrics.round_metrics(orr),
            "grid": [{
                "trail_atr_mult": g["cfg"].trail_atr_mult,
                "structure_lookback": g["cfg"].structure_lookback,
                "params_hash": g["cfg"].hash(),
                "is_trades": g["is_metrics"]["trades"],
                "is_win_rate": g["is_metrics"]["win_rate"],
                "is_net_pnl": g["is_metrics"]["net_pnl"],
                "is_net_exp_wilson_lb": g["is_metrics"]["net_expectancy_wilson_lb"],
            } for g in grid_rows]}


def _init_worker():
    frames = data.load_all_features(use_cache=True)
    _STATE["market"] = simulator.MarketData.from_frames(frames)
    _STATE["swing"] = {}


def _process_block(args):
    block, frozen = args
    m = _STATE["market"]
    swing = _STATE["swing"]
    label = block.to_dict()["label"]
    fg = frozen[label]
    out = {"block": label, "index": block.index}
    for pol in POLICIES:
        r = evaluate_policy(block, fg, pol, m, swing)
        out[pol] = {
            "selected_params": r["config"].to_dict(),
            "selected_hash": r["config"].hash(),
            "is_rounds": r["is_rounds"], "is_legs": r["is_legs"],
            "oos_rounds": r["oos_rounds"], "oos_legs": r["oos_legs"],
            "is_metrics": r["is_metrics"], "oos_metrics": r["oos_metrics"],
            "grid": r["grid"],
        }
    return out


# --------------------------------------------------------------------------- analysis

def pct(vals):
    a = np.asarray([float(v) for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))],
                   dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "median": None, "p25": None, "p75": None, "p90": None}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75)),
            "p90": float(np.percentile(a, 90))}


def _rstat(rounds, key):
    return pct([r.get(key) for r in rounds])


def tp1_path(rounds: list) -> dict:
    n = len(rounds)
    if n == 0:
        return {"trades": 0}
    tp1 = [r for r in rounds if "TP1" in r["legs"]]
    n_tp1 = len(tp1)
    n_tp2 = sum(1 for r in rounds if "TP2" in r["legs"])
    n_fb = sum(1 for r in rounds if "TP1_FALLBACK" in r["legs"])
    n_trail = sum(1 for r in rounds if "TRAIL_STOP" in r["legs"])
    n_struct = sum(1 for r in rounds if "STRUCT_STOP" in r["legs"])
    n_sl = sum(1 for r in rounds if "STOP_LOSS" in r["legs"])
    return {
        "trades": n,
        "n_tp1": n_tp1, "tp1_rate": n_tp1 / n,
        "n_tp2": n_tp2, "tp2_rate_all": n_tp2 / n,
        "tp2_rate_given_tp1": (n_tp2 / n_tp1) if n_tp1 else 0.0,
        "n_tp1_fallback": n_fb, "tp1_fallback_rate_given_tp1": (n_fb / n_tp1) if n_tp1 else 0.0,
        "n_trail_stop": n_trail, "n_struct_stop": n_struct, "n_sl": n_sl,
        "avg_holding_bars": float(np.mean([r["holding_bars"] for r in rounds])),
        "mfe_r": _rstat(rounds, "mfe_r"),
        "mae_r": _rstat(rounds, "mae_r"),
        "post_tp1_mfe_r": _rstat(tp1, "post_tp1_mfe_r"),
        "post_tp1_mae_r": _rstat(tp1, "post_tp1_mae_r"),
    }


def cross_policy(policy_rounds: dict[str, list]) -> dict:
    """On trades matched by (symbol, direction, entry_ts_ms): what does the other
    policy do on the trades policy A exits early (TP1_FALLBACK)?"""
    base = policy_rounds["A"]
    index = {}
    for r in base:
        index.setdefault((r["symbol"], r["direction"], r["entry_ts_ms"]), r)
    out = {}
    for pol in ("B", "C", "D"):
        other = {(r["symbol"], r["direction"], r["entry_ts_ms"]): r for r in policy_rounds[pol]}
        matched = [(index[k], other[k]) for k in index if k in other]
        n = len(matched)
        a_fb = [(a, b) for a, b in matched if "TP1_FALLBACK" in a["legs"]]
        n_fb = len(a_fb)
        out[pol] = {
            "n_matched": n,
            "n_a_tp1_fallback": n_fb,
            "of_fallback_other_reaches_tp2": sum(1 for a, b in a_fb if "TP2" in b["legs"]),
            "of_fallback_other_hits_sl": sum(1 for a, b in a_fb if "STOP_LOSS" in b["legs"]),
            "of_fallback_other_trail_stop": sum(1 for a, b in a_fb if "TRAIL_STOP" in b["legs"]),
            "of_fallback_other_struct_stop": sum(1 for a, b in a_fb if "STRUCT_STOP" in b["legs"]),
            "sum_net_A_matched": float(sum(a["net_pnl"] for a, b in matched)),
            "sum_net_other_matched": float(sum(b["net_pnl"] for a, b in matched)),
        }
    return out


def assign_round_ids(rounds, legs):
    idx = 0
    for ri, r in enumerate(rounds):
        n = int(r["n_legs"])
        rid = f"{r['symbol']}_{r['entry_ts_ms']}_{ri}"
        for j in range(idx, min(idx + n, len(legs))):
            legs[j]["round_id"] = rid
        idx += n
    return legs


# --------------------------------------------------------------------------- main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen_gate()
    blocks = monthly.generate_monthly_blocks(2022, 1, 2026, 10)
    assert len(blocks) == 58, len(blocks)
    labels = [b.to_dict()["label"] for b in blocks]
    missing = [l for l in labels if l not in frozen]
    assert not missing, f"missing frozen gate params: {missing}"

    print(f"blocks: {len(blocks)} ({labels[0]} .. {labels[-1]})", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1), initializer=_init_worker) as ex:
        block_results = list(ex.map(_process_block, [(b, frozen) for b in blocks]))
    print(f"backtest elapsed {time.time() - t0:.1f}s", flush=True)

    # ---- aggregate per policy ----
    policy_is_rounds = {p: [] for p in POLICIES}
    policy_oos_rounds = {p: [] for p in POLICIES}
    selected_by_block = {p: {} for p in POLICIES}
    block_rows = []
    for br in block_results:
        label = br["block"]
        for pol in POLICIES:
            d = br[pol]
            policy_is_rounds[pol].extend(d["is_rounds"])
            policy_oos_rounds[pol].extend(d["oos_rounds"])
            selected_by_block[pol][label] = d["selected_params"]
            m_is, m_oos = d["is_metrics"], d["oos_metrics"]
            block_rows.append({
                "block": label, "policy": pol,
                "u_max": d["selected_params"]["u_max"], "c_max": d["selected_params"]["c_max"],
                "trail_atr_mult": d["selected_params"].get("trail_atr_mult"),
                "structure_lookback": d["selected_params"].get("structure_lookback"),
                "is_trades": m_is["trades"], "is_win_rate": m_is["win_rate"], "is_net_pnl": m_is["net_pnl"],
                "is_net_exp_wilson_lb": m_is["net_expectancy_wilson_lb"], "is_max_dd": m_is["max_drawdown"],
                "oos_trades": m_oos["trades"], "oos_win_rate": m_oos["win_rate"], "oos_net_pnl": m_oos["net_pnl"],
                "oos_net_exp_wilson_lb": m_oos["net_expectancy_wilson_lb"], "oos_max_dd": m_oos["max_drawdown"],
            })

    policies = {}
    for pol in POLICIES:
        is_r, oos_r = policy_is_rounds[pol], policy_oos_rounds[pol]
        m_is = metrics.round_metrics(is_r)
        m_oos = metrics.round_metrics(oos_r)
        gate = metrics.gate_verdict(m_is, m_oos, min_is_trades=MIN_TRADES, min_oos_trades=MIN_TRADES,
                                    win_threshold=WIN_THRESHOLD, require_positive_net=False)
        policies[pol] = {
            "overall_is": m_is, "overall_oos": m_oos, "gate": gate,
            "tp1_path_all": tp1_path(is_r + oos_r),
            "tp1_path_oos": tp1_path(oos_r),
            "selected_params_by_block": selected_by_block[pol],
        }

    def best_key(pol):
        m = policies[pol]["overall_oos"]
        return (m["net_expectancy_wilson_lb"], m["net_pnl"], m["win_rate"])
    best_policy = max(POLICIES, key=best_key)

    all_rounds = {p: policy_is_rounds[p] + policy_oos_rounds[p] for p in POLICIES}

    # ---- CSVs ----
    best_is = policy_is_rounds[best_policy]
    best_oos = policy_oos_rounds[best_policy]
    for r in best_is:
        r["policy"], r["split"] = best_policy, "IS"
    for r in best_oos:
        r["policy"], r["split"] = best_policy, "OOS"
    df_is = pd.DataFrame(best_is)
    df_oos = pd.DataFrame(best_oos)
    df_all = pd.concat([df_is, df_oos], ignore_index=True)
    df_is.to_csv(OUT / "is_trades.csv", index=False)
    df_oos.to_csv(OUT / "oos_trades.csv", index=False)
    df_all.to_csv(OUT / "all_trades.csv", index=False)

    # best-policy legs with round ids
    best_legs = []
    for br in block_results:
        d = br[best_policy]
        best_legs.extend(d["is_legs"])
        best_legs.extend(d["oos_legs"])
    assign_round_ids(list(df_all.to_dict("records")), best_legs)
    pd.DataFrame(best_legs).to_csv(OUT / "legs.csv", index=False)

    # all-policy master trades (recomputability of per-policy numbers)
    master = []
    for pol in POLICIES:
        for r in policy_is_rounds[pol]:
            master.append({**r, "policy": pol, "split": "IS"})
        for r in policy_oos_rounds[pol]:
            master.append({**r, "policy": pol, "split": "OOS"})
    pd.DataFrame(master).to_csv(OUT / "trades_by_policy.csv", index=False)

    pd.DataFrame(block_rows).to_csv(OUT / "policy_comparison.csv", index=False)

    # ---- rolling 3-month aggregate (best policy) ----
    rolling_aggregate = []
    for i in range(len(block_results)):
        lo = max(0, i - 2)
        is_r = [rd for br in block_results[lo:i + 1] for rd in br[best_policy]["is_rounds"]]
        oos_r = [rd for br in block_results[lo:i + 1] for rd in br[best_policy]["oos_rounds"]]
        m_is = metrics.round_metrics(is_r)
        m_oos = metrics.round_metrics(oos_r)
        rolling_aggregate.append({
            "month": block_results[i]["block"], "window_months": 3,
            "is_trades": m_is["trades"], "is_win_rate": m_is["win_rate"], "is_net_pnl": m_is["net_pnl"],
            "oos_trades": m_oos["trades"], "oos_win_rate": m_oos["win_rate"], "oos_net_pnl": m_oos["net_pnl"],
            "both_above_60": bool(m_is["win_rate"] > WIN_THRESHOLD and m_oos["win_rate"] > WIN_THRESHOLD
                                  and m_is["trades"] >= MIN_TRADES and m_oos["trades"] >= MIN_TRADES),
        })

    blocks_gate_pass_by_policy = {p: int(sum(1 for br in block_results
                                             if br[p]["is_metrics"]["win_rate"] > WIN_THRESHOLD
                                             and br[p]["oos_metrics"]["win_rate"] > WIN_THRESHOLD
                                             and br[p]["is_metrics"]["trades"] >= MIN_TRADES
                                             and br[p]["oos_metrics"]["trades"] >= MIN_TRADES))
                                  for p in POLICIES}

    # ---- summary.json ----
    summary = {
        "protocol": {
            "data_root": str(specs.BYBIT_DATA_ROOT),
            "blocks": len(blocks),
            "protocol": "monthly strict-causal (pair protocol withdrawn: 2-month pair mixed future H1 data into earlier OOS)",
            "is_definition": "H1 of month (days 1-15)",
            "oos_definition": "H2 of month (days 16-end)",
            "gate_params": "frozen from artifacts/baseline_monthly/selected_params_by_block.json (IS-selected)",
            "policy_params_selected_on_is": {"A": [], "B": [], "C": ["trail_atr_mult"], "D": ["structure_lookback"]},
            "C_grid": list(C_TRAIL_GRID), "D_grid": list(D_LOOKBACK_GRID),
            "selection_objective": "max net_expectancy_wilson_lb on IS, min 20 IS trades",
            "win_threshold": WIN_THRESHOLD, "initial_equity": 100000.0,
            "fees": {"maker_bps": specs.MAKER_FEE_RATE * 1e4, "taker_bps": specs.TAKER_FEE_RATE * 1e4},
            "intrabar_mode": "conservative", "portfolio_mode": "batch",
        },
        "best_policy": best_policy,
        "best_policy_selection_note": "argmax over OOS net_expectancy_wilson_lb (reporting label only; no OOS refit)",
        "overall_is": policies[best_policy]["overall_is"],
        "overall_oos": policies[best_policy]["overall_oos"],
        "policies": policies,
        "cross_policy_A_vs_BCD": cross_policy(all_rounds),
        "gate": policies[best_policy]["gate"],
        "blocks_gate_pass": blocks_gate_pass_by_policy[best_policy],
        "blocks_gate_pass_by_policy": blocks_gate_pass_by_policy,
        "rolling_window_months": 3,
        "rolling_aggregate": rolling_aggregate,
        "latest_rolling_both_above_60": bool(rolling_aggregate[-1]["both_above_60"]) if rolling_aggregate else False,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    sel_out = {p: selected_by_block[p] for p in POLICIES}
    (OUT / "selected_params_by_block.json").write_text(json.dumps(sel_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- causality.json ----
    caus = {
        "feature_causality": causality.check_feature_causality("BTCUSDT", n_probe=3),
        "incremental_parity": causality.check_incremental_parity("BTCUSDT", start=50000, length=300),
        "swing_levels_causal": causality_test.swing_levels_causal(n_probe=6),
        "exit_decisions_causal_D": causality_test.exit_decisions_causal(policy="D", n_probe=2),
        "trade_causality_best_policy": causality.check_trade_causality(df_all.to_dict("records")),
    }
    caus["pass"] = bool(
        caus["feature_causality"]["pass"] and caus["incremental_parity"]["pass"]
        and caus["swing_levels_causal"]["pass"] and caus["exit_decisions_causal_D"]["pass"]
        and caus["trade_causality_best_policy"]["pass"])
    (OUT / "causality.json").write_text(json.dumps(caus, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- REPORT.md ----
    report = render_report(summary, caus, labels)
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")

    # ---- console ----
    print(json.dumps({
        "best_policy": best_policy,
        "overall_is": {k: policies[best_policy]["overall_is"][k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "overall_oos": {k: policies[best_policy]["overall_oos"][k] for k in ("trades", "win_rate", "net_pnl", "max_drawdown")},
        "blocks_gate_pass_by_policy": summary["blocks_gate_pass_by_policy"],
        "causality_pass": caus["pass"],
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2, ensure_ascii=False))


def _fmt_row(pol, policies):
    ism = policies[pol]["overall_is"]
    osm = policies[pol]["overall_oos"]
    tp = policies[pol]["tp1_path_oos"]
    return (f"| {pol} | {ism['win_rate']:.3f} | {osm['win_rate']:.3f} | {ism['net_pnl']:,.0f} | "
            f"{osm['net_pnl']:,.0f} | {ism['max_drawdown']:,.0f} | {osm['max_drawdown']:,.0f} | "
            f"{ism['right_tail_share']:.3f} | {osm['right_tail_share']:.3f} | "
            f"{tp.get('tp2_rate_all', 0):.3f} | {tp.get('tp2_rate_given_tp1', 0):.3f} |")


def render_report(summary, caus, labels) -> str:
    policies = summary["policies"]
    bp = summary["best_policy"]
    cross = summary["cross_policy_A_vs_BCD"]
    lines = []
    lines += [
        "# Branch 乙 (yi_exits) — exit mechanisms A/B/C/D report",
        "",
        "## Goal",
        "Record per-round MFE/MAE and the post-TP1 price path, then backtest four exit policies "
        "(A: first return to TP1 closes remaining; B: hold original SL to TP2; C: post-TP1 ATR "
        "trailing stop; D: post-TP1 structure stop at last confirmed swing high/low) on Bybit 15m "
        "rolling IS/OOS, with per-trade logs + params and no lookahead.",
        "",
        "## Commands",
        "```bash",
        "cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/yi-exits",
        "python3 branches/yi_exits/run.py",
        "python3 branches/yi_exits/causality_test.py   # standalone causality module",
        "```",
        "",
        "## Protocol",
        f"- {summary['protocol']['blocks']} monthly blocks 2022-01..2026-10; IS=H1 of month (days 1-15), OOS=H2 (days 16-end).",
        "- Gate params u_max/c_max/min_score frozen per month from baseline_monthly IS selection.",
        "- A/B: no extra params. C: trail_atr_mult in [0.5,0.6,0.7,0.8]. D: structure_lookback in [2,3].",
        "- Selection objective (IS only): max net_expectancy_wilson_lb, min 20 IS trades. Conservative intrabar.",
        "- **The earlier 2-month pair protocol is withdrawn (lookahead: OOS1 used params trained on future month2 H1 data). "
        "This report supersedes the pair-protocol run in `artifacts/branches/yi_exits/`.**",
        "",
        "## Results (overall, all 58 months)",
        "",
        "| policy | IS WR | OOS WR | IS net | OOS net | IS maxDD | OOS maxDD | IS rt | OOS rt | OOS TP2 rate | OOS TP2|TP1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pol in POLICIES:
        lines.append(_fmt_row(pol, policies))
    ra = summary.get("rolling_aggregate", [])
    last_rolling = ra[-1] if ra else {}
    lines += [
        "",
        f"**Best policy (reporting label, argmax OOS net_expectancy_wilson_lb): `{bp}`**",
        "",
        "## Gate verdict",
        f"- Months passing IS>60% and OOS>60% (min 20 trades each): "
        + ", ".join(f"{p}={summary['blocks_gate_pass_by_policy'][p]}" for p in POLICIES),
        f"- Overall gate (best policy {bp}): pass={summary['gate']['pass']}",
        f"- Latest 3-month rolling (best policy {bp}): IS WR={last_rolling.get('is_win_rate')}, "
        f"OOS WR={last_rolling.get('oos_win_rate')}, both>60%={summary.get('latest_rolling_both_above_60')}",
        "",
        "## TP1 post-path: does policy A exit early?",
        "",
        "On trades matched by (symbol, direction, entry_ts_ms), of the trades A closed via "
        "TP1_FALLBACK (first return to TP1):",
        "",
        "| other | matched | A fallback | other→TP2 | other→SL | other→trail | other→struct |",
        "|---|---|---|---|---|---|---|",
    ]
    for pol in ("B", "C", "D"):
        c = cross[pol]
        lines.append(f"| {pol} | {c['n_matched']} | {c['n_a_tp1_fallback']} | "
                     f"{c['of_fallback_other_reaches_tp2']} | {c['of_fallback_other_hits_sl']} | "
                     f"{c['of_fallback_other_trail_stop']} | {c['of_fallback_other_struct_stop']} |")
    lines += [
        "",
        "## Causality",
        f"- feature_causality pass: {caus['feature_causality']['pass']}",
        f"- incremental_parity pass: {caus['incremental_parity']['pass']}",
        f"- swing_levels_causal pass: {caus['swing_levels_causal']['pass']}",
        f"- exit_decisions_causal_D pass: {caus['exit_decisions_causal_D']['pass']}",
        f"- trade_causality pass: {caus['trade_causality_best_policy']['pass']}",
        f"- **overall: {caus['pass']}**",
        "",
        "## Limitations / negative findings",
        "- `LESSONS_TP_FITTING.md` referenced by the seed does not exist anywhere under SMC_v4; "
        "the frozen-geometry instruction (do not tune TP/SL/30-70) is taken from the README + seed instead.",
        "- Policy D structure stop: `compute_swing_levels` is causal (verified). The simulator raises "
        "the stop to the last confirmed swing low/high only when that level is beyond the current open; "
        "if price gaps through the swing level the stop is left at the original SL (documented design choice).",
        "- Conservative intrabar matching (SL wins on a tie bar) depresses C/D trailing/structure stops.",
        "- None of A/B/C/D is expected to clear the 60% win-rate gate; see verdict above.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
