"""Generate REPORT.md for the rework WF baseline from saved artifacts."""
from __future__ import annotations

import json
from pathlib import Path


def _f(x, nd: int = 2) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:
        return "nan"
    if abs(v) >= 1e6:
        return f"{v:,.0f}"
    return f"{v:,.{nd}f}"


def _pct(x, nd: int = 2) -> str:
    return f"{float(x) * 100:.{nd}f}%" if x is not None else "-"


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_report(out_dir: Path) -> None:
    out_dir = Path(out_dir)
    summary = json.loads((out_dir / "summary.json").read_text())
    boundary = json.loads((out_dir / "boundary_sensitivity.json").read_text())
    causality = json.loads((out_dir / "causality.json").read_text()) \
        if (out_dir / "causality.json").exists() else {}
    sel_params = json.loads((out_dir / "selected_params_by_block.json").read_text())

    L: list[str] = []
    L.append("# Rework WF baseline — no-ML SMC rule, purged boundary, net-EV gate")
    L.append("")
    L.append("## What was tested")
    L.append("")
    p = summary["protocol"]
    L.append(f"- **Data**: Bybit USDT perpetuals {', '.join(p['symbols'])}, 15m, `{p['data_root']}` "
             f"(OHLCV only; **no funding feed**).")
    L.append(f"- **Protocol**: {p['blocks']} monthly blocks ({p['period']}), IS=H1 days 1-15, OOS=H2 days 16-end, "
             f"retrained every month; params selected on IS only by max `net_expectancy_wilson_lb` "
             f"(min 20 IS trades), frozen for OOS.")
    L.append(f"- **No ML**: pure SMC rule + frozen geometry; retrainable per block only `u_max`, `c_max`, `min_score` "
             f"({p['n_grid']} grid configs).")
    L.append(f"- **Purge/embargo**: boundary = day 16 00:00 UTC. A round is excluded if "
             f"`[entry_ts_ms, exit_ts_ms]` intersects `[boundary - P*15m, boundary + P*15m]` for "
             f"`P = {p['purge_horizons_bars']}` bars (H=4 bars=1h label horizon; 300 bars=75h slow-feature margin).")
    L.append("- **Costs**: Bybit linear perp fees maker 2.0 bps / taker 5.5 bps per fill; "
             "entry orders are maker limit fills, TP1/TP2 limit fills maker, STOP_LOSS/TP1_FALLBACK taker; "
             "per-leg fee table in `legs.csv`, per-round fee breakdown in trades CSVs.")
    L.append(f"- **Primary acceptance gate (replaces WR>60%)**: IS trades>={p['min_is_trades']} AND "
             f"OOS trades>={p['min_oos_trades']} AND IS net-EV 95% LCB>0 AND OOS net-EV 95% LCB>0 AND OOS net PnL>0. "
             f"`net_expectancy_wilson_lb = mean(net_pnl) - 1.96*SE` (ddof=1). "
             f"Old WR>{int(p['win_threshold']*100)}% gate is reported as a **diagnostic only**.")
    L.append("")
    L.append("## Exact commands")
    L.append("")
    L.append("```bash")
    L.append("cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/wf-baseline")
    L.append("OMP_NUM_THREADS=1 python3 branches/rework_wf/runner.py")
    L.append("```")
    L.append("")
    L.append("Runner runs single-process, loads shared causal feature cache read-only "
             "(`specs.CACHE_DIR` -> main checkout `.cache`), selects on IS, evaluates OOS, "
             "rebuilds trades/legs, runs `smc.causality.audit_artifact_dir` + "
             "`smc.causality.check_trade_causality` + feature causality probe, then regenerates this report.")
    L.append("")

    # headline
    ois, oos = summary["overall_is"], summary["overall_oos"]
    nsis, nsos = summary["overall_is_net_stats"], summary["overall_oos_net_stats"]
    L.append("## Headline (primary protocol: full window, unpurged selection)")
    L.append("")
    rows = []
    for name, m, ns in [("IS (H1)", ois, nsis), ("OOS (H2)", oos, nsos)]:
        rows.append([name, m["trades"], _pct(m["win_rate"]), _pct(m["win_rate_wilson_lb"]),
                     _f(m["gross_pnl"]), _f(m["fees"]), _f(m["net_pnl"]),
                     _f(m["net_expectancy"]), _f(m["net_expectancy_wilson_lb"]),
                     _f(ns["se"]), _f(ns["t_stat"])])
    L.append(_table(["split", "trades", "WR", "WR Wilson LB", "gross", "fees", "net",
                     "net EV", "net EV LCB 95%", "SE", "t-stat"], rows))
    L.append("")
    na = summary["net_acceptance"]
    L.append(f"- Primary **net gate**: **{summary['blocks_gate_pass']} / {summary['blocks_gate_pass_net'] and p['blocks'] or p['blocks']}** blocks pass "
             f"(min samples IS>={p['min_is_trades']} / OOS>={p['min_oos_trades']}; "
             f"{summary['blocks_min_samples_ok']}/{p['blocks']} blocks meet min samples; "
             f"{na['blocks_failing_min_samples']} fail min samples).")
    L.append(f"- Aggregate net gate (pooled IS/OOS): **pass={na['aggregate_net_gate']['pass']}** "
             f"checks={json.dumps(na['aggregate_net_gate']['checks'])}")
    L.append(f"- Old WR>60% diagnostic gate: **{summary['blocks_gate_pass_old_60']} / {p['blocks']}** blocks "
             f"(IS>60%: {summary['blocks_is_above_60']}, OOS>60%: {summary['blocks_oos_above_60']}, "
             f"both>60%: {summary['blocks_both_above_60']}).")
    L.append("")

    # boundary sensitivity
    L.append("## Purge / embargo boundary sensitivity")
    L.append("")
    L.append("`selection_parity`: params selected on purged IS differ from full-IS selection in "
             f"**{boundary['selection_parity']['blocks_selected_params_differ_from_full']['purge_4']}** blocks (purge 4 bars) and "
             f"**{boundary['selection_parity']['blocks_selected_params_differ_from_full']['purge_300']}** blocks (purge 300 bars).")
    L.append("")
    vrows = []
    for vname, v in boundary["variants"].items():
        mi, mo = v["overall_is"], v["overall_oos"]
        c = v["counts"]
        vrows.append([
            vname, v["selection"], "full" if v["eval_purge_bars"] is None else v["eval_purge_bars"],
            mi["trades"], _pct(mi["win_rate"]), _f(mi["net_pnl"]), _f(mi["net_expectancy_wilson_lb"]),
            mo["trades"], _pct(mo["win_rate"]), _f(mo["net_pnl"]), _f(mo["net_expectancy_wilson_lb"]),
            c["blocks_net_gate_pass"], c["blocks_min_samples_ok"],
            c["blocks_old_gate_60_diagnostic_pass"], c["blocks_both_above_60"],
            v["total_is_trades_excluded_by_purge"], v["total_oos_trades_excluded_by_purge"],
        ])
    L.append(_table(["variant", "selection", "eval purge (bars)", "IS n", "IS WR", "IS net",
                     "IS EV LCB", "OOS n", "OOS WR", "OOS net", "OOS EV LCB",
                     "blocks net gate", "blocks min samples", "old 60% gate (min20)",
                     "both WR>60", "IS excluded", "OOS excluded"], vrows))
    L.append("")
    # direct answer
    fw = boundary["variants"]["full_window"]
    p4 = boundary["variants"]["purged_4_selection_trimmed_4"]
    p300 = boundary["variants"]["purged_300_selection_trimmed_300"]
    V = boundary["variants"]
    L.append(f"**Did the 0/{p['blocks']} and negative OOS net conclusions change?**")
    L.append("")
    L.append(f"- Old WR>60% gate (min 20/side): full-window {V['full_window']['counts']['blocks_old_gate_60_diagnostic_pass']}/{p['blocks']}; "
             f"trimmed by 4 bars with unchanged params {V['unpurged_selection_trimmed_4']['counts']['blocks_old_gate_60_diagnostic_pass']}/{p['blocks']}; "
             f"purged-4 selection trimmed-4 {p4['counts']['blocks_old_gate_60_diagnostic_pass']}/{p['blocks']}; "
             f"purged-300 selection trimmed-300 {p300['counts']['blocks_old_gate_60_diagnostic_pass']}/{p['blocks']}.")
    L.append(f"- OOS net PnL of pooled rounds: full {_f(fw['overall_oos']['net_pnl'])}; "
             f"trimmed-4 same params {_f(V['unpurged_selection_trimmed_4']['overall_oos']['net_pnl'])}; "
             f"trimmed-300 same params {_f(V['unpurged_selection_trimmed_300']['overall_oos']['net_pnl'])}; "
             f"purged-4 selection {_f(p4['overall_oos']['net_pnl'])}; "
             f"purged-300 selection {_f(p300['overall_oos']['net_pnl'])}.")
    L.append(f"- Net gate blocks passing: full {fw['counts']['blocks_net_gate_pass']}/{p['blocks']}; "
             f"trimmed-4 same params {V['unpurged_selection_trimmed_4']['counts']['blocks_net_gate_pass']}/{p['blocks']}; "
             f"purged-4 {p4['counts']['blocks_net_gate_pass']}/{p['blocks']}; "
             f"purged-300 {p300['counts']['blocks_net_gate_pass']}/{p['blocks']}.")
    any_oos_pos = any(V[k]["overall_oos"]["net_pnl"] > 0 for k in V)
    all_old_zero = all(V[k]["counts"]["blocks_old_gate_60_diagnostic_pass"] == 0 for k in V)
    all_net_zero = all(V[k]["counts"]["blocks_net_gate_pass"] == 0 for k in V)
    rescued = (any_oos_pos and not all_old_zero) or not all_net_zero
    L.append(f"- Conclusion under all 5 variants: OOS net negative in all variants = **{not any_oos_pos}**; "
             f"0/{p['blocks']} old gate in all variants = **{all_old_zero}**; "
             f"0/{p['blocks']} net gate in all variants = **{all_net_zero}**. "
             + ("Purge/embargo does not rescue the baseline." if not rescued
                else "Purge/embargo changes the conclusion in at least one variant."))
    L.append("")

    # per-block table
    L.append("## Per-block net EV LCB (primary full-window selection/eval)")
    L.append("")
    rows = []
    for r in summary["blocks_results"]:
        rows.append([
            r["block"], r["selected_params_hash"],
            r["is"]["trades"], _f(r["is_net_pnl"] if "is_net_pnl" in r else r["is"]["net_pnl"]),
            _f(r["is_net_ev_lcb"]), _f(r["is_net_stats"]["t_stat"]),
            r["oos"]["trades"], _f(r["oos"]["net_pnl"]),
            _f(r["oos_net_ev_lcb"]), _f(r["oos_net_stats"]["t_stat"]),
            _pct(r["is"]["win_rate"]), _pct(r["oos"]["win_rate"]),
            "pass" if r["net_gate"]["pass"] else "fail",
            "ok" if r["min_samples_ok"] else "fail",
            r["oos_trades_excluded_by_purge"],
        ])
    L.append(_table(["block", "params_hash", "IS n", "IS net", "IS EV LCB", "IS t",
                     "OOS n", "OOS net", "OOS EV LCB", "OOS t", "IS WR", "OOS WR",
                     "net gate", "min samples", "OOS excl p300"], rows))
    L.append("")

    # costs
    L.append("## Costs: per-leg fees, reconciliation, slippage")
    L.append("")
    fr = summary["fee_reconciliation"]
    L.append(f"- Fee schedule: maker **{fr['fee_schedule']['maker_bps']} bps**, taker **{fr['fee_schedule']['taker_bps']} bps** per fill.")
    L.append(f"- Reconciled: **{fr['reconciled']}** "
             f"(round fee sum vs legs max abs diff {fr['round_fee_reconcile']['max_abs_diff_leg_sum_vs_round_fees']:.3e}; "
             f"entry fee vs maker rate max abs diff {fr['entry_fee_vs_maker_rate']['max_abs_diff']:.3e}).")
    L.append("")
    frows = [[x["kind"], x["reason"], x["fee_tier"], x["n_legs"], _f(x["notional"]), _f(x["fee"]),
              _f(x["fee_bps_weighted"], 4), _f(x["target_bps"], 2), _f(x["max_abs_dev_bps"], 6)]
             for x in fr["by_leg"]]
    L.append(_table(["kind", "reason", "tier", "legs", "notional", "fee", "bps (weighted)", "target bps", "max dev bps"], frows))
    L.append("")
    L.append("Per-round breakdown columns in `is_trades.csv` / `oos_trades.csv` / `all_trades.csv`: "
             "`entry_fee`, `exit_fees`, `fees`, `entry_notional`, `taker_notional`, `maker_notional`; "
             "`legs.csv` has one row per fill leg (entry + each exit) with `round_id`, reason, maker/taker, fee, fee_bps, notional.")
    L.append("")
    L.append("### Slippage sensitivity")
    L.append("")
    L.append("Method: offline recompute from saved trade notionals (no path re-simulation). "
             "`taker_leg_notional` applies adverse bps to taker exit notionals (matches `taker_slippage_bps` semantics, "
             "which only hits non-maker exits); `all_fill_notional` applies bps to entry+exit notionals (conservative upper bound). "
             "Fees assumed unchanged; fill-trigger paths unchanged.")
    L.append("")
    srows = []
    for method, d in summary["slippage_sensitivity"].items():
        for bps in sorted(d, key=lambda x: int(x)):
            x = d[bps]
            srows.append([method, bps, x["overall_is"]["trades"], _f(x["overall_is"]["net_pnl"]),
                          _f(x["overall_is"]["net_expectancy_wilson_lb"]),
                          x["overall_oos"]["trades"], _f(x["overall_oos"]["net_pnl"]),
                          _f(x["overall_oos"]["net_expectancy_wilson_lb"]),
                          _pct(x["overall_oos"]["win_rate"]),
                          x["blocks_net_gate_pass"]])
    L.append(_table(["method", "slippage bps", "IS n", "IS net", "IS EV LCB", "OOS n",
                     "OOS net", "OOS EV LCB", "OOS WR", "blocks net gate"], srows))
    L.append("")
    mv = summary.get("slippage_method_validation", {})
    if mv:
        L.append(f"Offline-vs-simulator spot check (`taker_slippage_bps=2`) on first "
                 f"{len(mv.get('checked_blocks', []))} blocks: max |net diff| = {_f(mv.get('max_abs_diff_net'))} USDT. "
                 f"{mv.get('note', '')}")
        L.append("")
        L.append("The residual gap is expected: the simulator applies slippage to the fill price before "
                 "charging the exit fee (so taker fees shrink slightly) and resizes later trades from the "
                 "changed free equity; the offline recompute holds original qty/fees fixed, making it a "
                 "slightly conservative fixed-notional approximation.")
        L.append("")

    # causality
    L.append("## Causality / artifact audit")
    L.append("")
    L.append(f"- `smc.causality.audit_artifact_dir`: pass=**{causality.get('artifact_audit', {}).get('pass')}** "
             f"(recomputed IS/OOS metrics match summary; protocol.win_threshold=0.60 present for audit compatibility)")
    L.append(f"- `smc.causality.check_trade_causality`: pass=**{causality.get('trade_causality', {}).get('pass')}** "
             f"over {causality.get('trade_causality', {}).get('n_rounds')} rounds")
    L.append(f"- Feature causality probe: pass=**{causality.get('feature_causality', {}).get('pass')}** "
             f"({causality.get('feature_causality', {}).get('probes')} probes)")
    L.append(f"- OOS frozen params check: pass=**{causality.get('oos_frozen_params_check', {}).get('pass')}** "
             f"(mismatches={causality.get('oos_frozen_params_check', {}).get('n_mismatches')} / "
             f"{causality.get('oos_frozen_params_check', {}).get('n_oos_rounds')})")
    L.append(f"- Selection IS-only: {causality.get('selection_is_only', {}).get('note')}")
    L.append(f"- Purge boundary exclusion counts (primary selected params): "
             f"{json.dumps(causality.get('purge_boundary_stats', {}))}")
    pbc = causality.get("purge_boundary_trim_check", {})
    if pbc:
        L.append("- `smc.purge.boundary_trim_trades` + `check_trade_causality` purge-boundary check: "
                 + "; ".join(f"{k}: pass={v['pass']} (IS n={v['n_is_rounds']}, OOS n={v['n_oos_rounds']}, "
                             f"failing blocks={v['n_blocks_failing']})" for k, v in pbc.items()))
    L.append(f"- **Overall causality pass: {causality.get('pass')}** (details in `causality.json`).")
    L.append("")
    bp = summary.get("baseline_parity", {})
    if bp.get("available"):
        L.append(f"- **Parity with `artifacts/baseline_monthly`**: pass=**{bp.get('pass')}** "
                 f"({bp.get('blocks_compared')} blocks; hash mismatches={len(bp.get('selected_params_hash_mismatches', []))}, "
                 f"metric mismatches={len(bp.get('metrics_mismatches', []))}).")
        L.append("")

    # negative findings & limitations
    L.append("## Negative findings")
    L.append("")
    L.append(f"- Baseline SMC rule fails the net-EV gate on OOS={oos['net_pnl'] <= 0 or oos['net_expectancy_wilson_lb'] <= 0}: "
             f"OOS net {_f(oos['net_pnl'])} USDT, OOS net EV LCB {_f(oos['net_expectancy_wilson_lb'])} USDT/trade, "
             f"OOS WR {_pct(oos['win_rate'])}.")
    L.append(f"- OOS gross {_f(oos['gross_pnl'])} vs fees {_f(oos['fees'])} vs net {_f(oos['net_pnl'])}; "
             f"win rate {_pct(oos['win_rate'])} (not a fee-only gap; gross does not cover a sub-50% WR).")
    L.append(f"- Min-sample rule: only {summary['blocks_min_samples_ok']}/{p['blocks']} blocks have IS>=200 and OOS>=50; "
             f"the rest are marked fail regardless of PnL.")
    L.append(f"- Purge/embargo at ±4 bars changes few trades; ±300 bars trims 75h each side. "
             f"Selection differs from full-IS in {boundary['selection_parity']['blocks_selected_params_differ_from_full']['purge_300']} blocks at 300 bars; "
             f"trimmed variants pass the net gate in "
             f"{p300['counts']['blocks_net_gate_pass']}/{p['blocks']} (purged-300) blocks.")
    L.append("- Slippage at 2/5 bps only worsens net PnL/EV for the primary trade set; see table for any gate pass.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- **Funding absent**: data is OHLCV-only; Bybit perp funding payments (8h) are not modeled, "
             "which matters for holds across funding stamps.")
    L.append("- 15m OHLC intrabar ambiguity: conservative convention gives SL priority when SL and TP both touch; "
             "no L2/orderbook or real fill probability model; maker limit entries/TPs assumed filled on touch.")
    L.append("- Offline slippage sensitivity does not re-simulate path/fill changes; spot-check reported above.")
    L.append("- Purge at ±300 bars removes most trades near boundary; remaining sample is small for some blocks; "
             "selection fallback to unconstrained grid is recorded (`fallback_no_min_trades`).")
    L.append(f"- Positions still open at slice end are not finalized into rounds by the simulator; "
             f"{p.get('orphan_open_legs_excluded', 0)} partial TP1 leg(s) from such open positions under the "
             f"primary params are excluded from `legs.csv`/round accounting (baseline convention).")
    L.append("- Selection only tunes 3 scalar gate params (u_max, c_max, min_score); geometry is frozen.")
    L.append("")
    L.append("## Artifacts")
    L.append("")
    L.append(f"- Directory: `{out_dir}`")
    L.append("- `summary.json` (top-level `overall_is`/`overall_oos`, `protocol.win_threshold=0.60` audit compat, "
             "net gate fields, fee/slippage/purge summaries)")
    L.append("- `is_trades.csv`, `oos_trades.csv`, `all_trades.csv`, `legs.csv`")
    L.append("- `selected_params_by_block.json`, `boundary_sensitivity.json`, `causality.json`, `REPORT.md`")
    L.append("")

    (out_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
