#!/usr/bin/env python3
"""Render REPORT.md from factor artifacts and the Credal-style audit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc import specs  # noqa: E402

DEFAULT_OUT = specs.ARTIFACTS_DIR / "rework" / "factor_credal"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _ci(ci, nd=2):
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def render(out: Path) -> str:
    fs = _load(out / "factor_scores.json")
    sel = _load(out / "selected_factors.json")
    audit = _load(out / "credal_audit.json")
    meta = fs["meta"]
    pooled = fs["pooled_oos"]
    boot = fs["bootstrap"]
    null = fs["null_permutation"]
    unc = fs["uncertainty"]
    names = meta["catalog_names"]

    lines: list[str] = []
    add = lines.append
    add("# Causal Factor Mining + Credal-Style Overfit Audit (Bybit 15m)")
    add("")
    add(f"Generated from `{out}`. All experimental numbers below are computed by "
        "`branches/rework_factors/run_experiment.py` and re-checked by `credal_review.py`; "
        "no external results are claimed as reproduced.")
    add("")
    add("## 1. Sources and scope")
    add("")
    add("| Item | Source | Status | What it gave us |")
    add("|---|---|---|---|")
    add("| AlphaGPT repo | https://github.com/imbue-bit/AlphaGPT | verified (primary source read 2026-12-22) | Apache-2.0; Transformer + StackVM formula search; 12 operators; backtest reward; Solana/Postgres pipeline |")
    add("| AlphaGPT runtime | repo `requirements.txt`, `model_core/config.py` | verified files; runtime not benchmarked (inferred) | Python 3.10+/3.11, torch>=2.0, Postgres+Solana deps, TRAIN_STEPS=1000, BATCH_SIZE=8192, MAX_FORMULA_LEN=12 |")
    add("| Credal Transformer | https://arxiv.org/abs/2510.12137 (HTML: https://arxiv.org/html/2510.12137) | verified (abstract/HTML read 2026-12-22) | Credal Attention Mechanism with Dirichlet evidence, vacuity U=L/alpha0, OOD/abstention motivation |")
    add("| Credal Transformer runnability | arXiv paper | inferred: not runnable here | Paper describes architecture; no released pretrained checkpoint/code in the paper. Used as an audit design analogy only. |")
    add("")
    add("**AlphaGPT method (verified from repo files).** A Transformer generates a 12-token max formula "
        "sequence over 6 base features (12 in the advanced engineer), a StackVM executes the token sequence "
        "over a feature tensor, and `MemeBacktest` scores the resulting signal by median per-token net return "
        "with fees/slippage. A policy-gradient loop (with optional LoRD low-rank regularization) trains the "
        "generator. The repo's data/execution path is Solana meme-token oriented (Postgres, Birdeye, DexScreener, "
        "Jupiter) and `CATREADME.md` states no pretrained `best_meme_strategy.json` is shipped. "
        "**We did not train AlphaGPT's Transformer.** We implemented a bounded, explicit, causal grid over "
        "AlphaGPT-style features and operators on Bybit 15m perpetual OHLCV.")
    add("")
    add("**Credal Transformer mapping (verified method; inferred audit analogy).** The paper replaces softmax "
        "attention with a credal set parameterized by Dirichlet evidence, using vacuity (`L / alpha0`) and "
        "abstention on low-evidence/OOD inputs. Here we build an empirical credal set from 4 natural-year OOS "
        "folds x 4 symbols x day-block bootstrap draws: vacuity = share of estimates <= 0, credal width = "
        "p95-p05 of IC, and selection abstains unless IS evidence, OOS consistency, bootstrap, and a "
        "family-wise permutation guard all pass. This is **not** the Credal Transformer model.")
    add("")
    add("## 2. Experiment protocol")
    add("")
    add(f"- Data: Bybit USDT perpetuals 15m, symbols `{', '.join(meta['symbols'])}`, "
        f"`close_ms` range `{meta['data_start_close_ms']}` .. `{meta['data_end_close_ms']}` "
        "(governed parquet lake, OHLCV only; no funding or L2).")
    add(f"- Candidate grid: **{meta['factor_count']} factors** in `factor_catalog.csv` "
        "(momentum/reversal, volatility/ATR, volume/liquidity, SMC proxies, intraday seasonality, AlphaGPT operator combos).")
    add("- Strict causality: factors at bar `j` use only bars <= `j`; rolling z-scores/JUMP use rolling "
        "past statistics (no global median/MAD or `torch.roll` wrap).")
    add(f"- Label: `{meta['label_definition']}`; primary horizon H={meta['horizon_bars']} bars (1h), "
        f"decay checked at H={meta['horizons_for_decay']}.")
    add("- Non-overlapping 4-bar samples; entry/exit at next/future open avoids same-bar fills.")
    add(f"- Natural-year folds: test years `{meta['test_years']}`, expanding IS before each year; "
        f"IS/OOS purge >= H bars (`train_end = test_start - H*bar_ms`); OOS decisions start at `test_start`.")
    add(f"- Costs: {meta['cost_one_way_bps']:.2f} bps one-way = taker {meta['cost_assumption']['taker_fee_bps']:.1f} bps "
        f"+ explicit {meta['cost_assumption']['slippage_bps']:.1f} bps/side slippage; charged on |position change|; "
        "flat at start.")
    add("- IS-only selection per fold: require >=100 IS trades and IS net EV > 0 after cost; rank by |IS Spearman IC| then IS net EV; top 5. "
        "OOS is evaluated once with frozen IS orientation/median. If no factor passes the cost gate, the ensemble is cash.")
    add("- Blocks: 24 samples = one UTC day at 15m bars; bootstrap "
        f"{meta['bootstrap_draws']} draws (seed {meta['bootstrap_seed']}), block permutation null "
        f"{meta['permutation_draws']} draws (seed {meta['permutation_seed']}).")
    add("")
    add("## 3. Factor results")
    add("")
    add(f"**Survivors: {len(sel['survivors'])}** — {sel['meta']['abstention_note']}")
    add("")
    add("### 3.1 Per-fold IS selection and OOS ensemble")
    add("")
    add("| Fold | IS n | OOS n | IS eligible | Selected (IS) | Ensemble OOS net bps/trade | OOS trades | OOS hit rate |")
    add("|---|---:|---:|---:|---|---:|---:|---:|")
    for f in sel["folds"]:
        eo = f["ensemble_oos"]
        add(f"| {f['test_year']} | {f['n_is_samples']} | {f['n_oos_samples']} | "
            f"{f['selection']['eligible_count']} | {', '.join(f['selection']['selected']) or '(none)'} | "
            f"{_fmt(eo['net_ev_bps'])} | {eo['trades']} | {_fmt(eo['hit_rate'])} |")
    add("")
    add("### 3.2 Pooled OOS diagnostics (all candidates, descriptive; selection was IS-only)")
    add("")
    add("| Factor | Pooled OOS IC | Gross bps | Cost bps | Net bps | Positive folds (net/ic) | Bootstrap 95% CI net bps | P(net>0) | Familywise null pass |")
    add("|---|---:|---:|---:|---:|---|---:|---:|---|")
    for row in sel["top_candidates_by_pooled_oos_net_ev"]:
        nm = row["factor"]
        p = row["pooled_oos"]
        b = row["bootstrap"]
        add(f"| {nm} | {_fmt(p.get('ic_spearman', 0), 4)} | {_fmt(p['gross_ev_bps'])} | "
            f"{_fmt(p['cost_bps'])} | {_fmt(p['net_ev_bps'])} | "
            f"{p['positive_folds_net']}/4, {p['positive_folds_ic']}/4 | "
            f"{_ci(b['net_ev_bps_ci95'])} | {_fmt(b['p_net_ev_positive'], 3)} | "
            f"{row['null']['familywise_pass']} |")
    add("")
    # Highest IC factors and cost drag
    by_ic = sorted(
        names,
        key=lambda n: (-pooled[n].get("ic_spearman", 0.0), n),
    )[:8]
    add("### 3.3 Highest pooled OOS IC and cost drag")
    add("")
    add("| Factor | IC | Gross bps | Cost bps | Net bps | Positive folds net |")
    add("|---|---:|---:|---:|---:|---:|")
    for nm in by_ic:
        p = pooled[nm]
        add(f"| {nm} | {_fmt(p.get('ic_spearman', 0), 4)} | {_fmt(p['gross_ev_bps'])} | "
            f"{_fmt(p['cost_bps'])} | {_fmt(p['net_ev_bps'])} | {p['positive_folds_net']}/4 |")
    add("")
    add("### 3.4 IC decay (pooled OOS, Spearman IC by horizon)")
    add("")
    horizons = [str(h) for h in meta["horizons_for_decay"]]
    add("| Factor | " + " | ".join(f"H={h}" for h in horizons) + " |")
    add("|---|" + "|".join(["---:"] * len(horizons)) + "|")
    for nm in by_ic[:6]:
        d = pooled[nm].get("ic_decay", {})
        add(f"| {nm} | " + " | ".join(_fmt(d.get(h, 0.0), 4) for h in horizons) + " |")
    add("")
    add("### 3.5 Cost inclusion summary")
    add("")
    add(f"- Cost identity checked on {audit['checks']['cost_inclusion']['factors_checked']} factor/strategy columns; "
        f"factors with positive gross but non-positive net: "
        f"{audit['checks']['cost_inclusion']['factors_with_positive_gross_but_nonpositive_net']}.")
    add(f"- Pooled ensemble OOS: net {_fmt(pooled['ENSEMBLE_SELECTED']['net_ev_bps'])} bps/trade, "
        f"trades {pooled['ENSEMBLE_SELECTED']['trades']}, "
        f"bootstrap P(net>0)={_fmt(boot['ENSEMBLE_SELECTED']['p_net_ev_positive'], 3)}.")
    add("")
    add("## 4. Credal-style audit findings")
    add("")
    add(f"**Verdict:** {audit['verdict']}")
    add("")
    add("| Gate | Pass | Finding |")
    add("|---|---|---|")
    for k, v in audit["checks"].items():
        extra = ""
        if k == "label_maturity":
            extra = f"records={v['n_records_checked']}, max_lead_bars={v['max_lead_bars']}, off-by-H selftest={v['leaky_off_by_H_selftest_pass']}"
        elif k == "factor_causality":
            extra = f"symbol={v['symbol']}, probes={len(v['probes'])}, failures={v['n_failures']}"
        elif k == "purge_embargo":
            extra = f"failures={v['n_failures']}, min purge={v['purge_bars_required_min']} bars"
        elif k == "cost_inclusion":
            extra = f"cost one-way={v['cost_one_way_bps']:.2f} bps, cost-killed={v['factors_with_positive_gross_but_nonpositive_net']}"
        elif k == "regime_stability":
            extra = (f"mean IC vacuity={_fmt(v['mean_ic_symbol_fold_vacuity'], 3)}, "
                     f"median credal width={_fmt(v['median_ic_credal_width'], 4)}")
        elif k == "multiple_hypothesis_guard":
            extra = (f"null max|IC| p95={_fmt(v['null_max_abs_ic_p95'], 4)}, "
                     f"observed max|IC|={_fmt(v['max_observed_abs_pooled_ic'], 4)}, "
                     f"familywise pass={len(v['factors_familywise_pass'])}")
        elif k == "bootstrap_stability":
            extra = f"targets={len(v['targets'])}, draws={v['draws']}, failures={len(v['failures'])}"
        elif k == "is_only_selection":
            extra = f"failures={v['n_failures']}"
        elif k == "artifact_consistency":
            extra = f"mismatches={v['mismatch_count']}"
        add(f"| {k} | {v['pass']} | {extra} |")
    add("")
    add("**Credal metrics:**")
    add(f"- Factors with positive OOS IC in all 4 folds: "
        f"{', '.join(audit['credal_audit_findings']['factors_positive_oos_ic_all_4_folds']) or '(none)'}")
    add(f"- Factors with positive OOS net EV in all 4 folds: "
        f"{', '.join(audit['credal_audit_findings']['factors_positive_oos_net_all_4_folds']) or '(none)'}")
    add(f"- Factors passing family-wise permutation null: "
        f"{', '.join(audit['credal_audit_findings']['familywise_permutation_pass']) or '(none)'}")
    add("")
    boot_t = audit["checks"]["bootstrap_stability"]["targets"]
    if boot_t:
        add("| Bootstrap target | Seed1 CI95 | Seed2 CI95 | CI overlap | P(net>0) s1/s2 | Vacuity s1/s2 |")
        add("|---|---|---|---|---|---|")
        for nm, v in boot_t.items():
            add(f"| {nm} | {_ci(v['seed1_net_ev_bps_ci95'])} | {_ci(v['seed2_net_ev_bps_ci95'])} | "
                f"{v['ci_overlap']} | {_fmt(v['seed1_p_positive'], 3)}/{_fmt(v['seed2_p_positive'], 3)} | "
                f"{_fmt(v['vacuity_seed1'], 3)}/{_fmt(v['vacuity_seed2'], 3)} |")
        add("")
    add("## 5. Surprises and negative findings")
    add("")
    add("- **AlphaGPT reference code is not causal as written.** Its `robust_norm` uses full-series median/MAD, "
        "`_op_jump` uses full-series mean/std, and `torch.roll` wraps boundaries. Direct reuse on Bybit would leak "
        "future statistics; this experiment reimplemented rolling causal versions.")
    add("- **Positive IC is not enough after costs.** Several factors have stable positive OOS rank IC across all "
        "four folds (e.g. `rsi14_reversal`) but lose after turnover/fees; selection requires positive IS net EV, "
        "and most folds have no eligible factor at all.")
    add(f"- **Selected 2023 factor failed OOS.** `hour_sin` was the only 2023 IS cost-gate pass; its ensemble OOS "
        f"net EV was {_fmt(sel['folds'][0]['ensemble_oos']['net_ev_bps'])} bps/trade with "
        f"{sel['folds'][0]['ensemble_oos']['trades']} trades, so abstention is the honest outcome.")
    add("- **No factor survives all pre-registered gates.** The result is a negative finding, not a claimed edge.")
    add("")
    add("## 6. What is not possible / limitations")
    add("")
    add("- No pretrained Credal Transformer and no official runnable detector from the paper; no guaranteed proof of no overfit.")
    add("- AlphaGPT RL search was not executed (repo targets Solana meme data and needs Postgres/Birdeye/Solana services; "
        "no pretrained formula policy is shipped). Our grid is a bounded hand-built operator/feature family, not RL search.")
    add("- Only 4 symbols, 4 annual OOS folds, 62 candidates, OHLCV only; no funding, orderbook/L2, queue position, or maker-fill modeling.")
    add("- Cost uses Bybit taker 5.5 bps + explicit 1 bp/side slippage; alternative fee/slippage regimes can change borderline factors.")
    add("")
    add("## 7. Next-round actions")
    add("")
    add("1. Test turnover controls (hysteresis/deadband, quantile gating, longer H=8/16 holds) on factors with persistent "
        "OOS IC (`rsi14_reversal`, `neg_ret1`, `mom_accel`, `atr_pct`) strictly inside the same purged IS/OOS protocol.")
    add("2. Build a cross-sectional 4-symbol long/short portfolio with rank weights and turnover penalties; "
        "compare against per-symbol sign baseline and report net EV/Sharpe after costs.")
    add("3. Expand universe (more Bybit perps) and folds (monthly/yearly), plus funding-rate and L2/slippage data; "
        "increase block-bootstrap/permutation draws for tighter multiplicity thresholds.")
    add("4. Add a Credal-style abstention gate directly into the selection objective (low vacuity + familywise null pass), "
        "and run deflated Sharpe / White reality-check style multiple-testing diagnostics on a wider candidate pool.")
    add("5. Revisit AlphaGPT only with a causalized data pipeline and IS-only RL training; do not reuse its reference "
        "global-normalization/JUMP operators or its stale/wrapping `torch.roll` features.")
    add("")
    add("## 8. Reproduction and artifacts")
    add("")
    add("```bash")
    add(f"cd {Path(__file__).resolve().parents[2]}")
    add("OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 branches/rework_factors/run_experiment.py")
    add("OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 branches/rework_factors/credal_review.py")
    add("python3 branches/rework_factors/render_report.py")
    add("```")
    add("")
    add(f"- Shared artifacts: `{out}`")
    add("- `factor_catalog.csv`, `factor_scores.json`, `selected_factors.json`, `credal_audit.json`, `REPORT.md`")
    add("- Code: `branches/rework_factors/` (`factors.py`, `pipeline.py`, `run_experiment.py`, `credal_review.py`, `render_report.py`)")
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--copy-to-branch", action="store_true", default=True)
    args = ap.parse_args()
    text = render(args.out)
    report_path = args.out / "REPORT.md"
    report_path.write_text(text, encoding="utf-8")
    if args.copy_to_branch:
        (Path(__file__).resolve().parent / "REPORT.md").write_text(text, encoding="utf-8")
    print(f"wrote {report_path} and worktree copy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
