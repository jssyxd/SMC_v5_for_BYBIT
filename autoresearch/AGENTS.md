# Repository Guidelines

## Project Overview

`SMC_v4` (origin: `https://github.com/jssyxd/SMC_v4`) is a NautilusTrader event-driven
15-minute SMC trend-pullback strategy with a Dirichlet evidential uncertainty gate and
portfolio-level position coordination for OKX USDT perpetuals (BTC / ETH / SOL / BNB).
The active workspace `W:/SMC-bybit-Grok` holds the task contract (`1.role-and-rules.txt`
.. `6.output-requirements.txt`), the `BYBIT-DEMO-001` live-trade export, and the
benchmark/port harness for migrating the strategy to Bybit USDT-linear perpetuals.

Relevant locations (Windows):

| Path | Purpose |
|---|---|
| `W:/SMC_Bybit/SMC_v4` | Git clone of the OKX repo; `strategy/` live trader, `v5/` deployed v5, OKX backtest/repro, dashboard, deploy, reports |
| `W:/SMC_Bybit/bybit_lab` | Bybit research lab: causal features, fast bar simulator, Nautilus parity engine, rolling IS/OOS protocol, branch experiments, artifacts |
| `W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals` | Sole allowed Bybit OHLCV lake (15m/30m/1h/4h, 2021-12-21 .. 2026-12-21, 175,295 15m bars/symbol, 0 grid gaps, OHLCV only) |
| `W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate` | Bybit funding-rate parquet per symbol (not yet consumed by the simulator) |
| `W:/SMC_bybit/Grok/env.md` (`W:/SMC-bybit-Grok/env.md`) | Plaintext credentials — never copy into code, docs, commits, or reports |

Current evidence state: prior Bybit work (baseline v5 + 5 research branches + rework suites)
concluded **NO-GO** under the old 60% win-rate gate; recent two-slice causal ML-gate results
are positive but not statistically significant (S2 OOS: 19 trades, EV +255 USDT, LCB −321).
The task contract now forbids win rate as a gate and requires net-expectancy 95% LCB > 0,
PF > 1.2, Sharpe/Calmar, max-DD cap, rolling 3-month stability, and a minimum trade count.

## Architecture & Data Flow

**Strategy decision chain (one full pass per 15m bar close, shared by OKX live and Bybit lab):**

1. Pending limit order timeout: cancel after 3 bars unfilled.
2. Manage open position: SL, TP1 (30% at 1.5R), TP2 (70% at 2.0R), then v5 policy-A
   fallback (after trading strictly beyond TP1, a return to TP1 closes the runner at market).
3. Per-symbol 3-loss streak → 48-bar (12h) cooldown.
4. Portfolio cap: at most 4 concurrent positions; 1-second batch flush on OKX.
5. Score (100 pts): 30 trend alignment + 25 volume expansion + 15 CLV + 15 ATR ratio
   [0.45, 2.0] + 15 EMA20 pullback. `min_score` = 60/60/58/60 (BTC/ETH/SOL/BNB).
6. Dirichlet evidence filter (K=3): pass iff `u ≤ u_max` (0.30), `C < c_max` (0.30),
   `max(b) ≥ 0.50`.
7. Sizing: `risk_pct=1%` of free margin, 3× leverage, margin cap 90% of free equity,
   max 500 contracts; OKX uses contracts/`ctVal`; Bybit uses qty steps
   (BTC 0.001 / ETH 0.01 / SOL 0.1 / BNB 0.01) and min notional 5 USDT.
8. Entry: GTC limit at `close ∓ 0.20×ATR14`; fills only on bars `t+1..t+3`, never bar `t`.
9. SL/TP geometry: `R = max(1.5×ATR14, 0.5% × entry)`; TP1 = 1.5R (30%), TP2 = 2.0R (70%),
   v5 has no breakeven move (v4 moved SL to entry after TP1).

**Bybit data flow:**

```text
governed Bybit parquet (15m/1h/4h)
  -> smc.data.compute_raw_features / load_higher_tf   (strictly causal EMA/ATR/score/u/C/b)
  -> smc.simulator.MarketData (aligned 15m close_ms grid)
  -> smc.simulator.SMCBacktester  [or branches/rework_nautilus native Nautilus strategy]
  -> round / leg trade dicts
  -> smc.metrics.round_metrics, smc.purge boundary/embargo, rolling monthly blocks
  -> artifacts/<...>/{summary.json, is_trades.csv, oos_trades.csv, all_trades.csv, REPORT.md}
```

**Key architectural split:** the OKX repo is the production Nautilus live node
(`strategy/smc_live_trader_logparams.py` uses the Nautilus OKX adapter, REST warmup, OKX
state files); `bybit_lab/smc` is a vectorized causal research engine with a fast bar
simulator and a native Nautilus Bybit-parity strategy (`branches/rework_nautilus/strategy.py`).

## Key Directories

- `W:/SMC_Bybit/SMC_v4/strategy/` — OKX live trader (`smc_live_trader_logparams.py`),
  archived v2, OKX `frozen_params.py`.
- `W:/SMC_Bybit/SMC_v4/v5/` — deployed v5 (target-price exits 30/70 + TP1 fallback),
  configs, deploy compose/systemd, dashboard, strategy.
- `W:/SMC_Bybit/SMC_v4/backtest/` — OKX log-reproduction suite: `smc_core.py`,
  `smc_backtest.py`, warmup/signal parity, report builders.
- `W:/SMC_Bybit/SMC_v4/data/live_trades/` — `OKX-DEMO-001_trades.csv`,
  `OKX-DAYUAN-001_trades.csv`, `BYBIT-DEMO-001_trades.csv`.
- `W:/SMC_Bybit/SMC_v4/reports/` — reproduction and Bybit/OKX 4-SL audit reports.
- `W:/SMC_Bybit/bybit_lab/smc/` — core library: `specs.py`, `data.py`, `params.py`,
  `simulator.py`, `nautilus_engine.py`, `rolling.py`, `metrics.py`, `purge.py`, `causality.py`.
- `W:/SMC_Bybit/bybit_lab/branches/` — experiment branches (each owns its subdirectory):
  `rework_wf`, `rework_online`, `rework_e2e`, `rework_exits`, `rework_factors`,
  `rework_nautilus`, `rework_year`, plus original `jia_tp2_market`, `yi_exits`,
  `bing_online`, `ding_mtf`, `wu_e2e`. `rework_slices` lives only in the worktree
  `.herd-dispatch/worktrees/slice-core/branches/rework_slices/`.
- `W:/SMC_Bybit/bybit_lab/scripts/` — CLI entrypoints (baseline, audit, Nautilus validation,
  demo reconcile, quant stack prototype).
- `W:/SMC_Bybit/bybit_lab/tests/` — pytest foundation/purge tests; `formal/` — TLA+ model.
- `W:/SMC_Bybit/bybit_lab/artifacts/` — generated results (not committed); `docs/` — reports.
- `W:/SMC-bybit-Grok/` — task files, `autoresearch.sh` benchmark, `AGENTS.md`.

## Development Commands

Environment (verified on this host): Python 3.12.9 with pandas 2.3.3, numpy 2.5.1,
scikit-learn 1.9.0, pyarrow 25.0.1, nautilus_trader 1.219.0.

`bybit_lab/smc/specs.py` defaults to Linux paths (`/home/da/桌面/iflow/...`). On Windows
always export these before running bybit_lab:

```bash
export BYBIT_DATA_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals'
export BYBIT_LAB_MAIN='W:/SMC_Bybit/bybit_lab'
export BYBIT_LAB_SHARED='W:/SMC_Bybit/bybit_lab'
export BYBIT_LAB_CACHE='W:/SMC_Bybit/bybit_lab/.cache'
export BYBIT_LAB_ARTIFACTS='W:/SMC_Bybit/bybit_lab/artifacts'
export BYBIT_DEMO_CSV='W:/SMC-bybit-Grok/BYBIT-DEMO-001_trades.csv'
```

Commands from `W:/SMC_Bybit/bybit_lab`:

```bash
python scripts/run_baseline_monthly.py        # 58-month strict IS=H1 / OOS=H2 baseline
python scripts/run_demo_reconcile.py          # BYBIT-DEMO-001 post-hoc reconciliation (never fit)
python scripts/run_audit.py                   # causality + artifact consistency audit
python scripts/run_nautilus_validation.py     # simulator vs Nautilus parity
python -m pytest tests/test_foundation.py tests/test_purge.py -q
python -m pytest -q tests/test_purge.py branches/rework_e2e/test_data_stream.py \
  branches/rework_online/tests/test_label_maturity.py
python branches/rework_nautilus/checks.py     # native-order synthetic checks (no data lake)
python scripts/collect_branch_results.py
```

Commands from `W:/SMC_Bybit/SMC_v4` (OKX side):

```bash
python data/ingest_okx_trades_15m.py --download --workers 8
python data/ingest_okx_trades_15m.py --build
cd backtest && python warmup_check.py && python signal_parity.py
python deploy/test_pnl_attribution.py
python deploy/test_analytics.py
```

This workspace: `bash autoresearch.sh` runs the deterministic recent-slice benchmark and
prints `METRIC name=value` lines.

SMC_v4 live sizing (OKX): `free_USDT * risk_pct * weight * candidate_count / (sl_dist * ctVal)`,
capped by `free_USDT * 0.90 * weight * 3 / (price * ctVal)` and 500 contracts, floored to
`lotSz`, skip if `< minSz` (BNB `minSz=1`, others `0.01`; `ctVal` BTC 0.01 / ETH 0.1 / SOL 1 / BNB 0.01).

## Code Conventions & Common Patterns

- **Frozen geometry, retrainable gates.** `smc/params.py` `StrategyParams` freezes ATR 14/50,
  EMA 20/50/96, VOL SMA20, pullback 0.5 ATR, entry offset 0.20 ATR, SL `max(1.5*ATR14, 0.5%)`,
  TP1 1.5R/30%, TP2 2.0R/70%, risk 1%, 4 concurrent, 3-loss/48-bar cooldown, leverage 3×.
  Retraining only touches `u_max`, `c_max`, `min_score` via `params.grid_params()`;
  `params.hash()` tags every trade row (`params_hash`, `u_max`, `c_max`, `min_score`).
- **Strict causality, fail-closed.** Decisions at bar close `t` use only bars with
  `close_ms ≤ t`; orders placed at `t` fill only on `t+1..t+3`; label ingestion requires
  `outcome_close_ms < cutoff` (`smc/purge.py`); `smc/causality.py` includes feature-mutation
  and label-maturity probes. Never tune on OOS or the last 12 months (holdout).
- **Config as dataclasses.** `@dataclass StrategyParams`, `SMCStrategyConfig`,
  `MarketData`; type annotations with `from __future__ import annotations`.
- **Costs are part of every backtest.** Bybit maker 2.0 bps / taker 5.5 bps per side
  (reconciled from `BYBIT-DEMO-001_trades.csv`); slippage sensitivity 0/2/5 bps applied to
  taker legs only; conservative intrabar = SL wins when SL and TP are touched in one 15m bar
  (`intrabar_mode="nautilus"` only for parity runs).
- **Metrics from trade rows.** `smc.metrics.round_metrics()` is the single source:
  `win = net_pnl > 0`, PF, max DD, `net_expectancy = mean(net_pnl)`,
  `net_expectancy_wilson_lb = mean - 1.96*SE`; win rate is diagnostic only.
- **Artifacts/ownership.** Each branch writes only under `branches/<name>/` and
  `artifacts/<...>/`, never edits shared `smc/` without escalating; every run emits
  `summary.json`, `all_trades.csv`, `legs.csv`, `causality.json`, `REPORT.md`.
- **Env-var path overrides** (`BYBIT_DATA_ROOT`, `BYBIT_LAB_*`, `DATABASE_ROOT`,
  `BYBIT_DEMO_CSV`); `num`-safe seeds; no live network calls inside benchmarks/backtests.
- **Validation errors:** `smc.data.validate_bars` raises `ValueError` on non-monotonic or
  duplicate timestamps, OHLC envelope violation, non-positive price, negative volume, or
  misaligned grid timestamps.

## Important Files

| File | Role |
|---|---|
| `W:/SMC_Bybit/SMC_v4/strategy/smc_live_trader_logparams.py` | OKX live entrypoint; Nautilus OKX adapter, REST warmup, portfolio coordinator, risk controls (1215 lines) |
| `W:/SMC_Bybit/SMC_v4/v5/strategy/smc_live_trader_logparams.py` | Deployed v5 live trader (v5 exits + rolling 30-round halt / PnL decay) |
| `W:/SMC_Bybit/SMC_v4/v5/configs/frozen_params.json` | Authoritative v5 frozen parameters (`tp1_partial=0.3`, `breakeven_after_tp1=false`) |
| `W:/SMC_Bybit/SMC_v4/configs/frozen_params.json` | v4.1.0 frozen parameters (`tp1_partial=0.5`, breakeven true) |
| `W:/SMC_Bybit/SMC_v4/backtest/smc_core.py` | OKX causal feature/score/gate clone for log reproduction |
| `W:/SMC_Bybit/bybit_lab/smc/specs.py` | Bybit symbols, instrument specs, fees, data/cache paths |
| `W:/SMC_Bybit/bybit_lab/smc/data.py` | Governed parquet loader, invariants, causal features |
| `W:/SMC_Bybit/bybit_lab/smc/params.py` | Frozen geometry + retrainable grid |
| `W:/SMC_Bybit/bybit_lab/smc/simulator.py` | Fast bar-level SMC v5 portfolio simulator |
| `W:/SMC_Bybit/bybit_lab/smc/nautilus_engine.py` | Legacy Nautilus Bybit parity engine |
| `W:/SMC_Bybit/bybit_lab/branches/rework_nautilus/strategy.py` | Native Nautilus SMC strategy for Bybit (real orders, fees, hydration) |
| `W:/SMC_Bybit/bybit_lab/smc/rolling.py` | Monthly H1 IS / H2 OOS block generator + trainer |
| `W:/SMC_Bybit/bybit_lab/smc/purge.py` | Purge/embargo, label maturity, boundary trim |
| `W:/SMC_Bybit/bybit_lab/smc/causality.py` | Lookahead mutation / incremental parity / artifact audits |
| `W:/SMC_Bybit/bybit_lab/smc/metrics.py` | Round metrics, Wilson LB, gates |
| `W:/SMC_Bybit/bybit_lab/branches/rework_slices/runner.py` | Two-slice recency-window SMC+ML experiment (in `.herd-dispatch/worktrees/slice-core/` only) |
| `W:/SMC_Bybit/bybit_lab/docs/rework/FINAL_REWORK_zh.md` | Latest NO-GO rework summary |
| `W:/SMC-bybit-Grok/BYBIT-DEMO-001_detail.md` / `_trades.csv` | Bybit demo fills (16 rounds, +6.12 USDT net) |
| `W:/SMC-bybit-Grok/1..6*.txt` | Task contract: role, tools, data windows, slices/gates, research design, outputs |
| `W:/SMC-bybit-Grok/autoresearch.sh` | Canonical benchmark entrypoint (emits `METRIC name=value`) |
| `W:/SMC-bybit-Grok/bench_recent.py` | Deterministic two-slice evaluator: causal IS/OOS purge, chained equity, fees/funding/slippage, block-bootstrap LCB, OKX live comparison |
| `W:/SMC-bybit-Grok/port_strategy.py` | Candidate strategy: frozen SMC v5 geometry + validation-selected gate params + triple-barrier LightGBM meta-label (the file edited during autoresearch iterations) |
| `W:/SMC-bybit-Grok/FINAL_REPORT_ZH.md` | Results, NO-GO verdict, improvement roadmap and regime-change retraining playbook |

## Runtime/Tooling Preferences

- Python 3.12; repo `requirements.txt` pins `nautilus_trader==1.219.0` for reproduction
  (live deployment used 1.221.x), plus `pandas>=2.2`, `polars>=1.0`, `pyarrow>=15`,
  `numpy>=1.26`, `requests>=2.31`. ML branches use `scikit-learn` and `lightgbm`.
- No Node build step for the dashboard: static `dashboard/index.html` + Vercel functions;
  `dashboard/package.json` has no dependencies.
- Docker image `ghcr.io/nautechsystems/nautilus_trader:latest` with `nautilus_trader[okx]`;
  live containers `nautilus-okx-demo` and `nautilus-okx-live-dayuan`; systemd units for
  snapshot server (8787/8788), rejected-signal shadow, watchdog.
- Tool priority from `2.tools-and-frames.txt`: RD-Agent workflow, **NautilusTrader**
  mandatory for backtests (check official docs, never guess), AlphaGPT factor mining,
  Credal Transformer review every optimization round before advancing, quantskills/qlib.
- `bybit_lab` paths are Linux-hardcoded in `smc/specs.py`, `scripts/quant_stack_proto.py`
  (`SHARED`, `--trades`), and `scripts/run_nautilus_validation.py` (`ART`); override env vars
  or CLI args on Windows. `SMC_v4` uses `DATABASE_ROOT` (default `W:/database`).
- Secrets: only in `env.md` / VPS `.env` / `snapshot.env`; never print or commit.

## Testing & QA

- `pytest -q tests/test_foundation.py tests/test_purge.py` (bybit_lab): feature causality,
  incremental parity, rolling protocol, simulator↔Nautilus parity; purge/embargo exactness,
  label-maturity probe, future-mutilation, boundary trim.
- `pytest -q tests/test_purge.py branches/rework_e2e/test_data_stream.py
  branches/rework_online/tests/test_label_maturity.py` — streaming BarStore/FeatureStream and
  label-maturity contracts (23 passed in prior run).
- `python branches/rework_nautilus/checks.py` — synthetic native-order checks (no same-bar
  entry/exit, SL taker fee/slippage, TP1 fallback, GTD expiry, min-qty guard, hydration).
- `python scripts/run_audit.py` — recomputes metrics from CSV, checks timestamps/window
  containment, planted-failure controls; `python deploy/test_pnl_attribution.py` and
  `deploy/test_analytics.py` for OKX snapshot attribution/analytics.
- `formal/SMCRound.tla` — TLA+ round state machine model-checked with TLC 2.19
  (`java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC -cleanup -config SMCRound.cfg SMCRound.tla`).
- QA gates for acceptance (task contract): OOS/final-holdout net expectancy monthly-clustered
  bootstrap 95% lower bound > 0; PF > 1.2; Sharpe/Calmar acceptable; max DD capped; rolling
  3-month stability; minimum trade count. Win rate is diagnostic only. Required per-slice
  outputs: IS/OOS metrics, ablation, Monte Carlo with CI, Credal Transformer verdict,
  optimization notes (anti-overfit measures, feature count, train/val/holdout split,
  purge+embargo, cost/fill assumptions), final conclusion. No `sign(close[t+4]-close[t])`
  label; use SMC-primary meta-labeling/triple-barrier net-R targets; retrain at least every
  2 months, freeze, then evaluate the next OOS month; no same-month H1 train+select+eval.
