# Repository Guidelines

Read `0.constitution.md` first. It is the immutable anti-overfitting contract and
overrides every task prompt.

## Mandatory research workflow (强制工作流)

These rules are non-negotiable. A run that violates them is invalid.

1. **omp only.** Every research loop, parameter search, backtest and model fit
   runs inside the oh-my-pi (`omp`) CLI through its `/autoresearch` command
   workflow. Do not bypass omp with hand-written scripts and do not replace it
   with another agent CLI. Record the omp run id and the `/autoresearch`
   transcript with the run artifacts.
2. **rd-agent + kaggle cli required.** The omp agent must invoke `rd-agent` and
   must use the `kaggle` CLI to mine factors and fit models. Every factor and
   trial is logged in the experiment ledger with code, data snapshot and metric.
3. **Loop stop condition (pass).** An `/autoresearch` loop may stop successfully
   only when both hold:
   - every LCB-series anti-overfitting gate in `0.constitution.md` passes: OOS
     net expectancy 95% LCB (block5d and month-cluster) > 0, PF > 1.2,
     MaxDD ≤ 20%, minimum trades, every weighted window's OOS EV > 0,
     `funding_costs_valid`, parameter plateau test, multiple-testing audit, and
     research-to-execution parity;
   - the final two-day validation set, HOLDOUT `[D-2 00:00, T]` (the last two
     local days plus the D morning, never used in training), is net profitable
     after fees, funding and slippage (`net_pnl > 0`).
4. **Loop stop condition (cap).** The loop is capped at 30 rounds. If round 30
   ends without a passing candidate, stop and keep the previous day's
   parameters (`NO_CHANGE`; Champion unchanged, no switch). Never relax a gate,
   keep sampling past the cap, or ship a failing candidate to make the loop end.
5. **Fail closed.** A failed round, timeout or missing evidence retains the
   previous day's parameters and the last accepted snapshot, and raises an alert.

## Project Overview

Bybit USDT-linear perpetual **SMC v5** strategy: a 15-minute trend-pullback system with a
Dirichlet evidential uncertainty gate, portfolio-level position coordination, and a
triple-barrier LightGBM meta-label. Venue and data are Bybit only.

Universe: `BTCUSDT`, `ETHUSDT`, `BNBUSDT` (15m closed bars). No other instruments or venues.

## Strategy decision chain (one pass per closed 15m bar)

1. Pending limit order timeout: cancel after 3 bars unfilled.
2. Manage open position: SL, TP1 (30% at 1.5R), TP2 (70% at 2.0R), v5 policy-A fallback.
3. Per-symbol 3-loss streak → 48-bar (12h) cooldown.
4. Portfolio cap: at most 3 concurrent positions, one per symbol; batch allocation on the
   same closed bar ranked by predicted net R after cost, deterministic tie-break
   BTCUSDT → ETHUSDT → BNBUSDT; aggregate open risk capped at 3%; insufficient budget logs
   `BUDGET_CONFLICT`.
5. Score (100 pts): 30 trend alignment + 25 volume expansion + 15 CLV + 15 ATR ratio
   [0.45, 2.0] + 15 EMA20 pullback. `min_score` default 60/60/60.
6. Dirichlet evidence filter (K=3): pass iff `u ≤ u_max` (0.30), `C < c_max` (0.30),
   `max(b) ≥ 0.50`.
7. Sizing: `risk_pct=1%` of free margin, 3× leverage, margin cap 90% of free equity;
   Bybit qty steps (BTC 0.001 / ETH 0.01 / BNB 0.01) and min notional 5 USDT.
8. Entry: GTC limit at `close ∓ 0.20×ATR14`; fills only on bars `t+1..t+3`, never bar `t`.
9. SL/TP geometry: `R = max(1.5×ATR14, 0.5% × entry)`; TP1 = 1.5R (30%), TP2 = 2.0R (70%);
   no breakeven move.

## Data flow

```text
Bybit governed parquet (15m)
  -> smc.data.compute_raw_features  (strictly causal EMA/ATR/score/u/C/b)
  -> smc.simulator.MarketData (aligned 15m close_ms grid)
  -> smc.simulator.SMCBacktester
  -> round / leg trade dicts
  -> autoresearch/{stage_training.py, bench_recent.py}
  -> artifacts: summary.json, all_trades.csv, holdout_trades.csv
```

## Time-window contract (`autoresearch/windows.py`)

Anchored on the cycle date D in Asia/Shanghai; T = latest fully closed 15m bar at the
D 10:30 local snapshot cutoff.

| Window | Range | Weight | Use |
|---|---|---|---|
| W_25y | [D-1882, D-1217) | 0.02 | training |
| W_2y | [D-1217, D-487) | 0.05 | training |
| W_1y | [D-487, D-122) | 0.10 | training |
| W_m2 | [D-122, D-62) | 0.50 | training |
| W_m1 | [D-62, D-32) | 1.00 | training |
| VALIDATION | [D-32, D-3) | 0 | gate/variant/threshold selection only |
| HOLDOUT | [D-2, T] | 0 | final test, never fitted |

Effective training weight = window weight × label uniqueness (1/concurrency). Every
weighted window splits 50/50 IS/OOS at its midpoint with purge/embargo of 4 bars.
The last two local days `[D-2, T]` never enter any fit.

## Key directories

- `autoresearch/` — `windows.py` (window contract), `port_strategy.py` (candidate signal +
  meta-label), `stage_training.py` (pack protocol runner), `bench_recent.py` (legacy
  two-slice benchmark + shared metrics), `realism.py` (sealed 12m holdout, funding checks),
  `risk_overlay.py` (risk gates/sizing), `feature_lab.py` (feature candidates + FDR),
  `data_lake/` (Bybit + cryptohftdata ingestion with manifests), `scripts/` (refresh,
  validate), `prompts/`, `spec/`.
- `bybit_lab/smc/` — core library: `specs.py`, `data.py`, `params.py`, `simulator.py`,
  `nautilus_engine.py`, `rolling.py`, `metrics.py`, `purge.py`, `causality.py`.
- `live/` — NautilusTrader Bybit live strategy and shared signal core.
- `dashboard/`, `deploy/` — read-only snapshot API/UI and VPS deployment units.
- `tests/`, `bybit_lab/tests/`, `autoresearch/tests/` — unit and regression suites.

## Development commands

Environment: Python 3.12 with pandas, numpy, scikit-learn, pyarrow, nautilus_trader, lightgbm.

```bash
export BYBIT_DATA_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals'
export BYBIT_FUNDING_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit'
export BYBIT_LAB_ROOT="$(pwd)/bybit_lab"
cd autoresearch && python stage_training.py --out stage_artifacts
cd autoresearch && bash autoresearch.sh
python -m pytest -q tests/test_live_core.py bybit_lab/tests/test_purge.py \
  autoresearch/tests
python autoresearch/scripts/validate_autoresearch.py
```

## Code conventions

- **Frozen geometry, retrainable gates.** `smc/params.py` freezes ATR/EMA/VOL periods,
  pullback and entry offsets, SL/TP geometry, risk 1%, cooldown, leverage 3×.
  Retraining may touch only `u_max`, `c_max`, `min_score`, meta-label variant/threshold,
  probability calibration and position scale.
- **Strict causality.** Decisions at bar close `t` use bars with `close_ms ≤ t`; orders
  placed at `t` fill only on `t+1..t+3`. Labels require matured outcomes
  (`outcome_close_ms < cutoff`); purge/embargo at every boundary.
- **Fail closed.** Missing data, funding coverage shortfall, missing benchmark or parity
  evidence is `INVALID`/`REJECT`, never zero and never implicit pass.
- **Costs in every backtest.** Bybit maker 2.0 bps / taker 5.5 bps per side; slippage
  sensitivity 0/2/5 bps; funding overlay from the Bybit funding lake; conservative intrabar
  (SL first) unless `intrabar_mode="nautilus"` for parity runs.
- **Metrics from trade rows.** `smc.metrics.round_metrics`; win rate is diagnostic only.
  Gates: net EV 95% LCB > 0, PF > 1.2, max DD ≤ 20%, min trades, stage stability,
  funding costs valid.
- **No secrets** in source, prompts, logs or reports.
