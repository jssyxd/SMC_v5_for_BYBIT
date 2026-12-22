# bybit_lab — Bybit SMC v5 rolling IS/OOS research lab

NautilusTrader 1.221 backtest lab for the SMC v5 strategy adapted from OKX to Bybit
USDT-margined linear perpetuals (BTC/ETH/SOL/BNB). Data source:
`/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/`
(15m/1h/4h, 2021-12-21 19:30 UTC .. 2026-12-21 19:00 UTC, 175,295 15m bars per symbol,
0 missing grid bars, OHLCV only — no historical L2 orderbook or funding feed).

## Protocol (frozen contract — no lookahead)

**Current strict protocol (monthly, supersedes the withdrawn pair protocol):**
- 58 monthly blocks: 2022-01 .. 2026-10 (58 months).
  - IS = H1 (days 1-15, 00:00 UTC) of month M.
  - OOS = H2 (days 16-end, 00:00 UTC) of the same month M.
  - Retrain every month on IS only (frequency >= the required every-2-months), freeze, evaluate OOS.
  - Each half-month slice starts flat; feature warmup uses only bars with close_ms < window start.
- **Withdrawn pair protocol (2-month block):** it mixed IS = H1(M1)+H1(M2) and evaluated
  OOS1 = H2(M1) with parameters that used future M2 H1 data. Artifacts in `artifacts/baseline/`
  and `artifacts/branches/*` (without `_monthly`) are kept only as audit trail and marked superseded.
- New baseline artifacts: `artifacts/baseline_monthly/` (58 blocks, 0/58 gate pass,
  IS 41.22% WR, OOS 39.16% WR).
- Features are strictly causal: decision for bar t happens at close t and uses only bars <= t.
  Orders placed at close t can fill only on bars t+1..t+3. No same-bar entry or exit.
- Frozen geometry: ATR14/50, EMA20/50/96, VOL SMA20, pullback 0.5 ATR, entry offset 0.20 ATR,
  SL = max(1.5*ATR14, 0.5%*close), TP1 = 1.5R (30%), TP2 = 2.0R (70%), A/T exit policy A,
  risk 1% of free equity, 3-loss 48-bar per-symbol cooldown, max 4 concurrent positions.
- Retrainable per block: `u_max`, `c_max`, `min_score` (scalar for all symbols on the grid).
  Selection objective: max `net_expectancy_wilson_lb` on IS with >=20 IS trades.
- Fees: Bybit maker 2.0 bps / taker 5.5 bps (reconciled from `BYBIT-DEMO-001_trades.csv`:
  maker-only rounds = 2.00 bps total, maker+taker SL rounds = 3.74-3.76 bps total).
- Go-live gate: IS win rate > 60% AND OOS win rate > 60% per block (min 20 trades each),
  plus rolling 3-block (6-month) aggregate IS/OOS both > 60%. Win rate = closed rounds with
  net PnL > 0 after fees. Net PnL and full trade logs are always reported too.
- Intrabar convention (15m OHLC cannot order wicks): conservative = SL wins when SL and a TP
  are both touched in one bar. Nautilus native matching is optimistic (TP first) — parity runs
  set `intrabar_mode="nautilus"` in the simulator.

## Layout

```
smc/specs.py       paths, Bybit instrument specs, fee schedule
smc/data.py        governed parquet loader, invariants, cached causal features
smc/incremental.py incremental feature state (verified equal to vectorized)
smc/params.py      frozen geometry + retrainable gate params + grid
smc/simulator.py   fast portfolio bar simulator (all exit policies, MFE/MAE, trade logs)
smc/nautilus_engine.py  NautilusTrader BYBIT engine (native orders, parity target)
smc/rolling.py     2-month IS/OOS trainer, selection, gate, summaries
smc/metrics.py     round metrics, Wilson lower bound, gate verdict
smc/causality.py   lookahead mutation audit, incremental parity, artifact audit
scripts/           baseline rolling, demo reconciliation, audit
branches/          one directory per if-line branch (甲/乙/丙/丁/戊)
artifacts/         shared outputs (not committed): baseline/, branches/<name>/, audit/
```

## Commands

```bash
python3 scripts/run_baseline_monthly.py    # strict 58-month baseline (~146s on 5 cores)
python3 scripts/run_demo_reconcile.py      # BYBIT-DEMO-001 vs frozen v5 backtest
python3 smc/causality.py                   # causality + incremental parity checks
```

## Branch contract (each worker owns its directory only)

Each branch writes code under `branches/<branch_name>/` (do not edit `smc/` shared files;
if a shared change is needed, report it to the captain). Artifacts go to the shared path
`/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/branches/<branch_name>/`:
- `summary.json`: protocol, params per block, IS/OOS metrics, gate verdicts, honesty notes.
- `is_trades.csv`, `oos_trades.csv`, `all_trades.csv`: one row per closed round with
  `params_hash`, `u_max`, `c_max`, `min_score`, entry/exit timestamps/prices, legs/outcome,
  gross/fees/net PnL, win flag, MFE/MAE.
- `legs.csv`: one row per fill leg.
- `selected_params_by_block.json`: frozen params and selection evidence per block.
- `REPORT.md`: what was tested, exact commands, results, negative findings, limitations.
- `causality.json`: result of `smc.causality` checks + any extra branch-specific causality test.

No-lookahead rules for every branch:
1. No feature/filter/ML training may read bars with close_ms > decision time.
2. Model/threshold fitting happens only on IS windows; OOS is evaluated once with frozen state.
   Online-learning branches update only from outcomes whose outcome bar has already closed.
3. Any ML/RL/score process that updates during OOS must be causal: predictions at t use only
   labeled samples whose outcome_time <= t, and the same code path must pass a shuffled-future test.
4. Every reported number must be recomputable from `all_trades.csv` by `smc.metrics.round_metrics`.
5. Never fit parameters to `BYBIT-DEMO-001_trades.csv`; use it only for post-hoc reconciliation.

## Baseline result (strict monthly protocol 2022-01 .. 2026-10, 58 months, conservative intrabar, batch portfolio)

Source: `artifacts/baseline_monthly/summary.json`.

- IS (H1): 11,178 rounds, win rate 41.22% (Wilson LB 40.31%), net +132,504 USDT (gross +752,949, fees 620,445).
- OOS (H2): 11,418 rounds, win rate 39.16% (Wilson LB 38.27%), net -284,258 USDT (gross +352,213, fees 636,471).
- Months passing IS>60% and OOS>60%: **0 / 58** (IS>60%: 1 month; OOS>60%: 0 months).
- Bybit gate params differ from OKX v5 in 58/58 months; full-period threshold diagnostics cap win rate at ~41%.
- The earlier 29-block pair-protocol baseline (IS 40.73% / OOS 39.46%) is withdrawn (cross-month lookahead)
  and kept under `artifacts/baseline/` with a SUPERSEDED note only.
- Baseline Bybit V5 fails the 60% gate; the gap is not a fee-only issue (win rate ~40%).
