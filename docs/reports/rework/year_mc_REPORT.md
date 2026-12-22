# Natural-Year Rolling WF + Compounding + Monte Carlo (SMC v5 Bybit baseline)

Generated: 2026-12-22 04:53 UTC  
Code: `branches/rework_year/` (worktree branch `herd/year-mc`, based on master with `smc/purge.py`)  
Artifacts: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc`  
Data: `/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals` — 175295 15m bars/symbol, 2021-12-21T19:45:00+00:00 .. 2026-12-21T19:15:00+00:00, OHLCV only (no funding/L2)

## Verdict

**NO-GO** — fails acceptance (net EV LCB / MC ruin / min samples); win rate also diagnostic-only.

- Primary mode A (expanding IS, purge=4 bars): OOS 26284 rounds, WR 39.88%, net -99,500 USDT (100k start, chain end 500 USDT, total return -99.50%, maxDD 99.72%).
- Clean OOS 2023..2026 (2022 treated as initial IS due to 11-day IS): 20665 rounds, WR 39.90%, net -98,829 USDT, net EV LCB -7.5133 USDT/trade.
- Year gate pass: 0/5 (all years), 0/4 (2023..2026).
- MC primary series `expanding_2023_2026`: IID P(net<=0)=99.95%, P(maxDD>20%)=100.00%; day-block P(net<=0)=99.75%.
- Causality/audit pass: **True** (feature=True, incremental=True, artifact=True, trade=True, boundary=True, windows=True, compounding scaling=True).

## Protocol and definitions

- **OOS years**: 2022..2026. 2026 is partial through the last available close (2026-12-21T19:15:00+00:00); a 2022-01-01..2026-10-31 aligned comparison is also reported.
- **Mode A `expanding` IS**: all bars strictly before Jan 1 of the OOS year `[first_close, Jan1(y))`. 2022 has only ~11 days of IS (2021-12-21..2022-01-01), so 2022 fails the IS>=200 min-sample rule; both the all-years 2022..2026 and the clean OOS 2023..2026 results are reported.
- **Mode B `rolling1y` IS**: prior natural calendar year `[Jan1(y-1), Jan1(y))`. 2022 again has only ~11 days (2021-12-21..2022-01-01) and fails min samples; clean OOS is 2023..2026.
- **Grid (bounded, 16 configs, scalar min_score for all 4 symbols)**: u_max ∈ [0.2, 0.25, 0.3, 0.35], c_max ∈ [0.3, 0.35], min_score ∈ [50.0, 60.0]. Geometry is frozen v5 Bybit; only gate params are retrained.
- **Selection**: on IS only, max `net_expectancy_wilson_lb` = mean(net PnL) - 1.96*SE, with >=200 IS trades (fallback to all configs + `min_sample_fallback=true` if none).
- **Purge/embargo**: primary 4 bars (=60 min = H, label horizon). IS selection drops trades with exit_ts > boundary - purge_bars*900000 ms; OOS simulation starts at boundary + purge_bars*900000 ms. Sensitivity 300 bars (75.0 h) for slow-feature margin; variant `full` uses purge=0 for both. Boundary-trimmed results are primary; full and 300-bar variants reported side by side.
- **Fees/costs**: maker 2.0 bps and taker 5.5 bps per leg (simulator contract). Slippage sensitivity via `StrategyParams.taker_slippage_bps` ∈ {0, 2, 5} bps; the simulator applies slippage only to taker/market exits (`STOP_LOSS`, `TP1_FALLBACK`), while limit entries/TP1/TP2 fill at limit price with maker fee. No funding cost is available (disclosed). All PnL is net of fees/slippage.
- **Compounding**: OOS equity chain starts at 100,000 USDT; each calendar year simulates with `initial_equity = current equity`. The simulator sizes risk from `free = balance - used_margin` (risk_budget = free * 1% * batch weight), so risk is 1% of current free equity per trade and compounds across trades and years. `equity_curve.csv` reconstructs closed-round equity (trades sorted by exit; open positions at year boundaries are not carried).
- **Metrics**: `net_expectancy_wilson_lb` = mean net PnL/trade - 1.96*SE (net EV LCB); maxDD% and CAGR are computed on the closed-round compounded equity curve; Sharpe is annualized (sqrt(365)) from daily closed-equity returns; fee drag ratio = fees / |gross PnL|; PF = gross profit / gross loss on net PnL.
- **Gates**: year pass = IS>=200 trades AND OOS>=50 trades AND IS net-EV LCB>0 AND OOS net-EV LCB>0. Aggregate adds MC ruin: IID and day-block bootstrap P(net<=0)<=0.05, P(maxDD>20%)<=0.05, P(maxDD>50%)<=0.01. Win rate >60% is kept only as a diagnostic (`protocol.win_threshold=0.60` retained for `audit_artifact_dir` compatibility).
- **Monte Carlo**: seed 20261222, 2000 sims per method. Trade return `r_k = net_pnl_k / equity_before_k`; paths compound `equity_{k+1} = equity_k * (1 + r_k)` from 100,000 USDT. Methods: IID bootstrap; day-block bootstrap (entry UTC day clusters, keeps 4 correlated symbols together); month-block bootstrap (entry month); order shuffle (same returns permuted); sign permutation (per-trade random ± sign, zero-mean null); day-block sign permutation (one random sign per day block, preserves cross-symbol correlation). Order-shuffle final level is invariant; its maxDD distribution is the informative part.

## Exact commands

```bash
cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/year-mc
OMP_NUM_THREADS=1 python3 branches/rework_year/run_year_mc.py
```

Runtime: single process, threads=1, cached features from shared `.cache`; total 597.53s, simulator runs 244, sim wall 400.34s. Grid IS results are cached in `/tmp/year_mc_grid_cache_v1.json` across reruns; cache is safe to delete (recomputed deterministically).

## Windows

| Mode | Year | IS window (UTC) | IS days | OOS boundary (UTC) | OOS end (UTC) | OOS days |
|---|---|---:|---:|---|---|---:|
| expanding | 2022 | 2021-12-21T19:45:00+00:00 .. 2022-01-01T00:00:00+00:00 | 10.18 | 2022-01-01T00:00:00+00:00 | 2023-01-01T00:00:00+00:00 | 365.00 |
| expanding | 2023 | 2021-12-21T19:45:00+00:00 .. 2023-01-01T00:00:00+00:00 | 375.18 | 2023-01-01T00:00:00+00:00 | 2024-01-01T00:00:00+00:00 | 365.00 |
| expanding | 2024 | 2021-12-21T19:45:00+00:00 .. 2024-01-01T00:00:00+00:00 | 740.18 | 2024-01-01T00:00:00+00:00 | 2025-01-01T00:00:00+00:00 | 366.00 |
| expanding | 2025 | 2021-12-21T19:45:00+00:00 .. 2025-01-01T00:00:00+00:00 | 1106.18 | 2025-01-01T00:00:00+00:00 | 2026-01-01T00:00:00+00:00 | 365.00 |
| expanding | 2026 | 2021-12-21T19:45:00+00:00 .. 2026-01-01T00:00:00+00:00 | 1471.18 | 2026-01-01T00:00:00+00:00 | 2026-12-21T19:15:00.001000+00:00 | 354.80 |
| rolling1y | 2022 | 2021-12-21T19:45:00+00:00 .. 2022-01-01T00:00:00+00:00 | 10.18 | 2022-01-01T00:00:00+00:00 | 2023-01-01T00:00:00+00:00 | 365.00 |
| rolling1y | 2023 | 2022-01-01T00:00:00+00:00 .. 2023-01-01T00:00:00+00:00 | 365.00 | 2023-01-01T00:00:00+00:00 | 2024-01-01T00:00:00+00:00 | 365.00 |
| rolling1y | 2024 | 2023-01-01T00:00:00+00:00 .. 2024-01-01T00:00:00+00:00 | 365.00 | 2024-01-01T00:00:00+00:00 | 2025-01-01T00:00:00+00:00 | 366.00 |
| rolling1y | 2025 | 2024-01-01T00:00:00+00:00 .. 2025-01-01T00:00:00+00:00 | 366.00 | 2025-01-01T00:00:00+00:00 | 2026-01-01T00:00:00+00:00 | 365.00 |
| rolling1y | 2026 | 2025-01-01T00:00:00+00:00 .. 2026-01-01T00:00:00+00:00 | 365.00 | 2026-01-01T00:00:00+00:00 | 2026-12-21T19:15:00.001000+00:00 | 354.80 |

## Year-by-year results (primary: purge=4 bars, slippage=0 bps, compounding chain)

### Mode A — expanding IS

| Year | Selected u/c/ms | IS trades | IS WR | IS net (USDT) | IS netEV LCB | OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | OOS maxDD% | CAGR% | Sharpe | PF | Fee drag | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2022 | 0.25/0.35/50 | 146 | 35.62% | -11,562 | -228.5440 | 5621 | 39.71% | -59,588 | -28.2104 | 76.59 | -59.59 | -0.39 | 0.96 | 1.48 | fail (IS<200) |
| 2023 | 0.25/0.35/50 | 5767 | 39.60% | -64,114 | -26.8361 | 4843 | 38.32% | -37,419 | -12.3652 | 93.27 | -92.59 | -3.30 | 0.87 | 11.51 | fail |
| 2024 | 0.25/0.35/50 | 10612 | 39.00% | -97,390 | -17.9164 | 5599 | 40.19% | -398 | -0.6546 | 57.54 | -13.25 | 0.27 | 0.99 | 1.06 | fail |
| 2025 | 0.25/0.35/50 | 16208 | 39.39% | -97,706 | -11.7531 | 5327 | 39.89% | -1,917 | -0.7456 | 76.73 | -73.88 | -1.30 | 0.94 | 1.76 | fail |
| 2026 | 0.35/0.35/50 | 21539 | 39.50% | -99,454 | -8.9220 | 4894 | 41.25% | -178 | -0.1784 | 60.19 | -26.87 | -0.02 | 0.98 | 1.12 | fail |

- Compounded OOS chain: start 100,000 → end 500 USDT; total return -99.50%; CAGR -65.53%; maxDD 99.72%; Sharpe -0.87; trades 26284, WR 39.88%, net -99,500, fees 238,807, fee drag 1.71.
- Clean OOS 2023..2026 (fresh 100k chain starting 2023-01-01): trades 20665, WR 39.90%, net -98,829, netEV LCB -7.5133, maxDD 99.26%, total return -98.83%, chain end 1,171.

### Mode B — rolling 1-natural-year IS

| Year | Selected u/c/ms | IS trades | IS WR | IS net (USDT) | IS netEV LCB | OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | OOS maxDD% | CAGR% | Sharpe | PF | Fee drag | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2022 | 0.25/0.35/50 | 146 | 35.62% | -11,562 | -228.5440 | 5621 | 39.71% | -59,588 | -28.2104 | 76.59 | -59.59 | -0.39 | 0.96 | 1.48 | fail (IS<200) |
| 2023 | 0.25/0.35/50 | 5620 | 39.70% | -61,103 | -27.8226 | 4843 | 38.32% | -37,419 | -12.3652 | 93.27 | -92.59 | -3.30 | 0.87 | 11.51 | fail |
| 2024 | 0.25/0.35/50 | 4845 | 38.31% | -92,666 | -30.5146 | 5599 | 40.19% | -398 | -0.6546 | 57.54 | -13.25 | 0.27 | 0.99 | 1.06 | fail |
| 2025 | 0.35/0.35/50 | 5602 | 40.18% | -17,389 | -22.3368 | 5329 | 39.88% | -1,935 | -0.7476 | 77.32 | -74.54 | -1.33 | 0.94 | 1.78 | fail |
| 2026 | 0.25/0.35/50 | 5332 | 39.89% | -74,992 | -28.6306 | 4892 | 41.21% | -187 | -0.1771 | 61.61 | -29.00 | -0.06 | 0.98 | 1.13 | fail |

- Compounded OOS chain: start 100,000 → end 474 USDT; total return -99.53%; CAGR -65.90%; maxDD 99.73%; Sharpe -0.88; trades 26284, WR 39.87%, net -99,526, fees 238,748, fee drag 1.71.
- Clean OOS 2023..2026 (fresh 100k chain starting 2023-01-01): trades 20664, WR 39.90%, net -98,879, netEV LCB -7.5159, maxDD 99.29%, total return -98.88%, chain end 1,121.

## Purge/embargo sensitivity (full vs 4 bars vs 300 bars)

| Mode | Variant | OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | Chain end equity | Chain return% | Chain maxDD% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| expanding | full (purge=0) | 26287 | 39.86% | -99,535 | -7.5040 | 465 | -99.53 | 99.73 |
| expanding | primary (purge=4) | 26284 | 39.88% | -99,500 | -7.6502 | 500 | -99.50 | 99.72 |
| expanding | sensitivity (purge=300) | 26080 | 39.89% | -99,418 | -8.0334 | 582 | -99.42 | 99.70 |
| rolling1y | full (purge=0) | 26285 | 39.86% | -99,546 | -7.5050 | 454 | -99.55 | 99.74 |
| rolling1y | primary (purge=4) | 26284 | 39.87% | -99,526 | -7.6512 | 474 | -99.53 | 99.73 |
| rolling1y | sensitivity (purge=300) | 26078 | 39.88% | -99,464 | -8.0357 | 536 | -99.46 | 99.73 |

## Slippage sensitivity (primary purge=4 selection, compounded chain)

| Mode | Slippage (bps) | OOS trades | OOS WR | OOS net (USDT) | OOS netEV LCB | Chain end equity | Chain return% | Chain maxDD% | Fees (USDT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| expanding | 0 | 26284 | 39.88% | -99,500 | -7.6502 | 500 | -99.50 | 99.72 | 238,807 |
| expanding | 2 | 24941 | 39.78% | -99,979 | -7.3125 | 21 | -99.98 | 99.99 | 162,400 |
| expanding | 5 | 15808 | 39.40% | -99,997 | -10.5185 | 3 | -100.00 | 100.00 | 107,891 |
| rolling1y | 0 | 26284 | 39.87% | -99,526 | -7.6512 | 474 | -99.53 | 99.73 | 238,748 |
| rolling1y | 2 | 24930 | 39.79% | -99,979 | -7.3157 | 21 | -99.98 | 99.99 | 162,399 |
| rolling1y | 5 | 15808 | 39.40% | -99,997 | -10.5185 | 3 | -100.00 | 100.00 | 107,891 |

## Monte Carlo results (2000 sims, seed 20261222, compounding from 100,000 USDT)

| Series | Method | P(net>0) | P(net<=0) | P(maxDD>20%) | P(maxDD>50%) | P(equity<=0) | PnL p5 / p50 / p95 | Return% p5 / p50 / p95 | maxDD% p5 / p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| expanding_2022_2026 | iid_bootstrap | 0.00% | 100.00% | 100.00% | 100.00% | 0.00% | -99,959 / -99,524 / -93,725 | -99.96 / -99.52 / -93.72 | 96.49 / 99.67 / 99.97 |
| expanding_2022_2026 | block_day | 0.20% | 99.80% | 100.00% | 100.00% | 0.00% | -99,973 / -99,510 / -89,766 | -99.97 / -99.51 / -89.77 | 96.02 / 99.72 / 99.98 |
| expanding_2022_2026 | block_month | 0.10% | 99.90% | 100.00% | 100.00% | 0.00% | -99,970 / -99,473 / -91,650 | -99.97 / -99.47 / -91.65 | 96.72 / 99.70 / 99.98 |
| expanding_2022_2026 | order_shuffle | 0.00% | 100.00% | 100.00% | 100.00% | 0.00% | -99,500 / -99,500 / -99,500 | -99.50 / -99.50 / -99.50 | 99.53 / 99.64 / 99.78 |
| expanding_2022_2026 | sign_permutation | 25.10% | 74.90% | 100.00% | 99.85% | 0.00% | -96,409 / -63,771 / 272,681 | -96.41 / -63.77 / 272.68 | 65.67 / 89.02 / 98.12 |
| expanding_2022_2026 | day_block_sign_permutation | 28.60% | 71.40% | 100.00% | 100.00% | 0.00% | -98,226 / -64,161 / 572,219 | -98.23 / -64.16 / 572.22 | 72.24 / 92.30 / 99.21 |
| expanding_2023_2026 | iid_bootstrap | 0.05% | 99.95% | 100.00% | 100.00% | 0.00% | -99,836 / -98,828 / -91,047 | -99.84 / -98.83 / -91.05 | 94.65 / 99.17 / 99.88 |
| expanding_2023_2026 | block_day | 0.25% | 99.75% | 100.00% | 100.00% | 0.00% | -99,902 / -98,771 / -83,281 | -99.90 / -98.77 / -83.28 | 92.48 / 99.26 / 99.93 |
| expanding_2023_2026 | block_month | 0.10% | 99.90% | 100.00% | 100.00% | 0.00% | -99,894 / -98,873 / -87,097 | -99.89 / -98.87 / -87.10 | 93.54 / 99.27 / 99.92 |
| expanding_2023_2026 | order_shuffle | 0.00% | 100.00% | 100.00% | 100.00% | 0.00% | -98,829 / -98,829 / -98,829 | -98.83 / -98.83 / -98.83 | 98.90 / 99.13 / 99.45 |
| expanding_2023_2026 | sign_permutation | 27.05% | 72.95% | 100.00% | 99.60% | 0.00% | -94,233 / -55,156 / 270,812 | -94.23 / -55.16 / 270.81 | 59.41 / 84.00 / 96.80 |
| expanding_2023_2026 | day_block_sign_permutation | 29.45% | 70.55% | 100.00% | 100.00% | 0.00% | -96,414 / -56,462 / 416,126 | -96.41 / -56.46 / 416.13 | 66.49 / 88.00 / 98.38 |
| rolling1y_2023_2026 | iid_bootstrap | 0.00% | 100.00% | 100.00% | 100.00% | 0.00% | -99,843 / -98,868 / -90,832 | -99.84 / -98.87 / -90.83 | 94.49 / 99.19 / 99.89 |
| rolling1y_2023_2026 | block_day | 0.20% | 99.80% | 100.00% | 100.00% | 0.00% | -99,906 / -98,819 / -83,926 | -99.91 / -98.82 / -83.93 | 92.50 / 99.28 / 99.93 |
| rolling1y_2023_2026 | block_month | 0.10% | 99.90% | 100.00% | 100.00% | 0.00% | -99,901 / -98,914 / -87,454 | -99.90 / -98.91 / -87.45 | 93.53 / 99.29 / 99.93 |
| rolling1y_2023_2026 | order_shuffle | 0.00% | 100.00% | 100.00% | 100.00% | 0.00% | -98,879 / -98,879 / -98,879 | -98.88 / -98.88 / -98.88 | 98.94 / 99.15 / 99.46 |
| rolling1y_2023_2026 | sign_permutation | 25.60% | 74.40% | 100.00% | 99.20% | 0.00% | -94,837 / -55,485 / 264,203 | -94.84 / -55.49 / 264.20 | 59.57 / 84.48 / 96.94 |
| rolling1y_2023_2026 | day_block_sign_permutation | 29.35% | 70.65% | 100.00% | 100.00% | 0.00% | -96,347 / -56,732 / 411,470 | -96.35 / -56.73 / 411.47 | 66.59 / 87.89 / 98.35 |

### Is net EV distinguishable from zero?

| Series | Trades | Mean r/trade | t-stat | Normal two-sided p | Sign-perm two-sided p | Day-block sign-perm p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| expanding_2022_2026 | 26284 | -0.000161 | -2.910 | 0.003616 | 0.004998 | 0.02199 | distinguishable_negative |
| expanding_2023_2026 | 20665 | -0.000176 | -2.879 | 0.00399 | 0.007996 | 0.02899 | distinguishable_negative |
| rolling1y_2023_2026 | 20664 | -0.000179 | -2.914 | 0.003573 | 0.007996 | 0.02999 | distinguishable_negative |

Observed compounded metrics for each MC series:

| Series | Trades | Sum net PnL (USDT) | Compounded PnL on 100k | Compounded return% | Compounded maxDD% |
|---|---:|---:|---:|---:|---:|
| expanding_2022_2026 | 26284 | -99,500 | -99,500 | -99.50 | 99.72 |
| expanding_2023_2026 | 20665 | -98,829 | -98,829 | -98.83 | 99.26 |
| rolling1y_2023_2026 | 20664 | -98,879 | -98,879 | -98.88 | 99.29 |

Interpretation: the sign-permutation / day-block null p-values test whether the OOS net EV differs from zero (two-sided against a symmetric ± null); the normal p-value uses mean/SE. Order shuffle preserves total net PnL and only varies path/drawdown; block bootstraps preserve intra-day/intra-month cross-symbol clustering.

## Comparison with prior 58-month monthly baseline (2022-01..2026-10)

| Protocol | OOS trades | OOS WR | OOS net PnL (USDT) | OOS netEV LCB | OOS maxDD | Notes |
|---|---:|---:|---:|---:|---:|---|
| Prior 58-month monthly baseline (H1 IS / H2 OOS, additive 100k) | 11418 | 39.16% | -284,258 | -41.5514 | 363,456 | IS 41.22% (0/58 gate pass) |
| This work: Mode A natural-year, aligned 2022-01..2026-10-31, purge=4 | 25543 | 39.79% | -99,574 | -7.8750 | 124,055 | compounded chain, annual IS selected params; fees 238,644 vs gross 139,070 |
| This work: Mode A natural-year full available 2022..2026-12-21, purge=4 | 26284 | 39.88% | -99,500 | -7.6502 | 124,132 | 2026 partial |

Protocol difference: the prior baseline retrains monthly on H1 and evaluates H2 with additive 100k restarts; here params are frozen per natural year (selected on expanding/rolling yearly IS) and the OOS equity chain compounds 1%-of-free-equity risk. Totals therefore are not expected to match exactly; both show negative OOS net EV and ~39-40% OOS win rate.

## Surprises / honesty notes / limitations

- **2022 IS minimum-sample failure**: both modes have only ~11 days of IS before 2022-01-01 (10.18 days). 2022 IS trades fail IS>=200; 2022 results are reported and flagged, and clean OOS 2023..2026 is reported separately.
- **2026 is partial**: data ends 2026-12-21, so the 2026 OOS window is ~355/365 days; CAGR annualizes over actual days. The aligned 2026-through-Oct-31 comparison with the 58-month baseline uses trades with exit < 2026-11-01 (2026-Oct metrics: trades 4153, WR 40.96%, net -252).
- **Compounding shrinks dollar risk in losses**: with 1% risk of *current* free equity, negative-EV years reduce position sizes, so additive-trade USD sums differ from a flat-stake simulation; return%/maxDD% are computed on the compounded chain. This is why the 2024-2026 OOS dollar nets (-398 / -1,917 / -178 USDT) look small while their return% remain negative: equity started those years at 2,993 / 2,595 / 678 USDT after the 2022-2023 losses. The simulator's compounding was verified empirically by doubling initial equity on 2024: net PnL ratio 200k/100k = 1.934, avg qty ratio = 2.012.
- **IS aggregate rows overlap**: expanding IS windows are nested, so `is_trades.csv` (54272 rows) repeats earlier IS trades across later blocks; it is a per-year selection log, not a count of unique IS trades. Per-year IS metrics are the selection evidence.
- **Sharpe definition caveat**: daily Sharpe is from daily closed-equity returns (realized only, open positions unrealized, zero-return days forward-filled). It can be positive in a negative-return year (e.g. 2024) when one large loss day offsets many small positive days; treat it as path-dependent and secondary to net PnL/maxDD.
- **legs.csv convention**: matches the existing simulator/branch contract (one row per exit fill leg; entry fee is recorded in the trade row's `fees`, not as a separate leg), so summing leg net PnL omits the entry fee component of each round.
- **Purge trade-level trimming**: for IS selection, trades exiting within the purge window are removed from IS metrics after the full IS simulation (their small effect on remaining IS-trade sizing/cooldowns is not re-simulated). OOS simulations start after the embargo, so no OOS trade enters inside the embargo. The `full` variant is untrimmed selection + OOS from boundary; the 300-bar variant uses the 300-bar trimmed IS selection and OOS starting 300 bars after boundary.
- **Slippage method**: `taker_slippage_bps` only penalizes taker/market exits (stops and TP1 fallback). Limit entries and TP1/TP2 fills are modelled as maker at the limit price with no additional slippage. No funding cost (data unavailable). 15m OHLC uses conservative intrabar convention (SL wins ties). Higher slippage shrinks the equity chain faster (and changes trade counts via margin/qty), so total fees in the 2/5 bps rows are lower even though per-trade costs are higher.
- **Year boundaries**: each OOS year starts flat; positions still open at a year boundary are truncated (not carried into the next year) and their entry fee is excluded from the trade-based equity chain. IS windows likewise start flat with causal precomputed features.
- **MC model**: assumes trade returns scale proportionally with current equity (consistent with fixed fractional 1% risk; verified by scaling check) and ignores cross-year parameter re-selection uncertainty. Day/month blocks group by entry timestamp (UTC); sign permutation flips signs of returns, not entry timestamps, and day-block sign preserves intra-day cross-symbol correlation. Order shuffle cannot change final net PnL (product invariant) and tests drawdown/path only.
- **Grid scope**: bounded 16-config grid covering all configs selected in the prior 58-month baseline plus the OKX defaults; frozen geometry and scalar min_score across symbols, no exhaustive 150-config search.
- **No cherry-picking**: primary mode/selection/purge/slippage were fixed in protocol before results; full and 300-bar purge variants and 2022-inclusive results are disclosed alongside the primary numbers.

## Artifacts

- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/summary.json`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/year_summary.json`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/is_trades.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/oos_trades.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/all_trades.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/legs.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/selected_params_by_block.json`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/selection_evidence.json`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/mc_results.json`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/equity_curve.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/causality.json`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/REPORT.md`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/is_trades_rolling1y.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/oos_trades_rolling1y.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/equity_curve_rolling1y.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/oos_trades_clean_2023_2026.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/oos_trades_rolling1y_clean_2023_2026.csv`
- `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/year_mc/equity_curve_clean_2023_2026.csv`

## Causality / audit checks

- Feature future-mutation test (BTCUSDT, 4 probes): True
- Incremental vs vectorized feature parity: True
- Artifact audit (recompute IS/OOS metrics from CSVs vs summary.json): True
- Trade causality structural (all_trades): True (0 failures)
- IS/OOS boundary purge checks (purge=4, both modes, all years): True
- Window membership checks: True
- Compounding scaling check: True ({'year': 2024, 'mode': 'expanding', 'params_hash': 'e94098fe2723', 'window_start_utc': '2024-01-01T01:00:00+00:00', 'window_end_utc': '2025-01-01T00:00:00+00:00', 'trades_100k': 5596, 'trades_200k': 5596, 'net_pnl_100k': -17504.350560109815, 'net_pnl_200k': -33850.53671605984, 'net_pnl_ratio_200k_over_100k': 1.9338356255958962, 'avg_qty_ratio_200k_over_100k': 2.0121318208415593, 'pass': True, 'note': 'risk budget = free_equity * risk_pct * batch_weight; doubling initial equity should ~double net PnL and qty (discrete qty/min-notional may change a few trades)'})

