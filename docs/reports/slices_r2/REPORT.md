# Two-slice SMC + causal ML-gate experiment (round 2, pre-October 2026)

Generated: 2026-12-22T07:24:39Z | commit `82e16f90a77526d5b687bbc1de497d716d002acc` | elapsed 46.3s

## Protocol (frozen)

- Symbols: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT (Bybit 15m perpetuals, data through 2026-12-21).
- R1: IS `[2026-08-20, 2026-09-05)`, OOS `[2026-09-05, 2026-09-20)`; R2: IS `[2026-09-20, 2026-10-05)`, OOS `[2026-10-05, 2026-10-20)` (UTC, half-open).
- Training buckets are relative to each slice's OOS start `T` (calendar-month offsets): W_m1 `[T-1 month, T)` w=1.0, W_m2 `[T-3 months, T-1 month)` w=0.5, W_1y `[T-13 months, T-3 months)` w=0.1 (recency). Exact UTC timestamps:
  - R1 (T=2026-09-05 00:00:00+00:00): W_m1 `[2026-08-05 00:00:00+00:00, 2026-09-05 00:00:00+00:00)` w=1.0; W_m2 `[2026-06-05 00:00:00+00:00, 2026-08-05 00:00:00+00:00)` w=0.5; W_1y `[2025-08-05 00:00:00+00:00, 2026-06-05 00:00:00+00:00)` w=0.1
  - R2 (T=2026-10-05 00:00:00+00:00): W_m1 `[2026-09-05 00:00:00+00:00, 2026-10-05 00:00:00+00:00)` w=1.0; W_m2 `[2026-07-05 00:00:00+00:00, 2026-09-05 00:00:00+00:00)` w=0.5; W_1y `[2025-09-05 00:00:00+00:00, 2026-07-05 00:00:00+00:00)` w=0.1
- Causal cutoff: T=OOS start; `label_cutoff_ms = T - max(0, purge_bars-H)*BAR_MS`; ingest j iff `close_ms` in window AND `outcome_close_ms < label_cutoff_ms` AND `close_ms < T - H*BAR_MS` (H=4, BAR_MS=900000, primary purge_bars=4).
  - R1 primary cutoff: T=1788566400000 (`2026-09-05 00:00:00+00:00`), label_cutoff_ms=1788566400000 (`2026-09-05 00:00:00+00:00`), close_cutoff_ms=1788562800000 (`2026-09-04 23:00:00+00:00`); purge300 cutoff: 1788300000000 (`2026-09-01 22:00:00+00:00`).
  - R2 primary cutoff: T=1791158400000 (`2026-10-05 00:00:00+00:00`), label_cutoff_ms=1791158400000 (`2026-10-05 00:00:00+00:00`), close_cutoff_ms=1791154800000 (`2026-10-04 23:00:00+00:00`); purge300 cutoff: 1790892000000 (`2026-10-01 22:00:00+00:00`).
- Model: pooled `StandardScaler` + `SGDClassifier(loss=log_loss, alpha=1e-4, max_iter=2000, tol=1e-4, class_weight=balanced, random_state=0, shuffle=False)` on 19 rework_online causal features; sample_weight = raw bucket weight (not normalized); pooled training rows canonically sorted by `(feature_ts_ms, symbol_rank)` (`SYMBOL_RANK` BTC=0, ETH=1, SOL=2, BNB=3) before fit; `fit_order_sha256` recorded per slice/variant in `summary.json`/`causality.json`; fit once per slice/variant, frozen for IS+OOS.
- No-ML baselines `no_ml` and `no_ml_tp2_market`: same frozen `params.baseline_params()` SMC params, no ML gate (`signal_fn=None`), same costs/slippage/boundary purge for R1/R2 IS/OOS.
- TP2 market variants (`recency_tp2_market`, `uniform_tp2_market`, `no_ml_tp2_market`): identical protocol with `tp2_fill_mode='market'`; only the post-TP1 TP2 exit becomes taker (`TP2_MARKET`, taker fee + taker slippage). TP1 stays maker.
- Label: direction sign of H=4 forward return; gate threshold 0.50 (long p>0.5, short p<0.5).
- Frozen SMC params: `params.baseline_params()` v5 default geometry/gate constraints (u_max=0.30, c_max=0.30, max_belief_min=0.50, per-symbol min_score 60/60/58/60) for all runs.
- Backtester: `smc.simulator.SMCBacktester`, equity 100,000, maker 2.0 bps / taker 5.5 bps, primary slippage 0 bps, sensitivity 2/5 bps; conservative intrabar; batch portfolio; each window starts flat. Reported trades are boundary-trimmed per variant purge (IS exit <= T-purge, OOS entry >= T+purge).
- Diagnostic gate: IS trades>=20 AND OOS trades>=20 AND OOS net_expectancy_wilson_lb>0. Win rate >60% is NOT the primary gate.

## Primary (`recency`) per slice

| slice | split | trades | wins | win_rate | gross_pnl | fees | net_pnl | net_EV | EV_LCB | PF | maxDD% | ret% | fee/trade | gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1 | IS | 7 | 4 | 0.5714 | 4244.22 | 617.34 | 3626.88 | 518.13 | -459.19 | 2.404 | 0.02 | 3.63 | 88.19 | - |
| R1 | OOS | 2 | 0 | 0.0000 | -1332.78 | 199.16 | -1531.94 | -765.97 | -1517.00 | 0.000 | 0.02 | -1.53 | 99.58 | False |
| R2 | IS | 35 | 17 | 0.4857 | 7810.56 | 3102.27 | 4708.29 | 134.52 | -254.62 | 1.291 | 0.06 | 4.71 | 88.64 | - |
| R2 | OOS | 30 | 6 | 0.2000 | -10126.36 | 2648.20 | -12774.56 | -425.82 | -716.74 | 0.298 | 0.13 | -12.77 | 88.27 | False |

## Primary (`recency`) vs no-ML baseline

| slice | split | recency trades | recency EV | recency PnL | recency WR | no_ml trades | no_ml EV | no_ml PnL | no_ml WR | no_ml gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1 | IS | 7 | 518.13 | 3626.88 | 0.5714 | 90 | 60.94 | 5484.75 | 0.4444 | - |
| R1 | OOS | 2 | -765.97 | -1531.94 | 0.0000 | 73 | -164.94 | -12040.77 | 0.3699 | False |
| R2 | IS | 35 | 134.52 | 4708.29 | 0.4857 | 63 | -47.87 | -3016.11 | 0.3968 | - |
| R2 | OOS | 30 | -425.82 | -12774.56 | 0.2000 | 70 | 0.70 | 49.17 | 0.4571 | False |

## TP2 market cost vs limit baseline (recency gate; OOS primary, 0 bps)

| slice | limit trades | limit EV | limit PnL | market trades | market EV | market PnL | OOS EV delta (market-limit) | PnL delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 2 | -765.97 | -1531.94 | 2 | -765.97 | -1531.94 | 0.00 | 0.00 |
| R2 | 30 | -425.82 | -12774.56 | 30 | -427.72 | -12831.65 | -1.90 | -57.09 |
- R1 OOS converted TP2 exits: market legs=0, remaining limit-path TP2 legs=0 (same-bar TP1+TP2 touch in shared pre-TP1 branch stays maker); market-leg fees=0.00, limit-leg fees=0.00.
- R2 OOS converted TP2 exits: market legs=2, remaining limit-path TP2 legs=2 (same-bar TP1+TP2 touch in shared pre-TP1 branch stays maker); market-leg fees=100.81, limit-leg fees=35.94.

## Raw SMC candidates vs ML-gated variants (per slice/split)

| slice | split | variant | raw SMC rounds (untrimmed) | raw SMC rounds (trimmed) | variant rounds (trimmed) | rejected rounds (untrimmed) | rejected rounds (trimmed) | raw SMC signals | variant signals | rejected signals |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | IS | recency | 90 | 90 | 7 | 83 | 83 | 100 | 8 | 92 |
| R1 | IS | uniform | 90 | 90 | 7 | 83 | 83 | 100 | 7 | 93 |
| R1 | IS | steep | 90 | 90 | 7 | 83 | 83 | 100 | 7 | 93 |
| R1 | IS | purge300 | 90 | 71 | 33 | 46 | 38 | 100 | 47 | 53 |
| R1 | IS | leaky_diagnostic | 90 | 90 | 5 | 85 | 85 | 100 | 5 | 95 |
| R1 | IS | no_ml | 90 | 90 | 90 | 0 | 0 | 100 | 100 | 0 |
| R1 | IS | recency_tp2_market | 90 | 90 | 7 | 83 | 83 | 100 | 8 | 92 |
| R1 | IS | uniform_tp2_market | 90 | 90 | 7 | 83 | 83 | 100 | 7 | 93 |
| R1 | IS | no_ml_tp2_market | 90 | 90 | 90 | 0 | 0 | 100 | 100 | 0 |
| R1 | OOS | recency | 73 | 73 | 2 | 71 | 71 | 90 | 3 | 87 |
| R1 | OOS | uniform | 73 | 73 | 2 | 71 | 71 | 90 | 3 | 87 |
| R1 | OOS | steep | 73 | 73 | 2 | 71 | 71 | 90 | 3 | 87 |
| R1 | OOS | purge300 | 73 | 55 | 31 | 26 | 24 | 90 | 56 | 34 |
| R1 | OOS | leaky_diagnostic | 73 | 73 | 1 | 72 | 72 | 90 | 2 | 88 |
| R1 | OOS | no_ml | 73 | 73 | 73 | 0 | 0 | 90 | 90 | 0 |
| R1 | OOS | recency_tp2_market | 73 | 73 | 2 | 71 | 71 | 90 | 3 | 87 |
| R1 | OOS | uniform_tp2_market | 73 | 73 | 2 | 71 | 71 | 90 | 3 | 87 |
| R1 | OOS | no_ml_tp2_market | 73 | 73 | 73 | 0 | 0 | 90 | 90 | 0 |
| R2 | IS | recency | 64 | 63 | 35 | 28 | 28 | 75 | 43 | 32 |
| R2 | IS | uniform | 64 | 63 | 32 | 31 | 31 | 75 | 39 | 36 |
| R2 | IS | steep | 64 | 63 | 35 | 28 | 28 | 75 | 43 | 32 |
| R2 | IS | purge300 | 64 | 51 | 2 | 62 | 49 | 75 | 2 | 73 |
| R2 | IS | leaky_diagnostic | 64 | 63 | 19 | 44 | 44 | 75 | 23 | 52 |
| R2 | IS | no_ml | 64 | 63 | 63 | 0 | 0 | 75 | 75 | 0 |
| R2 | IS | recency_tp2_market | 64 | 63 | 35 | 28 | 28 | 75 | 43 | 32 |
| R2 | IS | uniform_tp2_market | 64 | 63 | 32 | 31 | 31 | 75 | 39 | 36 |
| R2 | IS | no_ml_tp2_market | 64 | 63 | 63 | 0 | 0 | 75 | 75 | 0 |
| R2 | OOS | recency | 70 | 70 | 30 | 40 | 40 | 78 | 34 | 44 |
| R2 | OOS | uniform | 70 | 70 | 30 | 40 | 40 | 78 | 35 | 43 |
| R2 | OOS | steep | 70 | 70 | 30 | 40 | 40 | 78 | 34 | 44 |
| R2 | OOS | purge300 | 70 | 52 | 2 | 68 | 50 | 78 | 2 | 76 |
| R2 | OOS | leaky_diagnostic | 70 | 70 | 26 | 44 | 44 | 78 | 30 | 48 |
| R2 | OOS | no_ml | 70 | 70 | 70 | 0 | 0 | 78 | 78 | 0 |
| R2 | OOS | recency_tp2_market | 70 | 70 | 30 | 40 | 40 | 78 | 34 | 44 |
| R2 | OOS | uniform_tp2_market | 70 | 70 | 30 | 40 | 40 | 78 | 35 | 43 |
| R2 | OOS | no_ml_tp2_market | 70 | 70 | 70 | 0 | 0 | 78 | 78 | 0 |

`raw_smc` = no-ML frozen-SMC run on the same window (boundary trim uses each variant's purge); rejected = raw_smc minus variant gated run; signal counts reflect simulator cooldown/concurrency context.

## All variants — delta vs primary `recency` (OOS / IS net EV, LCB, WR, trades)

| variant | slice | IS EV | IS EV d | IS WR | OOS trades | OOS EV | OOS EV d | OOS LCB | OOS WR (d) | OOS PnL | gate | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| recency | R1 | 518.13 | 0.00 | 0.5714 | 2 | -765.97 | 0.00 | -1517.00 | 0.0000 (0.0000) | -1531.94 | False | primary causal recency weights 1.0/0.5/0.1, purge_bars=4, TP2 limit |
| recency | R2 | 134.52 | 0.00 | 0.4857 | 30 | -425.82 | 0.00 | -716.74 | 0.2000 (0.0000) | -12774.56 | False | primary causal recency weights 1.0/0.5/0.1, purge_bars=4, TP2 limit |
| uniform | R1 | 518.13 | 0.00 | 0.5714 | 2 | -765.97 | 0.00 | -1517.00 | 0.0000 (0.0000) | -1531.94 | False | ablation: all training buckets weight 1.0 |
| uniform | R2 | 250.99 | 116.47 | 0.5312 | 30 | -403.10 | 22.72 | -691.10 | 0.2000 (0.0000) | -12093.01 | False | ablation: all training buckets weight 1.0 |
| steep | R1 | 518.13 | 0.00 | 0.5714 | 2 | -765.97 | 0.00 | -1517.00 | 0.0000 (0.0000) | -1531.94 | False | ablation: steeper recency weights 1.0/0.25/0.05 |
| steep | R2 | 134.52 | 0.00 | 0.4857 | 30 | -425.82 | 0.00 | -716.74 | 0.2000 (0.0000) | -12774.56 | False | ablation: steeper recency weights 1.0/0.25/0.05 |
| purge300 | R1 | -15.05 | -533.18 | 0.3939 | 31 | 12.14 | 778.11 | -368.54 | 0.4194 (0.4194) | 376.31 | False | ablation: recency weights with purge_bars=300 (cutoff T-296 bars) |
| purge300 | R2 | 1383.53 | 1249.01 | 1.0000 | 2 | 102.55 | 528.36 | -2350.95 | 0.5000 (0.3000) | 205.09 | False | ablation: recency weights with purge_bars=300 (cutoff T-296 bars) |
| leaky_diagnostic | R1 | 476.89 | -41.23 | 0.6000 | 1 | -1149.15 | -383.18 | -1149.15 | 0.0000 (0.0000) | -1149.15 | False | LEAKY DIAGNOSTIC ONLY |
| leaky_diagnostic | R2 | 383.35 | 248.83 | 0.6316 | 26 | -419.73 | 6.09 | -749.15 | 0.2308 (0.0308) | -10912.93 | False | LEAKY DIAGNOSTIC ONLY |
| no_ml | R1 | 60.94 | -457.18 | 0.4444 | 73 | -164.94 | 601.03 | -356.89 | 0.3699 (0.3699) | -12040.77 | False | no-ML baseline: frozen SMC params, no ML gate, same costs/slippage/purge |
| no_ml | R2 | -47.87 | -182.40 | 0.3968 | 70 | 0.70 | 426.52 | -245.63 | 0.4571 (0.2571) | 49.17 | False | no-ML baseline: frozen SMC params, no ML gate, same costs/slippage/purge |
| recency_tp2_market | R1 | 508.88 | -9.24 | 0.5714 | 2 | -765.97 | 0.00 | -1517.00 | 0.0000 (0.0000) | -1531.94 | False | primary recency gate with tp2_fill_mode='market' (taker TP2 + slippage) |
| recency_tp2_market | R2 | 132.68 | -1.85 | 0.4857 | 30 | -427.72 | -1.90 | -716.82 | 0.2000 (0.0000) | -12831.65 | False | primary recency gate with tp2_fill_mode='market' (taker TP2 + slippage) |
| uniform_tp2_market | R1 | 508.88 | -9.24 | 0.5714 | 2 | -765.97 | 0.00 | -1517.00 | 0.0000 (0.0000) | -1531.94 | False | uniform weights with tp2_fill_mode='market' |
| uniform_tp2_market | R2 | 248.93 | 114.41 | 0.5312 | 30 | -405.01 | 20.80 | -691.21 | 0.2000 (0.0000) | -12150.44 | False | uniform weights with tp2_fill_mode='market' |
| no_ml_tp2_market | R1 | 57.50 | -460.63 | 0.4444 | 73 | -165.71 | 600.26 | -357.18 | 0.3699 (0.3699) | -12096.71 | False | no-ML baseline with tp2_fill_mode='market' |
| no_ml_tp2_market | R2 | -49.55 | -184.07 | 0.3968 | 70 | -0.64 | 425.18 | -246.45 | 0.4571 (0.2571) | -44.72 | False | no-ML baseline with tp2_fill_mode='market' |

## Chained R1 OOS -> R2 OOS (equity re-sized)

| variant | R1 final equity | chain trades | chain net PnL | chain ret% | chain EV | chain EV LCB | chain maxDD% |
|---|---:|---:|---:|---:|---:|---:|---:|
| recency | 98468.06 | 32 | -14110.17 | -14.11 | -440.94 | -712.94 | 0.14 |
| uniform | 98468.06 | 32 | -13438.81 | -13.44 | -419.96 | -689.53 | 0.13 |
| steep | 98468.06 | 32 | -14110.17 | -14.11 | -440.94 | -712.94 | 0.14 |
| purge300 | 100376.31 | 33 | 582.22 | 0.58 | 17.64 | -355.41 | 0.05 |
| leaky_diagnostic | 98850.85 | 27 | -11936.69 | -11.94 | -442.10 | -759.93 | 0.12 |
| no_ml | 87959.23 | 143 | -11997.18 | -12.00 | -83.90 | -228.42 | 0.16 |
| recency_tp2_market | 98468.06 | 32 | -14166.29 | -14.17 | -442.70 | -713.02 | 0.14 |
| uniform_tp2_market | 98468.06 | 32 | -13496.38 | -13.50 | -421.76 | -689.67 | 0.13 |
| no_ml_tp2_market | 87903.29 | 143 | -12135.65 | -12.14 | -84.86 | -229.01 | 0.16 |

## Slippage sensitivity (taker_slippage_bps)

| variant | slice | split | 0bps EV / LCB / net | 2bps EV / LCB / net | 5bps EV / LCB / net |
|---|---|---|---|---|---|
| recency | R1 | IS | 518.13 / -459.19 / 3626.88 | 502.34 / -483.04 / 3516.36 | 478.68 / -518.96 / 3350.77 |
| recency | R1 | OOS | -765.97 / -1517.00 / -1531.94 | -792.48 / -1569.50 / -1584.95 | -832.23 / -1648.24 / -1664.47 |
| recency | R2 | IS | 134.52 / -254.62 / 4708.29 | 114.86 / -276.27 / 4019.93 | 85.61 / -308.52 / 2996.47 |
| recency | R2 | OOS | -425.82 / -716.74 / -12774.56 | -445.84 / -741.04 / -13375.12 | -475.59 / -777.23 / -14267.77 |
| uniform | R1 | IS | 518.13 / -459.19 / 3626.88 | 502.34 / -483.04 / 3516.36 | 478.68 / -518.96 / 3350.77 |
| uniform | R1 | OOS | -765.97 / -1517.00 / -1531.94 | -792.48 / -1569.50 / -1584.95 | -832.23 / -1648.24 / -1664.47 |
| uniform | R2 | IS | 250.99 / -165.41 / 8031.79 | 232.49 / -186.09 / 7439.55 | 204.87 / -216.95 / 6555.83 |
| uniform | R2 | OOS | -403.10 / -691.10 / -12093.01 | -422.45 / -714.69 / -12673.52 | -451.26 / -749.87 / -13537.68 |
| steep | R1 | IS | 518.13 / -459.19 / 3626.88 | 502.34 / -483.04 / 3516.36 | 478.68 / -518.96 / 3350.77 |
| steep | R1 | OOS | -765.97 / -1517.00 / -1531.94 | -792.48 / -1569.50 / -1584.95 | -832.23 / -1648.24 / -1664.47 |
| steep | R2 | IS | 134.52 / -254.62 / 4708.29 | 114.86 / -276.27 / 4019.93 | 85.61 / -308.52 / 2996.47 |
| steep | R2 | OOS | -425.82 / -716.74 / -12774.56 | -445.84 / -741.04 / -13375.12 | -475.59 / -777.23 / -14267.77 |
| purge300 | R1 | IS | -15.05 / -365.33 / -496.64 | -32.58 / -384.61 / -1075.04 | -58.70 / -413.41 / -1937.12 |
| purge300 | R1 | OOS | 12.14 / -368.54 / 376.31 | -4.46 / -386.52 / -138.21 | -29.01 / -413.15 / -899.26 |
| purge300 | R2 | IS | 1383.53 / 1359.36 / 2767.07 | 1355.80 / 1331.48 / 2711.61 | 1314.23 / 1289.64 / 2628.46 |
| purge300 | R2 | OOS | 102.55 / -2350.95 / 205.09 | 68.48 / -2396.17 / 136.96 | 17.37 / -2463.99 / 34.74 |
| leaky_diagnostic | R1 | IS | 476.89 / -723.84 / 2384.47 | 459.06 / -751.58 / 2295.28 | 432.31 / -793.30 / 2161.57 |
| leaky_diagnostic | R1 | OOS | -1149.15 / -1149.15 / -1149.15 | -1188.92 / -1188.92 / -1188.92 | -1248.56 / -1248.56 / -1248.56 |
| leaky_diagnostic | R2 | IS | 383.35 / -82.20 / 7283.62 | 365.66 / -101.03 / 6947.57 | 339.30 / -129.22 / 6446.63 |
| leaky_diagnostic | R2 | OOS | -419.73 / -749.15 / -10912.93 | -440.22 / -774.62 / -11445.78 | -470.67 / -812.56 / -12237.30 |
| no_ml | R1 | IS | 60.94 / -170.36 / 5484.75 | 43.90 / -187.73 / 3951.43 | 18.81 / -213.32 / 1692.69 |
| no_ml | R1 | OOS | -164.94 / -356.89 / -12040.77 | -181.32 / -373.91 / -13236.62 | -205.48 / -399.05 / -14999.97 |
| no_ml | R2 | IS | -47.87 / -316.29 / -3016.11 | -66.82 / -336.38 / -4209.92 | -94.84 / -366.09 / -5975.03 |
| no_ml | R2 | OOS | 0.70 / -245.63 / 49.17 | -15.68 / -263.63 / -1097.81 | -39.87 / -290.26 / -2790.94 |
| recency_tp2_market | R1 | IS | 508.88 / -462.29 / 3562.18 | 487.88 / -487.92 / 3415.13 | 456.29 / -526.38 / 3194.06 |
| recency_tp2_market | R1 | OOS | -765.97 / -1517.00 / -1531.94 | -792.48 / -1569.50 / -1584.95 | -832.23 / -1648.24 / -1664.47 |
| recency_tp2_market | R2 | IS | 132.68 / -255.82 / 4643.67 | 111.97 / -278.13 / 3918.96 | 81.16 / -311.36 / 2840.49 |
| recency_tp2_market | R2 | OOS | -427.72 / -716.82 / -12831.65 | -448.81 / -741.19 / -13464.36 | -480.12 / -777.46 / -14403.46 |
| uniform_tp2_market | R1 | IS | 508.88 / -462.29 / 3562.18 | 487.88 / -487.92 / 3415.13 | 456.29 / -526.38 / 3194.06 |
| uniform_tp2_market | R1 | OOS | -765.97 / -1517.00 / -1531.94 | -792.48 / -1569.50 / -1584.95 | -832.23 / -1648.24 / -1664.47 |
| uniform_tp2_market | R2 | IS | 248.93 / -166.79 / 7965.92 | 229.27 / -188.22 / 7336.78 | 199.87 / -220.26 / 6395.74 |
| uniform_tp2_market | R2 | OOS | -405.01 / -691.21 / -12150.44 | -425.46 / -714.89 / -12763.73 | -455.82 / -750.17 / -13674.73 |
| no_ml_tp2_market | R1 | IS | 57.50 / -172.40 / 5174.94 | 38.59 / -190.85 / 3472.86 | 10.79 / -217.98 / 971.48 |
| no_ml_tp2_market | R1 | OOS | -165.71 / -357.18 / -12096.71 | -182.50 / -374.34 / -13322.35 | -207.30 / -399.73 / -15133.21 |
| no_ml_tp2_market | R2 | IS | -49.55 / -317.13 / -3121.45 | -69.39 / -337.65 / -4371.47 | -98.76 / -368.04 / -6221.87 |
| no_ml_tp2_market | R2 | OOS | -0.64 / -246.45 / -44.72 | -17.71 / -264.85 / -1239.73 | -43.02 / -292.17 / -3011.58 |

## Per-slice conclusion

- **R1**: primary recency diagnostic gate **FAIL** (IS trades=7, OOS trades=2, OOS EV=-765.97, OOS EV LCB=-1517.00, OOS net=-1531.94, OOS WR=0.0000). TP2 market OOS EV=-765.97 (delta 0.00), net=-1531.94. no_ml OOS EV=-164.94, net=-12040.77, gate=False.
- **R2**: primary recency diagnostic gate **FAIL** (IS trades=35, OOS trades=30, OOS EV=-425.82, OOS EV LCB=-716.74, OOS net=-12774.56, OOS WR=0.2000). TP2 market OOS EV=-427.72 (delta -1.90), net=-12831.65. no_ml OOS EV=0.70, net=49.17, gate=False.

## Causality

- Overall causality pass: **True**
- `label_maturity_probe`: causal training variants pass with failures=0, max_lead_bars<=0 (see `causality.json`); `leaky_diagnostic` is expected to FAIL the probe (failures>0, max_lead_bars>0) and is excluded from acceptance; `no_ml*` variants have no training rows and are recorded as not applicable.
- `maturity_mutation_selftest`: pass=True
- feature future-mutilation (all 4 symbols, raw + rework 19 features): pass=True
- trade causality (no same-bar entries; IS exit<=T-purge; OOS entry>=T+purge): pass=True
- training-window membership/weights verification: pass=True

## Exact commands / environment

- `python3 branches/rework_slices_r2/runner.py --out /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices_r2`
- `pytest -q branches/rework_slices_r2/tests/test_protocol.py`
- `python3 branches/rework_slices_r2/runner.py --help`

```json
{
  "python": "3.11.14",
  "platform": "Linux-6.17.0-41-generic-x86_64-with-glibc2.42",
  "numpy": "2.4.6",
  "pandas": "2.3.3",
  "sklearn": "1.9.1",
  "git_commit": "82e16f90a77526d5b687bbc1de497d716d002acc",
  "git_branch": "herd/slice-new",
  "argv": [
    "branches/rework_slices_r2/runner.py",
    "--out",
    "/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices_r2"
  ]
}
```

## Limitations / negative findings

- Small 15-day slices (IS/OOS 15-16 days each); low trade counts make net_EV LCB noisy; IS/OOS windows are not independent of the 2026 market regime.
- R1/R2 model fits include their own IS bars whose label outcomes closed before the slice OOS boundary T (causal cutoff), so IS metrics are in-sample relative to the fitted cutoff and are not independent OOS evidence; only the OOS columns gate.
- Relative windows [T-1m,T), [T-3m,T-1m), [T-13m,T-3m) end at or before T; with the causal cutoff the last ~H bars before T are excluded, so leaky_diagnostic leaks only the final few bars before T (still caught by the maturity probe).
- OHLCV-only data: no historical L2 orderbook or perpetual funding feed; funding ignored.
- Conservative intrabar convention (SL wins when SL and TP both touched in a bar); slippage sensitivity only on taker exits via taker_slippage_bps (maker entries unchanged).
- Trade boundary purge trim drops trades within purge_bars of the IS/OOS boundary from reported metrics; purge300 drops ~75h at each boundary side.
- leaky_diagnostic is explicitly non-causal and not accepted; its results are shown only to quantify leakage and its maturity probe intentionally fails.
- TP2 market variant converts only the post-TP1 TP2 exit to taker (TP2_MARKET) and applies taker slippage; the rare same-bar TP1+TP2 touch inside the pre-TP1 branch closes TP2 via the existing maker path in shared smc/simulator.py (unchanged per worktree rule).
- Optional IS-only threshold/weight grid optimisation was not run; core deliverables and TP2 market cost quantification were prioritized.
- Model is a linear SGD logistic gate on 19 features; no hyperparameter tuning on OOS.
- Canonical fit ordering is (feature_ts_ms, symbol_rank) with SGDClassifier(shuffle=False) to make variants construction-order invariant; fit_order_sha256 is recorded.
- no_ml variants have no ML training/label probe (kind=no_ml) and are excluded from training-window membership/probe checks while still passing trade-causality checks.
- Primary recency R1 failed diagnostic gate: IS trades=7, OOS trades=2, OOS net_EV LCB=-1517.00.
- Primary recency R2 failed diagnostic gate: IS trades=35, OOS trades=30, OOS net_EV LCB=-716.74.
- TP2 market OOS cost on R1: recency EV -765.97 -> -765.97 (delta 0.00), net -1531.94 -> -1531.94 (delta 0.00).
- TP2 market OOS cost on R2: recency EV -425.82 -> -427.72 (delta -1.90), net -12774.56 -> -12831.65 (delta -57.09).
- Both fresh slices failed the diagnostic gate under the primary recency protocol.

Artifacts: `summary.json`, `causality.json`, `training_ingest.csv` (primary recency full rows), `r1_is_trades.csv`, `r1_oos_trades.csv`, `r2_is_trades.csv`, `r2_oos_trades.csv`, `all_trades.csv`, `legs.csv` (primary recency), `variant_trades_all.csv`, `variant_legs_all.csv` (all variants, bounded), `REPORT.md`.
