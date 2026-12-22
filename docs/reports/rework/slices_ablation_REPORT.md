# Two-slice SMC/ML-gate weight & leakage ablation

Artifacts: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices_ablation`

## Protocol (frozen)

- Data: Bybit 15m, symbols BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT; bar_ms=900000.
- S1: IS `2026-10-20T00:00:00Z` .. `2026-11-05T00:00:00Z` (excl), OOS `2026-11-05T00:00:00Z` .. `2026-11-20T00:00:00Z` (excl); T=OOS start=1793836800000 ms; label_cutoff=1793836800000 ms.
- S2: IS `2026-11-20T00:00:00Z` .. `2026-12-05T00:00:00Z` (excl), OOS `2026-12-05T00:00:00Z` .. `2026-12-20T00:00:00Z` (excl); T=OOS start=1796428800000 ms; label_cutoff=1796428800000 ms.
- Training windows: W_m1 [2026-11-20, 2026-12-20) w=1.0, W_m2 [2026-09-20, 2026-11-20) w=0.5, W_1y [2025-09-20, 2026-09-20) w=0.1 (same windows for S1 and S2).
- Causal admissions: feature close_ms in a window AND direction-label outcome_close_ms < label_cutoff_ms AND close_ms < T - H*BAR_MS (H=4, purge_bars=4).
- Model: StandardScaler + SGDClassifier(loss='log_loss', alpha=1e-4, max_iter=2000, tol=1e-4, class_weight='balanced', random_state=0, shuffle=False), pooled symbols, sample_weight = window weight, direction label.
- Canonical fit order: pooled rows sorted by `(feature_close_ms asc, symbol_rank asc)`; `fit_order_sha256` hashes the C-order int64 `[feature_close_ms, symbol_rank]` matrix in exact fit order. This removes symbol-major vs window-major ordering sensitivity.
- Gate: threshold 0.5, same `make_gated_signal_fn` semantics as core (long p>0.5, short p<0.5, frozen SMC filters + `params.baseline_params()` geometry/gate values).
- Costs: maker 2.0 bps / taker 5.5 bps per leg, slippage 0 bps primary + 2/5 bps taker slippage sensitivity; initial_equity=100000.
- Boundary purge (4 bars): IS trades exit <= boundary - purge, OOS trades enter >= boundary + purge (`smc.purge.boundary_trim_trades`).
- `leaky_full_windows` is a **LEAKY diagnostic only** (ignores the causal cutoff and fits on all rows in the literal three windows, including rows after OOS start); it is NOT an accepted variant.
- `no_ml` baseline: frozen SMC params/geometry only (`signal_fn=None`, same costs, slippage and boundary purge); no model is trained.

## Exact commands
```bash
cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/slice-ablation
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m unittest branches.rework_slices_ablation.test_ablation -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 branches/rework_slices_ablation/run_ablation.py --out /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices_ablation
```

## Training ingest counts

| slice | variant | leaky | n_ingested | pos_rate | max_outcome-T (bars) | n_outcome after cutoff |
|---|---|---|---:|---:|---:|---:|
| S1 | recency | False | 157808 | 0.5000 | -1.00 | 0 |
| S1 | uniform | False | 157808 | 0.5000 | -1.00 | 0 |
| S1 | steep | False | 157808 | 0.5000 | -1.00 | 0 |
| S1 | leaky_full_windows | True | 175104 | 0.4981 | 4323.00 | 17296 |
| S2 | recency | False | 169328 | 0.4973 | -1.00 | 0 |
| S2 | uniform | False | 169328 | 0.4973 | -1.00 | 0 |
| S2 | steep | False | 169328 | 0.4973 | -1.00 | 0 |
| S2 | leaky_full_windows | True | 175104 | 0.4981 | 1443.00 | 5776 |

## Model fit order (canonical, `shuffle=False`)

| slice | variant | n_ingested | n_iter | fit_order_sha256 | coef_sha256 |
|---|---|---:|---:|---|---|
| S1 | recency | 157808 | 6 | `bc737d250784810721a656f2283402719438b704e95e101e20fa54e8e368e7df` | `bbfa0989e1b99b51ddc0995c34c9eaadedcb335e96fae0cbd69507219db852c0` |
| S1 | uniform | 157808 | 7 | `bc737d250784810721a656f2283402719438b704e95e101e20fa54e8e368e7df` | `e7d5c2d4263714adc39077f3f1f75dff4e838ec064970c81d747b9420cae8898` |
| S1 | steep | 157808 | 6 | `bc737d250784810721a656f2283402719438b704e95e101e20fa54e8e368e7df` | `326631142677e6eb41769a6f576e62c4cf63c5c9924f1f683f1d0ffa90e70a3e` |
| S1 | leaky_full_windows | 175104 | 6 | `69ac2f59e4c03cd6a9ff1215c9b6780274c5fac80a0a53660b8fe378069635f2` | `1e243d7d4d4d63609819328e621eefbe0e25a96caaa6c26998995153a3544370` |
| S2 | recency | 169328 | 6 | `39d4ecf2a40951588d915bb4c1c08cf19d6ea1e3523d8ddd13c00dcd90ca9b21` | `a0f3b0cdb7623082d7ef85147597f8f436273d1810558d3a356d59d7ca797722` |
| S2 | uniform | 169328 | 7 | `39d4ecf2a40951588d915bb4c1c08cf19d6ea1e3523d8ddd13c00dcd90ca9b21` | `7f2c96f886ed8cc94033763b9a98f2e0c4bfc49243bd676eaf16af3555c9665a` |
| S2 | steep | 169328 | 6 | `39d4ecf2a40951588d915bb4c1c08cf19d6ea1e3523d8ddd13c00dcd90ca9b21` | `87f96e86ed23d8d22180a0caedcd5a3d02d6817031a743d6778a59fa17b52f61` |
| S2 | leaky_full_windows | 175104 | 6 | `69ac2f59e4c03cd6a9ff1215c9b6780274c5fac80a0a53660b8fe378069635f2` | `1e243d7d4d4d63609819328e621eefbe0e25a96caaa6c26998995153a3544370` |

## Raw SMC candidates and ML gate rejections

| slice | split | no_ml raw rounds | no_ml used rounds | variant | SMC candidate bars | gate passed bars | gate rejected bars (long/short) |
|---|---|---:|---:|---|---:|---:|---|
| S1 | IS | 70 | 70 | recency | 105 | 76 | 29 (14/15) |
| S1 | IS | 70 | 70 | uniform | 105 | 53 | 52 (31/21) |
| S1 | IS | 70 | 70 | steep | 105 | 76 | 29 (16/13) |
| S1 | IS | 70 | 70 | leaky_full_windows | 105 | 31 | 74 (45/29) |
| S1 | OOS | 78 | 78 | recency | 113 | 62 | 51 (2/49) |
| S1 | OOS | 78 | 78 | uniform | 113 | 53 | 60 (8/52) |
| S1 | OOS | 78 | 78 | steep | 113 | 59 | 54 (3/51) |
| S1 | OOS | 78 | 78 | leaky_full_windows | 113 | 13 | 100 (40/60) |
| S2 | IS | 55 | 55 | recency | 91 | 89 | 2 (2/0) |
| S2 | IS | 55 | 55 | uniform | 91 | 90 | 1 (1/0) |
| S2 | IS | 55 | 55 | steep | 91 | 88 | 3 (3/0) |
| S2 | IS | 55 | 55 | leaky_full_windows | 91 | 25 | 66 (16/50) |
| S2 | OOS | 63 | 63 | recency | 91 | 82 | 9 (9/0) |
| S2 | OOS | 63 | 63 | uniform | 91 | 82 | 9 (9/0) |
| S2 | OOS | 63 | 63 | steep | 91 | 83 | 8 (8/0) |
| S2 | OOS | 63 | 63 | leaky_full_windows | 91 | 9 | 82 (40/42) |

## Per-slice / per-split metrics (slippage 0 bps)

### S1 IS

| variant | trades | wins | win_rate | gross_pnl | fees | net_pnl | net_exp | net_exp_wilson_lb | PF | maxDD% | return% | fee/trade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recency | 52 | 25 | 0.4808 | 10261.19 | 4383.78 | 5877.41 | 113.03 | -199.46 | 1.2527107031939924 | 0.08 | 5.88 | 84.30 |
| uniform | 33 | 16 | 0.4848 | 5767.33 | 2769.47 | 2997.86 | 90.84 | -303.57 | 1.198542748610084 | 0.05 | 3.00 | 83.92 |
| steep | 49 | 20 | 0.4082 | 2283.74 | 3755.29 | -1471.55 | -30.03 | -320.14 | 0.9343788967704956 | 0.10 | -1.47 | 76.64 |
| **LEAKY** leaky_full_windows | 18 | 10 | 0.5556 | 5206.31 | 1604.88 | 3601.43 | 200.08 | -380.44 | 1.4498083263726607 | 0.03 | 3.60 | 89.16 |
| no_ml | 70 | 28 | 0.4000 | 3741.02 | 5098.68 | -1357.66 | -19.40 | -253.00 | 0.9563534597281738 | 0.12 | -1.36 | 72.84 |

### S1 OOS

| variant | trades | wins | win_rate | gross_pnl | fees | net_pnl | net_exp | net_exp_wilson_lb | PF | maxDD% | return% | fee/trade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recency | 46 | 12 | 0.2609 | -10667.16 | 3494.33 | -14161.49 | -307.86 | -555.66 | 0.45875464372008656 | 0.16 | -14.16 | 75.96 |
| uniform | 40 | 10 | 0.2500 | -9397.84 | 3139.85 | -12537.69 | -313.44 | -581.69 | 0.45994124601607517 | 0.15 | -12.54 | 78.50 |
| steep | 45 | 13 | 0.2889 | -7717.00 | 3515.32 | -11232.31 | -249.61 | -520.64 | 0.5544085505264446 | 0.15 | -11.23 | 78.12 |
| **LEAKY** leaky_full_windows | 9 | 4 | 0.4444 | 743.83 | 1057.76 | -313.93 | -34.88 | -934.34 | 0.9459109455295504 | 0.03 | -0.31 | 117.53 |
| no_ml | 78 | 24 | 0.3077 | -6334.70 | 5350.80 | -11685.50 | -149.81 | -359.65 | 0.7073954431277093 | 0.16 | -11.69 | 68.60 |

### S2 IS

| variant | trades | wins | win_rate | gross_pnl | fees | net_pnl | net_exp | net_exp_wilson_lb | PF | maxDD% | return% | fee/trade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recency | 53 | 21 | 0.3962 | 5920.70 | 3793.62 | 2127.08 | 40.13 | -278.10 | 1.0804508159093282 | 0.10 | 2.13 | 71.58 |
| uniform | 54 | 22 | 0.4074 | 7483.70 | 3956.59 | 3527.10 | 65.32 | -252.82 | 1.132443127394564 | 0.09 | 3.53 | 73.27 |
| steep | 53 | 21 | 0.3962 | 5920.70 | 3793.62 | 2127.08 | 40.13 | -278.10 | 1.0804508159093282 | 0.10 | 2.13 | 71.58 |
| **LEAKY** leaky_full_windows | 18 | 8 | 0.4444 | 4804.48 | 1394.07 | 3410.41 | 189.47 | -323.05 | 1.4815315655228576 | 0.02 | 3.41 | 77.45 |
| no_ml | 55 | 22 | 0.4000 | 6438.75 | 4032.02 | 2406.73 | 43.76 | -270.77 | 1.0869039500236266 | 0.10 | 2.41 | 73.31 |

### S2 OOS

| variant | trades | wins | win_rate | gross_pnl | fees | net_pnl | net_exp | net_exp_wilson_lb | PF | maxDD% | return% | fee/trade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recency | 57 | 27 | 0.4737 | 17551.18 | 4324.24 | 13226.94 | 232.05 | -83.50 | 1.5168048418416755 | 0.06 | 13.23 | 75.86 |
| uniform | 59 | 27 | 0.4576 | 15521.99 | 4368.23 | 11153.76 | 189.05 | -115.60 | 1.4132678266984273 | 0.06 | 11.15 | 74.04 |
| steep | 57 | 27 | 0.4737 | 17551.18 | 4324.24 | 13226.94 | 232.05 | -83.50 | 1.5168048418416755 | 0.06 | 13.23 | 75.86 |
| **LEAKY** leaky_full_windows | 8 | 4 | 0.5000 | 1465.69 | 844.64 | 621.06 | 77.63 | -844.55 | 1.1368885748200206 | 0.04 | 0.62 | 105.58 |
| no_ml | 63 | 29 | 0.4603 | 16879.62 | 4611.12 | 12268.50 | 194.74 | -104.44 | 1.4186793540998281 | 0.06 | 12.27 | 73.19 |

## Leaky lookahead delta vs causal recency

| slice | split | delta trades | delta net_pnl | delta net_exp | delta net_exp_wilson_lb | delta win_rate | delta return% |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | IS | -34 | -2275.97 | 87.05 | -180.98 | 0.0748 | -2.28 |
| S1 | OOS | -37 | 13847.56 | 272.98 | -378.68 | 0.1836 | 13.85 |
| S2 | IS | -35 | 1283.33 | 149.33 | -44.94 | 0.0482 | 1.28 |
| S2 | OOS | -49 | -12605.88 | -154.42 | -761.05 | 0.0263 | -12.61 |

## Slippage sensitivity (net_pnl / net_exp / return%)

| slice | split | variant | 0 bps | 2 bps | 5 bps |
|---|---|---|---|---|---|
| S1 | IS | recency | 5877 / 113.03 / 5.88 | 4979 / 95.75 / 4.98 | 3644 / 70.08 / 3.64 |
| S1 | IS | uniform | 2998 / 90.84 / 3.00 | 2430 / 73.63 / 2.43 | 1584 / 47.99 / 1.58 |
| S1 | IS | steep | -1472 / -30.03 / -1.47 | -2269 / -46.30 / -2.27 | -3454 / -70.48 / -3.45 |
| S1 | IS | **LEAKY** leaky_full_windows | 3601 / 200.08 / 3.60 | 3295 / 183.08 / 3.30 | 2838 / 157.68 / 2.84 |
| S1 | IS | no_ml | -1358 / -19.40 / -1.36 | -2434 / -34.78 / -2.43 | -4026 / -57.51 / -4.03 |
| S1 | OOS | recency | -14161 / -307.86 / -14.16 | -14956 / -325.13 / -14.96 | -16134 / -350.73 / -16.13 |
| S1 | OOS | uniform | -12538 / -313.44 / -12.54 | -13257 / -331.43 / -13.26 | -14328 / -358.20 / -14.33 |
| S1 | OOS | steep | -11232 / -249.61 / -11.23 | -12040 / -267.56 / -12.04 | -13239 / -294.21 / -13.24 |
| S1 | OOS | **LEAKY** leaky_full_windows | -314 / -34.88 / -0.31 | -541 / -60.12 / -0.54 | -881 / -97.86 / -0.88 |
| S1 | OOS | no_ml | -11685 / -149.81 / -11.69 | -12899 / -165.37 / -12.90 | -14689 / -188.32 / -14.69 |
| S2 | IS | recency | 2127 / 40.13 / 2.13 | 1308 / 24.68 / 1.31 | 89 / 1.68 / 0.09 |
| S2 | IS | uniform | 3527 / 65.32 / 3.53 | 2667 / 49.39 / 2.67 | 1390 / 25.74 / 1.39 |
| S2 | IS | steep | 2127 / 40.13 / 2.13 | 1308 / 24.68 / 1.31 | 89 / 1.68 / 0.09 |
| S2 | IS | **LEAKY** leaky_full_windows | 3410 / 189.47 / 3.41 | 3126 / 173.69 / 3.13 | 2701 / 150.06 / 2.70 |
| S2 | IS | no_ml | 2407 / 43.76 / 2.41 | 1536 / 27.92 / 1.54 | 239 / 4.34 / 0.24 |
| S2 | OOS | recency | 13227 / 232.05 / 13.23 | 12228 / 214.53 / 12.23 | 10745 / 188.50 / 10.74 |
| S2 | OOS | uniform | 11154 / 189.05 / 11.15 | 10134 / 171.76 / 10.13 | 8620 / 146.10 / 8.62 |
| S2 | OOS | steep | 13227 / 232.05 / 13.23 | 12228 / 214.53 / 12.23 | 10745 / 188.50 / 10.74 |
| S2 | OOS | **LEAKY** leaky_full_windows | 621 / 77.63 / 0.62 | 418 / 52.28 / 0.42 | 115 / 14.34 / 0.11 |
| S2 | OOS | no_ml | 12268 / 194.74 / 12.27 | 11188 / 177.59 / 11.19 | 9586 / 152.16 / 9.59 |

## Chained compounding (slippage 0 bps)

| variant | chain | start equity | end equity | return% |
|---|---|---:|---:|---:|
| recency | OOS_S1_then_S2 | 100000 | 97192.32 | -2.81 |
| recency | IS_then_OOS_S1 | 100000 | 90883.59 | -9.12 |
| recency | IS_then_OOS_S2 | 100000 | 115635.37 | 15.64 |
| recency | IS_OOS_sequence_S1_then_IS_OOS_S2 | 100000 | 105093.58 | 5.09 |
| uniform | OOS_S1_then_S2 | 100000 | 97217.64 | -2.78 |
| uniform | IS_then_OOS_S1 | 100000 | 90084.31 | -9.92 |
| uniform | IS_then_OOS_S2 | 100000 | 115074.26 | 15.07 |
| uniform | IS_OOS_sequence_S1_then_IS_OOS_S2 | 100000 | 103663.85 | 3.66 |
| steep | OOS_S1_then_S2 | 100000 | 100508.94 | 0.51 |
| steep | IS_then_OOS_S1 | 100000 | 87461.43 | -12.54 |
| steep | IS_then_OOS_S2 | 100000 | 115635.37 | 15.64 |
| steep | IS_OOS_sequence_S1_then_IS_OOS_S2 | 100000 | 101136.34 | 1.14 |
| leaky_full_windows | OOS_S1_then_S2 | 100000 | 100305.18 | 0.31 |
| leaky_full_windows | IS_then_OOS_S1 | 100000 | 103276.20 | 3.28 |
| leaky_full_windows | IS_then_OOS_S2 | 100000 | 104052.65 | 4.05 |
| leaky_full_windows | IS_OOS_sequence_S1_then_IS_OOS_S2 | 100000 | 107461.62 | 7.46 |
| no_ml | OOS_S1_then_S2 | 100000 | 99149.37 | -0.85 |
| no_ml | IS_then_OOS_S1 | 100000 | 87115.49 | -12.88 |
| no_ml | IS_then_OOS_S2 | 100000 | 114970.50 | 14.97 |
| no_ml | IS_OOS_sequence_S1_then_IS_OOS_S2 | 100000 | 100157.12 | 0.16 |

## Causality checks

| probe | n | n_failures | max_lead_bars | pass | note |
|---|---:|---:|---:|---|---|
| S1_causal | 157808 | 0 | -1.000 | True | causal |
| S1_leaky_full_windows_EXPECTED_FAIL | 175104 | 17292 | 4323.000 | False | LEAKY diagnostic (expected fail) |
| S2_causal | 169328 | 0 | -1.000 | True | causal |
| S2_leaky_full_windows_EXPECTED_FAIL | 175104 | 5772 | 1443.000 | False | LEAKY diagnostic (expected fail) |

- `maturity_mutation_selftest`: pass=True (leaky_detected=True, correct_passes=True).
- `smc.causality.check_feature_causality`: pass=True (probes=4, n_failures=0).
- rework_online feature future-mutilation: pass=True (probes=[169745, 172721, 174161], n_failures=0).
- `check_trade_causality` with boundary purge (4 bars): pass=True.
- **overall causality pass (excluding known-leaky diagnostic): True**.

## Artifacts

- `REPORT.md`
- `causality.json`
- `summary.json`
- `trades_S1_leaky_full_windows_IS.csv`
- `trades_S1_leaky_full_windows_OOS.csv`
- `trades_S1_no_ml_IS.csv`
- `trades_S1_no_ml_OOS.csv`
- `trades_S1_recency_IS.csv`
- `trades_S1_recency_OOS.csv`
- `trades_S1_steep_IS.csv`
- `trades_S1_steep_OOS.csv`
- `trades_S1_uniform_IS.csv`
- `trades_S1_uniform_OOS.csv`
- `trades_S2_leaky_full_windows_IS.csv`
- `trades_S2_leaky_full_windows_OOS.csv`
- `trades_S2_no_ml_IS.csv`
- `trades_S2_no_ml_OOS.csv`
- `trades_S2_recency_IS.csv`
- `trades_S2_recency_OOS.csv`
- `trades_S2_steep_IS.csv`
- `trades_S2_steep_OOS.csv`
- `trades_S2_uniform_IS.csv`
- `trades_S2_uniform_OOS.csv`
- `training_ingest.csv`

## Limitations / notes

- S1 and S2 use the same fixed training windows; causal truncation at T means S1 causal training has only W_1y (full) + W_m2 head, while S2 causal training has W_1y + W_m2 + W_m1 head.
- IS metrics are evaluated with the model trained up to its own OOS-start cutoff T; for S1 the IS window precedes T so IS labels are inside the causal training set (in-sample-like), while S2 IS [2026-11-20,2026-12-05) also precedes T.
- Reported trades are purged at the IS/OOS boundary (4 bars) via smc.purge.boundary_trim_trades; raw window counts and dropped counts are in summary.json.
- leaky_full_windows is a lookahead-bias diagnostic only; its metrics must never be used as an accepted result.
- Chained OOS_S1_then_S2 compounds S1 OOS return then S2 OOS return multiplicatively; the S2 IS period between them is not traded, and each slice backtest is sized from initial_equity=100000 rather than rescaling the second slice by the first slice's ending equity.
- Slippage sensitivity uses StrategyParams.taker_slippage_bps (taker/market exits only; maker entries/TP fills unchanged); funding is not modelled.
- Pooled training rows are canonically sorted by (feature_close_ms asc, symbol_rank asc) and SGDClassifier uses shuffle=False, so coefficients no longer depend on symbol-major vs window-major construction order; fit_order_sha256 and coef_sha256 are recorded per slice/variant.
- ML gate rejection counts are bar-level over all four symbols in each slice window (before portfolio concurrency/cooldown); raw SMC candidate rounds are the no_ml baseline rounds (raw and boundary-purged).
