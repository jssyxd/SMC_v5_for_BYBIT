# Rework WF baseline — no-ML SMC rule, purged boundary, net-EV gate

## What was tested

- **Data**: Bybit USDT perpetuals BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, 15m, `/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals` (OHLCV only; **no funding feed**).
- **Protocol**: 58 monthly blocks (2022-01..2026-10), IS=H1 days 1-15, OOS=H2 days 16-end, retrained every month; params selected on IS only by max `net_expectancy_wilson_lb` (min 20 IS trades), frozen for OOS.
- **No ML**: pure SMC rule + frozen geometry; retrainable per block only `u_max`, `c_max`, `min_score` (150 grid configs).
- **Purge/embargo**: boundary = day 16 00:00 UTC. A round is excluded if `[entry_ts_ms, exit_ts_ms]` intersects `[boundary - P*15m, boundary + P*15m]` for `P = [4, 300]` bars (H=4 bars=1h label horizon; 300 bars=75h slow-feature margin).
- **Costs**: Bybit linear perp fees maker 2.0 bps / taker 5.5 bps per fill; entry orders are maker limit fills, TP1/TP2 limit fills maker, STOP_LOSS/TP1_FALLBACK taker; per-leg fee table in `legs.csv`, per-round fee breakdown in trades CSVs.
- **Primary acceptance gate (replaces WR>60%)**: IS trades>=200 AND OOS trades>=50 AND IS net-EV 95% LCB>0 AND OOS net-EV 95% LCB>0 AND OOS net PnL>0. `net_expectancy_wilson_lb = mean(net_pnl) - 1.96*SE` (ddof=1). Old WR>60% gate is reported as a **diagnostic only**.

## Exact commands

```bash
cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/wf-baseline
OMP_NUM_THREADS=1 python3 branches/rework_wf/runner.py
```

Runner runs single-process, loads shared causal feature cache read-only (`specs.CACHE_DIR` -> main checkout `.cache`), selects on IS, evaluates OOS, rebuilds trades/legs, runs `smc.causality.audit_artifact_dir` + `smc.causality.check_trade_causality` + feature causality probe, then regenerates this report.

## Headline (primary protocol: full window, unpurged selection)

| split | trades | WR | WR Wilson LB | gross | fees | net | net EV | net EV LCB 95% | SE | t-stat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IS (H1) | 11178 | 41.22% | 40.31% | 752,949.49 | 620,445.08 | 132,504.41 | 11.85 | -5.55 | 8.88 | 1.34 |
| OOS (H2) | 11418 | 39.16% | 38.27% | 352,213.33 | 636,471.10 | -284,257.77 | -24.90 | -41.55 | 8.50 | -2.93 |

- Primary **net gate**: **0 / 58** blocks pass (min samples IS>=200 / OOS>=50; 37/58 blocks meet min samples; 21 fail min samples).
- Aggregate net gate (pooled IS/OOS): **pass=False** checks={"is_min_trades": true, "oos_min_trades": true, "is_net_expectancy_lcb_gt_0": false, "oos_net_expectancy_lcb_gt_0": false, "oos_net_pnl_gt_0": false}
- Old WR>60% diagnostic gate: **0 / 58** blocks (IS>60%: 1, OOS>60%: 0, both>60%: 0).

## Purge / embargo boundary sensitivity

`selection_parity`: params selected on purged IS differ from full-IS selection in **0** blocks (purge 4 bars) and **5** blocks (purge 300 bars).

| variant | selection | eval purge (bars) | IS n | IS WR | IS net | IS EV LCB | OOS n | OOS WR | OOS net | OOS EV LCB | blocks net gate | blocks min samples | old 60% gate (min20) | both WR>60 | IS excluded | OOS excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_window | full | full | 11178 | 41.22% | 132,504.41 | -5.55 | 11418 | 39.16% | -284,257.77 | -41.55 | 0 | 37 | 0 | 0 | 0 | 0 |
| unpurged_selection_trimmed_4 | full | 4 | 11142 | 41.18% | 121,145.74 | -6.56 | 11342 | 39.20% | -275,088.19 | -40.95 | 0 | 37 | 0 | 0 | 36 | 76 |
| unpurged_selection_trimmed_300 | full | 300 | 8844 | 40.80% | 49,887.20 | -13.84 | 8915 | 39.41% | -161,763.16 | -36.94 | 0 | 3 | 0 | 0 | 2334 | 2503 |
| purged_4_selection_trimmed_4 | purge_4 | 4 | 11142 | 41.18% | 121,145.74 | -6.56 | 11342 | 39.20% | -275,088.19 | -40.95 | 0 | 37 | 0 | 0 | 36 | 76 |
| purged_300_selection_trimmed_300 | purge_300 | 300 | 8804 | 40.89% | 70,564.81 | -11.56 | 8915 | 39.54% | -143,378.94 | -34.99 | 0 | 3 | 0 | 0 | 2340 | 2504 |

**Did the 0/58 and negative OOS net conclusions change?**

- Old WR>60% gate (min 20/side): full-window 0/58; trimmed by 4 bars with unchanged params 0/58; purged-4 selection trimmed-4 0/58; purged-300 selection trimmed-300 0/58.
- OOS net PnL of pooled rounds: full -284,257.77; trimmed-4 same params -275,088.19; trimmed-300 same params -161,763.16; purged-4 selection -275,088.19; purged-300 selection -143,378.94.
- Net gate blocks passing: full 0/58; trimmed-4 same params 0/58; purged-4 0/58; purged-300 0/58.
- Conclusion under all 5 variants: OOS net negative in all variants = **True**; 0/58 old gate in all variants = **True**; 0/58 net gate in all variants = **True**. Purge/embargo does not rescue the baseline.

## Per-block net EV LCB (primary full-window selection/eval)

| block | params_hash | IS n | IS net | IS EV LCB | IS t | OOS n | OOS net | OOS EV LCB | OOS t | IS WR | OOS WR | net gate | min samples | OOS excl p300 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022-01 | e94098fe2723 | 234 | -16,671.44 | -179.98 | -1.28 | 279 | 18,252.07 | -83.45 | 0.86 | 34.62% | 43.37% | fail | ok | 0 |
| 2022-02 | e94098fe2723 | 258 | -771.86 | -126.37 | -0.05 | 212 | 6,529.91 | -116.58 | 0.41 | 40.70% | 39.62% | fail | ok | 0 |
| 2022-03 | 8fd0107d0473 | 64 | 7,103.48 | -208.78 | 0.68 | 80 | 7,900.28 | -149.26 | 0.78 | 42.19% | 43.75% | fail | fail | 0 |
| 2022-04 | e94098fe2723 | 228 | -10,842.15 | -169.35 | -0.77 | 236 | -2,874.01 | -121.97 | -0.22 | 39.04% | 39.83% | fail | ok | 0 |
| 2022-05 | e94098fe2723 | 243 | 51,834.79 | 54.85 | 2.64 | 276 | -6,453.63 | -129.94 | -0.43 | 48.15% | 38.77% | fail | ok | 0 |
| 2022-06 | e94098fe2723 | 243 | 7,480.29 | -99.01 | 0.46 | 248 | 12,902.19 | -89.33 | 0.72 | 41.15% | 41.53% | fail | ok | 0 |
| 2022-07 | e94098fe2723 | 247 | -32,221.75 | -245.95 | -2.21 | 258 | 8,484.26 | -104.13 | 0.47 | 35.63% | 41.47% | fail | ok | 0 |
| 2022-08 | e94098fe2723 | 248 | -21,556.54 | -192.07 | -1.62 | 256 | -7,780.48 | -144.48 | -0.52 | 38.31% | 39.06% | fail | ok | 0 |
| 2022-09 | e94098fe2723 | 243 | -12,191.30 | -168.47 | -0.83 | 242 | -11,832.24 | -163.68 | -0.83 | 39.09% | 39.26% | fail | ok | 0 |
| 2022-10 | 8fd0107d0473 | 70 | 15,770.54 | -42.34 | 1.65 | 79 | 8,842.25 | -104.23 | 1.01 | 55.71% | 48.10% | fail | fail | 0 |
| 2022-11 | e94098fe2723 | 231 | 24,096.01 | -34.82 | 1.47 | 226 | -3,001.74 | -138.71 | -0.21 | 43.29% | 38.50% | fail | ok | 0 |
| 2022-12 | e94098fe2723 | 197 | 7,142.85 | -60.86 | 0.73 | 175 | -8,409.43 | -164.79 | -0.81 | 45.18% | 35.43% | fail | fail | 0 |
| 2023-01 | e94098fe2723 | 173 | -10,233.08 | -178.82 | -0.97 | 234 | -25,081.86 | -206.10 | -2.12 | 36.42% | 35.04% | fail | fail | 0 |
| 2023-02 | e94098fe2723 | 224 | 269.36 | -104.73 | 0.02 | 176 | -6,494.43 | -157.72 | -0.60 | 42.41% | 40.34% | fail | ok | 0 |
| 2023-03 | e94098fe2723 | 212 | 18,421.17 | -49.72 | 1.25 | 250 | -13,005.41 | -156.48 | -0.98 | 43.87% | 38.80% | fail | ok | 0 |
| 2023-04 | e94098fe2723 | 165 | -15,801.53 | -205.28 | -1.71 | 211 | -8,271.86 | -157.45 | -0.65 | 33.94% | 39.34% | fail | fail | 0 |
| 2023-05 | 8fd0107d0473 | 76 | 11,602.47 | -97.28 | 1.20 | 71 | -6,227.32 | -302.17 | -0.80 | 47.37% | 38.03% | fail | fail | 0 |
| 2023-06 | e94098fe2723 | 194 | -21,948.82 | -218.61 | -2.10 | 223 | -12,079.49 | -161.75 | -0.99 | 32.47% | 38.12% | fail | fail | 0 |
| 2023-07 | e94098fe2723 | 199 | -765.72 | -109.30 | -0.07 | 178 | -29,406.88 | -256.70 | -3.54 | 39.20% | 29.78% | fail | fail | 0 |
| 2023-08 | e94098fe2723 | 155 | 660.09 | -109.79 | 0.07 | 180 | -7,215.24 | -185.88 | -0.54 | 41.29% | 41.11% | fail | fail | 0 |
| 2023-09 | e94098fe2723 | 199 | -18,904.47 | -190.93 | -1.94 | 171 | -11,594.10 | -166.08 | -1.35 | 36.18% | 36.84% | fail | fail | 0 |
| 2023-10 | e94098fe2723 | 176 | -6,760.99 | -147.50 | -0.69 | 239 | -8,952.11 | -150.26 | -0.65 | 38.07% | 42.26% | fail | fail | 0 |
| 2023-11 | e94098fe2723 | 238 | -3,150.12 | -124.78 | -0.23 | 213 | -16,227.44 | -203.97 | -1.17 | 42.02% | 37.09% | fail | ok | 0 |
| 2023-12 | 8fd0107d0473 | 83 | 14,526.29 | -51.55 | 1.51 | 83 | 7,633.32 | -159.65 | 0.72 | 49.40% | 43.37% | fail | fail | 0 |
| 2024-01 | dcc3e268508c | 219 | -6,568.20 | -141.81 | -0.53 | 246 | -14,869.03 | -160.56 | -1.18 | 40.64% | 38.62% | fail | ok | 0 |
| 2024-02 | e94098fe2723 | 211 | 2,013.63 | -104.07 | 0.16 | 234 | 21,265.14 | -35.66 | 1.41 | 39.34% | 42.31% | fail | ok | 0 |
| 2024-03 | e94098fe2723 | 237 | -22,414.93 | -200.65 | -1.75 | 238 | -8,865.40 | -179.99 | -0.51 | 34.60% | 34.87% | fail | ok | 0 |
| 2024-04 | 8fd0107d0473 | 89 | 28,682.82 | 47.82 | 2.30 | 89 | 712.35 | -219.67 | 0.07 | 52.81% | 41.57% | fail | fail | 0 |
| 2024-05 | e94098fe2723 | 226 | -15,341.90 | -166.25 | -1.35 | 228 | -11,621.53 | -160.19 | -0.91 | 37.17% | 35.53% | fail | ok | 0 |
| 2024-06 | e94098fe2723 | 199 | -13,253.41 | -176.91 | -1.18 | 217 | -4,099.66 | -131.71 | -0.33 | 38.19% | 40.55% | fail | fail | 0 |
| 2024-07 | e94098fe2723 | 255 | 53,595.07 | 69.34 | 2.92 | 230 | -5,072.31 | -127.47 | -0.41 | 51.76% | 37.83% | fail | ok | 0 |
| 2024-08 | 863c2f82c162 | 85 | 34,604.49 | 114.54 | 2.73 | 88 | -4,874.32 | -266.54 | -0.51 | 54.12% | 40.91% | fail | fail | 0 |
| 2024-09 | e94098fe2723 | 212 | -16,498.89 | -190.38 | -1.36 | 248 | -6,323.29 | -120.85 | -0.52 | 33.02% | 40.73% | fail | ok | 0 |
| 2024-10 | e94098fe2723 | 224 | 3,141.27 | -106.10 | 0.23 | 243 | 6,781.29 | -79.31 | 0.51 | 41.07% | 43.21% | fail | ok | 0 |
| 2024-11 | e94098fe2723 | 261 | 8,287.14 | -89.28 | 0.51 | 254 | -626.47 | -108.78 | -0.05 | 43.68% | 39.37% | fail | ok | 0 |
| 2024-12 | e94098fe2723 | 245 | 6,830.84 | -91.25 | 0.46 | 250 | -18,285.08 | -183.67 | -1.30 | 39.59% | 36.80% | fail | ok | 0 |
| 2025-01 | 8fd0107d0473 | 72 | 16,822.82 | -43.41 | 1.65 | 69 | -18,005.80 | -514.80 | -2.01 | 51.39% | 27.54% | fail | fail | 0 |
| 2025-02 | e94098fe2723 | 243 | -9,451.92 | -167.19 | -0.59 | 210 | 13,415.23 | -76.01 | 0.90 | 39.51% | 46.67% | fail | ok | 0 |
| 2025-03 | e94098fe2723 | 233 | 22,881.47 | -49.85 | 1.30 | 243 | -15,134.51 | -162.05 | -1.22 | 46.35% | 38.27% | fail | ok | 0 |
| 2025-04 | e94098fe2723 | 211 | -22,068.31 | -217.97 | -1.81 | 196 | -33,523.79 | -259.13 | -3.81 | 34.60% | 29.08% | fail | ok | 0 |
| 2025-05 | e94098fe2723 | 224 | 735.47 | -115.82 | 0.05 | 242 | 20,822.29 | -23.16 | 1.54 | 43.75% | 46.69% | fail | ok | 0 |
| 2025-06 | e94098fe2723 | 217 | -3,332.16 | -126.66 | -0.27 | 192 | -1,058.24 | -112.02 | -0.10 | 41.47% | 41.67% | fail | ok | 0 |
| 2025-07 | e94098fe2723 | 210 | 2,624.30 | -90.97 | 0.24 | 260 | 14,423.69 | -56.78 | 0.97 | 40.00% | 45.38% | fail | ok | 0 |
| 2025-08 | e94098fe2723 | 238 | 2,327.28 | -100.52 | 0.17 | 226 | -17,679.76 | -179.71 | -1.51 | 40.34% | 34.51% | fail | ok | 0 |
| 2025-09 | 8fd0107d0473 | 74 | 4,464.56 | -165.23 | 0.52 | 74 | 1,805.33 | -217.47 | 0.20 | 44.59% | 44.59% | fail | fail | 0 |
| 2025-10 | e94098fe2723 | 215 | 11,549.32 | -79.62 | 0.79 | 238 | 2,382.45 | -111.10 | 0.16 | 42.79% | 38.66% | fail | ok | 0 |
| 2025-11 | e94098fe2723 | 221 | -15,487.86 | -188.64 | -1.16 | 233 | -19,498.26 | -205.18 | -1.35 | 35.75% | 36.91% | fail | ok | 0 |
| 2025-12 | e94098fe2723 | 234 | 10,404.69 | -83.80 | 0.68 | 198 | -20,900.00 | -214.72 | -1.90 | 43.59% | 30.81% | fail | ok | 0 |
| 2026-01 | 8fd0107d0473 | 80 | 15,906.75 | -41.06 | 1.62 | 86 | -4,062.08 | -246.37 | -0.46 | 52.50% | 40.70% | fail | fail | 0 |
| 2026-02 | 8fd0107d0473 | 94 | 23,223.76 | -15.86 | 1.84 | 57 | -4,228.01 | -331.22 | -0.57 | 51.06% | 42.11% | fail | fail | 0 |
| 2026-03 | e94098fe2723 | 238 | -4,926.60 | -124.34 | -0.39 | 229 | -7,184.23 | -144.95 | -0.54 | 41.60% | 39.30% | fail | ok | 0 |
| 2026-04 | e94098fe2723 | 210 | 2,644.98 | -100.55 | 0.22 | 206 | -13,050.14 | -163.66 | -1.24 | 43.33% | 37.86% | fail | ok | 0 |
| 2026-05 | 8fd0107d0473 | 69 | 22,726.82 | 61.43 | 2.41 | 77 | -4,268.93 | -262.00 | -0.53 | 60.87% | 37.66% | fail | fail | 0 |
| 2026-06 | e94098fe2723 | 261 | 45,604.28 | 17.62 | 2.18 | 219 | -18,122.54 | -186.34 | -1.57 | 49.43% | 36.07% | fail | ok | 0 |
| 2026-07 | e94098fe2723 | 207 | -1,792.85 | -129.10 | -0.14 | 197 | -8,955.85 | -140.03 | -0.94 | 41.55% | 39.59% | fail | ok | 0 |
| 2026-08 | e94098fe2723 | 154 | -23,313.44 | -242.43 | -3.26 | 216 | 31,993.86 | -1.12 | 1.95 | 32.47% | 47.22% | fail | fail | 0 |
| 2026-09 | e94098fe2723 | 205 | -20,939.40 | -203.87 | -1.97 | 190 | -8,108.61 | -166.27 | -0.68 | 37.07% | 37.89% | fail | ok | 0 |
| 2026-10 | e94098fe2723 | 205 | 1,734.93 | -108.10 | 0.14 | 199 | -15,078.18 | -183.98 | -1.37 | 44.88% | 34.17% | fail | ok | 0 |

## Costs: per-leg fees, reconciliation, slippage

- Fee schedule: maker **2.0 bps**, taker **5.5 bps** per fill.
- Reconciled: **True** (round fee sum vs legs max abs diff 1.421e-14; entry fee vs maker rate max abs diff 1.421e-14).

| kind | reason | tier | legs | notional | fee | bps (weighted) | target bps | max dev bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ENTRY | ENTRY | maker | 22596 | 1,915,292,817 | 383,058.56 | 2.0000 | 2.00 | 0.000000 |
| EXIT | STOP_LOSS | taker | 13517 | 1,140,765,725 | 627,421.15 | 5.5000 | 5.50 | 0.000000 |
| EXIT | TP1 | maker | 9124 | 233,009,963 | 46,601.99 | 2.0000 | 2.00 | 0.000000 |
| EXIT | TP1_FALLBACK | taker | 4455 | 261,585,819 | 143,872.20 | 5.5000 | 5.50 | 0.000000 |
| EXIT | TP2 | maker | 4624 | 279,811,378 | 55,962.28 | 2.0000 | 2.00 | 0.000000 |

Per-round breakdown columns in `is_trades.csv` / `oos_trades.csv` / `all_trades.csv`: `entry_fee`, `exit_fees`, `fees`, `entry_notional`, `taker_notional`, `maker_notional`; `legs.csv` has one row per fill leg (entry + each exit) with `round_id`, reason, maker/taker, fee, fee_bps, notional.

### Slippage sensitivity

Method: offline recompute from saved trade notionals (no path re-simulation). `taker_leg_notional` applies adverse bps to taker exit notionals (matches `taker_slippage_bps` semantics, which only hits non-maker exits); `all_fill_notional` applies bps to entry+exit notionals (conservative upper bound). Fees assumed unchanged; fill-trigger paths unchanged.

| method | slippage bps | IS n | IS net | IS EV LCB | OOS n | OOS net | OOS EV LCB | OOS WR | blocks net gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| taker_leg_notional | 0 | 11178 | 132,504.41 | -5.55 | 11418 | -284,257.77 | -41.55 | 39.16% | 0 |
| taker_leg_notional | 2 | 11178 | -5,028.12 | -17.97 | 11418 | -427,195.55 | -54.19 | 39.16% | 0 |
| taker_leg_notional | 5 | 11178 | -211,326.92 | -36.60 | 11418 | -641,602.22 | -73.14 | 39.16% | 0 |
| all_fill_notional | 0 | 11178 | 132,504.41 | -5.55 | 11418 | -284,257.77 | -41.55 | 39.16% | 0 |
| all_fill_notional | 2 | 11178 | -247,258.74 | -39.53 | 11418 | -670,587.77 | -75.40 | 39.16% | 0 |
| all_fill_notional | 5 | 11178 | -816,903.46 | -90.51 | 11418 | -1,250,083 | -126.18 | 39.16% | 0 |

Offline-vs-simulator spot check (`taker_slippage_bps=2`) on first 3 blocks: max |net diff| = 129.49 USDT. offline uses original fill notionals * bps (taker legs only, matching simulator taker_slippage_bps semantics which applies only to non-maker exits)

The residual gap is expected: the simulator applies slippage to the fill price before charging the exit fee (so taker fees shrink slightly) and resizes later trades from the changed free equity; the offline recompute holds original qty/fees fixed, making it a slightly conservative fixed-notional approximation.

## Causality / artifact audit

- `smc.causality.audit_artifact_dir`: pass=**True** (recomputed IS/OOS metrics match summary; protocol.win_threshold=0.60 present for audit compatibility)
- `smc.causality.check_trade_causality`: pass=**True** over 22596 rounds
- Feature causality probe: pass=**True** (3 probes)
- OOS frozen params check: pass=**True** (mismatches=0 / 11418)
- Selection IS-only: grid params evaluated only inside each block's IS H1 window; OOS window never read for selection
- Purge boundary exclusion counts (primary selected params): {"purge_4_bars": {"is_rounds_excluded_primary": 36, "oos_rounds_excluded_primary": 76}, "purge_300_bars": {"is_rounds_excluded_primary": 2334, "oos_rounds_excluded_primary": 2503}}
- `smc.purge.boundary_trim_trades` + `check_trade_causality` purge-boundary check: purge_4_bars: pass=True (IS n=11153, OOS n=11357, failing blocks=0); purge_300_bars: pass=True (IS n=8849, OOS n=8919, failing blocks=0)
- **Overall causality pass: True** (details in `causality.json`).

- **Parity with `artifacts/baseline_monthly`**: pass=**True** (58 blocks; hash mismatches=0, metric mismatches=0).

## Negative findings

- Baseline SMC rule fails the net-EV gate on OOS=True: OOS net -284,257.77 USDT, OOS net EV LCB -41.55 USDT/trade, OOS WR 39.16%.
- OOS gross 352,213.33 vs fees 636,471.10 vs net -284,257.77; win rate 39.16% (not a fee-only gap; gross does not cover a sub-50% WR).
- Min-sample rule: only 37/58 blocks have IS>=200 and OOS>=50; the rest are marked fail regardless of PnL.
- Purge/embargo at ±4 bars changes few trades; ±300 bars trims 75h each side. Selection differs from full-IS in 5 blocks at 300 bars; trimmed variants pass the net gate in 0/58 (purged-300) blocks.
- Slippage at 2/5 bps only worsens net PnL/EV for the primary trade set; see table for any gate pass.

## Limitations

- **Funding absent**: data is OHLCV-only; Bybit perp funding payments (8h) are not modeled, which matters for holds across funding stamps.
- 15m OHLC intrabar ambiguity: conservative convention gives SL priority when SL and TP both touch; no L2/orderbook or real fill probability model; maker limit entries/TPs assumed filled on touch.
- Offline slippage sensitivity does not re-simulate path/fill changes; spot-check reported above.
- Purge at ±300 bars removes most trades near boundary; remaining sample is small for some blocks; selection fallback to unconstrained grid is recorded (`fallback_no_min_trades`).
- Positions still open at slice end are not finalized into rounds by the simulator; 4 partial TP1 leg(s) from such open positions under the primary params are excluded from `legs.csv`/round accounting (baseline convention).
- Selection only tunes 3 scalar gate params (u_max, c_max, min_score); geometry is frozen.

## Artifacts

- Directory: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/wf_baseline`
- `summary.json` (top-level `overall_is`/`overall_oos`, `protocol.win_threshold=0.60` audit compat, net gate fields, fee/slippage/purge summaries)
- `is_trades.csv`, `oos_trades.csv`, `all_trades.csv`, `legs.csv`
- `selected_params_by_block.json`, `boundary_sensitivity.json`, `causality.json`, `REPORT.md`
