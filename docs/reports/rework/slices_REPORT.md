# Two-slice SMC + causal ML-gate experiment (recency-weighted windows)

Generated: 2026-12-22T06:13:54Z | commit `9ea1e9c524e64d400916f8936cce95b45254b6d6` | elapsed 117.04s

## Protocol (frozen)

- Symbols: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT (Bybit 15m perpetuals, data through 2026-12-21).
- S1: IS `[2026-10-20, 2026-11-05)`, OOS `[2026-11-05, 2026-11-20)`; S2: IS `[2026-11-20, 2026-12-05)`, OOS `[2026-12-05, 2026-12-20)` (UTC, half-open).
- Training buckets (feature bar close_ms): W_m1 `[2026-11-20, 2026-12-20)` w=1.0, W_m2 `[2026-09-20, 2026-11-20)` w=0.5, W_1y `[2025-09-20, 2026-09-20)` w=0.1 (recency).
- Causal cutoff: T=OOS start; `label_cutoff_ms = T - max(0, purge_bars-H)*BAR_MS`; ingest j iff `close_ms` in window AND `outcome_close_ms < label_cutoff_ms` AND `close_ms < T - H*BAR_MS` (H=4, BAR_MS=900000, primary purge_bars=4).
- Model: pooled `StandardScaler` + `SGDClassifier(loss=log_loss, alpha=1e-4, max_iter=2000, tol=1e-4, class_weight=balanced, random_state=0, shuffle=False)` on 19 rework_online causal features; sample_weight = raw bucket weight (not normalized); pooled training rows canonically sorted by `(feature_ts_ms, symbol_rank)` (`SYMBOL_RANK` BTC=0, ETH=1, SOL=2, BNB=3) before fit; `fit_order_sha256` recorded per slice/variant in `summary.json`/`causality.json`; fit once per slice/variant, frozen for IS+OOS.
- No-ML baseline variant `no_ml`: same frozen `params.baseline_params()` SMC params, no ML gate (`signal_fn=None`), same costs/slippage/boundary purge for S1/S2 IS/OOS.
- Label: direction sign of H=4 forward return; gate threshold 0.50 (long p>0.5, short p<0.5).
- Frozen SMC params: `params.baseline_params()` v5 default geometry/gate constraints (u_max=0.30, c_max=0.30, max_belief_min=0.50, per-symbol min_score 60/60/58/60) for all runs.
- Backtester: `smc.simulator.SMCBacktester`, equity 100,000, maker 2.0 bps / taker 5.5 bps, primary slippage 0 bps, sensitivity 2/5 bps; conservative intrabar; batch portfolio; each window starts flat. Reported trades are boundary-trimmed per variant purge (IS exit <= T-purge, OOS entry >= T+purge).
- Diagnostic gate: IS trades>=20 AND OOS trades>=20 AND OOS net_expectancy_wilson_lb>0. Win rate >60% is NOT the primary gate.

## Primary (`recency`) per slice

| slice | split | trades | win_rate | gross_pnl | fees | net_pnl | net_EV | EV_LCB | PF | maxDD% | ret% | fee/trade | gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S1 | IS | 52 | 0.4808 | 10261.19 | 4383.78 | 5877.41 | 113.03 | -199.46 | 1.253 | 0.08 | 5.88 | 84.30 | - |
| S1 | OOS | 46 | 0.2609 | -10667.16 | 3494.33 | -14161.49 | -307.86 | -555.66 | 0.459 | 0.16 | -14.16 | 75.96 | False |
| S2 | IS | 53 | 0.3962 | 5920.70 | 3793.62 | 2127.08 | 40.13 | -278.10 | 1.080 | 0.10 | 2.13 | 71.58 | - |
| S2 | OOS | 57 | 0.4737 | 17551.18 | 4324.24 | 13226.94 | 232.05 | -83.50 | 1.517 | 0.06 | 13.23 | 75.86 | False |

## Primary (`recency`) vs no-ML baseline

| slice | split | recency trades | recency EV | recency PnL | recency WR | no_ml trades | no_ml EV | no_ml PnL | no_ml WR | no_ml gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S1 | IS | 52 | 113.03 | 5877.41 | 0.4808 | 70 | -19.40 | -1357.66 | 0.4000 | - |
| S1 | OOS | 46 | -307.86 | -14161.49 | 0.2609 | 78 | -149.81 | -11685.50 | 0.3077 | False |
| S2 | IS | 53 | 40.13 | 2127.08 | 0.3962 | 55 | 43.76 | 2406.73 | 0.4000 | - |
| S2 | OOS | 57 | 232.05 | 13226.94 | 0.4737 | 63 | 194.74 | 12268.50 | 0.4603 | False |

## Raw SMC candidates vs ML-gated variants (per slice/split)

| slice | split | variant | raw SMC rounds (untrimmed) | raw SMC rounds (trimmed) | variant rounds (trimmed) | rejected rounds (untrimmed) | rejected rounds (trimmed) | raw SMC signals | variant signals | rejected signals |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | IS | recency | 70 | 70 | 52 | 18 | 18 | 81 | 62 | 19 |
| S1 | IS | uniform | 70 | 70 | 33 | 37 | 37 | 81 | 40 | 41 |
| S1 | IS | steep | 70 | 70 | 49 | 21 | 21 | 81 | 60 | 21 |
| S1 | IS | purge300 | 70 | 56 | 0 | 70 | 56 | 81 | 0 | 81 |
| S1 | IS | leaky_diagnostic | 70 | 70 | 18 | 52 | 52 | 81 | 24 | 57 |
| S1 | IS | no_ml | 70 | 70 | 70 | 0 | 0 | 81 | 81 | 0 |
| S1 | OOS | recency | 78 | 78 | 46 | 32 | 32 | 83 | 48 | 35 |
| S1 | OOS | uniform | 78 | 78 | 40 | 38 | 38 | 83 | 41 | 42 |
| S1 | OOS | steep | 78 | 78 | 45 | 33 | 33 | 83 | 47 | 36 |
| S1 | OOS | purge300 | 78 | 64 | 1 | 77 | 63 | 83 | 1 | 82 |
| S1 | OOS | leaky_diagnostic | 78 | 78 | 9 | 69 | 69 | 83 | 10 | 73 |
| S1 | OOS | no_ml | 78 | 78 | 78 | 0 | 0 | 83 | 83 | 0 |
| S2 | IS | recency | 55 | 55 | 53 | 2 | 2 | 68 | 66 | 2 |
| S2 | IS | uniform | 55 | 55 | 54 | 1 | 1 | 68 | 67 | 1 |
| S2 | IS | steep | 55 | 55 | 53 | 2 | 2 | 68 | 65 | 3 |
| S2 | IS | purge300 | 55 | 43 | 11 | 36 | 32 | 68 | 22 | 46 |
| S2 | IS | leaky_diagnostic | 55 | 55 | 18 | 37 | 37 | 68 | 22 | 46 |
| S2 | IS | no_ml | 55 | 55 | 55 | 0 | 0 | 68 | 68 | 0 |
| S2 | OOS | recency | 63 | 63 | 57 | 6 | 6 | 75 | 66 | 9 |
| S2 | OOS | uniform | 63 | 63 | 59 | 4 | 4 | 75 | 67 | 8 |
| S2 | OOS | steep | 63 | 63 | 57 | 6 | 6 | 75 | 67 | 8 |
| S2 | OOS | purge300 | 63 | 52 | 6 | 54 | 46 | 75 | 13 | 62 |
| S2 | OOS | leaky_diagnostic | 63 | 63 | 8 | 55 | 55 | 75 | 9 | 66 |
| S2 | OOS | no_ml | 63 | 63 | 63 | 0 | 0 | 75 | 75 | 0 |

`raw_smc` = no-ML frozen-SMC run on the same window (boundary trim uses each variant's purge); rejected = raw_smc minus variant gated run; signal counts reflect simulator cooldown/concurrency context.

## All variants — delta vs primary `recency` (OOS / IS net EV, LCB, WR, trades)

| variant | slice | IS EV | IS EV d | IS WR | OOS trades | OOS EV | OOS EV d | OOS LCB | OOS WR (d) | OOS PnL | gate | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| recency | S1 | 113.03 | 0.00 | 0.4808 | 46 | -307.86 | 0.00 | -555.66 | 0.2609 (0.0000) | -14161.49 | False | primary causal recency weights 1.0/0.5/0.1, purge_bars=4 |
| recency | S2 | 40.13 | 0.00 | 0.3962 | 57 | 232.05 | 0.00 | -83.50 | 0.4737 (0.0000) | 13226.94 | False | primary causal recency weights 1.0/0.5/0.1, purge_bars=4 |
| uniform | S1 | 90.84 | -22.18 | 0.4848 | 40 | -313.44 | -5.58 | -581.69 | 0.2500 (-0.0109) | -12537.69 | False | ablation: all training buckets weight 1.0 |
| uniform | S2 | 65.32 | 25.18 | 0.4074 | 59 | 189.05 | -43.00 | -115.60 | 0.4576 (-0.0161) | 11153.76 | False | ablation: all training buckets weight 1.0 |
| steep | S1 | -30.03 | -143.06 | 0.4082 | 45 | -249.61 | 58.25 | -520.64 | 0.2889 (0.0280) | -11232.31 | False | ablation: steeper recency weights 1.0/0.25/0.05 |
| steep | S2 | 40.13 | 0.00 | 0.3962 | 57 | 232.05 | 0.00 | -83.50 | 0.4737 (0.0000) | 13226.94 | False | ablation: steeper recency weights 1.0/0.25/0.05 |
| purge300 | S1 | 0.00 | -113.03 | 0.0000 | 1 | -1149.13 | -841.27 | -1149.13 | 0.0000 (-0.2609) | -1149.13 | False | ablation: recency weights with purge_bars=300 (cutoff T-296 bars) |
| purge300 | S2 | -189.85 | -229.98 | 0.3636 | 6 | -654.88 | -886.93 | -1621.47 | 0.1667 (-0.3070) | -3929.30 | False | ablation: recency weights with purge_bars=300 (cutoff T-296 bars) |
| leaky_diagnostic | S1 | 200.08 | 87.05 | 0.5556 | 9 | -34.88 | 272.98 | -934.34 | 0.4444 (0.1836) | -313.93 | False | LEAKY DIAGNOSTIC ONLY |
| leaky_diagnostic | S2 | 189.47 | 149.33 | 0.4444 | 8 | 77.63 | -154.42 | -844.55 | 0.5000 (0.0263) | 621.06 | False | LEAKY DIAGNOSTIC ONLY |
| no_ml | S1 | -19.40 | -132.42 | 0.4000 | 78 | -149.81 | 158.04 | -359.65 | 0.3077 (0.0468) | -11685.50 | False | no-ML baseline: frozen SMC params, no ML gate, same costs/slippage/purge |
| no_ml | S2 | 43.76 | 3.63 | 0.4000 | 63 | 194.74 | -37.31 | -104.44 | 0.4603 (-0.0134) | 12268.50 | False | no-ML baseline: frozen SMC params, no ML gate, same costs/slippage/purge |

## Chained S1 OOS -> S2 OOS (equity re-sized)

| variant | S1 final equity | chain trades | chain net PnL | chain ret% | chain EV | chain EV LCB | chain maxDD% |
|---|---:|---:|---:|---:|---:|---:|---:|
| recency | 85838.51 | 103 | -2807.31 | -2.81 | -27.26 | -219.05 | 0.16 |
| uniform | 87462.31 | 99 | -2782.03 | -2.78 | -28.10 | -225.01 | 0.15 |
| steep | 88767.69 | 102 | 509.91 | 0.51 | 5.00 | -195.94 | 0.15 |
| purge300 | 98850.87 | 7 | -5033.48 | -5.03 | -719.07 | -1538.75 | 0.05 |
| leaky_diagnostic | 99686.07 | 17 | 305.10 | 0.31 | 17.95 | -605.67 | 0.05 |
| no_ml | 88314.50 | 141 | -851.09 | -0.85 | -6.04 | -173.11 | 0.16 |

## Slippage sensitivity (taker_slippage_bps)

| variant | slice | split | 0bps EV / LCB / net | 2bps EV / LCB / net | 5bps EV / LCB / net |
|---|---|---|---|---|---|
| recency | S1 | IS | 113.03 / -199.46 / 5877.41 | 95.75 / -218.97 / 4979.02 | 70.08 / -247.99 / 3644.08 |
| recency | S1 | OOS | -307.86 / -555.66 / -14161.49 | -325.13 / -573.91 / -14955.80 | -350.73 / -601.02 / -16133.63 |
| recency | S2 | IS | 40.13 / -278.10 / 2127.08 | 24.68 / -294.81 / 1307.92 | 1.68 / -319.66 / 89.16 |
| recency | S2 | OOS | 232.05 / -83.50 / 13226.94 | 214.53 / -101.59 / 12228.10 | 188.50 / -128.44 / 10744.78 |
| uniform | S1 | IS | 90.84 / -303.57 / 2997.86 | 73.63 / -324.29 / 2429.82 | 47.99 / -355.22 / 1583.64 |
| uniform | S1 | OOS | -313.44 / -581.69 / -12537.69 | -331.43 / -600.89 / -13257.10 | -358.20 / -629.53 / -14327.81 |
| uniform | S2 | IS | 65.32 / -252.82 / 3527.10 | 49.39 / -269.80 / 2667.23 | 25.74 / -295.05 / 1389.85 |
| uniform | S2 | OOS | 189.05 / -115.60 / 11153.76 | 171.76 / -133.32 / 10134.08 | 146.10 / -159.64 / 8620.05 |
| steep | S1 | IS | -30.03 / -320.14 / -1471.55 | -46.30 / -338.74 / -2268.77 | -70.48 / -366.43 / -3453.52 |
| steep | S1 | OOS | -249.61 / -520.64 / -11232.31 | -267.56 / -539.60 / -12040.39 | -294.21 / -567.80 / -13239.35 |
| steep | S2 | IS | 40.13 / -278.10 / 2127.08 | 24.68 / -294.81 / 1307.92 | 1.68 / -319.66 / 89.16 |
| steep | S2 | OOS | 232.05 / -83.50 / 13226.94 | 214.53 / -101.59 / 12228.10 | 188.50 / -128.44 / 10744.78 |
| purge300 | S1 | IS | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| purge300 | S1 | OOS | -1149.13 / -1149.13 / -1149.13 | -1188.87 / -1188.87 / -1188.87 | -1248.48 / -1248.48 / -1248.48 |
| purge300 | S2 | IS | -189.85 / -939.77 / -2088.36 | -213.97 / -970.63 / -2353.62 | -250.04 / -1016.83 / -2750.45 |
| purge300 | S2 | OOS | -654.88 / -1621.47 / -3929.30 | -683.14 / -1660.48 / -4098.87 | -725.46 / -1718.97 / -4352.79 |
| leaky_diagnostic | S1 | IS | 200.08 / -380.44 / 3601.43 | 183.08 / -403.71 / 3295.50 | 157.68 / -438.59 / 2838.20 |
| leaky_diagnostic | S1 | OOS | -34.88 / -934.34 / -313.93 | -60.12 / -969.66 / -541.04 | -97.86 / -1022.57 / -880.77 |
| leaky_diagnostic | S2 | IS | 189.47 / -323.05 / 3410.41 | 173.69 / -342.98 / 3126.40 | 150.06 / -372.87 / 2701.09 |
| leaky_diagnostic | S2 | OOS | 77.63 / -844.55 / 621.06 | 52.28 / -877.83 / 418.28 | 14.34 / -927.70 / 114.75 |
| no_ml | S1 | IS | -19.40 / -253.00 / -1357.66 | -34.78 / -269.54 / -2434.30 | -57.51 / -294.03 / -4026.00 |
| no_ml | S1 | OOS | -149.81 / -359.65 / -11685.50 | -165.37 / -375.25 / -12898.89 | -188.32 / -398.29 / -14689.34 |
| no_ml | S2 | IS | 43.76 / -270.77 / 2406.73 | 27.92 / -287.64 / 1535.68 | 4.34 / -312.74 / 238.76 |
| no_ml | S2 | OOS | 194.74 / -104.44 / 12268.50 | 177.59 / -121.89 / 11188.44 | 152.16 / -147.78 / 9586.02 |

## Causality

- Overall causality pass: **True**
- `label_maturity_probe`: causal variants pass with failures=0, max_lead_bars<=0 (see `causality.json`); `leaky_diagnostic` is expected to FAIL the probe (failures>0, max_lead_bars>0) and is excluded from acceptance.
- `maturity_mutation_selftest`: pass=True
- feature future-mutilation (all 4 symbols, raw + rework 19 features): pass=True
- trade causality (no same-bar entries; IS exit<=T-purge; OOS entry>=T+purge): pass=True
- training-window membership/weights verification: pass=True

## Exact commands / environment

- `python3 branches/rework_slices/runner.py --out /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices`
- `pytest -q branches/rework_slices/tests/test_protocol.py`
- `python3 branches/rework_slices/runner.py --help`

```json
{
  "python": "3.11.14",
  "platform": "Linux-6.17.0-41-generic-x86_64-with-glibc2.42",
  "numpy": "2.4.6",
  "pandas": "2.3.3",
  "sklearn": "1.9.1",
  "git_commit": "9ea1e9c524e64d400916f8936cce95b45254b6d6",
  "git_branch": "herd/slice-core",
  "argv": [
    "branches/rework_slices/runner.py",
    "--out",
    "/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices"
  ]
}
```

## Limitations / negative findings

- Small 15-day slices (IS/OOS 15-16 days each); low trade counts make net_EV LCB noisy; IS/OOS windows are not independent of the 2026 market regime.
- S2 model fit includes S2 IS bars with label outcomes closed before the S2 OOS boundary (Nov20-Dec5) as mandated by the causal cutoff/three-window protocol; S2 IS metrics are therefore in-sample relative to the fitted cutoff. S1 has no W_m1 rows because W_m1 starts after the S1 OOS boundary.
- OHLCV-only data: no historical L2 orderbook or perpetual funding feed; funding ignored.
- Conservative intrabar convention (SL wins when SL and TP both touched in a bar); slippage sensitivity only on taker exits via taker_slippage_bps (maker entries unchanged).
- Trade boundary purge trim drops trades within purge_bars of the IS/OOS boundary from reported metrics; purge300 drops ~75h at each boundary side.
- leaky_diagnostic is explicitly non-causal and not accepted; its results are shown only to quantify leakage and its maturity probe intentionally fails.
- Optional Label B (TP1 vs SL) and threshold ablations were not run; core deliverables were prioritized and runtime stayed bounded.
- Model is a linear SGD logistic gate on 19 features; no hyperparameter tuning on OOS.
- Canonical fit ordering is (feature_ts_ms, symbol_rank) with SGDClassifier(shuffle=False) to make core and ablation fits construction-order invariant; fit_order_sha256 is recorded.
- no_ml baseline has no ML training/label probe (kind=no_ml) and is excluded from training-window membership/probe checks while still passing trade-causality checks.
- Primary recency S1 failed diagnostic gate: IS trades=52, OOS trades=46, OOS net_EV LCB=-555.66.
- Primary recency S2 failed diagnostic gate: IS trades=53, OOS trades=57, OOS net_EV LCB=-83.50.

Artifacts: `summary.json`, `causality.json`, `training_ingest.csv` (primary recency full rows), `s1_is_trades.csv`, `s1_oos_trades.csv`, `s2_is_trades.csv`, `s2_oos_trades.csv`, `all_trades.csv`, `legs.csv` (primary recency), `REPORT.md`.
