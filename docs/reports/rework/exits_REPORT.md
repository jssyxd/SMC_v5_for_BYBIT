# Rework exits — single-source exit/cost spec + purged monthly WF

Generated: 2026-12-22T04:33:07.448078+00:00  
Branch code: `branches/rework_exits/`  
Artifacts: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/exits`

## 1. Goal and v4 vs v5 resolution

- **v4 claim** (`SMC_v4/configs/frozen_params.json:15-18`, `SMC_v4/docs/LESSONS_TP_FITTING.md:35-37`, `SMC_v4/docs/OPTIMIZATION_LOG.md:104-113,132-134`, `SMC_v4/CHANGELOG.md:64-67`): TP1 = 1.5R closes **50%**, remaining stop moved to **breakeven**, rest to TP2 = 2.0R.
- **v5 claim** (`SMC_v4/v5/README.md:8-18`, `SMC_v4/v5/configs/frozen_params.json:16-24`, `SMC_v4/CHANGELOG.md:6-9`, `bybit_lab/README.md:24-26`, `bybit_lab/smc/params.py:25-27,48-49`): TP1 = 1.5R closes **30%** limit, TP2 = 2.0R closes **70%** limit, TP1 fallback market, **no breakeven**.
- **Resolution:** treated as competing exit **hypotheses**, not frozen truth. Both are tested on the same simulator state machine under the purged monthly WF. Discrepancy sources: (1) `LESSONS_TP_FITTING.md:36` was not updated after v5 changed geometry; (2) v4 IF-1b evidence is 161 OKX rounds with optimistic intrabar matching (`OPTIMIZATION_LOG.md:102-109`), not Bybit purged WF; (3) `LESSONS_TP_FITTING.md:46-54` defines net-EV acceptance with IS>=200/OOS>=50 while `bybit_lab/README.md:31-33` keeps WR>60%; this rework accepts on net EV LCB and retains `protocol.win_threshold=0.60` only for audit compatibility.
- Single source of truth: `branches/rework_exits/frozen_spec.json` + loader `branches/rework_exits/spec.py` (validates spec against `smc/specs.py`).

## 2. Protocol
- Primary evidence: **12 representative months** 2022-01..2026-10 (indices [0, 5, 10, 16, 21, 26, 31, 36, 41, 47, 52, 57] of 58 months 2022-01..2026-10).
- IS = H1 days 1-15 with **purge boundary H=4 bars**: IS window ends at mid - 4×15m; OOS = H2 day 16-end. Each slice starts flat; features strictly causal.
- Retrainable per block on IS only: `u_max` × `c_max` × `min_score` (150-config grid, same as baseline), objective max `net_expectancy_wilson_lb` with >=20 IS trades; OOS frozen and evaluated once.
- Evidence thresholds: IS >= 200, OOS >= 50. Acceptance = net EV LCB > 0 on both IS and OOS.
- Secondary evidence: all 58 months under the same purged windows with gate params inherited from `artifacts/baseline_monthly/selected_params_by_block.json` (not variant-specific; selection done under non-purged IS) — labeled reference only.
- Costs: Bybit maker 2.0 bps / taker 5.5 bps per side; funding data **ABSENT** (OHLCV only) -> excluded and disclosed.
- Slippage: 0 bps primary; 2/5 bps sensitivity applied adversely to all taker/market legs only (SL, BREAKEVEN, TP1_FALLBACK, TP2_MARKET); maker limit legs unchanged; params frozen from 0 bps IS selection.
- Commands:
```bash
cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/exits-sot
python3 branches/rework_exits/spec.py
python3 branches/rework_exits/constraint_analysis.py
python3 branches/rework_exits/run_exits.py
python3 -c "from smc import causality; ..."  # audit/trade causality also run inside run_exits.py
python3 smc/causality.py
```

## 3. Variant results (primary 12-month purged WF, 0 bps slippage)

| variant | IS trades | IS net EV | IS EV LCB | IS WR | IS fees | IS PF | IS maxDD | OOS trades | OOS net EV | OOS EV LCB | OOS WR | OOS fees | OOS PF | OOS maxDD | accept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| a_v5A_limit_30_70_noBE | 2075 | 39.09 | -2.69 | 0.4212 | 115,650 | 1.096 | 33,549 | 2124 | -28.29 | -70.72 | 0.3837 | 120,322 | 0.938 | 111,016 | FAIL |
| d_v5A_tp2_market | 2075 | 37.70 | -3.94 | 0.4212 | 118,302 | 1.092 | 34,004 | 2124 | -29.51 | -71.80 | 0.3837 | 122,957 | 0.935 | 112,506 | FAIL |
| c_tp1_100_single | 2148 | -0.59 | -37.99 | 0.4250 | 106,054 | 0.998 | 56,898 | 2215 | -71.94 | -109.49 | 0.3828 | 111,913 | 0.836 | 198,221 | FAIL |
| b_v4_50_BE | 1985 | 1.46 | -38.48 | 0.4222 | 101,684 | 1.004 | 48,376 | 2049 | -63.36 | -104.11 | 0.3880 | 108,245 | 0.857 | 169,906 | FAIL |

- **Best exit by pre-registered IS-only ranking:** `a_v5A_limit_30_70_noBE` (argmax overall IS net_expectancy_wilson_lb (IS-only; OOS not used to choose)).
- OOS descriptive ranking (not used to choose): a_v5A_limit_30_70_noBE, d_v5A_tp2_market, b_v4_50_BE, c_tp1_100_single.
- Legacy WR>60% gate (audit compatibility only): headline pass=False, months passing both IS/OOS WR>60% = 0/12.

## 4. Slippage sensitivity (0 / 2 / 5 bps; params fixed from 0 bps IS selection)

| variant | slip bps | IS net EV | IS EV LCB | IS WR | OOS net EV | OOS EV LCB | OOS WR |
|---|---:|---:|---:|---:|---:|---:|---:|
| a_v5A_limit_30_70_noBE | 0 | 39.09 | -2.69 | 0.4212 | -28.29 | -70.72 | 0.3837 |
| a_v5A_limit_30_70_noBE | 2 | 26.64 | -14.92 | 0.4212 | -40.24 | -82.45 | 0.3837 |
| a_v5A_limit_30_70_noBE | 5 | 8.50 | -32.74 | 0.4212 | -57.63 | -99.54 | 0.3837 |
| b_v4_50_BE | 0 | 1.46 | -38.48 | 0.4222 | -63.36 | -104.11 | 0.3880 |
| b_v4_50_BE | 2 | -8.71 | -48.61 | 0.4222 | -73.33 | -114.05 | 0.3880 |
| b_v4_50_BE | 5 | -23.61 | -63.46 | 0.4222 | -87.89 | -128.58 | 0.3880 |
| c_tp1_100_single | 0 | -0.59 | -37.99 | 0.4250 | -71.94 | -109.49 | 0.3828 |
| c_tp1_100_single | 2 | -9.92 | -47.30 | 0.4250 | -80.93 | -118.50 | 0.3828 |
| c_tp1_100_single | 5 | -23.58 | -60.94 | 0.4250 | -94.07 | -131.67 | 0.3828 |
| d_v5A_tp2_market | 0 | 37.70 | -3.94 | 0.4212 | -29.51 | -71.80 | 0.3837 |
| d_v5A_tp2_market | 2 | 24.51 | -16.83 | 0.4212 | -42.11 | -84.11 | 0.3837 |
| d_v5A_tp2_market | 5 | 5.31 | -35.59 | 0.4212 | -60.43 | -102.00 | 0.3837 |

## 5. Fees per leg and per round

### Headline `a_v5A_limit_30_70_noBE` — IS
- rounds=2075, total fees=115,649.52 USDT, entry fees=35,576.90, exit fees=80,072.62; fee/round mean=55.73, median=46.95, p90=107.88; entry fee/round=17.15, exit fee/round=38.59, exit fee/leg=27.12; fees=6.50 bps of entry notional; fee/|gross|=0.588.

| exit leg reason | n legs | maker/taker | fee/leg USDT | total fee USDT | bps of leg notional |
|---|---:|---|---:|---:|---:|
| STOP_LOSS | 1201 | taker | 46.5624 | 55,921.40 | 5.50 |
| TP1 | 878 | maker | 5.2153 | 4,578.99 | 2.00 |
| TP1_FALLBACK | 423 | taker | 33.1581 | 14,025.88 | 5.50 |
| TP2 | 451 | maker | 12.2979 | 5,546.35 | 2.00 |

### Headline `a_v5A_limit_30_70_noBE` — OOS
- rounds=2124, total fees=120,321.79 USDT, entry fees=36,421.48, exit fees=83,900.31; fee/round mean=56.65, median=49.63, p90=106.53; entry fee/round=17.15, exit fee/round=39.50, exit fee/leg=28.47; fees=6.61 bps of entry notional; fee/|gross|=1.997.

| exit leg reason | n legs | maker/taker | fee/leg USDT | total fee USDT | bps of leg notional |
|---|---:|---|---:|---:|---:|
| STOP_LOSS | 1309 | taker | 46.8592 | 61,338.66 | 5.50 |
| TP1 | 823 | maker | 5.1752 | 4,259.19 | 2.00 |
| TP1_FALLBACK | 413 | taker | 32.1511 | 13,278.40 | 5.50 |
| TP2 | 402 | maker | 12.4977 | 5,024.06 | 2.00 |

Funding: historical funding feed is absent from the governed lake; all metrics exclude funding PnL.

## 6. Small-account / min-order geometry

Finding: `split_exit_qty` (`smc/simulator.py:144-164`; live OKX mirror `SMC_v4/v5/strategy/smc_live_trader_logparams.py:435-455`) silently returns `tp2=0` (100% TP1) when entry qty is at/below min size or cannot fit two minimum legs; the 30/70 version identity is not changed. The simulator entry gate (`smc/simulator.py:566`) checks min_qty + min_notional on the **entry only**, not on TP1/TP2 exit legs, so a TP1 30% leg below 5 USDT on Bybit can be simulated as filled though the venue would reject/skip it.

Bybit (min_qty / min_notional 5 USDT) and OKX (lot-aware contract minSz) equity table (sample share of historical trades; full JSON in `min_order_analysis.json`):

| venue | equity USDT | skip entry | collapse to 100% TP1 | leg below min_notional | fraction distorted | healthy 30/70 |
|---|---:|---:|---:|---:|---:|---:|
| bybit | 1.55 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| bybit | 10.0 | 0.601 | 0.119 | 0.170 | 0.051 | 0.059 |
| bybit | 50.0 | 0.068 | 0.166 | 0.011 | 0.239 | 0.516 |
| bybit | 389.0 | 0.000 | 0.000 | 0.000 | 0.076 | 0.924 |
| bybit | 400.0 | 0.000 | 0.000 | 0.000 | 0.075 | 0.925 |
| bybit | 1000.0 | 0.000 | 0.000 | 0.000 | 0.009 | 0.991 |
| bybit | 10000.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| okx | 1.55 | 0.538 | 0.188 | 0.000 | 0.185 | 0.088 |
| okx | 10.0 | 0.003 | 0.037 | 0.000 | 0.164 | 0.797 |
| okx | 50.0 | 0.000 | 0.000 | 0.000 | 0.041 | 0.959 |
| okx | 389.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| okx | 400.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| okx | 1000.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| okx | 10000.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

- Account-size discrepancy check: the brief cites `.audit/decisions.tsv` for ~1.55 USDT vs ~400 USDT OKX-DAYUAN-001. In this worktree snapshot `.audit/decisions.tsv` contains no such account-balance row; the documented figure is **~389 USDT** (`SMC_v4/v5/README.md:114`, `SMC_v4/v5/configs/okx_instrument_specs.json:61`). Live `OKX-DAYUAN-001_trades.csv` leg notionals range 4.18–740.43 USDT (median 169.39). Both 1.55 and ~389/400 are quantified above.
- Required fix: versioned single-TP variant (`v6_single_tp_100pct`, own params_hash) + pre-entry two-leg feasibility check (qty >= 2×min_qty and each leg >= min_notional where applicable) with explicit skip/log, or explicit single-TP selection; never silently mutate 30/70 into 100% TP1 under the same version id.

## 7. Secondary full 58-month reference (purged windows, frozen baseline gate params)

| variant | IS trades | IS WR | IS net | OOS trades | OOS WR | OOS net | OOS EV LCB |
|---|---:|---:|---:|---:|---:|---:|---:|
| a_v5A_limit_30_70_noBE | 11142 | 0.4118 | 121,146 | 11418 | 0.3916 | -284,258 | -41.55 |
| b_v4_50_BE | 10659 | 0.4157 | -210,049 | 10954 | 0.3942 | -624,171 | -72.87 |
| c_tp1_100_single | 11633 | 0.4143 | -288,657 | 11887 | 0.3910 | -746,623 | -77.49 |
| d_v5A_tp2_market | 11142 | 0.4118 | 104,749 | 11418 | 0.3916 | -299,777 | -42.85 |

Reference caveat: gate params are inherited from `baseline_monthly` (selected on non-purged IS); only the exit variant differs, so this is not a variant-specific re-selection. Variant A OOS should match `artifacts/baseline_monthly/summary.json` OOS (validated in `causality.json`).

## 8. Causality and audit

- feature causality pass: True
- incremental parity pass: True
- trade causality (headline) pass: True (4199 rounds, failures=0)
- trade causality (all variants) pass: True
- purge boundary check pass: True (16795 records, failures=0)
- shared-vs-rework simulator parity pass: True (variants a_v5A_limit_30_70_noBE, d_v5A_tp2_market, c_tp1_100_single)
- breakeven-after-TP1 future-mutation causality pass: True
- baseline OOS reproduction check pass: True
- artifact audit (smc.causality.audit_artifact_dir) pass: True
- **overall causality/audit pass: True**

## 9. Negative findings and limitations
- Neither v4 50%+BE nor v5 30/70 A clears net-EV acceptance if net EV LCB <= 0 (see table); the 12-month evidence tracks the known negative OOS edge and fee drag from the 58-month reference.
- Same-bar TP1+TP2 in variant d stays maker in shared simulator semantics (partial TP2->market conversion); variant d fee drag is a lower bound for full TP2 taker conversion.
- Slippage sensitivity holds params selected at 0 bps; selection under 2/5 bps may differ.
- Funding is absent; no historical L2/orderbook; no order rejection/partial-fill/missed-limit modeling; bar-level conservative intrabar (SL wins ties).
- Primary evidence uses 12 representative months for compute budget; full 58-month reference uses inherited gate params, not variant-specific re-selection.
- Account equity table uses historical relative stop distances from baseline_monthly and weight_x=1.0; batch weights can scale thresholds.
