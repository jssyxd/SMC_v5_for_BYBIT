# Causal Factor Mining + Credal-Style Overfit Audit (Bybit 15m)

Generated from `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/factor_credal`. All experimental numbers below are computed by `branches/rework_factors/run_experiment.py` and re-checked by `credal_review.py`; no external results are claimed as reproduced.

## 1. Sources and scope

| Item | Source | Status | What it gave us |
|---|---|---|---|
| AlphaGPT repo | https://github.com/imbue-bit/AlphaGPT | verified (primary source read 2026-12-22) | Apache-2.0; Transformer + StackVM formula search; 12 operators; backtest reward; Solana/Postgres pipeline |
| AlphaGPT runtime | repo `requirements.txt`, `model_core/config.py` | verified files; runtime not benchmarked (inferred) | Python 3.10+/3.11, torch>=2.0, Postgres+Solana deps, TRAIN_STEPS=1000, BATCH_SIZE=8192, MAX_FORMULA_LEN=12 |
| Credal Transformer | https://arxiv.org/abs/2510.12137 (HTML: https://arxiv.org/html/2510.12137) | verified (abstract/HTML read 2026-12-22) | Credal Attention Mechanism with Dirichlet evidence, vacuity U=L/alpha0, OOD/abstention motivation |
| Credal Transformer runnability | arXiv paper | inferred: not runnable here | Paper describes architecture; no released pretrained checkpoint/code in the paper. Used as an audit design analogy only. |

**AlphaGPT method (verified from repo files).** A Transformer generates a 12-token max formula sequence over 6 base features (12 in the advanced engineer), a StackVM executes the token sequence over a feature tensor, and `MemeBacktest` scores the resulting signal by median per-token net return with fees/slippage. A policy-gradient loop (with optional LoRD low-rank regularization) trains the generator. The repo's data/execution path is Solana meme-token oriented (Postgres, Birdeye, DexScreener, Jupiter) and `CATREADME.md` states no pretrained `best_meme_strategy.json` is shipped. **We did not train AlphaGPT's Transformer.** We implemented a bounded, explicit, causal grid over AlphaGPT-style features and operators on Bybit 15m perpetual OHLCV.

**Credal Transformer mapping (verified method; inferred audit analogy).** The paper replaces softmax attention with a credal set parameterized by Dirichlet evidence, using vacuity (`L / alpha0`) and abstention on low-evidence/OOD inputs. Here we build an empirical credal set from 4 natural-year OOS folds x 4 symbols x day-block bootstrap draws: vacuity = share of estimates <= 0, credal width = p95-p05 of IC, and selection abstains unless IS evidence, OOS consistency, bootstrap, and a family-wise permutation guard all pass. This is **not** the Credal Transformer model.

## 2. Experiment protocol

- Data: Bybit USDT perpetuals 15m, symbols `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT`, `close_ms` range `1640115900000` .. `1797880500000` (governed parquet lake, OHLCV only; no funding or L2).
- Candidate grid: **62 factors** in `factor_catalog.csv` (momentum/reversal, volatility/ATR, volume/liquidity, SMC proxies, intraday seasonality, AlphaGPT operator combos).
- Strict causality: factors at bar `j` use only bars <= `j`; rolling z-scores/JUMP use rolling past statistics (no global median/MAD or `torch.roll` wrap).
- Label: `log(open[j+H+1]/open[j+1]); decision at close_ms[j]; outcome known at close_ms[j+H]`; primary horizon H=4 bars (1h), decay checked at H=[1, 2, 4, 8].
- Non-overlapping 4-bar samples; entry/exit at next/future open avoids same-bar fills.
- Natural-year folds: test years `[2023, 2024, 2025, 2026]`, expanding IS before each year; IS/OOS purge >= H bars (`train_end = test_start - H*bar_ms`); OOS decisions start at `test_start`.
- Costs: 6.50 bps one-way = taker 5.5 bps + explicit 1.0 bps/side slippage; charged on |position change|; flat at start.
- IS-only selection per fold: require >=100 IS trades and IS net EV > 0 after cost; rank by |IS Spearman IC| then IS net EV; top 5. OOS is evaluated once with frozen IS orientation/median. If no factor passes the cost gate, the ensemble is cash.
- Blocks: 24 samples = one UTC day at 15m bars; bootstrap 500 draws (seed 20261222), block permutation null 200 draws (seed 20261223).

## 3. Factor results

**Survivors: 0** — No factor passed all pre-registered OOS/cost/consistency/bootstrap/familywise checks.

### 3.1 Per-fold IS selection and OOS ensemble

| Fold | IS n | OOS n | IS eligible | Selected (IS) | Ensemble OOS net bps/trade | OOS trades | OOS hit rate |
|---|---:|---:|---:|---|---:|---:|---:|
| 2023 | 35720 | 35040 | 1 | hour_sin | -1.481 | 33580 | 0.487 |
| 2024 | 70760 | 35136 | 0 | (none) | 0.000 | 0 | 0.000 |
| 2025 | 105896 | 35040 | 0 | (none) | 0.000 | 0 | 0.000 |
| 2026 | 140936 | 34056 | 0 | (none) | 0.000 | 0 | 0.000 |

### 3.2 Pooled OOS diagnostics (all candidates, descriptive; selection was IS-only)

| Factor | Pooled OOS IC | Gross bps | Cost bps | Net bps | Positive folds (net/ic) | Bootstrap 95% CI net bps | P(net>0) | Familywise null pass |
|---|---:|---:|---:|---:|---|---:|---:|---|
| atr_pct | 0.0227 | 0.676 | 1.135 | -0.459 | 1/4, 4/4 | [-0.81, -0.16] | 0.002 | True |
| hour_cos | 0.0106 | 0.361 | 1.131 | -0.770 | 1/4, 3/4 | [-1.15, -0.39] | 0.000 | False |
| ema_gap_50_96 | -0.0202 | -0.382 | 0.455 | -0.838 | 0/4, 0/4 | [-1.17, -0.50] | 0.000 | True |
| hour_sin | -0.0090 | 0.059 | 1.131 | -1.073 | 0/4, 0/4 | [-1.43, -0.73] | 0.000 | False |
| ema_gap_20_50 | -0.0297 | -0.314 | 0.961 | -1.275 | 0/4, 0/4 | [-1.59, -0.93] | 0.000 | True |
| sub_ret4_volcluster | -0.0186 | 0.287 | 1.760 | -1.473 | 0/4, 0/4 | [-1.82, -1.12] | 0.000 | True |
| vol_cluster | 0.0176 | 0.254 | 1.756 | -1.502 | 0/4, 4/4 | [-1.84, -1.16] | 0.000 | True |
| atr_ratio | 0.0157 | -0.049 | 2.113 | -2.163 | 0/4, 4/4 | [-2.52, -1.82] | 0.000 | True |
| ret32 | -0.0409 | -0.228 | 2.260 | -2.488 | 0/4, 0/4 | [-2.85, -2.17] | 0.000 | True |
| macd_hist_norm | -0.0368 | 0.262 | 3.327 | -3.065 | 0/4, 0/4 | [-3.38, -2.74] | 0.000 | True |

### 3.3 Highest pooled OOS IC and cost drag

| Factor | IC | Gross bps | Cost bps | Net bps | Positive folds net |
|---|---:|---:|---:|---:|---:|
| rsi14_reversal | 0.0509 | -0.053 | 3.406 | -3.459 | 0/4 |
| neg_ret1 | 0.0465 | 0.851 | 6.552 | -5.701 | 0/4 |
| mom_accel | 0.0301 | 0.262 | 3.745 | -3.483 | 0/4 |
| atr_pct | 0.0227 | 0.676 | 1.135 | -0.459 | 1/4 |
| sweep_vol | 0.0200 | 1.035 | 11.816 | -10.782 | 0/4 |
| sweep | 0.0200 | 1.035 | 11.816 | -10.782 | 0/4 |
| vol_cluster | 0.0176 | 0.254 | 1.756 | -1.502 | 0/4 |
| abs_ret1 | 0.0165 | 0.484 | 5.215 | -4.732 | 0/4 |

### 3.4 IC decay (pooled OOS, Spearman IC by horizon)

| Factor | H=1 | H=2 | H=4 | H=8 |
|---|---:|---:|---:|---:|
| rsi14_reversal | 0.0553 | 0.0595 | 0.0509 | 0.0441 |
| neg_ret1 | 0.0563 | 0.0579 | 0.0465 | 0.0352 |
| mom_accel | 0.0187 | 0.0284 | 0.0301 | 0.0308 |
| atr_pct | 0.0110 | 0.0189 | 0.0227 | 0.0277 |
| sweep_vol | 0.0203 | 0.0232 | 0.0200 | 0.0207 |
| sweep | 0.0203 | 0.0231 | 0.0200 | 0.0207 |

### 3.5 Cost inclusion summary

- Cost identity checked on 63 factor/strategy columns; factors with positive gross but non-positive net: 41.
- Pooled ensemble OOS: net -1.481 bps/trade, trades 33580, bootstrap P(net>0)=0.000.

## 4. Credal-style audit findings

**Verdict:** AUDIT PASS — all executable protocol checks green; zero survivors (honest abstention).

| Gate | Pass | Finding |
|---|---|---|
| artifact_consistency | True | mismatches=0 |
| label_maturity | True | records=32, max_lead_bars=0.0, off-by-H selftest=True |
| purge_embargo | True | failures=0, min purge=4 bars |
| factor_causality | True | symbol=BTCUSDT, probes=3, failures=0 |
| is_only_selection | True | failures=0 |
| cost_inclusion | True | cost one-way=6.50 bps, cost-killed=41 |
| regime_stability | True | mean IC vacuity=0.683, median credal width=0.0423 |
| multiple_hypothesis_guard | True | null max|IC| p95=0.0111, observed max|IC|=0.0617, familywise pass=45 |
| bootstrap_stability | True | targets=5, draws=500, failures=0 |

**Credal metrics:**
- Factors with positive OOS IC in all 4 folds: neg_ret1, mom_accel, rsi14_reversal, atr_ratio, atr_pct, abs_ret1, vol_cluster, hl_range_z, vol_z, vol_trend, sweep, sweep_vol, mul_ret1_clv
- Factors with positive OOS net EV in all 4 folds: (none)
- Factors passing family-wise permutation null: ret1, ret4, ret8, ret16, ret32, neg_ret1, decay_ret1, delay1_ret1, max3_ret1, mom_accel, ret1_atr, ema_gap_20_50, ema_gap_50_96, price_vs_ema20, macd_hist_norm, rsi14_centered, rsi14_reversal, clv, close_pos, pressure, dev20, atr_ratio, atr_pct, abs_ret1, vol_cluster, hl_range_z, pressure_vol, clv_vol, ret1_vol, bos20, bos50, fvg, sweep, range_pos20, vwap_dev, bos20_vol, fvg_vol, sweep_vol, gate_ret1_vol, gate_bos_vol, decay_rsi, max3_clv, add_ret4_ema, sub_ret4_volcluster, sign_ret1

| Bootstrap target | Seed1 CI95 | Seed2 CI95 | CI overlap | P(net>0) s1/s2 | Vacuity s1/s2 |
|---|---|---|---|---|---|
| ENSEMBLE_SELECTED | [-2.12, -0.83] | [-2.09, -0.83] | True | 0.000/0.000 | 1.000/1.000 |
| atr_pct | [-0.81, -0.16] | [-0.78, -0.12] | True | 0.002/0.002 | 0.998/0.998 |
| ema_gap_50_96 | [-1.17, -0.50] | [-1.16, -0.50] | True | 0.000/0.000 | 1.000/1.000 |
| hour_cos | [-1.15, -0.39] | [-1.18, -0.41] | True | 0.000/0.000 | 1.000/1.000 |
| hour_sin | [-1.43, -0.73] | [-1.44, -0.73] | True | 0.000/0.000 | 1.000/1.000 |

## 5. Surprises and negative findings

- **AlphaGPT reference code is not causal as written.** Its `robust_norm` uses full-series median/MAD, `_op_jump` uses full-series mean/std, and `torch.roll` wraps boundaries. Direct reuse on Bybit would leak future statistics; this experiment reimplemented rolling causal versions.
- **Positive IC is not enough after costs.** Several factors have stable positive OOS rank IC across all four folds (e.g. `rsi14_reversal`) but lose after turnover/fees; selection requires positive IS net EV, and most folds have no eligible factor at all.
- **Selected 2023 factor failed OOS.** `hour_sin` was the only 2023 IS cost-gate pass; its ensemble OOS net EV was -1.481 bps/trade with 33580 trades, so abstention is the honest outcome.
- **No factor survives all pre-registered gates.** The result is a negative finding, not a claimed edge.

## 6. What is not possible / limitations

- No pretrained Credal Transformer and no official runnable detector from the paper; no guaranteed proof of no overfit.
- AlphaGPT RL search was not executed (repo targets Solana meme data and needs Postgres/Birdeye/Solana services; no pretrained formula policy is shipped). Our grid is a bounded hand-built operator/feature family, not RL search.
- Only 4 symbols, 4 annual OOS folds, 62 candidates, OHLCV only; no funding, orderbook/L2, queue position, or maker-fill modeling.
- Cost uses Bybit taker 5.5 bps + explicit 1 bp/side slippage; alternative fee/slippage regimes can change borderline factors.

## 7. Next-round actions

1. Test turnover controls (hysteresis/deadband, quantile gating, longer H=8/16 holds) on factors with persistent OOS IC (`rsi14_reversal`, `neg_ret1`, `mom_accel`, `atr_pct`) strictly inside the same purged IS/OOS protocol.
2. Build a cross-sectional 4-symbol long/short portfolio with rank weights and turnover penalties; compare against per-symbol sign baseline and report net EV/Sharpe after costs.
3. Expand universe (more Bybit perps) and folds (monthly/yearly), plus funding-rate and L2/slippage data; increase block-bootstrap/permutation draws for tighter multiplicity thresholds.
4. Add a Credal-style abstention gate directly into the selection objective (low vacuity + familywise null pass), and run deflated Sharpe / White reality-check style multiple-testing diagnostics on a wider candidate pool.
5. Revisit AlphaGPT only with a causalized data pipeline and IS-only RL training; do not reuse its reference global-normalization/JUMP operators or its stale/wrapping `torch.roll` features.

## 8. Reproduction and artifacts

```bash
cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/factor-credal-omp
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 branches/rework_factors/run_experiment.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 branches/rework_factors/credal_review.py
python3 branches/rework_factors/render_report.py
```

- Shared artifacts: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/factor_credal`
- `factor_catalog.csv`, `factor_scores.json`, `selected_factors.json`, `credal_audit.json`, `REPORT.md`
- Code: `branches/rework_factors/` (`factors.py`, `pipeline.py`, `run_experiment.py`, `credal_review.py`, `render_report.py`)

