# Rework E2E v2 — Purged Walk-Forward, Outcome-Aligned Labels, Streamed OHLCV

Worktree: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/e2e-v2`
Branch: `herd/e2e-v2`
Artifacts: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/e2e_v2/`

## What was built

- `branches/rework_e2e/protocol.py`
  - 58 monthly blocks, 2022-01..2026-10: IS = H1 days 1-15 UTC, OOS = H2 days 16-end UTC.
  - Causal train mask uses `smc.purge.eligible_indices` plus finite-label/window checks:
    every training row satisfies `close_ms[j + H] <= IS end (= OOS start)`, `H = 4`.
  - `label_maturity_probe` checks declared vs actual `close_ms[j+H]`, rejects OOS rows,
    and requires `failures == 0`, `max_lead_bars <= 0`, `min_purge_bars >= H`.
  - Threshold grid `[0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]` selected on IS only by
    `net_expectancy_wilson_lb`, with IS trades >= 200, then frozen for OOS.
  - Acceptance uses net EV LCB > 0 with IS >= 200 / OOS >= 50 trades; `win_threshold = 0.60`
    is retained only for legacy artifact-audit compatibility and is not the acceptance rule.
- `branches/rework_e2e/labels.py`
  - Label A (primary): `sign(close[t+4] - close[t])`, maturity `close_ms[t+4]`.
  - Label B (explicitly separated outcome/ablation label): frozen-geometry round simulation
    (entry offset, SL/TP1/TP2, policy A, conservative intrabar, Bybit fees); `y_B = 1` iff
    closed round net PnL > 0; maturity = exit bar close. Labels are never mixed.
- `branches/rework_e2e/models.py`
  - Shallow CPU LightGBM (`max_depth=2`, `num_leaves=4`, `min_child_samples=200`,
    `n_estimators=60`, strong L1/L2, 1 thread), Logistic Regression, and SGD log-loss.
- `branches/rework_e2e/run_e2e_v2.py`
  - Full 58-month primary run plus bounded 12-block model/label comparison; writes all
    trade/leg/selection artifacts and invokes the causality audit.
- `branches/rework_e2e/causality.py`
  - Label maturity probe, wu feature future-mutilation, shared `smc.causality` feature
    mutilation, `maturity_mutation_selftest`, prediction invariance, incremental parity,
    trade causality, Label B vs simulator outcome alignment, and `audit_artifact_dir`.
- `branches/rework_e2e/data_stream.py` + `test_data_stream.py`
  - Closed-bar-only 15m `BarStore`: partitioned parquet by `symbol/year/month`, idempotent
    `open_time` upsert (last-write-wins), explicit unclosed/invalid bar rejection, 15m grid
    gap detection + deduplicated gap log.
  - `FeatureStream`: ring buffer + `smc.incremental.IncrementalSMC` over closed bars only;
    parity verified against vectorized `smc.data.compute_raw_features`.
  - Label maturity buffer: scheduled labels enter training only when
    `label_close_ms <= now_ms`; pending vs matured labels are separated. Training contract
    pseudocode (matured-only buffer, cadence refit, decoupled inference/training) is in the
    module docstring.

## Primary 58-month result (shallow LightGBM, Label A)

| split | trades | wins | WR | gross PnL | fees | net PnL | net EV/trade | net EV LCB | profit factor | max DD % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IS | 15,120 | 8,191 | 54.17% | +4,648,095 | 929,607 | +3,718,488 | +245.93 | +227.45 | 1.65 | 9.23% |
| OOS | 14,943 | 5,817 | 38.93% | +10,902 | 737,897 | -726,995 | -48.65 | -61.24 | 0.87 | 608.91% |

- Blocks passing new acceptance gates: **0 / 58**. Per-block checks: IS min trades 57/58,
  OOS min trades 57/58, IS net EV LCB 49/58, **OOS net EV LCB 0/58**.
- Positive-net OOS blocks: **7 / 58**. Blocks with IS/OOS WR > 60%: **0 / 58**.
- Overall acceptance: IS min trades OK, OOS min trades OK, IS net EV LCB OK, **OOS net EV LCB
  FAIL (-61.24)**.
- Prior strict monthly `wu_e2e_monthly` reference:
  - OOS with offline halt: 2,075 trades, WR 40.53%, net -24,357.68, EV/trade -11.74.
  - OOS without offline halt: 16,469 trades, WR 40.24%, net -426,346.08, EV/trade -25.89.
  - Rework OOS (no offline halt) is worse: EV/trade -48.65, WR 38.93%, net -726,995.

## Bounded model / label comparison (12 spread blocks: 2,7,12,...,57)

| config | IS trades | IS WR | IS EV LCB | OOS trades | OOS WR | OOS net PnL | OOS EV LCB | block gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shallow_lgbm (Label A) | 3,121 | 55.72% | +225.6 | 3,163 | 38.29% | -192,955 | -88.03 | 0 / 12 |
| logistic (Label A) | 2,954 | 52.88% | +179.4 | 3,287 | 37.57% | -209,070 | -88.56 | 0 / 12 |
| sgd (Label A) | 3,035 | 52.22% | +171.0 | 3,273 | 38.16% | -148,389 | -71.11 | 0 / 12 |
| shallow_lgbm (Label B) | 2,917 | 59.86% | +337.9 | 3,005 | 37.30% | -185,693 | -88.52 | 0 / 12 |

- Linear models do not rescue OOS; SGD is least negative on this subset but still has
  OOS EV LCB -71.11.
- Label B raises IS apparent WR (59.86% vs 55.72%) but lowers OOS WR to 37.30% and remains
  negative. Label A vs B are reported separately and never pooled.

## Causality, maturity and audit

`causality.json` overall `pass = true`; all required checks true:

- Label maturity probe: 58 blocks, 333,384 mask rows checked, **failures = 0**,
  **max_lead_bars = 0.0**, **min_purge_bars = 4.0**, OOS rows ingested = 0.
  Runner ingested 333,378 rows with finite features/labels (6 non-finite rows dropped).
- Feature future-mutilation (`wu_e2e.features`): pass, 0 failures.
- Shared `smc.causality.feature_future_mutilation_test`: pass; `maturity_mutation_selftest`:
  pass (known off-by-H leaky ingester detected, correct ingester passes).
- Trade causality: 30,063 rounds, 0 failures (signal < entry <= exit, no same-bar entry).
- Label B vs simulator alignment: 30,063 trades, 29,907 resolved within 96-bar horizon,
  156 unresolved outside horizon; **100% outcome agreement, 100% win agreement, 0 mismatches**.
- `artifact_audit_dir`: pass; IS/OOS metrics in `summary.json` recompute from saved CSVs
  within 1e-6; `win_threshold == 0.60` compatibility check true.
- Incremental feature parity (`smc.incremental` vs vectorized): pass.

## Streaming tests

Command:
```bash
python3 -m pytest branches/rework_e2e/test_data_stream.py -v \
  | tee /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/e2e_v2/streaming_test_output.txt
```
Result: **6 passed** (5.10s): idempotent upsert, unclosed reject, gap detection/log,
incremental feature parity on 260-bar BTC slice, feature-stream unclosed reject, label
maturity contract.

## Compute plan, model choice, and stop rule

- This run is CPU-only, 1 thread (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`); measured
  pipeline elapsed **277.1s** (primary 122.0s; 12-block comparison plus Label B precompute
  included), bounded below the 15-minute target.
- GPU is not justified for the current bar-proxy dataset: 4 symbols, 15m bars, no L2/tick
  or funding features, and previous LightGBM/online attempts already failed OOS. GPU or
  higher-capacity models become relevant only after new data (LOB/funding) and a positive
  simple baseline exist.
- Planned budget for a follow-up (only if a positive OOS signal appears):
  58-month WF folds x small cost grid (maker/taker base, 0bps diagnostic, +2/+5bps slippage,
  funding stress) x bounded ablations (feature groups, label A/B, purge/embargo 4/48/96/192
  bars, recency half-lives, 3 seeds) x permutation/random-entry null. Cost re-evaluation is
  vectorized over precomputed round legs rather than rerunning full simulations.
- **Stop rule applied here**: the primary shallow LightGBM does not gain OOS net EV; net EV
  LCB is negative and 0/58 blocks pass. Do not tune hyperparameters against OOS or add model
  complexity to rescue it. Per the pre-registered kill criterion, stop the ML-gate route at
  this depth and move next to data/label improvements (funding, LOB, state variables) rather
  than larger models.

## Limitations / surprises

- Fees dominate: OOS gross PnL is only +10.9k against 737.9k fees; any edge must survive
  costs, not just improve WR.
- The legacy 60% WR gate remains in artifacts for audit compatibility only; the new
  acceptance gate is net EV LCB, and it fails.
- `smc.metrics.net_expectancy_wilson_lb` is a normal-approx mean - 1.96 SE, not a
  cluster-robust or block-bootstrap LCB; cluster-adjusted inference remains a follow-up.
- Funding and L2 orderbook data are absent from the governed lake; no fee/funding stress
  grid or permutation null was run because the base OOS gate already failed.
- 156 primary trades remain open beyond the 96-bar Label B horizon and are excluded from
  alignment; they do not produce mismatches in the resolved set.

## Commands

```bash
git merge master --no-edit
python3 -m branches.rework_e2e.run_e2e_v2
python3 -m pytest branches/rework_e2e/test_data_stream.py -v
```
