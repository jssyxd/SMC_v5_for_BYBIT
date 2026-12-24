# Every-3-days rolling walk-forward protocol

## 1. Purpose

Keep the Bybit SMC v5 port continuously re-evaluated as new Bybit data arrives, without touching `main` or promoting research candidates automatically. Every cycle is a **new causal experiment**: refresh data, fit only on matured pre-cutoff labels, freeze, then score OOS.

## 2. Cadence (72 hours)

- `CADENCE.json` marks `interval_hours: 72` and `schedule_cron: "17 3 */3 * *"` (UTC).
- GitHub Actions `.github/workflows/autoresearch.yml` supports:
  - `schedule` (symbolic every-3-days cron);
  - `workflow_dispatch` (recommended while the branch is not the default branch);
  - push / pull_request validation on `autoresearch`.
- GitHub only executes `schedule` for workflows on the default branch. Since `main` must remain clean, schedule activation options are:
  1. run manually or from an external 3-day cron:
     `gh workflow run autoresearch.yml --ref autoresearch -f lookback_days=760`;
  2. later merge only the workflow into `main` if the no-touch constraint is lifted.
- Cron `*/3` in days-of-month is approximate across month boundaries; an external 72h timer is the exact implementation.
- Hosted-runner network finding (verified): GitHub `ubuntu-latest` received HTTP 403 from `api.bybit.com`; the workflow therefore marks refresh failure as a warning, skips the full benchmark, and reports the blocked notice. Run with `runner_label=self-hosted` on a Bybit-accessible runner (Korea VPS) or set `BYBIT_PUBLIC_BASE_URL` to an allowed Bybit API base to execute the full rolling walk-forward.

## 3. Data refresh (Bybit only)

- Source: Bybit V5 public REST `/v5/market/kline`, `category=linear`, `interval=15`, symbols `BTCUSDT, ETHUSDT, BNBUSDT`.
- Script: `scripts/refresh_bybit_data.py` writes:
  `{BYBIT_DATA_ROOT}/{SYMBOL}/15m/{SYMBOL}_15m.parquet`
  with columns `timestamp, datetime, open, high, low, close, volume, quote_volume`.
- Incremental: reads existing parquet, fetches from the last closed bar onward, deduplicates by timestamp.
- Validation before training: strictly increasing timestamps, no duplicates, OHLC envelope, positive prices, non-negative volumes, 15m grid alignment, no still-forming bar.
- Never mix another exchange's OHLCV. Funding is optional and must be disclosed when missing.

## 4. Rolling walk-forward with purge + embargo

For every fold defined by cutoff `T`:

1. **Eligible labels only**: feature close `< T - purge`, outcome close `<= T - embargo`.
   Current harness defaults: `PURGE_BARS=4`, `EMBARGO_BARS=4` (15m bars), with slower features/longer holds requiring longer purge.
2. **Windows (pack contract, `windows.py`)**: five weighted windows ending at D-32 (W_m1 1.00, W_m2 0.50, W_1y 0.10, W_2y 0.05, W_25y 0.02); the last two local days [D-2, T] are the final holdout, never trained on.
3. **Train / validation**: training = weighted windows only; validation = [D-32, D-3), weight zero, never fitted. Select gate params / model variant / threshold on validation only.
4. **Freeze** the candidate (params hash, feature list, data snapshot, model seed).
5. **Evaluate OOS** after `T` (slice OOS half or next locked window). Never re-fit or re-select after seeing OOS.
6. **Holdout**: reserve the last 12 months as final holdout; do not tune on it. If the task contract requires the 1y window in training, explicitly document the boundary conflict and keep an untouched slice holdout.
7. **Chain equity** across folds; do not reset equity per month, and do not cumsum monthly reset slices.

## 5. Model and evaluation contract

- Primary signal: SMC v5 score + Dirichlet evidence gate (frozen geometry unless a version explicitly changes it).
- Meta-label: triple-barrier / realized candidate-trade net R under real SL/TP/fees/funding/slippage; **never** `sign(close[t+4] - close[t])`.
- Model: small LightGBM (early stopping when supported) or linear/quantile model; limited feature count; scale-free/cross-sectional features; uniqueness weights; calibrated probabilities.
- Costs: maker 2.0 bps, taker 5.5 bps per side; slippage 0/2/5 bps sensitivity; funding overlay; spread/queue/partial fill disclosed as gaps until modeled.
- Gates (all required): OOS net expectancy 95% bootstrap lower bound > 0 (month-cluster / block bootstrap), PF > 1.2, Sharpe/Calmar acceptable, max-DD cap, rolling 3-month stability, minimum trade count. Win rate is diagnostic only.
- Multiple-testing control: pre-register a bounded variant set each cycle; report Bonferroni/FDR or deflated Sharpe; log rejected variants.
- Credal-style audit: executable checks must pass; disclose remaining overfitting risk; abstain when evidence is insufficient.

## 6. Reporting and promotion

Each cycle emits:

- `bench_artifacts/summary.json` + trade CSVs + METRIC lines;
- per-slice IS/OOS metrics, ablation, Monte Carlo, audit conclusion;
- artifact retention via GitHub Actions upload.

No auto-promotion. Promotion requires all OOS gates + 4–8 weeks / ≥100 trades demo forward validation + manual approval + rollback plan. On trigger (rolling 30/60-round net EV < 0, PF < 1, drawdown breach, regime shift), freeze new entries, run the regime-change prompt, and re-fit from refreshed data.
