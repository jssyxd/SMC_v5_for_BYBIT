# SMC_v5_for_BYBIT · `autoresearch` branch

Research-only branch for the Bybit SMC v5 port. `main` stays untouched.

## What lives here

| Path | Purpose |
|---|---|
| `session/2026-12-22_conversation.html` | Complete user-prompt / AI-answer transcript of this session, credentials redacted |
| `prompts/autoresearch_master.md` | Master oh-my-pi autoresearch prompt (contract, invariants, metric protocol) |
| `prompts/3day_cycle_prompt.md` | Copy-paste prompt for a scheduled 3-day data + walk-forward cycle |
| `prompts/regime_change_retrain_prompt.md` | Copy-paste prompt when market regime changes / rollback triggers fire |
| `prompts/structured/` | Decoupled structured prompt components + `manifest.json` |
| `docs/AUTORESEARCH_3DAY_WALKFORWARD.md` | Cadence, purge/embargo protocol, gates, promotion/rollback rules |
| `docs/DEPLOYMENT_DEMO3.md` | Bybit demo3 Docker/NautilusTrader deployment and dashboard record |
| `scripts/refresh_bybit_data.py` | Incremental Bybit V5 linear perpetual 15m kline refresh (BTC/ETH/SOL/BNB only) |
| `scripts/validate_autoresearch.py` | Static validation for prompts, manifest, Python syntax, secret scan |
| `autoresearch.sh`, `bench_recent.py`, `port_strategy.py` | Canonical benchmark harness and current research candidate v27 |
| `bench_artifacts/summary.json` | Snapshot of the last local benchmark result |
| `spec/` | Original task contract files (data, slices, research design, output format) |
| `FINAL_REPORT_ZH.md`, `AGENTS.md` | Research conclusions and environment/code guidelines |

## Cadence: every 3 days

- Machine-readable cadence: `autoresearch/CADENCE.json` (`interval_hours: 72`).
- Intended loop: refresh Bybit 15m data for BTC/ETH/SOL/BNB → rebuild causal features → rolling walk-forward with purge/embargo → evaluate gates → append report/artifacts. No automatic promotion to live trading.
- GitHub Actions workflow: `.github/workflows/autoresearch.yml` (cron `17 3 */3 * *`, plus `workflow_dispatch`).
- GitHub limitation: `schedule` triggers only run for workflows on the **default branch**. Because `main` must stay clean, the workflow is stored on `autoresearch`; trigger it manually from this branch or wire an external 3-day scheduler:

```bash
gh workflow run autoresearch.yml --ref autoresearch -f lookback_days=760
```

- Network note: GitHub-hosted runners received **HTTP 403** from `api.bybit.com` in verification. The workflow keeps static validation green and reports the blocked refresh; for a full walk-forward run use `-f runner_label=self-hosted` on a runner with Bybit access (e.g. Korea VPS) or set repository variable `BYBIT_PUBLIC_BASE_URL` to an allowed Bybit API base. Local/VPS run: `bash autoresearch/autoresearch.sh`.

## Local / oh-my-pi autoresearch loop

```bash
cd autoresearch
BYBIT_DATA_ROOT=/path/to/bybit_perpetuals \
BYBIT_LAB_ROOT="$(cd .. && pwd)/bybit_lab" \
bash autoresearch.sh
```

The harness prints one `METRIC name=value` line per metric and writes
`bench_artifacts/{summary.json,all_trades.csv,is_trades.csv,oos_trades.csv}`.

## Non-negotiables

- Bybit BTCUSDT/ETHUSDT/SOLUSDT/BNBUSDT linear perpetuals only; never mix other exchanges' OHLCV.
- Never select parameters on OOS / final holdout. Purge + embargo every fold boundary.
- Win rate is diagnostic only. Primary gate: OOS net expectancy 95% LCB > 0; PF > 1.2; Sharpe/Calmar; max-DD cap; rolling 3-month stability; minimum trade count.
- No API keys, passwords, tokens, or `.env` files in this branch.
