# Bybit demo3 / research deployment record

> Status change 2026-12-24: the VPS was rebuilt since 2026-12-22. The demo3
> Docker stack, systemd demo, nginx, and dashboard described below no longer
> exist on `168.93.224.251` (verified: empty `/opt`, no docker, no nginx).
> The original record is kept for history; the current state is the research
> stack documented at the end of this file.

No secrets are stored in this document.

## 2026-12-22 original record (state no longer present)

> VPS: `168.93.224.251` (Debian 13 trixie, hostname `da-jawd-01.evoxt.com`)

## Target

- VPS: `168.93.224.251` (Debian 13 trixie, hostname `da-jawd-01.evoxt.com`)
- Existing dashboard: `http://168.93.224.251/smc/`
- Existing demo deployment remains on systemd at `/opt/smc-v5` (untouched).
- New isolated demo3 Docker deployment: `/opt/smc-v5-demo3`
- New dashboard tab: `demo3` (sidebar account tabs `demo` / `demo3`; deep link `/smc/?account=demo3`)

## Docker

- Installed via Docker's official script: Docker Engine `29.10.2`, Docker Compose `v5.8.1`.
- Build context: `/opt/smc-v5-demo3` (copies current `live/`, `bybit_lab/smc/`, `dashboard/snapshot_server.py`, `requirements.txt`).
- Image: `smc-v5-demo3:latest` based on `python:3.11-slim-bookworm`; installs `nautilus_trader==1.221.0` + pandas/numpy/pyarrow/polars/requests.
- `docker compose` services:
  - `smc-v5-demo3-live`: `python live/bybit_smc_v5_live.py --log-dir /app/logs`; env from `/opt/smc-v5-demo3/.env` (chmod 600, demo3 API credentials only on VPS); logs bind-mounted to `/opt/smc-v5-demo3/logs`; `restart: unless-stopped`.
  - `smc-v5-demo3-snapshot`: `python dashboard/snapshot_server.py`; binds `0.0.0.0:8788` inside container and `127.0.0.1:8788` on host; healthcheck `curl -fsS http://127.0.0.1:8788/health`; same log mount.
- Verified before going live:
  - `--selftest`: NautilusTrader 1.221.0 build OK, 4 symbols, 300 warmup bars, no network/order.
  - `--once`: warmup 4/4, Bybit demo wallet `5000.0 USDT`, no orders.
  - Live: `SMC-V5-001.TradingNode: RUNNING`, 4 symbols subscribed, heartbeat #1+ received, runtime state written, 0 positions/pending initially.

## Nginx / API

- Added to `/etc/nginx/sites-available/smc-v5.conf`:
  - `/smc-api/` → existing `127.0.0.1:8787` (existing demo, unchanged)
  - `/smc-api-demo3/` → new `127.0.0.1:8788`
- Existing `/smc-api/` health and status still 200; `/smc-api-demo3/health`, `/status`, `/runtime` return demo3 wallet/equity and live runtime.
- Backups on VPS: `/opt/smc-v5/dashboard/index.html.bak.*`, `/etc/nginx/sites-available/smc-v5.conf.bak.*`.

## Dashboard

- `index.html` updated with account tabs (`demo`, `demo3`), active account badge, page header, per-account API base, localStorage/query deep-link, and dynamic footer API label.
- Visual reference: `https://smc-v4-dashboard.vercel.app/` (dark navy/teal palette, sidebar account tabs, page header, cards/tables).
- Verified screenshots (Chrome headless through local SSH tunnel) for both `demo` (4,994.49 USDT, heartbeat 272, 318 bars) and `demo3` (4,994.2150 USDT, heartbeat 3, 300 bars, `DEMO3` tab active).

## Operations

```bash
cd /opt/smc-v5-demo3
docker compose ps
docker compose logs -f live
tail -f logs/strategy.log
curl -s http://127.0.0.1:8788/health
```

## Scope note

The live demo3 stack runs the current NautilusTrader Bybit **SMC v5** program (`smc-v5-bybit-live-1.0.0`, frozen geometry from `/opt/smc-v5/live`). The research v27 candidate (`W:/SMC-bybit-Grok/port_strategy.py`) remains a research candidate and is not silently promoted to live trading; see `FINAL_REPORT_ZH.md` for its overfitting caveats.

## 2026-12-24 rebuild + research stack (current state)

The box was rebuilt into a bare Debian 13 image: 1 vCPU, 967 MiB RAM, 9.9 GB
disk, Python 3.13.5, no docker, no nginx, empty `/opt`. Everything in the
original record above is gone. The hostname still matches
(`da-jawd-01.evoxt.com`), the SSH host key changed (rebuild), and the VPS
reaches `api.bybit.com` directly (HTTP 200, unlike GitHub hosted runners).

### Research environment

- `/opt/smc-v5-research-venv`: Python 3.13 venv; pandas, numpy, pyarrow,
  lightgbm, scikit-learn, pyyaml.
- `/opt/smc-v5-src`: `autoresearch/` (repo branch `autoresearch`, commit
  `cbde4e4`) + `bybit_lab/smc/` (simulator/feature lab).
- `/opt/smc-v5-data`: read-only copy of Bybit 15m klines (4 symbols, trimmed
  to T-460d for feature warmup) and Bybit-venue funding history
  (`funding_rate_bybit/`, 2025-09-10 .. 2026-12-23, fetched by
  `scripts/refresh_bybit_funding.py`).
- 2 GiB swapfile for the 967 MiB box.

### Weighted three-stage training (user protocol)

Window spec note: the three windows above are the user-provided protocol
(T-2~T-32, T-33~T-63, T-64~T-430 with highest/middle/lowest weights). They
differ from the harness-pack `config/research.yaml` windows (W_m1 [D-62,
D-32) etc. plus a separate validation window) and from the fixed dates in
`3.data-timeframe.txt`. The inline user spec was adopted verbatim; the pack
weight pattern (1.0 / 0.5 / 0.1) supplies the concrete weights.

Entry point: `bash stage_training.sh` (env defaults point at the paths above).
Windows relative to `T` = latest fully closed 15m bar (2026-12-23 20:45 UTC):

| Stage | Window | Weight | 50/50 split |
|---|---|---|---|
| S1 | [T-32d, T-2d) | 1.00 | IS [T-32d, T-17d), OOS [T-17d, T-2d) |
| S2 | [T-63d, T-33d) | 0.50 | IS [T-63d, T-48d), OOS [T-48d, T-33d) |
| S3 | [T-430d, T-64d) | 0.10 | IS [T-430d, T-247d), OOS [T-247d, T-64d) |

- Holdout [T-2d, T]: weight 0, excluded from every fit, selection,
  calibration and threshold step. This cycle evaluated the holdout five
  times (primary, two ablations, two slippage sensitivities) with the
  candidate frozen before any holdout exposure; the window is consumed for
  this cycle and must not be treated as pristine afterwards.
- Effective sample weight = stage weight x label uniqueness. Purge/embargo =
  4 bars at every boundary. Costs: maker 2 bps / taker 5.5 bps per side,
  2 bps slippage primary (0/5 sensitivity), Bybit funding overlay.
- Ablations pre-registered: base-gate-only and uniform stage weights.
- Audit: per-fold fold diagnostics, calibration gap, trial counts; abstain
  rules on calibration gap > 0.10 or validation n < 60.

### Run results (VPS and local Windows identical to 6 decimals)

| Metric | Pooled IS | Pooled OOS | Holdout (T-2..T) |
|---|---|---|---|
| Trades | 1,292 | 2,500 | 19 |
| Net EV (USDT/trade) | -22.22 | -19.83 | -92.39 |
| EV LCB block5d | - | -40.10 | -208.00 |
| EV LCB month-cluster | - | -28.25 | - |
| Profit factor | 0.937 | 0.907 | 0.385 |
| Max DD | 56.0% | 58.8% | 1.8% |
| Sharpe | -0.63 | -1.36 | -71.7 |

Per-stage OOS EV: S1 -72.32 (91 trades), S2 -13.16 (201), S3 -18.28 (2,208).
Gate verdict: **FAIL** (5 of 6 checks fail; only the minimum-trade check
passed). Audit verdict: PASS (no abstain triggers; the audit checks process
integrity, not profitability). Slippage 0/2/5 bps OOS EV is negative in all
three scenarios. Ablation: base-gate-only pooled OOS EV -4.46 vs meta-label
-19.83; both negative. The base gate alone trades more and its EV sits
nearer the fee-drag floor. Caveat: the S3 in-sample segment ran without the
meta-label gate (its fold at S3 start has no in-window history, so the
pipeline falls back to the base gate), so the S3 OOS/IS EV ratio compares a
gated OOS against an ungated IS and is not meaningful.

Artifacts: `/opt/smc-v5-src/autoresearch/stage_artifacts/`
(`summary.json`, `all_trades.csv`, `holdout_trades.csv`); committed locally at
`autoresearch/stage_artifacts/summary.json` (CSVs are gitignored by repo
convention). Log: `/opt/smc-v5-data/stage_run.log`.

### Known gaps (unchanged from FINAL_REPORT_ZH.md unless noted)

- Live execution stack (demo/demo3/dashboard/nginx) not restored after the
  rebuild; no orders can run on this box today.
- No Bybit 1m/tick/orderbook data; intrabar SL/TP ordering bias is
  unquantified (P0).
- 12-month sealed holdout conflicts with the declared training windows; the
  T-2..T rolling holdout is the operative exclusion per the harness pack
  constitution.
- Multiple-testing correction is documented, not yet enforced numerically
  (trial counts reported in `summary.json` audit block).
- v27 candidate (two-slice protocol) remains rejected by this three-stage
  protocol; no live promotion.

## 2026-12-24 data lake, omp agent environment, realism improvements

### Agent environment (omp)

- bun 1.5.0 and `@oh-my-pi/pi-coding-agent@18.0.11` installed: `/root/.bun/bin/omp`.
- Skills: `/root/.agents/skills` (89 skill dirs incl. `poteto-mode`, `laya-reasoning`,
  copied from the workstation `~/.agents/skills`).
- Config: `/root/.omp/agent/config.yml` (deepseek model roles: slow/plan/task
  `deepseek/deepseek-v4-pro`, default/smol `deepseek/deepseek-v4-flash`, tiny
  `deepseek/deepseek-flash`); provider credentials live in
  `/root/.omp/agent/agent.db` table `auth_credentials` (deepseek, minimax-code-cn, xiaomi),
  never in the repo.
- Verified: `omp models` lists deepseek (3) and minimax-code-cn (13);
  `omp -p 'Reply with exactly: OMP_OK' --model deepseek/deepseek-v4-flash --no-tools < /dev/null`
  returns OMP_OK on the VPS. In non-tty shells `omp -p` waits on stdin unless stdin is
  redirected from `/dev/null`.
- Daily timer unit `/etc/systemd/system/smc-auto-daily.service` includes
  `Environment=PATH=/root/.bun/bin:...` so `omp` resolves under systemd, and the
  deployed `research.yaml` sets `agent_run_as: "smc-research"` (its HOME has the
  copied model profile) for research/evaluation view isolation.
- A `NO_CHANGE` research outcome is a normal terminal cycle result
  (ledger status `NO_CHANGE`, CLI exit 0): registered hypotheses are recorded as
  trials, the active registry is untouched, and no gate report is expected
  because no candidate was produced.

### Governed Bybit data lake (`/opt/smc-v5-data`)

- Klines via Bybit V5 public REST (category=linear): `bybit_perpetuals/{SYM}/{15m,1m}` for
  BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT.
  - 15m: 175,528 rows/symbol, 2021-12-21 19:30 .. 2026-12-24 05:15 UTC (last open), 0 missing, 0 duplicates.
  - 1m: ~690,0xx rows/symbol, 2025-09-01 00:00 .. 2026-12-24 05:1x-05:32 UTC, 0 missing.
  - mark_15m and premium_15m: 44,277-44,278 rows/symbol, 2025-09-19 .. 2026-12-24 05:00-05:15 UTC.
  - Funding: `funding_rate_bybit/{SYM}/{SYM}_funding_rate.parquet`, 1,411 rows/symbol at 8h,
    2025-09-10 00:00 .. 2026-12-24 00:00 UTC (Bybit `/v5/market/funding/history`).
- Governance code: `autoresearch/data_lake/{bybit_api.py, ingest_klines.py, governance.py,
  build_manifest.py}`. Incremental (resumes from last stored bar), fully closed bars only,
  atomic tmp+replace writes, sort/dedupe, grid alignment, OHLC envelope, positive prices,
  non-negative volume, funding 8h continuity; manifest records per-file sha256, rows,
  first/last UTC, missing bars, duplicates, validation status.
  - Manifest: `/opt/smc-v5-data/manifests/lake_manifest.json` (20 files, validation pass).
  - Re-run: `/opt/smc-v5-research-venv/bin/python -m data_lake.ingest_klines --root
    /opt/smc-v5-data/bybit_perpetuals --timeframes 15m,1m --index` then
    `python -m data_lake.build_manifest --root ... --funding-root ... --out .../lake_manifest.json`.
- cryptohftdata (Bybit futures hourly parquet, 2,400 files, 1.159 GB, `/opt/smc-v5-data/crypto_hft`):
  - windows: trades+orderbook 2026-12-22 05:00 .. 2026-12-24 04:00 UTC (48 h);
    mark_price+open_interest+liquidations 2026-12-17 05:00 .. 2026-12-24 04:00 UTC (168 h).
  - derived: `crypto_hft/derived/{trades_1m, orderbook_1m, mark_price_1m, open_interest_1h,
    liquidations_1h}/`, `spread_stats.json` (top-of-book spread median: BTC 0.021 bps,
    ETH 0.066 bps; depth in USD within 0.1%/0.5%).
  - manifest: `/opt/smc-v5-data/manifests/crypto_hft_manifest.json` (schema_ok true,
    missing_hours 0, duplicate rows 570 at file boundaries, liquidations_empty_hours 116).
  - API key lives only at `/opt/smc-v5-data/.cryptohftdata_key` (chmod 600), never in the repo.
- Cycle snapshot for the pack protocol (T capped at D 10:30 Asia/Shanghai):
  `/opt/smc-v5-data/snapshots/2026-12-24_1030/` — 3-symbol 15m cut to last close
  2026-12-24 02:30 UTC (10:30 +0800), 175,516 rows/symbol.

### Improvement code (branch clean-v1, commits a86b5dc + a17a1db)

- `windows.py`: pack time-window contract (W_25y 0.02, W_2y 0.05, W_1y 0.10, W_m2 0.50,
  W_m1 1.00; VALIDATION [D-32,D-3); HOLDOUT [D-2,T]); three-symbol universe BTCUSDT,
  ETHUSDT, BNBUSDT.
- `realism.py` + `stage_training.py --protocol sealed12m`: sealed 12-month holdout
  H=[C,T-2d) with C=T-2d-365d, monthly sub-slices, monthly-cluster bootstrap gate
  (>=6 clusters), forced MTM at slice boundaries (`bybit_lab/smc/simulator.run(...,
  force_close_boundary=True)`), fail-closed funding continuity (funding_costs_valid).
- `feature_lab.py` + `hypothesis_registry.json` (13 pre-registered hypotheses, 11 evaluable):
  PASS btc_ret4, btc_atr_ratio (observed sign opposite to pre-registration), alt_beta,
  alt_rank, atr_pctile, rv4, rv16, session; FAIL funding_rate, funding_z, basis_proxy
  (funding history starts 2025-09-10, only ~3.4 months pre-holdout); not evaluated
  taker_buy_imbalance, liquidation_spike (cryptohft derived data was not on the VPS at
  evaluation time). Recommended feature list: 15 base + 5 additions (rv16, rv4, alt_beta,
  btc_atr_ratio, atr_pctile) = 20.
- `risk_overlay.py`: vol-target sizing, exposure caps, 20% drawdown circuit breaker, daily
  loss limit. Smoke on `stage_artifacts/all_trades.csv`: 1,122 of 3,811 rounds blocked by
  the circuit breaker, max DD ~20% (raw 56-58%).
- `reconcile_demo.py`; Nautilus parity `run_nautilus_validation.py`: 3 windows 100% outcome
  agreement; demo CSV has no exchange order IDs, so order-ID reconciliation is not possible
  (3/17 fills matched by symbol+direction+time+price).
- `docs/OPS_RETRAIN_ROLLBACK.md`: 2-month retrain cadence, shadow/Demo 4-8 weeks and >=100
  trades before small capital, model/param/data snapshot versioning, rollback triggers.
- Tests: `python -m pytest autoresearch/tests -q` -> 53 passed.

### Sealed12m run on VPS (2026-12-24 10:30 +0800 snapshot)

Run: `stage_training.py --protocol sealed12m --out stage_artifacts_sealed12m` with
`BYBIT_DATA_ROOT=/opt/smc-v5-data/snapshots/2026-12-24_1030/bybit_perpetuals`,
`BYBIT_FUNDING_ROOT=/opt/smc-v5-data/snapshots/2026-12-24_1030/funding_rate_bybit`
(3-symbol snapshot, T = 2026-12-24 02:30 UTC, 175,516 bars).

- Protocol `sealed12m_holdout_v2`: pack windows W_25y 0.02, W_2y 0.05, W_1y 0.10,
  W_m2 0.50, W_m1 1.00; VALIDATION [D-32, D-3); sealed HOLDOUT
  [2025-12-21 16:00, 2026-12-21 16:00) UTC split into 13 monthly slices; RELEASE
  [2026-12-21 16:00, 2026-12-24 02:30) UTC.
- Sealed holdout: 3,674 trades, net EV -0.69 USDT/trade, net PnL -2,535.70, PF 0.852,
  MaxDD 2.57%, Sharpe -3.02; EV LCB block5d -1.04, monthly-cluster LCB -1.06
  (13 monthly clusters).
- Monthly slice EV: 12 of 13 slightly negative, one +0.05.
- Release window: 23 trades, EV -0.34, PF 0.773, net -7.84 USDT.
- Stage OOS halves (W_25y..W_m1): 5,009 trades, EV -10.18, PF 0.916.
- Funding coverage 3,674 trades, 0 incomplete (OK); boundary MTM 21 rounds.
- Gate: FAIL (4 of 9 pass: min trades, MaxDD <= 20%, monthly clusters >= 6,
  funding_costs_valid; EV LCB block5d/month, PF, Sharpe and all-stage OOS EV fail).
  Audit verdict ABSTAIN (calibration gaps 0.363 and 0.4406 at two fold cutoffs).
  Pooled OOS 5,009 trades, EV -10.18, PF 0.916, MaxDD 58.54%. Elapsed 535 s on 1 vCPU.
- Artifact: `/opt/smc-v5-src/autoresearch/stage_artifacts_sealed12m/summary.json`;
  local copy `W:/tmpSMC_BYBIT_GROK_AUTOresearch/vps_sealed12m_summary.json`.

Honest verdict: the sealed 12-month holdout and the release window are both negative;
v27 remains rejected under the pack protocol. No live promotion.

### Data retention and limits (2026-12-24 policy)

- 15m klines and funding are the long-term store (full history, incremental).
- 1m klines and micro data are rolling 2-day only: 1m files hold 2,881 rows per
  symbol (2026-12-22 .. 2026-12-24); crypto_hft was pruned from 1.1 GB to 286 MB
  (raw hourly files older than the 2-day window deleted: 1990 files / 861 MB;
  raw capped at 300 MB by deleting oldest-first; derived series trimmed to 2 days).
- Consequence: historical microstructure checks longer than 2 days (e.g. a 7-day
  parity run) are not possible from the local lake; re-download from cryptohftdata
  if needed.
- crypto_hft manifest: duplicates 570 are rows repeated across adjacent hourly
  files (file-boundary overlap, not double counting); liquidations_empty_hours 116
  are hours where the liquidation dataset had no events (HTTP 404), not missing
  data.
- VPS has no git metadata; provenance for the deployed code is the commit sha of
  this repo plus per-file sha256 recorded in /opt/smc-v5-src/PROVENANCE.json.

### Hard research constraints (recorded 2026-12-24)

Freeze strategy structure, labels, features and execution logic; at most 5
pre-registered hypotheses per cycle changing only allowlisted low-dimensional
parameters; chronological train/validation splits with purge/embargo; candidate
frozen before the independent gatekeeper; the research agent never reads the
sealed OOS and never receives its numeric feedback; the OOS window is not reused
for tuning; release only on the pre-frozen net-EV confidence lower bound, PF,
drawdown, sample size, cost/funding coverage and a paired comparison against the
Champion, otherwise REJECT/NO_CHANGE; 1-SE is a parsimony tie-break only; record
all trials and code/data/config hashes; no automatic live switching (parity,
Demo and human approval required).

## 2026-12-24 live (demo3) + dashboard deployment on the VPS

- Live venv: `/opt/smc-v5-live-venv` (py3.13) with `nautilus_trader==1.221.0` +
  pandas/numpy/pyarrow/requests/polars. pip TMPDIR must be on disk: `/tmp` is a
  484 MB tmpfs and fills up (`TMPDIR=/var/tmp/pip-tmp`).
- Layout: `/opt/smc-v5-src/{live,dashboard,deploy,...}`; `/opt/smc-v5-live/.env`
  (chmod 600: demo3 keys, BYBIT_DEMO=1, BYBIT_BASE_URL=https://api-demo.bybit.com,
  SMC_LOG_DIR, SNAPSHOT_TOKEN, optional SNAPSHOT_ALLOW_UNAUTH).
  Set `SNAPSHOT_ALLOW_UNAUTH=1` to expose the read-only dashboard/API without a
  token; the public E2E URL is `http://168.93.224.251/smc/#overview`. Without that
  explicit opt-in, every non-`/health` endpoint requires `SNAPSHOT_TOKEN` via
  Bearer header or `?token=`.
- Units: `/etc/systemd/system/smc-v5-live.service`, `smc-v5-snapshot.service`;
  nginx site `/etc/nginx/sites-available/smc-v5.conf` serves `/smc/` from
  `/opt/smc-v5-src/dashboard` and proxies `/smc-api/` to 127.0.0.1:8787.
- Verified: `--selftest` ok (nautilus 1.221.0, 3 symbols BTC/ETH/BNB, node built);
  `--once` demo wallet 5,043.09 USDT, 3 symbols ready 300 bars; live node:
  Execution state reconciled, TradingNode RUNNING, strategy RUNNING; `/health` 200.
  With `SNAPSHOT_ALLOW_UNAUTH=1`, `/status`, `/runtime`, `/daily`, `/training` return
  200 without a token (DEMO, equity ~5,037 USDT, 0 positions/orders); with the
  opt-in off, non-health endpoints return 401 unless the Bearer token is supplied.
- Compatibility patch: `patch_bybit_order_history_smpgroup()` coerces Bybit demo
  order-history smpGroup strings to int (Nautilus 1.221 decode error on
  `/v5/order/history` during startup reconciliation).
- Dashboard sub-tab: `/smc/` has `当日训练` (`#training`) reading `GET
  /smc-api/training` (smc-auto ledger + registry + gate reports +
  components_status.json): kaggle / rd-agent usage, LCB check rounds,
  current/historical params, version labels V<YYYYMMDD>[-N] (e.g. V20261224).
  Verdict follows the gate-report checks: a failed check forces REJECT and sets
  verdict_conflict if the ledger said PASS; state errors surface in state_errors.
- Public E2E URL: `http://168.93.224.251/smc/#overview` (no token needed when
  `SNAPSHOT_ALLOW_UNAUTH=1`). For private mode without the opt-in, open
  `http://168.93.224.251/smc/?token=<SNAPSHOT_TOKEN>` once (token value only in
  `/opt/smc-v5-live/.env`; the page stores it in localStorage).
- Provenance: `/opt/smc-v5-src/PROVENANCE.json` records the commit and sha256 of
  deployed files (the VPS has no git metadata).

### Tooling decision 2026-12-24

See `docs/QUANT_STACK.md` section "2026-12-24 tooling decision (final)" for the full record. Statuses: qlib discarded; AlphaGPT discarded; Credal Transformer model discarded (keep `credal_review.py` audit); RD-Agent downgraded to optional offline candidate generator; Kaggle kept (non-essential, cloud execution / reproduction); NautilusTrader kept (contract mandatory, parity / e2e / demo3 live on VPS).
RD-Agent is installed for optional offline use in `/opt/rdagent-venv`
(`rdagent 1.0.0`, CLI `/usr/local/bin/rdagent`, source `/opt/RD-Agent`);
the daily omp cycle remains the only research loop and does not invoke it
(`used_in_cycle=false`).

VPS component status sync: `/opt/smc-auto/components_status.json` updated (tool notes + top-level `decisions["2026-12-24"]`) and copied to `W:/tmpSMC_BYBIT_GROK_AUTOresearch/components_status.json`.
