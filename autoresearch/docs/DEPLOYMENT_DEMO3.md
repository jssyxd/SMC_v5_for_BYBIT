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
