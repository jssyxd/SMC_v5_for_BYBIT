# Bybit demo3 Docker deployment record

Date: 2026-12-22 (UTC). No secrets are stored in this document.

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
