#!/usr/bin/env bash
# Idempotent installer for SMC v5 Bybit live service on Debian 13.
# Does NOT contain or print secret values. Run as root on the target VPS.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="/opt/smc-v5"
LOG_DIR="$APP_DIR/logs"
ENV_FILE="$APP_DIR/.env"
ENV_TEMPLATE="$APP_DIR/.env.template"
PYTHON_VERSION="${SMC_PYTHON_VERSION:-3.11}"

log() { printf '[install_vps] %s\n' "$*"; }

if [ "$(id -u)" -ne 0 ]; then
  log "warning: not running as root; systemd/nginx/apt steps will likely fail"
fi

log "installing OS packages (Debian 13)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
  nginx ca-certificates curl rsync python3 python3-venv build-essential

# ---- uv (preferred) ----
if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    log "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

# ---- copy application tree (never touch logs/, venv/, .env) ----
log "syncing application to $APP_DIR"
mkdir -p "$APP_DIR" "$LOG_DIR"
for d in live dashboard deploy bybit_lab docs; do
  if [ -d "$REPO_DIR/$d" ]; then
    mkdir -p "$APP_DIR/$d"
    rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
      "$REPO_DIR/$d/" "$APP_DIR/$d/"
  fi
done
for f in requirements.txt README.md FINAL_CONCLUSIONS_zh.md; do
  if [ -f "$REPO_DIR/$f" ]; then
    install -m 644 "$REPO_DIR/$f" "$APP_DIR/$f"
  fi
done
chmod +x "$APP_DIR/live/bybit_smc_v5_live.py" "$APP_DIR/dashboard/snapshot_server.py" "$APP_DIR/deploy/monitor.py" 2>/dev/null || true

# ---- python environment with nautilus_trader==1.221.0 ----
log "provisioning Python $PYTHON_VERSION venv in $APP_DIR/venv"
if command -v uv >/dev/null 2>&1; then
  uv python install "$PYTHON_VERSION" || true
  if [ ! -x "$APP_DIR/venv/bin/python" ]; then
    uv venv --python "$PYTHON_VERSION" "$APP_DIR/venv"
  fi
  uv pip install --python "$APP_DIR/venv/bin/python" -r "$APP_DIR/requirements.txt"
else
  if [ ! -x "$APP_DIR/venv/bin/python" ]; then
    python3 -m venv "$APP_DIR/venv"
  fi
  "$APP_DIR/venv/bin/pip" install --upgrade pip
  "$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements.txt"
fi
"$APP_DIR/venv/bin/python" -c "import nautilus_trader; print('nautilus_trader', nautilus_trader.__version__)"
# Bybit Demo returns smpGroup as a string; widen Nautilus 1.221's Bybit schema
# before the live service imports it.
log "patching Nautilus Bybit Demo order schema"
"$APP_DIR/venv/bin/python" "$REPO_DIR/deploy/patch_nautilus_bybit_demo.py"

# ---- env file: only from local .env if provided; otherwise template only ----
if [ -f "$REPO_DIR/.env" ]; then
  log "installing .env from local checkout (chmod 600)"
  install -m 600 "$REPO_DIR/.env" "$ENV_FILE"
elif [ ! -f "$ENV_FILE" ]; then
  log "no local .env provided; writing secret-free template $ENV_TEMPLATE"
  cat > "$ENV_TEMPLATE" <<'EOF'
# Fill real values only on the VPS and save as /opt/smc-v5/.env (chmod 600).
BYBIT_API_KEY=
BYBIT_API_SECRET=
BYBIT_ENV=live
BYBIT_DEMO=0
# Optional overrides:
# BYBIT_BASE_URL=
# SMC_LOG_DIR=/opt/smc-v5/logs
# SNAPSHOT_HOST=127.0.0.1
# SNAPSHOT_PORT=8787
# SNAPSHOT_TOKEN=
# SMC_FLATTEN_UNCERTAIN=0
EOF
  chmod 600 "$ENV_TEMPLATE"
fi

# ---- systemd units ----
log "installing systemd units"
install -m 644 "$REPO_DIR/deploy/systemd/smc-v5-live.service" /etc/systemd/system/smc-v5-live.service
install -m 644 "$REPO_DIR/deploy/systemd/smc-v5-snapshot.service" /etc/systemd/system/smc-v5-snapshot.service
install -m 644 "$REPO_DIR/deploy/systemd/smc-v5-monitor.service" /etc/systemd/system/smc-v5-monitor.service
systemctl daemon-reload
systemctl enable smc-v5-live.service smc-v5-snapshot.service smc-v5-monitor.service

# ---- nginx site ----
log "installing nginx site"
install -m 644 "$REPO_DIR/deploy/nginx/smc-v5.conf" /etc/nginx/sites-available/smc-v5.conf
rm -f /etc/nginx/sites-enabled/default
ln -sf /etc/nginx/sites-available/smc-v5.conf /etc/nginx/sites-enabled/smc-v5.conf
nginx -t
systemctl enable nginx

# ---- restart services ----
log "restarting snapshot service"
systemctl restart smc-v5-snapshot.service
if [ -f "$ENV_FILE" ] || [ "${SMC_ALLOW_NO_ENV:-0}" = "1" ]; then
  log "restarting live strategy service"
  systemctl restart smc-v5-live.service
else
  log "skipping live service start: $ENV_FILE not provisioned yet (copy template and fill secrets)"
fi
systemctl reload nginx || systemctl restart nginx
systemctl restart smc-v5-monitor.service

log "done. dashboard: http://<vps-ip>/smc/  api: http://<vps-ip>/smc-api/health"
log "logs: $LOG_DIR/{strategy.log,runtime_state.json,equity_history.jsonl,monitor.jsonl,bugs.jsonl}"
