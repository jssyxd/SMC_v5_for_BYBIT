#!/usr/bin/env bash
# Weighted three-stage training entrypoint for the VPS research stack.
# Data is a read-only copy under /opt/smc-v5-data; artifacts go to
# /opt/smc-v5-src/autoresearch/stage_artifacts.
set -euo pipefail
cd "$(dirname "$0")"
export BYBIT_DATA_ROOT="${BYBIT_DATA_ROOT:-/opt/smc-v5-data/bybit_perpetuals}"
export BYBIT_FUNDING_ROOT="${BYBIT_FUNDING_ROOT:-/opt/smc-v5-data/funding_rate_bybit}"
export BYBIT_LAB_ROOT="${BYBIT_LAB_ROOT:-/opt/smc-v5-src/bybit_lab}"
export BYBIT_LAB_CACHE="${BYBIT_LAB_CACHE:-/opt/smc-v5-data/.cache}"
export BYBIT_LAB_MAIN="$BYBIT_LAB_ROOT"
export BYBIT_LAB_SHARED="$BYBIT_LAB_ROOT"
export BYBIT_LAB_ARTIFACTS="${BYBIT_LAB_ARTIFACTS:-/opt/smc-v5-data/artifacts}"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec python stage_training.py --out "${1:-stage_artifacts}" "${@:2}"
