#!/usr/bin/env bash
# Canonical benchmark entrypoint for the Bybit SMC port autoresearch session.
# Deterministic, offline: evaluates the current port_strategy candidate on the
# two required recent slices using the Bybit governed OHLCV lake.
set -euo pipefail

cd "$(dirname "$0")"

export BYBIT_DATA_ROOT="${BYBIT_DATA_ROOT:-W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals}"
export BYBIT_FUNDING_ROOT="${BYBIT_FUNDING_ROOT:-W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate}"
export BYBIT_LAB_ROOT="${BYBIT_LAB_ROOT:-W:/SMC_Bybit/bybit_lab}"
export BYBIT_LAB_MAIN="${BYBIT_LAB_MAIN:-W:/SMC_Bybit/bybit_lab}"
export BYBIT_LAB_SHARED="${BYBIT_LAB_SHARED:-W:/SMC_Bybit/bybit_lab}"
export BYBIT_LAB_CACHE="${BYBIT_LAB_CACHE:-W:/SMC_Bybit/bybit_lab/.cache}"
export BYBIT_LAB_ARTIFACTS="${BYBIT_LAB_ARTIFACTS:-W:/SMC_Bybit/bybit_lab/artifacts}"
export BYBIT_DEMO_CSV="${BYBIT_DEMO_CSV:-W:/SMC-bybit-Grok/BYBIT-DEMO-001_trades.csv}"
export OKX_LIVE_CSV="${OKX_LIVE_CSV:-W:/SMC_Bybit/SMC_v4/data/live_trades/OKX-DAYUAN-001_trades.csv}"
export OKX_DEMO_CSV="${OKX_DEMO_CSV:-W:/SMC_Bybit/SMC_v4/data/live_trades/OKX-DEMO-001_trades.csv}"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python bench_recent.py
