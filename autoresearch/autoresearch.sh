#!/usr/bin/env bash
# Canonical benchmark entrypoint for the Bybit SMC port autoresearch session.
# Deterministic, offline: evaluates the current port_strategy candidate on the
# two required recent slices using the Bybit governed OHLCV lake.
set -euo pipefail

cd "$(dirname "$0")"

export BYBIT_DATA_ROOT="${BYBIT_DATA_ROOT:-W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals}"
export BYBIT_FUNDING_ROOT="${BYBIT_FUNDING_ROOT:-W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit}"
export BYBIT_LAB_ROOT="${BYBIT_LAB_ROOT:-$(cd .. && pwd)/bybit_lab}"
export BYBIT_LAB_MAIN="${BYBIT_LAB_MAIN:-$(cd .. && pwd)/bybit_lab}"
export BYBIT_LAB_SHARED="${BYBIT_LAB_SHARED:-$(cd .. && pwd)/bybit_lab}"
export BYBIT_LAB_CACHE="${BYBIT_LAB_CACHE:-$(cd .. && pwd)/bybit_lab/.cache}"
export BYBIT_LAB_ARTIFACTS="${BYBIT_LAB_ARTIFACTS:-$(cd .. && pwd)/bybit_lab/artifacts}"
export BYBIT_DEMO_CSV="${BYBIT_DEMO_CSV:-$(cd .. && pwd)/autoresearch/BYBIT-DEMO-001_trades.csv}"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python bench_recent.py
