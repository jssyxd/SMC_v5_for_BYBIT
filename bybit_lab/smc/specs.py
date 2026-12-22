"""Bybit linear perpetual instrument specs and data paths (verified 2026-12-22)."""
from __future__ import annotations

import os
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB_ROOT.parent
# Canonical main checkout (shared across herdr worktrees).
MAIN_LAB_ROOT = Path(os.environ.get("BYBIT_LAB_MAIN", "/home/da/桌面/iflow/SMC_Bybit/bybit_lab"))

# Governed Bybit OHLCV lake (15m/30m/1h/4h, 2021-12-21 .. 2026-12-21).
BYBIT_DATA_ROOT = Path(os.environ.get(
    "BYBIT_DATA_ROOT",
    "/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals",
))
# Shared cache/artifacts live in the main checkout, not in worker worktrees.
LAB_SHARED_ROOT = Path(os.environ.get("BYBIT_LAB_SHARED", str(MAIN_LAB_ROOT)))
CACHE_DIR = Path(os.environ.get("BYBIT_LAB_CACHE", str(LAB_SHARED_ROOT / ".cache")))
ARTIFACTS_DIR = Path(os.environ.get("BYBIT_LAB_ARTIFACTS", str(LAB_SHARED_ROOT / "artifacts")))
DEMO_TRADES_CSV = Path(os.environ.get("BYBIT_DEMO_CSV", "/home/da/桌面/iflow/SMC_Bybit/BYBIT-DEMO-001_trades.csv"))

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
VENUE = "BYBIT"
BAR_MS = 15 * 60 * 1000
HOUR_MS = 60 * 60 * 1000
FOUR_HOUR_MS = 4 * HOUR_MS

# From Bybit V5 /v5/market/instruments-info?category=linear (fetched 2026-12-22).
# Linear perpetuals settle in USDT and trade in base coin (multiplier = 1).
INSTRUMENT_SPECS: dict[str, dict] = {
    "BTCUSDT": {
        "base": "BTC", "quote": "USDT", "price_precision": 1, "price_increment": 0.1,
        "size_precision": 3, "size_increment": 0.001, "min_qty": 0.001,
        "min_notional": 5.0, "max_qty": 1500.0,
    },
    "ETHUSDT": {
        "base": "ETH", "quote": "USDT", "price_precision": 2, "price_increment": 0.01,
        "size_precision": 2, "size_increment": 0.01, "min_qty": 0.01,
        "min_notional": 5.0, "max_qty": 10000.0,
    },
    "SOLUSDT": {
        "base": "SOL", "quote": "USDT", "price_precision": 2, "price_increment": 0.01,
        "size_precision": 1, "size_increment": 0.1, "min_qty": 0.1,
        "min_notional": 5.0, "max_qty": 96000.0,
    },
    "BNBUSDT": {
        "base": "BNB", "quote": "USDT", "price_precision": 2, "price_increment": 0.01,
        "size_precision": 2, "size_increment": 0.01, "min_qty": 0.01,
        "min_notional": 5.0, "max_qty": 940.0,
    },
}

# Bybit perpetual fee schedule (confirmed against BYBIT-DEMO-001_trades.csv:
# maker-only rounds = 2.00 bps total, maker+taker SL rounds = 3.74-3.76 bps total).
MAKER_FEE_RATE = 0.0002   # 2.0 bps per side
TAKER_FEE_RATE = 0.00055  # 5.5 bps per side
DEFAULT_LEVERAGE = 3.0
DEFAULT_SLIPPAGE_BPS = 0.0  # demo CSV shows no extra price slippage beyond fee


def floor_to_step(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    import math
    return math.floor(qty / step + 1e-12) * step
