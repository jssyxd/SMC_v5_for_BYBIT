"""Import-path and lake environment bootstrap for the ml test package."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "bybit_lab"), str(_ROOT / "autoresearch")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Governed lake locations (overridable from the environment).
os.environ.setdefault(
    "BYBIT_DATA_ROOT",
    "W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals",
)
os.environ.setdefault(
    "BYBIT_FUNDING_ROOT",
    "W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit",
)
os.environ.setdefault("BYBIT_LAB_ROOT", str(_ROOT / "bybit_lab"))
os.environ.setdefault("BYBIT_LAB_CACHE", str(_ROOT / ".cache"))
