"""Frozen contracts shared by every ``ml`` module.

Facts and constants mirror ``autoresearch/0.constitution.md`` and
``bybit_lab/smc/params.py``.  Do not silently change a value here: the E2E v1
design review (docs/E2E_ARCHITECTURE.md) freezes the execution geometry and
only the policy weights are learned.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

BAR_MS = 900_000
DAY_MS = 86_400_000
HOUR_MS = 3_600_000

PURGE_BARS = 4
EMBARGO_BARS = 4
PURGE_MS = PURGE_BARS * BAR_MS
EMBARGO_MS = EMBARGO_BARS * BAR_MS

DEFAULT_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
TIMEFRAME = "15m"

# Frozen SMC v5 execution geometry (bybit_lab/smc/params.py).
ATR_FAST = 14
ATR_SLOW = 50
EMA_FAST = 20
EMA_SLOW = 50
EMA_TREND = 96
VOL_SMA = 20
PULLBACK_MULT = 0.50
ENTRY_OFFSET_ATR = 0.20
SL_ATR_MULT = 1.5
SL_FLOOR_PCT = 0.005
TP1_R = 1.5
TP2_R = 2.0
TP1_FRACTION = 0.30
TP2_FRACTION = 0.70
MAX_PENDING_BARS = 3
MAX_CONCURRENT_POSITIONS = 3
MAX_LOSS_STREAK = 3
COOLDOWN_BARS = 48
RISK_PCT = 0.01
LEVERAGE = 3.0

# Costs.  E2E labels mirror the live path: TP2 is a market (taker) exit.
MAKER_FEE_RATE = 0.0002   # 2.0 bps per side
TAKER_FEE_RATE = 0.00055  # 5.5 bps per side
SLIPPAGE_BPS = 2.0        # primary research slippage (taker legs)
INITIAL_EQUITY = 100_000.0

# Optional legacy meta-label horizon.  E2E v1 labels mirror SMCBacktester,
# which has no holding-time timeout (0 means unbounded).
META_LABEL_HOLD_BARS = 96

# Versioned E2E protocol identifiers.  Changing either requires a new design
# review (constitution A.3) and a new manifest hash.
E2E_FUNDED_WINDOWS_VERSION = "e2e_funded_windows_v1"
FEATURE_SCHEMA_VERSION = "e2e_features_v1"
LABEL_SCHEMA_VERSION = "e2e_triple_barrier_v1"
GATE_SCHEMA_VERSION = "e2e_gates_v1"


@dataclass(frozen=True)
class EntryAction:
    """Signal contract consumed by ``SMCBacktester.run(signal_fn=...)``.

    ``direction`` is +1 (long) or -1 (short).  ``priority`` must be strictly
    positive: it is the portfolio weight numerator used by the batch sizing
    path in ``bybit_lab/smc/simulator.py``.  ``sl_dist`` and ``atr_sig`` follow
    the frozen v5 geometry computed from causal features at the decision bar.
    """

    direction: int
    priority: float
    sl_dist: float
    atr_sig: float

    def as_signal(self) -> tuple[int, float, float, float]:
        return (int(self.direction), float(self.priority), float(self.sl_dist), float(self.atr_sig))


@runtime_checkable
class Policy(Protocol):
    """Minimal inference contract used by evaluation and the live adapter."""

    def predict_actions(self, panel: Any, start_ms: int, end_ms: int) -> dict[str, Any]:
        ...


@dataclass
class FeaturePanel:
    """Aligned causal feature panel on a common close_ms grid.

    Arrays are shaped ``[T, S, ...]``.  ``X`` is float32, finite after warmup
    (early rows are zero-padded and flagged in ``valid``).  ``valid``[t] is
    true once every symbol has completed the feature warmup at bar ``t``.
    """

    symbols: tuple[str, ...]
    feature_names: tuple[str, ...]
    close_ms: Any                 # int64 [T]
    X: Any                        # float32 [T, S, F]
    open: Any                     # float64 [T, S]
    high: Any                     # float64 [T, S]
    low: Any                      # float64 [T, S]
    close: Any                    # float64 [T, S]
    volume: Any                   # float64 [T, S]
    atr14: Any                    # float64 [T, S]
    funding_rate: Any             # float64 [T, S] (as-of last settlement <= close_ms)
    funding_available: Any        # bool [T, S]
    valid: Any                    # bool [T]
    manifest: dict
    feature_schema_hash: str = ""
    dataset_sha256: str = ""


@dataclass
class LabelSet:
    """Per-direction triple-barrier outcomes for every (bar, symbol).

    Arrays are ``[T, S, 2]`` where the last axis is direction ``[long, short]``.
    ``valid`` is true when the candidate limit order filled and the outcome
    matured inside the available history.  ``net_r`` is post-cost net R
    (fees + slippage + funding when covered).  ``outcome_close_ms`` is the
    close timestamp of the exit bar (maturity key).
    """

    symbols: tuple[str, ...]
    close_ms: Any                 # int64 [T]
    net_r: Any                    # float32 [T, S, 2]
    win: Any                      # bool  [T, S, 2]
    entry_close_ms: Any           # int64 [T, S, 2]
    outcome_close_ms: Any         # int64 [T, S, 2]
    frequency: Any                # float32 [T, S, 2] (label uniqueness 1/concurrency)
    valid: Any                    # bool  [T, S, 2]
    funding_complete: Any         # bool  [T, S, 2]
    funding_cost: Any             # float64 [T, S, 2] (per 1 unit qty, in price units)
    manifest: dict
    schema_version: str = LABEL_SCHEMA_VERSION
