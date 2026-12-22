"""Strategy parameters: frozen v5 geometry + retrainable Bybit gate params."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from . import specs


@dataclass
class StrategyParams:
    # ---- frozen geometry (SMC v5 contract; training must not change) ----
    version: str = "v5.0.0-bybit-lab"
    atr_fast: int = 14
    atr_slow: int = 50
    ema_fast: int = 20
    ema_slow: int = 50
    ema_trend: int = 96
    vol_sma: int = 20
    pullback_mult: float = 0.50
    entry_offset_atr: float = 0.20
    sl_atr_mult: float = 1.5
    sl_floor_pct: float = 0.005
    tp1_r: float = 1.5
    tp2_r: float = 2.0
    tp1_fraction: float = 0.30
    risk_pct: float = 0.01
    max_concurrent_positions: int = 4
    max_loss_streak: int = 3
    cooldown_bars: int = 48
    max_pending_bars: int = 3
    leverage: float = specs.DEFAULT_LEVERAGE
    maker_fee_rate: float = specs.MAKER_FEE_RATE
    taker_fee_rate: float = specs.TAKER_FEE_RATE
    taker_slippage_bps: float = specs.DEFAULT_SLIPPAGE_BPS
    initial_equity: float = 100000.0

    # ---- retrainable gate params ----
    u_max: float = 0.30
    c_max: float = 0.30
    max_belief_min: float = 0.50
    min_score: dict = field(default_factory=lambda: {
        "BTCUSDT": 60.0, "ETHUSDT": 60.0, "SOLUSDT": 58.0, "BNBUSDT": 60.0,
    })

    # ---- exit policy (branch switches; baseline = v5 "A") ----
    exit_policy: str = "A"           # A=v5 TP1 fallback, B=hold to TP2/SL, C=ATR trail, D=structure stop
    tp2_fill_mode: str = "limit"     # limit | market (branch 甲)
    trail_atr_mult: float = 0.6      # branch 乙C (0.5-0.8)
    structure_lookback: int = 2      # branch 乙D fractal half-window
    intrabar_mode: str = "conservative"  # conservative (SL first) | nautilus (TP first)
    portfolio_mode: str = "batch"        # batch (live v5 weights) | independent
    extra_filter: str = "none"       # branch hooks: none | mtf_ema | ml | online
    extra_filter_conf: dict = field(default_factory=dict)

    def min_score_for(self, symbol: str) -> float:
        v = self.min_score
        if isinstance(v, dict):
            return float(v.get(symbol, 60.0))
        return float(v)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    def hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]


def baseline_params(**overrides) -> StrategyParams:
    p = StrategyParams()
    for k, v in overrides.items():
        if not hasattr(p, k):
            raise KeyError(f"unknown param {k}")
        setattr(p, k, v)
    return p


# Parameter grid for IS retraining. Geometry stays frozen; only u_max / c_max / min_score change.
GRID_U_MAX = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
GRID_C_MAX = [0.15, 0.20, 0.25, 0.30, 0.35]
GRID_MIN_SCORE = [50.0, 55.0, 60.0, 65.0, 70.0]


def grid_params() -> list[StrategyParams]:
    out = []
    for u in GRID_U_MAX:
        for cmax in GRID_C_MAX:
            for ms in GRID_MIN_SCORE:
                out.append(StrategyParams(
                    u_max=u, c_max=cmax,
                    min_score={s: ms for s in specs.SYMBOLS},
                ))
    return out
