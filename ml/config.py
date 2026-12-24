"""Typed E2E experiment configuration."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .contracts import (
    DEFAULT_SYMBOLS,
    E2E_FUNDED_WINDOWS_VERSION,
    FEATURE_SCHEMA_VERSION,
    GATE_SCHEMA_VERSION,
    LABEL_SCHEMA_VERSION,
)


@dataclass
class E2EConfig:
    experiment_id: str = "e2e-v1"
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    context_len: int = 64
    arch: str = "tcn"              # "mlp" | "tcn" | "transformer"
    hidden: int = 64
    layers: int = 4
    kernel_size: int = 3
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    steps: int = 1000
    seed: int = 0
    ev_threshold: float = 0.0      # abstain when predicted net R <= threshold
    min_prob: float = 0.0          # minimum win probability (diagnostic gate)
    loss_reg_weight: float = 0.5   # Huber weight next to BCE
    huber_beta: float = 1.0
    tp2_fill_mode: str = "market"  # mirror live Bybit TP2 market order
    include_funding: bool = True
    max_hold_bars: int = 0         # 0 = no timeout, mirror SMCBacktester
    protocol: str = E2E_FUNDED_WINDOWS_VERSION
    feature_schema: str = FEATURE_SCHEMA_VERSION
    label_schema: str = LABEL_SCHEMA_VERSION
    gate_schema: str = GATE_SCHEMA_VERSION
    gradient_clip: float = 1.0
    threads: int = 1               # deterministic CPU training default
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.arch not in ("mlp", "tcn", "transformer"):
            raise ValueError(f"unknown arch: {self.arch}")
        if self.context_len < 4:
            raise ValueError("context_len must be >= 4")
        if self.hidden < 1 or self.layers < 1 or self.steps < 1 or self.batch_size < 1:
            raise ValueError("hidden/layers/steps/batch_size must be positive")
        if self.tp2_fill_mode not in ("market", "limit"):
            raise ValueError("tp2_fill_mode must be market or limit")
        if self.max_hold_bars < 0:
            raise ValueError("max_hold_bars must be >= 0")
        if not self.symbols:
            raise ValueError("symbols must not be empty")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["symbols"] = list(self.symbols)
        return d

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "E2EConfig":
        known = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in d.items() if k in known}
        if "symbols" in clean:
            clean["symbols"] = tuple(clean["symbols"])
        cfg = cls(**clean)
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "E2EConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
