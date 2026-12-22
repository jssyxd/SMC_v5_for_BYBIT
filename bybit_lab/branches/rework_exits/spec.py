"""Loader for branches/rework_exits/frozen_spec.json (single source of truth).

Reads exit geometry, fee schedule, slippage, min-order constraints, partial-fill
and restart/idempotency assumptions. Validates internal consistency; raises on
mismatch. Does not edit shared smc/ modules.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_BRANCH_DIR_INIT = Path(__file__).resolve().parent
_ROOT_INIT = _BRANCH_DIR_INIT.parents[1]
if str(_ROOT_INIT) not in sys.path:
    sys.path.insert(0, str(_ROOT_INIT))

from smc import specs
from smc.params import StrategyParams

BRANCH_DIR = Path(__file__).resolve().parent
SPEC_PATH = BRANCH_DIR / "frozen_spec.json"
MAIN_LAB_ROOT = specs.MAIN_LAB_ROOT
SMC4_ROOT = MAIN_LAB_ROOT.parent / "SMC_v4"


@dataclass
class ReworkParams(StrategyParams):
    """StrategyParams + exit-hypothesis fields (so params_hash covers them)."""
    variant: str = "a_v5A_limit_30_70_noBE"
    breakeven_after_tp1: bool = False


def load_spec(path: Path | None = None) -> dict:
    p = Path(path) if path else SPEC_PATH
    spec = json.loads(p.read_text(encoding="utf-8"))
    validate_spec(spec)
    return spec


def validate_spec(spec: dict) -> None:
    assert spec["schema_version"] == "rework_exits_frozen_spec_v1"
    g = spec["exit_geometry"]
    assert g["tp1_r"] == 1.5 and g["tp2_r"] == 2.0
    assert abs(g["tp1_fraction"] + g["tp2_fraction"] - 1.0) < 1e-12
    assert g["intrabar_mode"] == "conservative"
    assert g["risk_pct"] == 0.01
    assert spec["protocol"]["purge_bars"] == 4
    assert spec["protocol"]["win_threshold_legacy_for_audit_compat"] == 0.60
    # Bybit fee/spec cross-check against shared smc.specs (no silent drift).
    f = spec["fees"]
    assert abs(f["maker_fee_rate_per_side"] - specs.MAKER_FEE_RATE) < 1e-12
    assert abs(f["taker_fee_rate_per_side"] - specs.TAKER_FEE_RATE) < 1e-12
    for sym, m in spec["min_order_constraints"]["bybit"]["per_symbol"].items():
        s = specs.INSTRUMENT_SPECS[sym]
        assert abs(m["min_qty"] - s["min_qty"]) < 1e-12
        assert abs(m["min_notional"] - s["min_notional"]) < 1e-12
        assert abs(m["size_increment"] - s["size_increment"]) < 1e-12
    for name, v in spec["exit_variants"].items():
        assert 0.0 < v["tp1_fraction"] <= 1.0
        assert v["exit_policy"] in ("A", "B", "C", "D")
        assert v["tp2_fill_mode"] in ("limit", "market")
    # Hypothesis check: variants cover the v4/v5 conflict explicitly.
    names = set(spec["exit_variants"])
    assert {"a_v5A_limit_30_70_noBE", "b_v4_50_BE", "c_tp1_100_single", "d_v5A_tp2_market"} <= names


def variants(spec: dict) -> dict[str, dict]:
    return spec["exit_variants"]


def make_params(spec: dict, base: dict, variant_name: str) -> ReworkParams:
    v = spec["exit_variants"][variant_name]
    explicit = {"variant", "breakeven_after_tp1", "tp1_fraction", "exit_policy",
                "tp2_fill_mode", "maker_fee_rate", "taker_fee_rate"}
    clean = {k: val for k, val in base.items()
             if k in StrategyParams.__dataclass_fields__ and k not in explicit}
    return ReworkParams(
        **clean,
        variant=variant_name,
        tp1_fraction=float(v["tp1_fraction"]),
        exit_policy=str(v["exit_policy"]),
        breakeven_after_tp1=bool(v["breakeven_after_tp1"]),
        tp2_fill_mode=str(v["tp2_fill_mode"]),
        maker_fee_rate=float(spec["fees"]["maker_fee_rate_per_side"]),
        taker_fee_rate=float(spec["fees"]["taker_fee_rate_per_side"]),
    )


def fee_rate_by_leg(spec: dict, reason: str, maker: bool) -> float:
    """Fee rate per side for an exit leg reason (and entry when reason='ENTRY')."""
    f = spec["fees"]
    if reason == "ENTRY":
        return f["maker_fee_rate_per_side"]
    if maker:
        return f["maker_fee_rate_per_side"]
    return f["taker_fee_rate_per_side"]


def min_order_specs(spec: dict, venue: str) -> dict:
    if venue == "bybit":
        return spec["min_order_constraints"]["bybit"]["per_symbol"]
    if venue == "okx":
        return spec["min_order_constraints"]["okx_reference"]["per_symbol"]
    raise ValueError(venue)


if __name__ == "__main__":
    s = load_spec()
    print(json.dumps({
        "spec_path": str(SPEC_PATH),
        "variants": list(variants(s)),
        "purge_bars": s["protocol"]["purge_bars"],
        "maker_bps": s["fees"]["maker_fee_rate_per_side"] * 1e4,
        "taker_bps": s["fees"]["taker_fee_rate_per_side"] * 1e4,
        "validation": "ok",
    }, indent=2))
