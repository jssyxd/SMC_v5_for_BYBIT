"""Inference adapter: load a verified artifact and emit per-symbol decisions.

This module never places orders and never calls a trading API.  Its output is
a JSONL of demo-only decision records consumed downstream by the frozen SMC
simulator/state machine via ``signal_fn``.

Design notes
------------
* ``load_artifact`` **always** verifies the artifact (hash) before loading the
  model.  There is no ``--no-verify`` escape hatch: an unverifiable model is
  refused.  PyTorch and ``ml.models`` / ``ml.features`` are imported lazily so
  that this module (and its schema/guard helpers) stays importable in
  torch-free data/registry scripts.
* The decision schema and the risk/demo guards are pure functions and are
  unit-tested without torch.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import E2EConfig
from .contracts import (
    LEVERAGE,
    MAX_CONCURRENT_POSITIONS,
    RISK_PCT,
    SL_ATR_MULT,
    SL_FLOOR_PCT,
)
from .registry import IntegrityError, Registry, sha256_file, utc_now

# Hard risk limits (frozen).  Inference must not exceed any of these.
HARD_MAX_LEVERAGE = float(LEVERAGE)          # 3.0
HARD_RISK_PCT = float(RISK_PCT)              # 0.01
HARD_MAX_CONCURRENT = int(MAX_CONCURRENT_POSITIONS)  # 3

_DECISION_KEYS = (
    "symbol", "action", "direction", "priority", "prob", "expected_net_r",
    "sl_dist", "atr_sig", "model_id", "model_hash", "feature_schema_hash",
    "decision_ts", "demo_only",
)


class LiveRefusal(RuntimeError):
    """Raised when the demo/live guard refuses to proceed."""


class RiskViolation(RuntimeError):
    """Raised when a decision set exceeds a hard risk limit."""


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _is_true(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def check_demo_mode(env: dict | None = None, *, live: bool = False) -> None:
    """Fail closed unless running in demo mode (or live is explicitly allowed).

    Refuses when ``E2E_ALLOW_LIVE != 1`` AND (``BYBIT_DEMO`` not in 1/true OR
    ``--live``).  In other words: proceed only if the user explicitly allows
    live labeling, or is in demo mode and did not ask for live.
    """
    env = dict(os.environ if env is None else env)
    allow_live = env.get("E2E_ALLOW_LIVE") == "1"
    demo_mode = _is_true(env.get("BYBIT_DEMO", ""))
    if not allow_live and (not demo_mode or live):
        raise LiveRefusal(
            "refusing to run: inference never places orders and requires demo mode. "
            "Set BYBIT_DEMO=1 for demo, or E2E_ALLOW_LIVE=1 to explicitly allow a "
            "live-labeled run (still no order placement)."
        )


def risk_guard(
    decisions: Sequence[dict],
    *,
    max_leverage: float = HARD_MAX_LEVERAGE,
    risk_pct: float = HARD_RISK_PCT,
    max_concurrent: int = HARD_MAX_CONCURRENT,
) -> None:
    """Enforce frozen risk limits on a set of decisions (fail closed)."""
    if max_leverage > HARD_MAX_LEVERAGE:
        raise RiskViolation(f"leverage {max_leverage} exceeds hard cap {HARD_MAX_LEVERAGE}")
    if risk_pct > HARD_RISK_PCT:
        raise RiskViolation(f"risk_pct {risk_pct} exceeds hard cap {HARD_RISK_PCT}")
    if max_concurrent > HARD_MAX_CONCURRENT:
        raise RiskViolation(f"max_concurrent {max_concurrent} exceeds hard cap {HARD_MAX_CONCURRENT}")
    active = [d for d in decisions if d.get("action") in ("LONG", "SHORT")]
    if len(active) > max_concurrent:
        raise RiskViolation(
            f"{len(active)} concurrent signals exceed max_concurrent {max_concurrent}"
        )


def format_decision(
    symbol: str,
    pred4: Sequence[float],
    atr14: float,
    close: float,
    *,
    model_id: str,
    model_hash: str,
    feature_schema_hash: str,
    ev_threshold: float = 0.0,
    min_prob: float = 0.0,
    decision_ts: str | None = None,
) -> dict:
    """Convert one model output row ``[logit_long, logit_short, er_long, er_short]``
    into the frozen decision record."""
    logit_long, logit_short, er_long, er_short = (float(v) for v in pred4)
    prob_long = _sigmoid(logit_long)
    prob_short = _sigmoid(logit_short)

    if er_long >= er_short:
        direction, er, prob, logit = 1, er_long, prob_long, logit_long
    else:
        direction, er, prob, logit = -1, er_short, prob_short, logit_short

    action = "HOLD"
    priority = 0.0
    if er > ev_threshold and prob >= min_prob:
        action = "LONG" if direction == 1 else "SHORT"
        priority = 100.0 * _sigmoid(logit)

    sl_dist = max(SL_ATR_MULT * float(atr14), SL_FLOOR_PCT * float(close))
    return {
        "symbol": symbol,
        "action": action,
        "direction": direction if action != "HOLD" else 0,
        "priority": round(priority, 6),
        "prob": round(prob, 6),
        "expected_net_r": round(er, 6),
        "sl_dist": round(sl_dist, 8),
        "atr_sig": round(float(atr14), 8),
        "model_id": model_id,
        "model_hash": model_hash,
        "feature_schema_hash": feature_schema_hash,
        "decision_ts": decision_ts or utc_now(),
        "demo_only": True,
    }


def decisions_from_outputs(
    symbols: Sequence[str],
    out: Any,
    atr14: Sequence[float],
    close: Sequence[float],
    *,
    model_id: str,
    model_hash: str,
    feature_schema_hash: str,
    ev_threshold: float = 0.0,
    min_prob: float = 0.0,
) -> list[dict]:
    """Build decision records from an ``[N, 4]`` model output array aligned to
    ``symbols``.  ``out`` may be a numpy array or any nested sequence."""
    rows = [list(r) for r in out]
    if len(rows) != len(symbols):
        raise ValueError(f"expected {len(symbols)} output rows, got {len(rows)}")
    decisions = [
        format_decision(
            s, rows[i], atr14[i], close[i],
            model_id=model_id, model_hash=model_hash,
            feature_schema_hash=feature_schema_hash,
            ev_threshold=ev_threshold, min_prob=min_prob,
        )
        for i, s in enumerate(symbols)
    ]
    for dec in decisions:
        if set(dec) != set(_DECISION_KEYS):
            raise ValueError(f"decision schema mismatch: {sorted(dec)}")
    return decisions


@dataclass
class LoadedArtifact:
    manifest: dict
    config: E2EConfig
    model: Any          # torch.nn.Module (lazily imported)
    device: str


def _meta(manifest: dict, config: E2EConfig | None = None) -> dict:
    model_id = manifest.get("model_id") or (
        f"{config.arch}-h{config.hidden}x{config.layers}" if config is not None else ""
    )
    model_hash = manifest.get("model_hash") or ""
    feature_schema_hash = manifest.get("feature_schema_hash") or (
        config.feature_schema if config is not None else ""
    )
    return {
        "model_id": model_id,
        "model_hash": model_hash,
        "feature_schema_hash": feature_schema_hash,
    }


def load_artifact(artifact_dir: str | Path, *, device: str = "cpu") -> LoadedArtifact:
    """Verify the artifact and load the model.

    * The model weights are always sha256-checked against ``manifest.model_hash``
      (and every other artifact listed in the manifest) BEFORE torch is imported.
    * When the manifest carries a ``manifest_hash``, the full registry
      verification is also run.
    * PyTorch is imported lazily here (fail closed if unavailable).
    """
    adir = Path(artifact_dir)
    mpath = adir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"{adir}: missing manifest.json")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    model_path = adir / "model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"{adir}: missing model.pt")

    model_hash = manifest.get("model_hash")
    if not model_hash:
        raise ValueError(f"{adir}: manifest lacks model_hash; refusing unverifiable model")
    actual = sha256_file(model_path)
    if actual != model_hash:
        raise IntegrityError(f"{adir}: model.pt sha256 does not match manifest.model_hash")

    # Every artifact listed in the manifest must match its recorded hash/size.
    for name, meta in (manifest.get("artifacts") or {}).items():
        rel = meta.get("path", name)
        p = adir / rel
        if not p.is_file():
            raise IntegrityError(f"{adir}: artifact {name!r} missing")
        if sha256_file(p) != meta.get("sha256"):
            raise IntegrityError(f"{adir}: artifact {name!r} sha256 mismatch")
        if p.stat().st_size != meta.get("bytes"):
            raise IntegrityError(f"{adir}: artifact {name!r} byte count mismatch")
        if name == "model.pt" and meta.get("sha256") != model_hash:
            raise IntegrityError(f"{adir}: model_hash disagrees with artifacts['model.pt']")

    # When the manifest is a registry manifest, run the full registry check.
    if manifest.get("manifest_hash"):
        Registry(adir.parent).verify(adir.name)

    cfg_path = adir / "config.json"
    config = E2EConfig.load(cfg_path) if cfg_path.is_file() else E2EConfig()

    # Verification passed: only now do we need torch.
    import torch  # noqa: F401  (lazy; raises a clear error if torch is absent)

    try:
        from . import models as models_mod
    except ImportError:  # pragma: no cover - only when run outside the package
        from ml import models as models_mod

    # Prefer the safe unpickler; the artifact hash was already verified above.
    try:
        state = torch.load(str(model_path), map_location=device, weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only kwarg
        state = torch.load(str(model_path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
        feature_dim = state.get("feature_dim")
    else:
        state_dict = state
        feature_dim = None
    model = models_mod.build_model(config, feature_dim=feature_dim)
    model.load_state_dict(state_dict)
    model.eval()
    return LoadedArtifact(manifest=manifest, config=config, model=model, device=device)


def predict_latest(
    loaded: LoadedArtifact,
    panel: Any,
    symbols: Sequence[str] | None = None,
) -> list[dict]:
    """Run the model on the latest valid bar of each symbol and emit decisions."""
    import numpy as np

    try:
        from . import models as models_mod
    except ImportError:  # pragma: no cover
        from ml import models as models_mod

    syms = list(panel.symbols if symbols is None else symbols)
    missing = [s for s in syms if s not in panel.symbols]
    if missing:
        raise ValueError(f"symbols not in panel: {missing}")

    valid_idx = np.flatnonzero(np.asarray(panel.valid))
    if len(valid_idx) == 0:
        raise ValueError("panel has no valid (warmed-up) bars")
    t = int(valid_idx[-1])

    s_idx = [panel.symbols.index(s) for s in syms]
    # predict_windows takes [N, 2] pairs of (bar_i, symbol_idx) -> [N, 4].
    indices = np.array([[t, i] for i in s_idx], dtype=np.int64)
    out = np.asarray(models_mod.predict_windows(
        loaded.model, panel, indices, loaded.config.context_len,
        device=loaded.device,
    ))
    if out.shape != (len(syms), 4):
        raise ValueError(f"unexpected model output shape {out.shape}, expected {(len(syms), 4)}")

    atr14 = [float(np.asarray(panel.atr14)[t, i]) for i in s_idx]
    close = [float(np.asarray(panel.close)[t, i]) for i in s_idx]

    decisions = decisions_from_outputs(
        syms, out, atr14, close,
        ev_threshold=loaded.config.ev_threshold,
        min_prob=loaded.config.min_prob,
        **_meta(loaded.manifest, loaded.config),
    )
    risk_guard(decisions)
    return decisions


def _load_panel(data_root: str | None, funding_root: str | None, symbols: Sequence[str] | None) -> Any:
    """Lazily import and call ``ml.features.load_panel``."""
    try:
        from . import features as features_mod
    except ImportError:  # pragma: no cover
        from ml import features as features_mod
    return features_mod.load_panel(data_root=data_root, funding_root=funding_root, symbols=symbols)


def _cli() -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m ml.infer", description=__doc__)
    ap.add_argument("--artifact", required=True, help="artifact directory (manifest.json + model.pt)")
    ap.add_argument("--out", required=True, help="output decisions JSONL path")
    ap.add_argument("--symbols", nargs="*", default=None, help="symbols to decide (default: panel symbols)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--funding-root", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--demo-only", action="store_true", help="assert demo mode (never live)")
    ap.add_argument("--live", action="store_true", help="request live-labeled run (still no orders)")
    args = ap.parse_args()

    if args.live and args.demo_only:
        ap.error("--demo-only conflicts with --live")

    check_demo_mode(live=args.live)

    loaded = load_artifact(args.artifact, device=args.device)
    panel = _load_panel(args.data_root, args.funding_root, args.symbols)
    decisions = predict_latest(loaded, panel, args.symbols)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(json.dumps({
        "decisions": len(decisions),
        "signals": sum(1 for d in decisions if d["action"] in ("LONG", "SHORT")),
        "out": str(out),
        "demo_only": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
