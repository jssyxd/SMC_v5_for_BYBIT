"""E2E promotion gates (``e2e_gates_v1``).

Faithful replication of ``autoresearch/stage_training.py::_gates`` so that a
candidate policy is judged by exactly the same 9 checks as the clean-v1
baseline, with the same output shape::

    {
        "checks": {...9 bool checks...},
        "pass": bool,
        "per_stage_oos_ev": {stage_name: net_expectancy},
        "oos_month_clusters": int,
        "oos_block5d_clusters": int,
        "funding_coverage": {...},
    }

The checks are pure functions over round rows and importable without torch.

Gates (frozen, matching clean-v1 ``stage_training``):

* ``oos_min_trades``             -- OOS trade count >= 40
* ``oos_ev_lcb_block5d_gt_0``    -- 5-day-block bootstrap EV LCB > 0
* ``oos_pf_gt_1_2``              -- profit factor > 1.2
* ``oos_maxdd_le_20pct``         -- max drawdown <= 20%
* ``oos_sharpe_gt_0``            -- Sharpe > 0
* ``all_stages_oos_ev_gt_0``     -- every stage's OOS net EV > 0
* ``oos_month_clusters_ge_6``    -- >= 6 distinct entry months
* ``oos_ev_lcb_month_gt_0``      -- monthly-cluster bootstrap EV LCB > 0
* ``funding_costs_valid``        -- funding coverage status == "OK"
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, Sequence

# --- repo bootstrap: clean-v1 helpers live at the repo root, not inside ml/ ---
_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("BYBIT_LAB_ROOT", str(_ROOT / "bybit_lab"))
for _p in (str(_ROOT), str(_ROOT / "bybit_lab"), str(_ROOT / "autoresearch")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autoresearch.bench_recent import (  # noqa: E402
    bootstrap_ev_lcb,
    summarize,
)
from autoresearch.realism import (  # noqa: E402
    count_block5d_clusters,
    count_month_clusters,
    verify_funding_coverage,
)
from autoresearch.windows import STAGE_WEIGHTS  # noqa: E402

__all__ = [
    "MIN_OOS_TRADES",
    "PF_GATE",
    "MAX_DD_GATE_PCT",
    "SHARPE_GATE",
    "MIN_MONTH_CLUSTERS",
    "DEFAULT_STAGE_NAMES",
    "pool_rows",
    "gate_checks",
    "verify_funding_coverage",
    "count_month_clusters",
    "count_block5d_clusters",
    "bootstrap_ev_lcb",
    "summarize",
]

# Frozen gate thresholds (same values as clean-v1 stage_training.py).
MIN_OOS_TRADES = 40
PF_GATE = 1.2
MAX_DD_GATE_PCT = 20.0
SHARPE_GATE = 0.0
MIN_MONTH_CLUSTERS = 6

# Clean-v1 stage names, chronological.  E2E funded windows (W_4/W_3/W_2/W_1)
# override these via ``gate_checks(stage_names=...)``.
DEFAULT_STAGE_NAMES: tuple[str, ...] = tuple(name for name, _w in STAGE_WEIGHTS)


def pool_rows(
    rows: Iterable[dict],
    stage: str | None = None,
    split: str | None = None,
    exclude_holdout: bool = True,
) -> list[dict]:
    """Filter round rows by ``slice`` (stage) / ``split``; drop holdout by default.

    Mirrors ``stage_training._pool``: the row field carrying the stage name is
    ``slice`` (written by ``bench_recent.augment_rounds``), not ``stage``.
    """
    out: list[dict] = []
    for r in rows:
        if exclude_holdout and r.get("slice") == "HOLDOUT":
            continue
        if stage is not None and r.get("slice") != stage:
            continue
        if split is not None and r.get("split") != split:
            continue
        out.append(r)
    return out


def gate_checks(
    stage_rows: list[dict],
    oos_rows: list[dict],
    funding_coverage: dict | None = None,
    stage_names: Sequence[str] | None = None,
) -> dict:
    """Run the 9 frozen E2E gates.

    ``stage_rows`` is the pooled IS+OOS round list (each row carries ``slice``
    and ``split``); ``oos_rows`` is its OOS subset.  ``funding_coverage`` is the
    output of ``realism.verify_funding_coverage(oos_rows, funding)``; when
    omitted the gate defaults to ``OK`` (matching ``stage_training._gates``).

    ``stage_names`` overrides which stage keys populate ``per_stage_oos_ev``.
    Defaults to the clean-v1 weighted-window names for parity.
    """
    oos_m = summarize(oos_rows)
    names = tuple(stage_names) if stage_names is not None else DEFAULT_STAGE_NAMES

    per_stage_oos_ev: dict[str, float] = {}
    for name in names:
        r = pool_rows(stage_rows, stage=name, split="OOS")
        per_stage_oos_ev[name] = summarize(r)["net_expectancy"]

    month_clusters = count_month_clusters(oos_rows)
    block5d_clusters = count_block5d_clusters(oos_rows)

    if funding_coverage is None:
        funding_coverage = {
            "trades_total": len(oos_rows),
            "trades_incomplete": 0,
            "status": "OK",
        }

    checks = {
        "oos_min_trades": int(oos_m["trades"]) >= MIN_OOS_TRADES,
        "oos_ev_lcb_block5d_gt_0": bootstrap_ev_lcb(oos_rows, "block5d") > 0.0,
        "oos_pf_gt_1_2": float(oos_m["profit_factor"]) > PF_GATE,
        "oos_maxdd_le_20pct": float(oos_m["max_drawdown_pct"]) <= MAX_DD_GATE_PCT,
        "oos_sharpe_gt_0": float(oos_m["sharpe"]) > SHARPE_GATE,
        "all_stages_oos_ev_gt_0": all(float(v) > 0.0 for v in per_stage_oos_ev.values()),
        "oos_month_clusters_ge_6": month_clusters >= MIN_MONTH_CLUSTERS,
        "oos_ev_lcb_month_gt_0": bootstrap_ev_lcb(oos_rows, "month") > 0.0,
        "funding_costs_valid": funding_coverage["status"] == "OK",
    }

    return {
        "checks": checks,
        "pass": bool(all(checks.values())),
        "per_stage_oos_ev": per_stage_oos_ev,
        "oos_month_clusters": month_clusters,
        "oos_block5d_clusters": block5d_clusters,
        "funding_coverage": funding_coverage,
    }
