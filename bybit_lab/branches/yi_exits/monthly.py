"""Local mirror of smc.rolling.generate_monthly_blocks (strict-causal monthly slices).

The captain added `MonthlyBlock` + `generate_monthly_blocks` to the shared
`smc/rolling.py` (fixing a lookahead in the 2-month pair protocol), but that change is
uncommitted in the main checkout and this worktree's `smc/` is stale at branch time. To
honour "do not edit shared smc/", this module mirrors the exact slice math locally.

Monthly slice: IS = H1 of month (days 1-15), OOS = H2 (days 16-end); retrain every month.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from smc.rolling import _add_month, _month_start, _ms


@dataclass
class MonthlyBlock:
    index: int
    year: int
    month: int
    is_windows: list
    oos_windows: list

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = f"{self.year}-{self.month:02d}"
        d["is_start_utc"] = [datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat() for a, _ in self.is_windows]
        d["is_end_utc"] = [datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat() for _, b in self.is_windows]
        d["oos_start_utc"] = [datetime.fromtimestamp(a / 1000, tz=timezone.utc).isoformat() for a, _ in self.oos_windows]
        d["oos_end_utc"] = [datetime.fromtimestamp(b / 1000, tz=timezone.utc).isoformat() for _, b in self.oos_windows]
        return d


def generate_monthly_blocks(start_year: int = 2022, start_month: int = 1,
                            end_year: int = 2026, end_month: int = 10) -> list[MonthlyBlock]:
    out = []
    y, m = start_year, start_month
    idx = 0
    while True:
        if (y > end_year) or (y == end_year and m > end_month):
            break
        m_start = _month_start(y, m)
        mid = datetime(y, m, 16)
        y2, m2 = _add_month(y, m, 1)
        m_end = _month_start(y2, m2)
        out.append(MonthlyBlock(idx, y, m, [(_ms(m_start), _ms(mid))], [(_ms(mid), _ms(m_end))]))
        idx += 1
        y, m = y2, m2
    return out
