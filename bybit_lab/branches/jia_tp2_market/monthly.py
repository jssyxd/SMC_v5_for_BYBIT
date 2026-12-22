"""Local strict-causal monthly block generation (self-contained mirror).

Verbatim mirror of `smc.rolling.MonthlyBlock` + `generate_monthly_blocks` (captain's
uncommitted shared update). Kept in the branch so it does not depend on the shared
`smc/rolling.py` working-tree state and so the branch touches no shared `smc/` file.

Monthly slice: IS = H1 of month (days 1-15), OOS = H2 (days 16-end); retrain every month.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone


def _ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1)


def _add_month(year: int, month: int, n: int = 1) -> tuple[int, int]:
    m = month - 1 + n
    return year + m // 12, m % 12 + 1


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
    out: list[MonthlyBlock] = []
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
