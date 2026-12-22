"""Rolling 15m OHLCV incremental streaming store and causal feature state.

Writes only to caller-supplied roots (tests use a temp dir; never the source lake).

Streaming training contract (pseudocode)
----------------------------------------
INFERENCE (decoupled, runs on every closed 15m bar):
    now_ms = bar.open_time + 15m
    row = feature_stream.ingest_bar(bar, now_ms)   # rejects unclosed, dedupes open_time
    if row is None: continue                       # duplicate / out-of-order reinsert
    p_up = frozen_model.predict(row.features)      # frozen scaler + estimator
    place_order_if_confidence(p_up, tau_frozen)

LABEL BUFFER (only matured labels enter the training buffer):
    for decision bar j:
        decision_close_ms = bar_j.open_time + 15m
        label_close_ms = decision_close_ms + H * 15m   # close_ms[j+H]
        schedule_label(decision_bar=j, label_close_ms, target)
    on each tick at t:
        for each pending label:
            if label_close_ms <= t:
                ingest_label(sample, now_ms=t)         # raises if label_close_ms > t
                training_buffer.append(sample)

REFIT (cadence loop, never blocks inference):
    every REFIT_CADENCE_BARS closed bars:
        new_scaler, new_model = fit(training_buffer, frozen_feature_spec)
        swap atomically; inference continues with previous frozen model until swap
    training never reads a sample whose label_close_ms > fit_time, and never
    fits on future OOS observations.
"""
from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from smc import specs
from smc.incremental import IncrementalSMC

BAR_MS = specs.BAR_MS
TF = "15m"
BAR_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "quote_volume"]


class BarValidationError(ValueError):
    """Base class for bar validation failures."""


class UnclosedBarError(BarValidationError):
    """Raised when a bar's close time is after `now_ms` (or bar is marked open)."""


class InvalidBarError(BarValidationError):
    """Raised when a bar violates schema / grid alignment / OHLC invariants."""


class UnmaturedLabelError(ValueError):
    """Raised when a label whose outcome bar has not closed is ingested."""


def _as_float(bar: dict, key: str, default: float | None = None) -> float:
    if key not in bar or bar[key] is None:
        if default is not None:
            return float(default)
        raise InvalidBarError(f"missing required field: {key}")
    val = float(bar[key])
    if not np.isfinite(val):
        raise InvalidBarError(f"non-finite {key}")
    return val


def validate_closed_bar(bar: dict, now_ms: int | None = None) -> dict:
    """Validate and normalize one closed 15m bar; reject unclosed bars."""
    if "open_time" not in bar:
        raise InvalidBarError("missing open_time (ms epoch UTC)")
    ot = int(bar["open_time"])
    if ot % BAR_MS != 0:
        raise InvalidBarError(f"open_time {ot} not aligned to 15m grid")

    if bar.get("closed") is False or bar.get("is_closed") is False:
        raise UnclosedBarError(f"bar at open_time={ot} explicitly marked unclosed")
    close_ms = ot + BAR_MS
    if now_ms is not None:
        if close_ms > int(now_ms):
            raise UnclosedBarError(
                f"bar open_time={ot} closes at {close_ms} > now_ms={int(now_ms)}")
    elif bar.get("closed") is not True and bar.get("is_closed") is not True:
        raise UnclosedBarError("now_ms required to prove the bar is closed")

    o = _as_float(bar, "open")
    h = _as_float(bar, "high")
    l = _as_float(bar, "low")
    c = _as_float(bar, "close")
    v = _as_float(bar, "volume")
    qv = _as_float(bar, "quote_volume", default=0.0)
    if min(o, h, l, c) <= 0:
        raise InvalidBarError(f"non-positive price at open_time={ot}")
    if h < max(o, c) or l > min(o, c) or h < l:
        raise InvalidBarError(f"OHLC envelope violation at open_time={ot}")
    if v < 0 or qv < 0:
        raise InvalidBarError(f"negative volume at open_time={ot}")
    return {
        "open_time": ot, "open": o, "high": h, "low": l, "close": c,
        "volume": v, "quote_volume": qv,
    }


def _partition_key(open_time_ms: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(open_time_ms / 1000.0, tz=timezone.utc)
    return dt.year, dt.month


def find_missing_bars(open_times_ms: Iterable[int], start_ms: int | None = None,
                      end_ms: int | None = None) -> list[dict]:
    """Find runs of missing 15m grid bars between start/min and end/max."""
    ts = np.unique(np.asarray(list(open_times_ms), dtype=np.int64))
    if len(ts) == 0:
        if start_ms is None or end_ms is None or end_ms < start_ms:
            return []
        expected = np.arange(start_ms, end_ms + BAR_MS, BAR_MS, dtype=np.int64)
        return [{"gap_start_ms": int(expected[0]), "gap_end_ms": int(expected[-1]),
                 "missing_bars": int(len(expected))}] if len(expected) else []
    first = int(start_ms) if start_ms is not None else int(ts[0])
    last = int(end_ms) if end_ms is not None else int(ts[-1])
    if last < first:
        return []
    present = set(int(x) for x in ts)
    expected = np.arange(first, last + BAR_MS, BAR_MS, dtype=np.int64)
    missing = [int(x) for x in expected if int(x) not in present]
    if not missing:
        return []
    gaps: list[dict] = []
    run_start = prev = missing[0]
    count = 1
    for m in missing[1:]:
        if m == prev + BAR_MS:
            count += 1
            prev = m
        else:
            gaps.append({"gap_start_ms": int(run_start), "gap_end_ms": int(prev),
                         "missing_bars": int(count)})
            run_start = prev = m
            count = 1
    gaps.append({"gap_start_ms": int(run_start), "gap_end_ms": int(prev),
                 "missing_bars": int(count)})
    return gaps


class BarStore:
    """Partitioned parquet store of closed 15m bars keyed by `open_time`."""

    def __init__(self, root: str | Path, symbol: str, tf: str = TF):
        self.root = Path(root)
        self.symbol = symbol
        self.tf = tf
        self.symbol_root = self.root / "bars" / f"symbol={symbol}" / f"tf={tf}"
        self.gap_log_path = self.root / "gaps" / f"symbol={symbol}_tf={tf}.jsonl"

    def _part_path(self, year: int, month: int) -> Path:
        return self.symbol_root / f"year={year}" / f"month={month:02d}" / "part-000.parquet"

    def _read_part(self, year: int, month: int) -> pd.DataFrame:
        p = self._part_path(year, month)
        if not p.exists():
            return pd.DataFrame(columns=BAR_COLUMNS)
        df = pd.read_parquet(p)
        return df[BAR_COLUMNS].sort_values("open_time").reset_index(drop=True)

    def read(self) -> pd.DataFrame:
        """Read the full store sorted by open_time."""
        if not self.symbol_root.exists():
            return pd.DataFrame(columns=BAR_COLUMNS)
        parts = []
        for p in sorted(self.symbol_root.glob("year=*/month=*/part-000.parquet")):
            parts.append(pd.read_parquet(p))
        if not parts:
            return pd.DataFrame(columns=BAR_COLUMNS)
        df = pd.concat(parts, ignore_index=True)
        df = df[BAR_COLUMNS].drop_duplicates(subset=["open_time"], keep="last")
        return df.sort_values("open_time").reset_index(drop=True)

    def detect_gaps(self, start_ms: int | None = None, end_ms: int | None = None) -> list[dict]:
        df = self.read()
        if df.empty:
            return find_missing_bars([], start_ms, end_ms)
        return find_missing_bars(df["open_time"].to_numpy(dtype=np.int64), start_ms, end_ms)

    def _log_gaps(self, gaps: list[dict], detected_at_ms: int | None) -> int:
        if not gaps:
            return 0
        existing = set()
        if self.gap_log_path.exists():
            for line in self.gap_log_path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                existing.add((int(rec.get("gap_start_ms")), int(rec.get("gap_end_ms"))))
        new_rows = []
        for g in gaps:
            key = (int(g["gap_start_ms"]), int(g["gap_end_ms"]))
            if key in existing:
                continue
            existing.add(key)
            new_rows.append({
                "symbol": self.symbol, "tf": self.tf,
                "detected_at_ms": None if detected_at_ms is None else int(detected_at_ms),
                "gap_start_ms": key[0], "gap_end_ms": key[1],
                "missing_bars": int(g["missing_bars"]),
            })
        if not new_rows:
            return 0
        self.gap_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.gap_log_path.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        return len(new_rows)

    def read_gap_log(self) -> list[dict]:
        if not self.gap_log_path.exists():
            return []
        return [json.loads(line) for line in self.gap_log_path.read_text().splitlines()
                if line.strip()]

    def upsert(self, bars: Iterable[dict] | pd.DataFrame, now_ms: int | None = None,
               log_gaps: bool = True) -> dict:
        """Append/upsert closed bars; idempotent by open_time (last write wins)."""
        if isinstance(bars, pd.DataFrame):
            records = bars.to_dict("records")
        else:
            records = list(bars)
        stats = {"received": len(records), "inserted": 0, "updated": 0,
                 "unchanged": 0, "stored_total": 0, "gaps_logged": 0}
        if not records:
            stats["stored_total"] = len(self.read())
            return stats

        validated = [validate_closed_bar(r, now_ms) for r in records]
        groups: dict[tuple[int, int], list[dict]] = {}
        for rec in validated:
            groups.setdefault(_partition_key(rec["open_time"]), []).append(rec)

        for (year, month), rows in groups.items():
            existing = self._read_part(year, month)
            ex_by_key = {int(r["open_time"]): r for r in existing.to_dict("records")}
            by_key = {int(r["open_time"]): r for r in rows}
            part_inserted = part_updated = part_unchanged = 0
            for k, r in by_key.items():
                if k not in ex_by_key:
                    part_inserted += 1
                else:
                    old = ex_by_key[k]
                    same = all(
                        (old[c] == r[c]) if c == "open_time"
                        else bool(np.isclose(float(old[c]), float(r[c]), rtol=0, atol=1e-12))
                        for c in BAR_COLUMNS
                    )
                    if same:
                        part_unchanged += 1
                    else:
                        part_updated += 1
            stats["inserted"] += part_inserted
            stats["updated"] += part_updated
            stats["unchanged"] += part_unchanged
            if part_inserted == 0 and part_updated == 0 and not existing.empty:
                continue
            incoming = pd.DataFrame(list(by_key.values()), columns=BAR_COLUMNS)
            combined = (incoming.copy() if existing.empty
                        else pd.concat([existing, incoming], ignore_index=True))
            combined = combined.drop_duplicates(subset=["open_time"], keep="last")
            combined = combined.sort_values("open_time").reset_index(drop=True)
            part = self._part_path(year, month)
            part.parent.mkdir(parents=True, exist_ok=True)
            tmp = part.parent / f".part-000.{os.getpid()}.tmp"
            combined.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, part)

        full = self.read()
        stats["stored_total"] = int(len(full))
        if log_gaps and not full.empty:
            gaps = self.detect_gaps()
            stats["gaps_logged"] = self._log_gaps(
                gaps, now_ms if now_ms is not None else None)
        return stats


class FeatureStream:
    """Incremental causal feature state over closed 15m bars (ring buffer)."""

    FEATURE_KEYS = (
        "score_long", "score_short", "u", "C", "b_bull", "b_bear",
        "atr14", "atr50", "atr_ratio", "ema20", "ema50", "ema96",
        "vol_ratio", "clv",
    )

    def __init__(self, symbol: str, max_buffer: int = 512, label_h: int = 4):
        self.symbol = symbol
        self.label_h = int(label_h)
        self.smc = IncrementalSMC()
        self.ring: deque[dict] = deque(maxlen=max_buffer)
        self.last_open_time: int | None = None
        self.gaps: list[dict] = []
        self.pending_labels: deque[dict] = deque()
        self.label_buffer: list[dict] = []

    @staticmethod
    def _to_feature_row(out: dict, open_time: int, symbol: str) -> dict:
        return {
            "symbol": symbol,
            "open_time": int(open_time),
            "close_ms": int(open_time + BAR_MS),
            "open": out["open"], "high": out["high"], "low": out["low"],
            "close": out["close"], "volume": out["volume"],
            "atr14": out["atr"], "atr50": out["atr_slow"], "atr_ratio": out["atr_ratio"],
            "ema20": out["ema_fast"], "ema50": out["ema_slow"], "ema96": out["ema_trend"],
            "vol_ratio": out["vol_ratio"], "clv": out["clv"],
            "score_long": out["score_long"], "score_short": out["score_short"],
            "u": out["u"], "b_bull": out["b_bull"], "b_bear": out["b_bear"],
            "C": out["C"],
            "bars_seen": int(out.get("bars_seen", 0)),
        }

    @property
    def latest(self) -> dict | None:
        return self.ring[-1] if self.ring else None

    @property
    def ready(self) -> bool:
        return self.smc.ready

    def ingest_bar(self, bar: dict, now_ms: int) -> dict | None:
        """Ingest one closed bar; duplicates/out-of-order bars return None."""
        b = validate_closed_bar(bar, now_ms)
        ot = int(b["open_time"])
        if self.last_open_time is not None and ot <= self.last_open_time:
            return None
        if self.last_open_time is not None and ot != self.last_open_time + BAR_MS:
            self.gaps.append({
                "prev_open_time": int(self.last_open_time), "open_time": ot,
                "missing_bars": int((ot - self.last_open_time) // BAR_MS - 1),
            })
        self.smc.update(b["open"], b["high"], b["low"], b["close"], b["volume"])
        out = self.smc.compute()
        out["bars_seen"] = self.smc.bars_seen
        row = self._to_feature_row(out, ot, self.symbol)
        self.ring.append(row)
        self.last_open_time = ot
        return row

    # ---- label maturity contract ----
    def label_close_ms(self, open_time_ms: int) -> int:
        """close_ms[j+H] for the decision bar j with open_time_ms."""
        return int(open_time_ms + BAR_MS + self.label_h * BAR_MS)

    def schedule_label(self, open_time_ms: int, target: Any,
                       feature_snapshot: dict | None = None) -> dict:
        sample = {
            "open_time": int(open_time_ms),
            "close_ms": int(open_time_ms + BAR_MS),
            "label_close_ms": self.label_close_ms(open_time_ms),
            "target": target,
            "features": feature_snapshot,
        }
        self.pending_labels.append(sample)
        return sample

    def ingest_label(self, sample: dict, now_ms: int) -> dict:
        """Insert a label into the training buffer only if it is matured."""
        lc = int(sample["label_close_ms"])
        if lc > int(now_ms):
            lead_bars = (lc - int(now_ms)) / BAR_MS
            raise UnmaturedLabelError(
                f"label close_ms={lc} > now_ms={int(now_ms)} (lead {lead_bars:.2f} bars)")
        self.label_buffer.append(sample)
        return sample

    def drain_matured_labels(self, now_ms: int) -> list[dict]:
        matured, remaining = [], deque()
        for sample in self.pending_labels:
            if int(sample["label_close_ms"]) <= int(now_ms):
                self.ingest_label(sample, now_ms)
                matured.append(sample)
            else:
                remaining.append(sample)
        self.pending_labels = remaining
        return matured
