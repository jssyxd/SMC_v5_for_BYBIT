#!/usr/bin/env python3
"""Independent precheck verifier for the pre-October slices_r2 audit.

Protocol (hard-coded from the audit brief; UTC, half-open [start, end)):
  R1: IS [2026-08-20, 2026-09-05), OOS [2026-09-05, 2026-09-20)
  R2: IS [2026-09-20, 2026-10-05), OOS [2026-10-05, 2026-10-20)
  At T = OOS start, relative training windows:
    W_m1 [T-1m, T) w=1.0
    W_m2 [T-3m, T-1m) w=0.5
    W_1y [T-13m, T-3m) w=0.1
  H=4, BAR_MS=900000, purge_bars=4:
    label_cutoff_ms = T - max(0, purge_bars-H)*BAR_MS
    eligible iff feature close_ms in window,
                outcome_close_ms < label_cutoff_ms,
                close_ms < T - H*BAR_MS

This script does not import the slice runner or its protocol module.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from smc import causality as C  # noqa: E402
from smc import data as D  # noqa: E402
from smc import specs  # noqa: E402

SHARED = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework")
OUT_DIR = SHARED / "slices_r2_audit"
SYMBOLS = list(specs.SYMBOLS)
H = 4
BAR_MS = 900_000
PURGE_PRIMARY = 4
PURGE_LONG = 300
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def iso_ms(ts: str) -> int:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return int((dt - EPOCH).total_seconds() * 1000)


def ms_iso(ms: int) -> str:
    dt = EPOCH + timedelta(milliseconds=int(ms))
    return dt.isoformat().replace("+00:00", "Z")


def shift_months(dt: datetime, months: int) -> datetime:
    dt = dt.astimezone(timezone.utc)
    total = dt.year * 12 + (dt.month - 1) + months
    y, m0 = divmod(total, 12)
    return datetime(y, m0 + 1, dt.day, dt.hour, dt.minute, dt.second, tzinfo=timezone.utc)


def sanitize(o):
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ---------------------------------------------------------------------------
# Exact UTC protocol definitions
# ---------------------------------------------------------------------------
SLICE_DEFS = {
    "R1": {
        "is": ("2026-08-20T00:00:00Z", "2026-09-05T00:00:00Z"),
        "oos": ("2026-09-05T00:00:00Z", "2026-09-20T00:00:00Z"),
    },
    "R2": {
        "is": ("2026-09-20T00:00:00Z", "2026-10-05T00:00:00Z"),
        "oos": ("2026-10-05T00:00:00Z", "2026-10-20T00:00:00Z"),
    },
}
SLICES = {
    k: {part: (iso_ms(a), iso_ms(b)) for part, (a, b) in v.items()}
    for k, v in SLICE_DEFS.items()
}

# Relative windows derived independently from T = OOS start.
WINDOW_SPECS = {
    "W_m1": (-1, 0),
    "W_m2": (-3, -1),
    "W_1y": (-13, -3),
}
WINDOWS = {}
for sname, sl in SLICES.items():
    T_dt = datetime.fromisoformat(SLICE_DEFS[sname]["oos"][0].replace("Z", "+00:00"))
    WINDOWS[sname] = []
    for wname, (m0, m1) in WINDOW_SPECS.items():
        a = int((shift_months(T_dt, m0) - EPOCH).total_seconds() * 1000)
        b = int((shift_months(T_dt, m1) - EPOCH).total_seconds() * 1000)
        WINDOWS[sname].append((wname, a, b))

WEIGHTS = {
    "recency": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
    "uniform": {"W_m1": 1.0, "W_m2": 1.0, "W_1y": 1.0},
    "steep": {"W_m1": 1.0, "W_m2": 0.25, "W_1y": 0.05},
    "purge300": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
    "leaky_diagnostic": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
}


def compute_cutoff(T: int, purge_bars: int, horizon: int = H, bar_ms: int = BAR_MS) -> int:
    return int(T) - max(0, int(purge_bars) - int(horizon)) * int(bar_ms)


def half_open_contains(x: int, a: int, b: int) -> bool:
    return a <= x < b


def protocol_payload() -> dict:
    return {
        "H": H,
        "BAR_MS": BAR_MS,
        "purge_bars_primary": PURGE_PRIMARY,
        "symbols": SYMBOLS,
        "slices": {
            k: {
                part: {
                    "start_ms": a, "end_ms": b,
                    "start_utc": ms_iso(a), "end_utc": ms_iso(b),
                    "days": (b - a) / 86_400_000,
                    "bars": (b - a) // BAR_MS,
                }
                for part, (a, b) in v.items()
            } for k, v in SLICES.items()
        },
        "windows": {
            k: [
                {"name": n, "start_ms": a, "end_ms": b,
                 "start_utc": ms_iso(a), "end_utc": ms_iso(b),
                 "days": (b - a) / 86_400_000, "bars": (b - a) // BAR_MS}
                for n, a, b in v
            ] for k, v in WINDOWS.items()
        },
        "weights": WEIGHTS,
        "label_cutoff_ms": {
            k: {
                "primary_purge4": compute_cutoff(v["oos"][0], PURGE_PRIMARY),
                "purge300": compute_cutoff(v["oos"][0], PURGE_LONG),
                "decision_bar_cap_ms": v["oos"][0] - H * BAR_MS,
            } for k, v in SLICES.items()
        },
        "cutoff_rule": "T - max(0, purge_bars-H)*BAR_MS; outcome_close_ms < cutoff; close_ms < T-H*BAR_MS",
    }


def check_protocol_boundaries() -> dict:
    checks = {}
    details = {}
    for sname, sl in SLICES.items():
        is_a, is_b = sl["is"]
        oos_a, oos_b = sl["oos"]
        T = oos_a
        is_days = (is_b - is_a) / 86_400_000
        oos_days = (oos_b - oos_a) / 86_400_000
        frac = is_days / (is_days + oos_days)
        details[sname] = {
            "is_days": is_days, "oos_days": oos_days, "is_fraction": frac,
            "T_ms": T, "T_utc": ms_iso(T),
        }
        checks[f"{sname}_is_end_equals_oos_start"] = is_b == oos_a
        checks[f"{sname}_is_before_oos"] = is_a < is_b
        checks[f"{sname}_oos_positive"] = oos_a < oos_b
        checks[f"{sname}_split_50_50_within_one_day"] = abs(is_days - oos_days) <= 1.0
        # Grid alignment: all slice boundaries on UTC 15m grid.
        checks[f"{sname}_boundaries_grid_aligned"] = all(
            (x % BAR_MS == 0) for x in (is_a, is_b, oos_a, oos_b))
    # No overlap between R1 and R2.
    checks["r1_before_r2"] = SLICES["R1"]["oos"][1] <= SLICES["R2"]["is"][0]
    checks["r1_r2_no_overlap"] = SLICES["R1"]["oos"][1] <= SLICES["R2"]["is"][0]
    checks["r1_r2_touch_or_gap"] = True
    details["r1_oos_end_utc"] = ms_iso(SLICES["R1"]["oos"][1])
    details["r2_is_start_utc"] = ms_iso(SLICES["R2"]["is"][0])
    details["gap_days_between_r1_r2"] = (
        SLICES["R2"]["is"][0] - SLICES["R1"]["oos"][1]) / 86_400_000

    # Relative window checks per slice.
    for sname, wins in WINDOWS.items():
        T = SLICES[sname]["oos"][0]
        wd = {n: (a, b) for n, a, b in wins}
        checks[f"{sname}_windows_three"] = len(wins) == 3
        checks[f"{sname}_window_m1_ends_at_T"] = wd["W_m1"][1] == T
        checks[f"{sname}_windows_touch_disjoint"] = (
            wd["W_1y"][1] == wd["W_m2"][0] and wd["W_m2"][1] == wd["W_m1"][0])
        checks[f"{sname}_windows_before_T"] = all(b <= T for a, b in wd.values())
        checks[f"{sname}_windows_grid_aligned"] = all(
            (x % BAR_MS == 0) for a, b in wd.values() for x in (a, b))
        checks[f"{sname}_window_starts_before_data_start"] = all(
            a >= iso_ms("2021-12-21T00:00:00Z") for a, b in wd.values())
        details[f"{sname}_windows"] = {
            n: {"start_ms": a, "end_ms": b, "start_utc": ms_iso(a),
                "end_utc": ms_iso(b), "bars": (b - a) // BAR_MS}
            for n, (a, b) in wd.items()
        }

    # Cutoff formula and strictness checks (independent).
    for sname, sl in SLICES.items():
        T = sl["oos"][0]
        c4 = compute_cutoff(T, 4)
        c300 = compute_cutoff(T, 300)
        cap = T - H * BAR_MS
        checks[f"{sname}_purge4_cutoff_equals_T"] = c4 == T
        checks[f"{sname}_purge300_cutoff_formula"] = c300 == T - 296 * BAR_MS
        checks[f"{sname}_decision_cap_formula"] = cap == T - 4 * BAR_MS
        details[f"{sname}_cutoffs"] = {
            "label_cutoff_purge4_ms": c4,
            "label_cutoff_purge300_ms": c300,
            "decision_bar_cap_ms": cap,
            "last_feature_close_ms_strict": cap - BAR_MS,
            "max_outcome_for_last_feature_close_ms": cap - BAR_MS + H * BAR_MS,
        }
        # Half-open membership sanity at exact boundaries.
        checks[f"{sname}_half_open_membership"] = (
            half_open_contains(T, T, T + BAR_MS)
            and not half_open_contains(T - 1, T, T + BAR_MS)
            and half_open_contains(T - 1, T - BAR_MS, T)
            and not half_open_contains(T, T - BAR_MS, T))

    checks["r1_split_50_50ish"] = abs(details["R1"]["is_days"] - details["R1"]["oos_days"]) <= 1.0
    checks["r2_split_50_50ish"] = abs(details["R2"]["is_days"] - details["R2"]["oos_days"]) <= 1.0
    return {"checks": checks, "details": details, "pass": bool(all(checks.values()))}


def check_data_coverage() -> dict:
    per_symbol = {}
    all_ok = True
    expected_windows = {}
    for sname, sl in SLICES.items():
        expected_windows[f"{sname}_IS"] = sl["is"]
        expected_windows[f"{sname}_OOS"] = sl["oos"]
        for wname, a, b in WINDOWS[sname]:
            expected_windows[f"{sname}_{wname}"] = (a, b)
    for sym in SYMBOLS:
        df = D.load_bars(sym, "15m")
        ts_open = df["timestamp"].to_numpy(dtype=np.int64)
        cms = df["close_ms"].to_numpy(dtype=np.int64)
        diffs = np.diff(ts_open)
        gaps = int((diffs != BAR_MS).sum())
        entry = {
            "rows": int(len(df)),
            "first_open_ms": int(ts_open[0]),
            "last_open_ms": int(ts_open[-1]),
            "first_close_ms": int(cms[0]),
            "last_close_ms": int(cms[-1]),
            "first_open_utc": ms_iso(int(ts_open[0])),
            "last_close_utc": ms_iso(int(cms[-1])),
            "gaps": gaps,
            "grid_aligned": bool(len(ts_open) > 1 and gaps == 0),
            "windows": {},
        }
        for name, (a, b) in expected_windows.items():
            # Half-open [a,b) on close_ms.
            i0 = int(np.searchsorted(cms, a, side="left"))
            i1 = int(np.searchsorted(cms, b, side="left"))
            n = i1 - i0
            expected = (b - a) // BAR_MS
            seg = cms[i0:i1]
            aligned = bool(
                len(seg) == 0 or
                (seg[0] == a and seg[-1] == b - BAR_MS and
                 np.all(np.diff(seg) == BAR_MS)))
            ok = bool(n == expected and aligned and gaps == 0)
            all_ok = all_ok and ok
            entry["windows"][name] = {
                "start_ms": a, "end_ms": b,
                "start_utc": ms_iso(a), "end_utc": ms_iso(b),
                "bars": int(n), "expected_bars": int(expected),
                "first_close_ms": int(seg[0]) if n else None,
                "last_close_ms": int(seg[-1]) if n else None,
                "first_close_utc": ms_iso(int(seg[0])) if n else None,
                "last_close_utc": ms_iso(int(seg[-1])) if n else None,
                "grid_aligned_exact": aligned,
                "pass": ok,
            }
        per_symbol[sym] = entry
    return {
        "per_symbol": per_symbol,
        "expected_windows": {k: {"start_ms": a, "end_ms": b,
                                 "start_utc": ms_iso(a), "end_utc": ms_iso(b)}
                             for k, (a, b) in expected_windows.items()},
        "pass": bool(all_ok),
    }


def check_selftest() -> dict:
    r = C.maturity_mutation_selftest()
    return {"result": r, "pass": bool(r.get("pass"))}


def _mutate_15m_after(df: pd.DataFrame, p: int, factor: float = 3.7) -> pd.DataFrame:
    d2 = df.copy()
    if p + 1 < len(d2):
        idx = d2.index[p + 1:]
        for c in ("open", "high", "low", "close", "volume", "quote_volume"):
            if c in d2.columns:
                d2.loc[idx, c] = d2.loc[idx, c].to_numpy(dtype=float) * factor
    return d2


def _mutate_htf_after(htf: pd.DataFrame, probe_close_ms: int, factor: float = 3.7) -> pd.DataFrame:
    d2 = htf.copy()
    mask = d2["close_ms"].to_numpy(dtype=np.int64) > int(probe_close_ms)
    if mask.any():
        idx = d2.index[mask]
        for c in ("open", "high", "low", "close", "volume",
                  "ema20", "ema50", "ema96"):
            if c in d2.columns:
                d2.loc[idx, c] = d2.loc[idx, c].to_numpy(dtype=float) * factor
    return d2


def check_feature_causality() -> dict:
    from branches.rework_online.features import _symbol_features

    out = {
        "raw_feature_check": {},
        "rework_feature_mutation": {},
        "feature_cache_integrity": {},
        "pass": True,
    }
    for sym in SYMBOLS:
        r = C.check_feature_causality(sym, n_probe=8)
        out["raw_feature_check"][sym] = r
        out["pass"] = out["pass"] and bool(r["pass"])

    probe_times = [
        "2023-06-01T00:00:00Z",
        "2025-10-01T00:00:00Z",
        "2026-08-25T00:00:00Z",
        "2026-09-10T00:00:00Z",
        "2026-09-25T00:00:00Z",
        "2026-10-10T00:00:00Z",
    ]
    htf1_all = D.load_higher_tf("1h")
    htf4_all = D.load_higher_tf("4h")
    for sym in SYMBOLS:
        df = D.load_bars(sym, "15m")
        cms = df["close_ms"].to_numpy(dtype=np.int64)
        base_raw = D.compute_raw_features(df)
        base = _symbol_features(base_raw, htf1_all[sym], htf4_all[sym],
                                label_horizon=H, with_outcome=True)
        # Feature cache integrity check against freshly computed raw features.
        cache = D.load_features(sym, "15m", use_cache=True)
        cache_ok = bool(
            len(cache) == len(base_raw) and
            np.array_equal(cache["close_ms"].to_numpy(dtype=np.int64),
                           base_raw["close_ms"].to_numpy(dtype=np.int64)) and
            np.allclose(cache["score_long"].to_numpy(dtype=float),
                        base_raw["score_long"].to_numpy(dtype=float), equal_nan=True) and
            np.allclose(cache["atr14"].to_numpy(dtype=float),
                        base_raw["atr14"].to_numpy(dtype=float), equal_nan=True)
        )
        out["feature_cache_integrity"][sym] = {
            "rows": int(len(cache)),
            "close_grid_match": bool(len(cache) == len(base_raw)),
            "raw_features_match": cache_ok,
            "pass": cache_ok,
        }
        out["pass"] = out["pass"] and cache_ok

        probes = []
        for tstr in probe_times:
            t = iso_ms(tstr)
            p = int(np.searchsorted(cms, t, side="left"))
            p = min(max(p, 2000), len(df) - 2000)
            if p not in probes:
                probes.append(p)
        fails = []
        for p in probes:
            # (a) mutate 15m bars after probe; recompute raw features + rework features.
            d2 = _mutate_15m_after(df, p)
            alt = _symbol_features(D.compute_raw_features(d2), htf1_all[sym],
                                   htf4_all[sym], label_horizon=H, with_outcome=True)
            a = base["X"][:p + 1]
            b = alt["X"][:p + 1]
            if a.shape != b.shape or not np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True):
                bad_cols = [nm for ci, nm in enumerate(base["feature_names"])
                            if a.shape != b.shape or not np.allclose(
                                a[:, ci], b[:, ci], rtol=0.0, atol=1e-12, equal_nan=True)]
                diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
                fails.append({
                    "probe": int(p), "probe_close_ms": int(cms[p]),
                    "probe_close_utc": ms_iso(int(cms[p])),
                    "mutation": "15m_after_probe",
                    "max_abs_diff": diff, "bad_cols": bad_cols,
                })
            # (b) mutate 1h/4h HTF rows closing after probe close.
            h1m = _mutate_htf_after(htf1_all[sym], int(cms[p]))
            h4m = _mutate_htf_after(htf4_all[sym], int(cms[p]))
            alt2 = _symbol_features(base_raw, h1m, h4m,
                                    label_horizon=H, with_outcome=True)
            a2 = base["X"][:p + 1]
            b2 = alt2["X"][:p + 1]
            if a2.shape != b2.shape or not np.allclose(a2, b2, rtol=0.0, atol=1e-12, equal_nan=True):
                bad_cols = [nm for ci, nm in enumerate(base["feature_names"])
                            if a2.shape != b2.shape or not np.allclose(
                                a2[:, ci], b2[:, ci], rtol=0.0, atol=1e-12, equal_nan=True)]
                diff = float(np.max(np.abs(a2 - b2))) if a2.shape == b2.shape else float("inf")
                fails.append({
                    "probe": int(p), "probe_close_ms": int(cms[p]),
                    "probe_close_utc": ms_iso(int(cms[p])),
                    "mutation": "htf_after_probe",
                    "max_abs_diff": diff, "bad_cols": bad_cols,
                })
        ok = not fails
        out["rework_feature_mutation"][sym] = {
            "probes": [int(p) for p in probes],
            "probe_close_utc": [ms_iso(int(cms[p])) for p in probes],
            "n_features": len(base["feature_names"]),
            "feature_names": list(base["feature_names"]),
            "failures": fails,
            "pass": bool(ok),
        }
        out["pass"] = out["pass"] and ok
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "verifier": "audit_r2/precheck.py (independent of runner/protocol)",
        "protocol": protocol_payload(),
        "protocol_boundaries": check_protocol_boundaries(),
        "selftest": check_selftest(),
        "data_coverage": check_data_coverage(),
        "feature_causality": check_feature_causality(),
    }
    result["pass"] = bool(
        result["protocol_boundaries"]["pass"] and
        result["selftest"]["pass"] and
        result["data_coverage"]["pass"] and
        result["feature_causality"]["pass"]
    )
    out = OUT_DIR / "precheck.json"
    out.write_text(json.dumps(sanitize(result), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "pass": result["pass"],
        "protocol_boundaries": result["protocol_boundaries"]["pass"],
        "selftest": result["selftest"]["pass"],
        "data_coverage": result["data_coverage"]["pass"],
        "raw_causality": all(v["pass"] for v in result["feature_causality"]["raw_feature_check"].values()),
        "rework_feature_mutation": all(v["pass"] for v in result["feature_causality"]["rework_feature_mutation"].values()),
        "cache_integrity": all(v["pass"] for v in result["feature_causality"]["feature_cache_integrity"].values()),
    }, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
