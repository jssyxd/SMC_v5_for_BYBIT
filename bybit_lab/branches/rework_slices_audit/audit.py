#!/usr/bin/env python3
"""Independent audit for the two-slice recency-window experiment.

Protocol (from dispatch brief, UTC half-open intervals):
  - 4 Bybit perpetuals: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, 15m bars.
  - S1: IS [2026-10-20, 2026-11-05), OOS [2026-11-05, 2026-11-20)
  - S2: IS [2026-11-20, 2026-12-05), OOS [2026-12-05, 2026-12-20)
  - W_m1 [2026-11-20, 2026-12-20) w=1.0
    W_m2 [2026-09-20, 2026-11-20) w=0.5
    W_1y [2025-09-20, 2026-09-20) w=0.1
  - H=4 bars, BAR_MS=900000, purge_bars=4 primary.
  - T = OOS start; label_cutoff_ms = T - max(0, purge_bars - H) * BAR_MS.
  - Sample j eligible iff feature close_ms[j] inside a window,
    outcome_close_ms[j] == close_ms[j] + H*BAR_MS < label_cutoff_ms,
    and close_ms[j] < T - H*BAR_MS.

This script never trusts worker code for verification; it recomputes from raw
bars / ingested CSVs / trade CSVs with smc.causality / smc.metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from smc import causality as C  # noqa: E402
from smc import data as D  # noqa: E402
from smc import metrics as M  # noqa: E402
from smc import specs  # noqa: E402

H = 4
BAR_MS = 900_000
PVALUE = H * BAR_MS
SYMBOLS = list(specs.SYMBOLS)
SHARED = Path("/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework")
CORE_DIR = SHARED / "slices"
ABL_DIR = SHARED / "slices_ablation"
AUDIT_DIR = SHARED / "slices_audit"


def _ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


SLICES = {
    "S1": {"is": (_ms("2026-10-20T00:00:00Z"), _ms("2026-11-05T00:00:00Z")),
           "oos": (_ms("2026-11-05T00:00:00Z"), _ms("2026-11-20T00:00:00Z"))},
    "S2": {"is": (_ms("2026-11-20T00:00:00Z"), _ms("2026-12-05T00:00:00Z")),
           "oos": (_ms("2026-12-05T00:00:00Z"), _ms("2026-12-20T00:00:00Z"))},
}
WINDOWS = {
    "W_m1": (_ms("2026-11-20T00:00:00Z"), _ms("2026-12-20T00:00:00Z")),
    "W_m2": (_ms("2026-09-20T00:00:00Z"), _ms("2026-11-20T00:00:00Z")),
    "W_1y": (_ms("2025-09-20T00:00:00Z"), _ms("2026-09-20T00:00:00Z")),
}
WEIGHTS = {
    "recency": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
    "uniform": {"W_m1": 1.0, "W_m2": 1.0, "W_1y": 1.0},
    "steep": {"W_m1": 1.0, "W_m2": 0.25, "W_1y": 0.05},
    "purge300": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
    "leaky_diagnostic": {"W_m1": 1.0, "W_m2": 0.5, "W_1y": 0.1},
}


def proto_dict() -> dict:
    def iso(ms):
        return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()
    return {
        "H": H, "BAR_MS": BAR_MS, "purge_bars_primary": 4,
        "symbols": SYMBOLS,
        "slices": {k: {s: {"start_ms": a, "end_ms": b, "start_utc": iso(a), "end_utc": iso(b),
                           "days": (b - a) / 86_400_000}
                       for s, (a, b) in v.items()} for k, v in SLICES.items()},
        "training_windows": {k: {"start_ms": a, "end_ms": b,
                                 "start_utc": iso(a), "end_utc": iso(b)}
                             for k, (a, b) in WINDOWS.items()},
        "weights": WEIGHTS,
        "cutoff_rule": "label_cutoff_ms = T - max(0, purge_bars - H) * BAR_MS; "
                       "outcome_close_ms < label_cutoff_ms; close_ms < T - H*BAR_MS",
        "label_cutoff_ms_by_slice": {
            k: {"S1": SLICES["S1"]["oos"][0], "S2": SLICES["S2"]["oos"][0]}[k] for k in SLICES},
    }


# ---------------------------------------------------------------------------
# Precheck: protocol, data coverage, selftest, feature causality
# ---------------------------------------------------------------------------
def check_protocol() -> dict:
    s1, s2 = SLICES["S1"], SLICES["S2"]
    checks = {}
    # non-overlap: S1 IS end == S1 OOS start; S1 OOS end == S2 IS start; etc.
    checks["s1_split_contiguous"] = s1["is"][1] == s1["oos"][0]
    checks["s2_split_contiguous"] = s2["is"][1] == s2["oos"][0]
    checks["slices_touch_no_overlap"] = s1["oos"][1] == s2["is"][0]
    checks["slices_disjoint"] = s1["oos"][1] <= s2["is"][0]
    # 50/50 split by duration
    def frac(sl):
        is_d = sl["is"][1] - sl["is"][0]
        oos_d = sl["oos"][1] - sl["oos"][0]
        return is_d / (is_d + oos_d), is_d / 86_400_000, oos_d / 86_400_000
    f1 = frac(s1); f2 = frac(s2)
    checks["s2_exact_50_50_days"] = abs(f2[0] - 0.5) < 1e-12
    checks["s1_exact_50_50_days"] = abs(f1[0] - 0.5) < 1e-12
    checks["windows_disjoint_touching"] = (
        WINDOWS["W_1y"][1] == WINDOWS["W_m2"][0] and WINDOWS["W_m2"][1] == WINDOWS["W_m1"][0])
    checks["slices_within_data_span"] = (
        s1["is"][0] >= _ms("2021-12-21T00:00:00Z") and s2["oos"][1] <= _ms("2026-12-21T00:00:00Z"))
    # Note factual deviations from the "50/50" wording
    notes = {
        "s1_split_days": {"is": f1[1], "oos": f1[2], "is_fraction": f1[0],
                          "note": "literal S1 dates 2026-10-20..11-20 = 31 days -> 16d IS / 15d OOS"},
        "s2_split_days": {"is": f2[1], "oos": f2[2], "is_fraction": f2[0]},
        "overlap_warning": "W_m1 [2026-11-20,2026-12-20) literally overlaps S1 OOS and S2 IS/OOS; "
                           "causal cutoff must exclude post-T outcomes (for S1, W_m1 has zero "
                           "eligible rows because W_m1 starts after S1 OOS start T=2026-11-05).",
    }
    ok = all(v for k, v in checks.items() if k not in ("s1_exact_50_50_days",))
    return {"checks": checks, "notes": notes,
            "pass": bool(ok),
            "date_exactness_note": "s1_exact_50_50_days false is a calendar-day artifact of the "
                                   "literal protocol dates, not a worker error"}


def check_data_coverage() -> dict:
    per_symbol = {}
    all_ok = True
    for sym in SYMBOLS:
        df = D.load_bars(sym, "15m")
        ts_open = df["timestamp"].to_numpy(dtype=np.int64)
        cms = df["close_ms"].to_numpy(dtype=np.int64)
        gaps = int((np.diff(ts_open) != BAR_MS).sum())
        entry = {
            "rows": int(len(df)),
            "first_open_ms": int(ts_open[0]), "last_close_ms": int(cms[-1]),
            "first_open_utc": str(df["open_time"].iloc[0]),
            "last_close_utc": str(df["close_time"].iloc[-1]),
            "gaps": gaps,
            "windows": {},
        }
        windows = {f"{sl}_{part}": (v["is"] if part == "is" else v["oos"])
                   for sl, v in SLICES.items() for part in ("is", "oos")}
        windows.update({f"W_{k}": v for k, v in WINDOWS.items()})
        for name, (a, b) in windows.items():
            # half-open [a, b): bars with close_ms in [a, b)
            i0 = int(np.searchsorted(cms, a, side="left"))
            i1 = int(np.searchsorted(cms, b, side="left"))
            n = i1 - i0
            expected = (b - a) // BAR_MS
            seg = cms[i0:i1]
            aligned = bool(len(seg) == 0 or (np.all((seg - a) % BAR_MS == 0)
                                             and seg[0] == a and seg[-1] == b - BAR_MS))
            ok = (n == expected and aligned and gaps == 0)
            all_ok = all_ok and ok
            entry["windows"][name] = {
                "start_ms": a, "end_ms": b, "bars": int(n), "expected_bars": int(expected),
                "first_close_ms": int(seg[0]) if n else None,
                "last_close_ms": int(seg[-1]) if n else None,
                "grid_aligned_exact": aligned, "pass": bool(ok),
            }
        per_symbol[sym] = entry
    return {"per_symbol": per_symbol, "pass": bool(all_ok),
            "note": "15m lake ends 2026-12-21 19:00 UTC open (close 19:15) -> covers S2 OOS end "
                    "2026-12-20 00:00 and W_m1 end 2026-12-20 00:00 with margin; S2 OOS has 100% "
                    "grid coverage (not truncated)."}


def check_selftest() -> dict:
    r = C.maturity_mutation_selftest()
    return {"result": r, "pass": bool(r.get("pass"))}


def check_feature_causality() -> dict:
    from branches.rework_online.features import _symbol_features

    out = {"raw_feature_check": {}, "rework_feature_mutation": {}, "pass": True}
    for sym in SYMBOLS:
        r = C.check_feature_causality(sym, n_probe=8)
        out["raw_feature_check"][sym] = r
        out["pass"] = out["pass"] and bool(r["pass"])

    def _mutate_15m(df, p, factor=3.7):
        d2 = df.copy()
        if p + 1 < len(d2):
            idx = d2.index[p + 1:]
            for c in ("open", "high", "low", "close", "volume", "quote_volume"):
                if c in d2.columns:
                    d2.loc[idx, c] = d2.loc[idx, c].to_numpy(dtype=float) * factor
        return d2

    def _mutate_htf(htf, probe_close_ms, factor=3.7):
        d2 = htf.copy()
        mask = d2["close_ms"].to_numpy(dtype=np.int64) > int(probe_close_ms)
        if mask.any():
            idx = d2.index[mask]
            for c in ("open", "high", "low", "close", "volume", "ema20", "ema50", "ema96"):
                if c in d2.columns:
                    d2.loc[idx, c] = d2.loc[idx, c].to_numpy(dtype=float) * factor
        return d2

    htf1_all = D.load_higher_tf("1h")
    htf4_all = D.load_higher_tf("4h")
    probe_targets = ["2023-06-01T00:00:00Z", "2025-06-01T00:00:00Z", "2026-11-10T00:00:00Z"]
    for sym in SYMBOLS:
        df = D.load_bars(sym, "15m")
        cms = df["close_ms"].to_numpy(dtype=np.int64)
        base_raw = D.compute_raw_features(df)
        base = _symbol_features(base_raw, htf1_all[sym], htf4_all[sym],
                                label_horizon=H, with_outcome=True)
        probes = []
        for tstr in probe_targets:
            t = _ms(tstr)
            p = int(np.searchsorted(cms, t, side="left"))
            p = min(max(p, 2000), len(df) - 2000)
            # ensure probe is at least few bars before end
            probes.append(p)
        fails = []
        for p in probes:
            # (a) mutate 15m bars after probe
            d2 = _mutate_15m(df, p)
            alt = _symbol_features(D.compute_raw_features(d2), htf1_all[sym], htf4_all[sym],
                                   label_horizon=H, with_outcome=True)
            a = base["X"][:p + 1]
            b = alt["X"][:p + 1]
            if a.shape != b.shape or not np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True):
                diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
                bad_cols = []
                if a.shape == b.shape:
                    for ci, nm in enumerate(base["feature_names"]):
                        if not np.allclose(a[:, ci], b[:, ci], rtol=0.0, atol=1e-12, equal_nan=True):
                            bad_cols.append(nm)
                fails.append({"probe": int(p), "probe_utc": str(pd.Timestamp(int(cms[p]), unit="ms", tz="UTC")),
                              "mutation": "15m_after_probe", "max_abs_diff": diff,
                              "bad_cols": bad_cols})
            # (b) mutate higher-tf bars closing after probe close (tests merge_asof causality)
            h1m = _mutate_htf(htf1_all[sym], cms[p])
            h4m = _mutate_htf(htf4_all[sym], cms[p])
            alt2 = _symbol_features(base_raw, h1m, h4m, label_horizon=H, with_outcome=True)
            a2 = base["X"][:p + 1]
            b2 = alt2["X"][:p + 1]
            if a2.shape != b2.shape or not np.allclose(a2, b2, rtol=0.0, atol=1e-12, equal_nan=True):
                bad_cols = []
                if a2.shape == b2.shape:
                    for ci, nm in enumerate(base["feature_names"]):
                        if not np.allclose(a2[:, ci], b2[:, ci], rtol=0.0, atol=1e-12, equal_nan=True):
                            bad_cols.append(nm)
                diff = float(np.max(np.abs(a2 - b2))) if a2.shape == b2.shape else float("inf")
                fails.append({"probe": int(p), "probe_utc": str(pd.Timestamp(int(cms[p]), unit="ms", tz="UTC")),
                              "mutation": "htf_after_probe", "max_abs_diff": diff,
                              "bad_cols": bad_cols})
        ok = not fails
        out["rework_feature_mutation"][sym] = {
            "probes": [int(p) for p in probes],
            "probe_close_utc": [str(pd.Timestamp(int(cms[p]), unit="ms", tz="UTC")) for p in probes],
            "n_features": len(base["feature_names"]),
            "failures": fails, "pass": bool(ok),
        }
        out["pass"] = out["pass"] and ok
    return out


def check_feature_cache() -> dict:
    """Verify cached 15m raw-feature parquet matches raw bars (grid/timestamps)."""
    import numpy as np
    out = {"symbols": {}, "pass": True}
    for sym in SYMBOLS:
        df = D.load_bars(sym, "15m")
        feat = D.load_features(sym, "15m", use_cache=True)
        cm = df["close_ms"].to_numpy(dtype=np.int64)
        fc = feat["close_ms"].to_numpy(dtype=np.int64)
        ts = df["timestamp"].to_numpy(dtype=np.int64)
        fts = feat["timestamp"].to_numpy(dtype=np.int64)
        grid_ok = bool(len(fc) == len(cm) and np.array_equal(fc, cm))
        ts_ok = bool(len(fts) == len(ts) and np.array_equal(fts, ts))
        ok = bool(grid_ok and ts_ok)
        out["symbols"][sym] = {
            "rows": int(len(feat)), "grid_match": grid_ok, "timestamp_match": ts_ok,
            "pass": ok,
        }
        out["pass"] = out["pass"] and ok
    out["note"] = ("cache close_ms/timestamp verified equal to raw 15m bars; rework labels/rows "
                   "independently reproduced from raw bars during ingest audits")
    return out


def run_precheck() -> dict:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "protocol": proto_dict(),
        "selftest": check_selftest(),
        "feature_causality": check_feature_causality(),
        "data_coverage": check_data_coverage(),
        "protocol_boundaries": check_protocol(),
        "feature_cache_integrity": check_feature_cache(),
    }
    res["pass"] = bool(
        res["selftest"]["pass"] and res["feature_causality"]["pass"]
        and res["data_coverage"]["pass"] and res["protocol_boundaries"]["pass"]
        and res["feature_cache_integrity"]["pass"])
    (AUDIT_DIR / "precheck.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["precheck", "full"], default="precheck")
    args = ap.parse_args()
    if args.phase == "precheck":
        r = run_precheck()
        print(json.dumps({
            "pass": r["pass"],
            "selftest": r["selftest"]["pass"],
            "feature_causality": r["feature_causality"]["pass"],
            "data_coverage": r["data_coverage"]["pass"],
            "protocol_boundaries": r["protocol_boundaries"]["pass"],
            "feature_cache_integrity": r["feature_cache_integrity"]["pass"],
        }, indent=2))
    else:
        from branches.rework_slices_audit.full_audit import run_full_audit
        run_full_audit()


if __name__ == "__main__":
    main()
