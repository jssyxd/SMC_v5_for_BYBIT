"""Anti-hallucination audit: causality, artifact consistency, and spot recompute."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, metrics, params, rolling, simulator, specs
from .purge import eligible_indices


def check_feature_causality(symbol: str = "BTCUSDT", n_probe: int = 8) -> dict:
    """Mutate all bars after probe time; features up to probe must be unchanged."""
    df = data.load_bars(symbol, "15m")
    base = data.compute_raw_features(df)
    rng = np.random.default_rng(7)
    n = len(df)
    probes = sorted(rng.choice(np.arange(1000, n - 500), size=n_probe, replace=False).tolist())
    failures = []
    for p in probes:
        d2 = df.copy()
        d2.loc[p + 1:, ["open", "high", "low", "close", "volume"]] *= 3.7
        alt = data.compute_raw_features(d2)
        cols = ["score_long", "score_short", "u", "C", "ema20", "ema50", "ema96", "atr14", "atr50", "vol_ratio", "clv"]
        for c in cols:
            a = base[c].iloc[:p + 1].to_numpy()
            b = alt[c].iloc[:p + 1].to_numpy()
            if not np.allclose(a, b, equal_nan=True):
                failures.append({"probe": int(p), "col": c})
    return {"symbol": symbol, "probes": len(probes), "failures": failures, "pass": not failures}


def check_incremental_parity(symbol: str = "BTCUSDT", start: int = 50000, length: int = 500) -> dict:
    from .incremental import IncrementalSMC
    df = data.load_bars(symbol, "15m")
    feat = data.compute_raw_features(df)
    inc = IncrementalSMC()
    max_diff = {}
    for i in range(0, start + length):
        r = df.iloc[i]
        inc.update(float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
        if i >= start:
            out = inc.compute()
            row = feat.iloc[i]
            for k, v in [("score_long", out["score_long"]), ("score_short", out["score_short"]),
                         ("u", out["u"]), ("C", out["C"]), ("atr", out["atr"])]:
                fk = "atr14" if k == "atr" else k
                max_diff[k] = max(max_diff.get(k, 0.0), abs(float(row[fk]) - float(v)))
    return {"symbol": symbol, "max_diff": max_diff,
            "pass": all(v < 1e-6 for v in max_diff.values())}


def _record_field(record, key, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def label_maturity_probe(records) -> dict:
    """Prove every ingested label's outcome bar has closed at decision time.

    ``records`` is an iterable of dicts/objects each with ``decision_ts_ms`` (t)
    and ``outcome_close_ms``. Optional per-record ``bar_ms`` is used to express
    the lead in bars (defaults to ``specs.BAR_MS``).

    Returns ``{n, failures, max_lead_bars, max_lead_ms, pass}`` where
    ``max_lead_ms = max(outcome_close_ms - decision_ts_ms)`` across records and
    the probe fails if any lead is > 0 (label ingested before it matured).
    """
    failures = []
    n = 0
    max_lead_ms = None
    max_lead_bars = None
    for rec in records:
        n += 1
        t = int(_record_field(rec, "decision_ts_ms"))
        outcome = int(_record_field(rec, "outcome_close_ms"))
        bar_ms = _record_field(rec, "bar_ms", specs.BAR_MS) or specs.BAR_MS
        lead_ms = outcome - t
        lead_bars = lead_ms / float(bar_ms)
        if max_lead_ms is None or lead_ms > max_lead_ms:
            max_lead_ms = float(lead_ms)
        if max_lead_bars is None or lead_bars > max_lead_bars:
            max_lead_bars = float(lead_bars)
        if lead_ms > 0:
            failures.append({
                "decision_ts_ms": t, "outcome_close_ms": outcome,
                "lead_ms": lead_ms, "lead_bars": lead_bars,
            })
    if max_lead_ms is None:
        max_lead_ms = 0.0
    if max_lead_bars is None:
        max_lead_bars = 0.0
    return {
        "n": n,
        "failures": failures[:50],
        "n_failures": len(failures),
        "max_lead_ms": float(max_lead_ms),
        "max_lead_bars": float(max_lead_bars),
        "pass": not failures,
    }


def feature_future_mutilation_test(feature_fn, df: pd.DataFrame, probes,
                                   feature_cols: list[str] | None = None,
                                   factor: float = 3.7) -> dict:
    """Mutate all bars after each probe; feature rows <= probe must be unchanged.

    ``feature_fn`` maps a bars DataFrame (with any subset of
    open/high/low/close/volume) to a feature DataFrame. For each probe index p
    the price/volume columns from row p+1 onward are multiplied by ``factor``
    and every numeric feature column at rows 0..p is compared to the baseline.
    """
    probes = [int(p) for p in probes]
    base = feature_fn(df)
    price_cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    if not price_cols:
        raise ValueError("df has no OHLCV columns to mutate")
    if feature_cols is None:
        feature_cols = list(base.select_dtypes(include=[np.number]).columns)
    cols = [c for c in feature_cols if c in base.columns]
    failures = []
    n = len(df)
    for p in probes:
        if p < 0 or p >= n:
            raise IndexError(f"probe {p} out of range 0..{n - 1}")
        d2 = df.copy()
        if p + 1 < n:
            idx = d2.index[p + 1:]
            for c in price_cols:
                d2.loc[idx, c] = d2.loc[idx, c].to_numpy(dtype=float) * factor
        alt = feature_fn(d2)
        for c in cols:
            a = base[c].iloc[:p + 1].to_numpy()
            b = alt[c].iloc[:p + 1].to_numpy()
            if not np.allclose(a, b, equal_nan=True):
                failures.append({"probe": int(p), "col": c})
    return {"probes": probes, "failures": failures, "n_failures": len(failures),
            "pass": not failures}


def maturity_mutation_selftest() -> dict:
    """Reproduce the known off-by-H leaky ingester and show the probe catches it.

    Leaky ingester: ingest every j <= searchsorted(close_ms, t, 'right') - H
    (one bar too far, outcome close_ms[j+H] lands at t + 1 bar). Correct
    ingester: ``eligible_indices(close_ms, t, H)`` (max lead 0 bar). The probe
    must fail the leaky ingester (failures > 0, max_lead > 0) and pass the
    correct one (failures == 0, max_lead <= 0).
    """
    bar_ms = int(specs.BAR_MS)
    horizon = 48
    n = 200
    close_ms = (np.arange(1, n + 1, dtype=np.int64) * bar_ms)
    probes = [80, 120, 160]
    leaky_records = []
    correct_records = []
    for p in probes:
        t = int(close_ms[p])
        # Correct causal ingester: only matured labels.
        for j in eligible_indices(close_ms, t, horizon):
            correct_records.append({
                "decision_ts_ms": t,
                "outcome_close_ms": int(close_ms[int(j) + horizon]),
                "bar_ms": bar_ms,
            })
        # Known off-by-H leak (inclusive upper bound): includes j = k - H where
        # close_ms[k] > t (side='right' gives k = p + 1), leaking one bar.
        k = int(np.searchsorted(close_ms, t, side="right"))
        hi = k - horizon
        for j in range(0, max(0, hi) + 1):
            if j + horizon >= n:
                break
            leaky_records.append({
                "decision_ts_ms": t,
                "outcome_close_ms": int(close_ms[j + horizon]),
                "bar_ms": bar_ms,
            })
    leaky = label_maturity_probe(leaky_records)
    correct = label_maturity_probe(correct_records)
    ok = (not leaky["pass"] and leaky["n_failures"] > 0 and leaky["max_lead_ms"] > 0
          and correct["pass"] and correct["n_failures"] == 0
          and correct["max_lead_ms"] <= 0 and correct["max_lead_bars"] <= 0)
    return {
        "leaky": leaky,
        "correct": correct,
        "leaky_detected": not leaky["pass"],
        "correct_passes": bool(correct["pass"]),
        "pass": bool(ok),
    }


def check_trade_causality(rounds: list[dict], params_by_block: dict | None = None,
                          split: str | None = None, boundary_ms: int | None = None,
                          purge_bars: int = 0, bar_ms: int = 900000) -> dict:
    """Every trade's signal/entry/exit timestamps must be ordered and entries
    must not use the exit or future bars (structural checks).

    Optional boundary metadata: with ``split`` ("IS"/"OOS" or "is"/"oos") and
    ``boundary_ms`` the IS/OOS boundary timestamp, trades inside the purge
    window (``boundary_ms - purge_bars*bar_ms .. boundary_ms + purge_bars*bar_ms``)
    are flagged: IS trades must exit <= boundary - purge, OOS trades must enter
    >= boundary + purge.
    """
    bad = []
    purge_ms = int(purge_bars) * int(bar_ms)
    for r in rounds:
        if not (r["signal_ts_ms"] <= r["entry_ts_ms"] <= r["exit_ts_ms"]):
            bad.append({"type": "timestamp_order", "trade": r.get("symbol"), "ts": r.get("entry_ts_ms")})
        if r.get("holding_bars", 0) < 0:
            bad.append({"type": "negative_holding", "trade": r.get("symbol")})
        if r.get("qty_total", 0) <= 0:
            bad.append({"type": "nonpositive_qty"})
        # entry must be at least one bar after signal
        if r["entry_ts_ms"] <= r["signal_ts_ms"]:
            bad.append({"type": "same_bar_entry", "symbol": r.get("symbol"), "ts": r.get("entry_ts_ms")})
        if boundary_ms is not None and split is not None:
            s = str(split).lower()
            if s in ("is", "train", "train_end"):
                if r["exit_ts_ms"] > int(boundary_ms) - purge_ms:
                    bad.append({"type": "is_purge_boundary", "symbol": r.get("symbol"),
                                "exit_ts_ms": r.get("exit_ts_ms"),
                                "cutoff_ms": int(boundary_ms) - purge_ms})
            elif s in ("oos", "test", "test_start"):
                if r["entry_ts_ms"] < int(boundary_ms) + purge_ms:
                    bad.append({"type": "oos_purge_boundary", "symbol": r.get("symbol"),
                                "entry_ts_ms": r.get("entry_ts_ms"),
                                "floor_ms": int(boundary_ms) + purge_ms})
    out = {"n_rounds": len(rounds), "failures": bad[:20], "n_failures": len(bad), "pass": not bad}
    if boundary_ms is not None and split is not None:
        out["purge_boundary"] = {
            "split": str(split).lower(), "boundary_ms": int(boundary_ms),
            "purge_bars": int(purge_bars), "purge_ms": purge_ms,
        }
    return out


def recompute_metrics_from_trades(trades_df: pd.DataFrame) -> dict:
    rounds = trades_df.to_dict("records")
    return metrics.round_metrics(rounds)


def audit_artifact_dir(artifact_dir: Path, splits=("IS", "OOS")) -> dict:
    """Recompute metrics from saved trades CSVs and compare with summary.json."""
    summary_path = artifact_dir / "summary.json"
    out = {"dir": str(artifact_dir), "checks": {}}
    if not summary_path.exists():
        return {"dir": str(artifact_dir), "pass": False, "error": "missing summary.json"}
    summary = json.loads(summary_path.read_text())
    out["checks"]["summary_exists"] = True
    for split, key in [("IS", "is_trades.csv"), ("OOS", "oos_trades.csv")]:
        p = artifact_dir / key
        if not p.exists():
            out["checks"][f"{split}_trades_exists"] = False
            continue
        df = pd.read_csv(p)
        out["checks"][f"{split}_trades_exists"] = True
        recomputed = recompute_metrics_from_trades(df)
        reported = summary.get(f"overall_{split.lower()}", {})
        diffs = {}
        for k in ("trades", "wins", "win_rate", "net_pnl", "gross_pnl", "fees"):
            a = recomputed.get(k); b = reported.get(k)
            if isinstance(a, float) and isinstance(b, (int, float)):
                diffs[k] = abs(a - b)
            elif a != b:
                diffs[k] = abs((a or 0) - (b or 0))
            else:
                diffs[k] = 0.0
        ok = all(v < 1e-6 for v in diffs.values())
        out["checks"][f"{split}_metrics_match"] = {"pass": ok, "diffs": diffs}
    out["checks"]["gate_threshold_60"] = summary.get("protocol", {}).get("win_threshold") == 0.60
    out["checks"]["blocks_gate_pass"] = summary.get("blocks_gate_pass")

    def _ok(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, dict):
            return bool(v.get("pass", True))
        return True
    out["pass"] = all(_ok(v) for v in out["checks"].values() if v is not None)
    return out


if __name__ == "__main__":
    print(json.dumps({
        "feature_causality": check_feature_causality(n_probe=4),
        "incremental_parity": check_incremental_parity(),
        "label_maturity_selftest": maturity_mutation_selftest(),
    }, indent=2))
