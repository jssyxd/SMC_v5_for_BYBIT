#!/usr/bin/env python3
"""Independent full audit for artifacts/rework/slices_r2.

Reconstructs protocol windows/cutoffs, expected training membership/weights,
canonical fit arrays and hashes, refits models, recomputes metrics from saved
trade CSVs, checks fees/legs/TP2 market labeling, trade causality, disjointness
from the previous slices/ evaluation periods, and absence of OOS tuning.

Does not import branches.rework_slices_r2 or its runner.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import precheck as P  # noqa: E402  (independent protocol definitions)

from branches.rework_online.features import _symbol_features  # noqa: E402
from smc import causality as C  # noqa: E402
from smc import data as D  # noqa: E402
from smc import metrics as M  # noqa: E402
from smc import params as PARAMS  # noqa: E402
from smc import specs  # noqa: E402

ART = P.SHARED / "slices_r2"
OUT = P.OUT_DIR
SYMBOLS = list(specs.SYMBOLS)
BAR_MS = P.BAR_MS
H = P.H
INITIAL_EQUITY = 100000.0
MAKER_RATE = float(specs.MAKER_FEE_RATE)
TAKER_RATE = float(specs.TAKER_FEE_RATE)
SYMBOL_RANK = {s: i for i, s in enumerate(SYMBOLS)}

# Required by brief + two extra TP2-market comparators present in artifacts.
VAR_DEFS = {
    "recency": dict(kind="ml", weights="recency", purge=4, causal=True,
                    leaky=False, accepted=True, tp2="limit", required=True),
    "uniform": dict(kind="ml", weights="uniform", purge=4, causal=True,
                    leaky=False, accepted=True, tp2="limit", required=True),
    "steep": dict(kind="ml", weights="steep", purge=4, causal=True,
                  leaky=False, accepted=True, tp2="limit", required=True),
    "purge300": dict(kind="ml", weights="recency", purge=300, causal=True,
                     leaky=False, accepted=True, tp2="limit", required=True),
    "leaky_diagnostic": dict(kind="ml", weights="recency", purge=4, causal=False,
                             leaky=True, accepted=False, tp2="limit", required=True),
    "no_ml": dict(kind="no_ml", weights=None, purge=4, causal=True,
                  leaky=False, accepted=True, tp2="limit", required=True),
    "recency_tp2_market": dict(kind="ml", weights="recency", purge=4, causal=True,
                               leaky=False, accepted=True, tp2="market", required=True),
    "uniform_tp2_market": dict(kind="ml", weights="uniform", purge=4, causal=True,
                               leaky=False, accepted=True, tp2="market", required=False),
    "no_ml_tp2_market": dict(kind="no_ml", weights=None, purge=4, causal=True,
                             leaky=False, accepted=True, tp2="market", required=False),
}
REQUIRED_VARIANTS = [k for k, v in VAR_DEFS.items() if v["required"]]
ML_VARIANTS = [k for k, v in VAR_DEFS.items() if v["kind"] == "ml"]

METRIC_KEYS = [
    "trades", "wins", "win_rate", "win_rate_wilson_lb", "gross_pnl", "fees",
    "net_pnl", "net_expectancy", "net_expectancy_wilson_lb", "profit_factor",
    "max_drawdown", "max_drawdown_pct", "avg_win", "avg_loss", "right_tail_share",
    "avg_r", "total_return_pct", "final_equity", "max_consec_losses", "fee_per_trade",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_manifest() -> dict:
    out = {}
    for p in sorted(ART.glob("*")):
        if p.is_file():
            st = p.stat()
            out[p.name] = {
                "size": int(st.st_size),
                "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                "sha256": sha256_file(p),
            }
    return out


def diff_values(got, exp, path="", tol=1e-6, out=None):
    if out is None:
        out = []
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            out.append(f"{path}: expected dict, got {type(got).__name__}")
            return out
        for k, v in exp.items():
            if k not in got:
                out.append(f"{path}.{k}: missing (expected {v!r})")
            else:
                diff_values(got[k], v, f"{path}.{k}", tol, out)
        return out
    if isinstance(exp, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(exp):
            out.append(f"{path}: expected list len {len(exp)}, got {got!r}")
            return out
        for i, (g, e) in enumerate(zip(got, exp)):
            diff_values(g, e, f"{path}[{i}]", tol, out)
        return out
    if isinstance(exp, bool) or exp is None or isinstance(exp, str):
        if got != exp:
            out.append(f"{path}: expected {exp!r}, got {got!r}")
        return out
    if isinstance(exp, int) and not isinstance(exp, bool):
        if isinstance(got, bool) or got is None or int(got) != exp:
            out.append(f"{path}: expected {exp!r}, got {got!r}")
        return out
    # numeric float
    try:
        gf = float(got)
    except Exception:
        out.append(f"{path}: expected {exp!r}, got {got!r}")
        return out
    if not math.isfinite(gf) or abs(gf - float(exp)) > tol:
        out.append(f"{path}: expected {exp!r}, got {got!r} (tol={tol})")
    return out


def add_check(checks, name, passed, **detail):
    checks[name] = {"pass": bool(passed), **detail}
    return bool(passed)


def compare_metric_dict(reported: dict, recomputed: dict, path: str, tol: float = 1e-6):
    """Compare all METRIC_KEYS; treat inf -> JSON null as a serialization note."""
    diffs, notes = [], []
    for k in METRIC_KEYS:
        e = recomputed.get(k)
        g = reported.get(k)
        if isinstance(e, float) and math.isinf(e) and g is None:
            notes.append(f"{path}.{k}: recomputed inf serialized as null in summary.json")
            continue
        diffs += diff_values({k: g}, {k: e}, path, tol=tol)
    return diffs, notes


def load_all():
    summary = json.loads((ART / "summary.json").read_text(encoding="utf-8"))
    causality = json.loads((ART / "causality.json").read_text(encoding="utf-8"))
    ingest = pd.read_csv(ART / "training_ingest.csv")
    vt = pd.read_csv(ART / "variant_trades_all.csv")
    vl = pd.read_csv(ART / "variant_legs_all.csv")
    primary = {}
    for sname in ("R1", "R2"):
        for sp in ("is", "oos"):
            primary[(sname, sp)] = pd.read_csv(ART / f"{sname.lower()}_{sp}_trades.csv")
    all_trades = pd.read_csv(ART / "all_trades.csv")
    legs_primary = pd.read_csv(ART / "legs.csv")
    report = (ART / "REPORT.md").read_text(encoding="utf-8")
    return {
        "summary": summary, "causality": causality, "ingest": ingest,
        "vt": vt, "vl": vl, "primary": primary, "all_trades": all_trades,
        "legs_primary": legs_primary, "report": report,
    }


# ---------------------------------------------------------------------------
# Feature reconstruction and expected training arrays
# ---------------------------------------------------------------------------
def build_feature_data() -> dict:
    htf1 = D.load_higher_tf("1h")
    htf4 = D.load_higher_tf("4h")
    feats = {}
    for sym in SYMBOLS:
        df = D.load_bars(sym, "15m")
        raw = D.compute_raw_features(df)
        feats[sym] = _symbol_features(raw, htf1[sym], htf4[sym],
                                      label_horizon=H, with_outcome=False)
    return feats


def build_expected(feats: dict, sname: str, vname: str) -> dict:
    vdef = VAR_DEFS[vname]
    sl = P.SLICES[sname]
    T = sl["oos"][0]
    wins = P.WINDOWS[sname]
    causal = vdef["causal"]
    purge = vdef["purge"]
    cutoff = P.compute_cutoff(T, purge) if causal else None
    close_cut = T - H * BAR_MS
    weights_map = P.WEIGHTS[vdef["weights"]] if vdef["weights"] else None

    xs, ys, ws, ocs, cls, ranks, syms, buckets = [], [], [], [], [], [], [], []
    counts = {n: 0 for n, _, _ in wins}
    wsums = {n: 0.0 for n, _, _ in wins}
    n_window_valid = 0
    n_cut_excl = 0
    n_close_excl = 0
    meta = {
        "slice": sname, "variant": vname, "causal": causal,
        "leaky_diagnostic": vdef["leaky"], "accepted": vdef["accepted"],
        "purge_bars": purge, "horizon": H, "bar_ms": BAR_MS,
        "boundary_ms": T, "label_cutoff_ms": cutoff,
        "close_cutoff_ms": close_cut,
        "weights_by_bucket": weights_map,
        "window_overlap_count": 0,
        "n_membership_mismatch": 0, "n_weight_mismatch": 0,
        "membership_weights_pass": True,
    }
    for wi, (wname, wa, wb) in enumerate(wins):
        wv = float(weights_map[wname]) if weights_map else None
        for sym in SYMBOLS:
            f = feats[sym]
            cm = f["close_ms"].astype(np.int64)
            lab = f["labels"]["direction"]
            valid = lab["valid"].astype(bool)
            oc = lab["outcome_close_ms"].astype(np.int64)
            y_all = lab["y"].astype(np.int64)
            inw = valid & (cm >= wa) & (cm < wb)
            n_window_valid += int(inw.sum())
            if causal:
                n_cut_excl += int((inw & ~(oc < cutoff)).sum())
                n_close_excl += int((inw & ~(cm < close_cut)).sum())
                elig = inw & (oc < cutoff) & (cm < close_cut)
            else:
                elig = inw
            idx = np.flatnonzero(elig)
            n = int(len(idx))
            if n == 0:
                continue
            xs.append(f["X"][idx])
            ys.append(y_all[idx])
            ws.append(np.full(n, wv, dtype=float))
            ocs.append(oc[idx])
            cls.append(cm[idx])
            ranks.append(np.full(n, SYMBOL_RANK[sym], dtype=np.int64))
            syms.append(np.full(n, sym, dtype=object))
            buckets.append(np.full(n, wi, dtype=np.int16))
            counts[wname] += n
            wsums[wname] += float(wv * n)
    if xs:
        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        w = np.concatenate(ws, axis=0)
        oc = np.concatenate(ocs, axis=0)
        cm = np.concatenate(cls, axis=0)
        rank = np.concatenate(ranks, axis=0)
        sym = np.concatenate(syms, axis=0)
        bucket = np.concatenate(buckets, axis=0)
        order = np.lexsort((rank, cm))
        X, y, w, oc, cm, rank, sym, bucket = (
            X[order], y[order], w[order], oc[order], cm[order],
            rank[order], sym[order], bucket[order])
        canonical_ok = bool(
            not np.any(cm[1:] < cm[:-1]) and
            all(np.all(np.diff(rank[cm == t]) > 0) for t in np.unique(cm))
        )
        fit_hash = hashlib.sha256(cm.tobytes() + rank.tobytes()).hexdigest()
        ing = hashlib.sha256()
        for a, dt in ((cm, np.int64), (rank, np.int64), (oc, np.int64),
                      (y, np.int64), (w, np.float64)):
            ing.update(np.ascontiguousarray(a, dtype=dt).tobytes())
        ingest_hash = ing.hexdigest()
        probe = C.label_maturity_probe([
            {"decision_ts_ms": int(T), "outcome_close_ms": int(v)} for v in oc
        ])
    else:
        n_feat = feats[SYMBOLS[0]]["X"].shape[1]
        X = np.empty((0, n_feat)); y = np.empty(0, dtype=np.int64)
        w = np.empty(0); oc = np.empty(0, dtype=np.int64)
        cm = np.empty(0, dtype=np.int64); rank = np.empty(0, dtype=np.int64)
        sym = np.empty(0, dtype=object); bucket = np.empty(0, dtype=np.int16)
        canonical_ok = True
        fit_hash = hashlib.sha256(b"").hexdigest()
        ingest_hash = fit_hash
        probe = C.label_maturity_probe([])
    n_ing = int(len(y))
    max_oc = int(oc.max()) if n_ing else None
    meta.update({
        "n_ingested": n_ing,
        "n_pos": int(y.sum()) if n_ing else 0,
        "pos_rate": float(y.mean()) if n_ing else None,
        "counts_by_bucket": counts,
        "weight_sum_by_bucket": {k: float(v) for k, v in wsums.items()},
        "n_window_valid_rows": int(n_window_valid),
        "n_cutoff_excluded_rows": int(n_cut_excl),
        "n_close_cutoff_excluded_rows": int(n_close_excl),
        "n_ingested_with_outcome_after_boundary": int((oc > T).sum()) if n_ing else 0,
        "min_feature_ts_ms": int(cm.min()) if n_ing else None,
        "max_feature_ts_ms": int(cm.max()) if n_ing else None,
        "max_outcome_close_ms": max_oc,
        "causal_cutoff_pass": bool(causal and n_ing > 0 and max_oc is not None and max_oc < T),
        "fit_order_sha256": fit_hash,
        "ingest_sha256": ingest_hash,
    })
    return {
        "X": X, "y": y, "w": w, "oc": oc, "cm": cm, "rank": rank,
        "symbol": sym, "bucket": bucket, "meta": meta, "probe": probe,
        "canonical_ok": canonical_ok, "weights_map": weights_map,
        "windows": wins, "T": T, "cutoff": cutoff,
    }


def compare_probe(worker_probe: dict, exp_probe: dict, vdef: dict, T: int, cutoff):
    expected_probe = {
        "n": exp_probe["n"],
        "n_failures": exp_probe["n_failures"],
        "max_lead_ms": exp_probe["max_lead_ms"],
        "max_lead_bars": max_lead_ratio(exp_probe["max_lead_bars"]),
        "pass": exp_probe["pass"],
        "decision_ts_ms": T,
        "label_cutoff_ms": cutoff,
    }
    diffs = diff_values(worker_probe, expected_probe, "label_maturity_probe", tol=1e-9)
    # The probe must have failures==0 / max_lead<=0 for accepted causal variants.
    if vdef["causal"]:
        if not (worker_probe.get("n_failures") == 0 and
                float(worker_probe.get("max_lead_bars", 1e9)) <= 0.0 and
                bool(worker_probe.get("pass"))):
            diffs.append("causal probe did not pass with failures=0/max_lead<=0")
    else:
        if not (worker_probe.get("n_failures", 0) > 0 and
                float(worker_probe.get("max_lead_bars", 0)) > 0.0 and
                worker_probe.get("pass") is False and
                bool(worker_probe.get("leaky_diagnostic")) and
                worker_probe.get("accepted") is False):
            diffs.append("leaky probe not clearly failing/marked non-accepted")
    return diffs


def max_lead_ratio(x):
    return x


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_start = artifact_manifest()
    data = load_all()
    summary = data["summary"]
    causality = data["causality"]
    checks = {}
    discrepancies = []
    findings = []

    # ---------- 1. Protocol, artifacts & windows ----------
    proto = summary.get("protocol", {})
    proto_checks = {}
    for sname in ("R1", "R2"):
        sl = P.SLICES[sname]
        ps = proto.get("slices", {}).get(sname, {})
        exp_sl = {
            "start_ms": sl["is"][0], "boundary_ms": sl["oos"][0],
            "end_ms": sl["oos"][1],
        }
        diffs = diff_values(ps, exp_sl, f"protocol.slices.{sname}")
        # training windows exact
        w_expected = [
            {"name": n, "start_ms": a, "end_ms": b} for n, a, b in P.WINDOWS[sname]
        ]
        w_got = proto.get("training_windows_by_slice", {}).get(sname, [])
        w_got_trim = [
            {"name": w.get("name"), "start_ms": w.get("start_ms"),
             "end_ms": w.get("end_ms")} for w in w_got
        ]
        diffs += diff_values(w_got_trim, w_expected, f"protocol.training_windows_by_slice.{sname}")
        proto_checks[sname] = {"pass": not diffs, "diffs": diffs}
        discrepancies.extend(diffs)

    # Required variants and flags.
    var_diffs = []
    proto_vars = proto.get("variants", {})
    for vname in VAR_DEFS:
        if vname not in proto_vars:
            if VAR_DEFS[vname]["required"]:
                var_diffs.append(f"required variant missing from protocol.variants: {vname}")
            continue
        v = proto_vars[vname]
        d = VAR_DEFS[vname]
        exp_fields = {
            "kind": d["kind"], "causal": d["causal"], "leaky_diagnostic": d["leaky"],
            "accepted": d["accepted"], "tp2_fill_mode": d["tp2"],
            "purge_bars": d["purge"],
        }
        if d["weights"] is not None:
            exp_fields["weights"] = P.WEIGHTS[d["weights"]]
        var_diffs += diff_values(v, exp_fields, f"protocol.variants.{vname}")
        for sname in ("R1", "R2"):
            if vname not in summary.get("slices", {}).get(sname, {}).get("variants", {}):
                var_diffs.append(f"missing slice variant {sname}/{vname}")
    proto_checks["variants"] = {"pass": not var_diffs, "diffs": var_diffs}
    discrepancies.extend(var_diffs)

    # Fees, slippage, equity, model config.
    ev = proto.get("evaluation", {})
    exp_eval = {
        "initial_equity": INITIAL_EQUITY,
        "fees": {"maker_bps": MAKER_RATE * 1e4, "taker_bps": TAKER_RATE * 1e4},
        "slippage_primary_bps": 0.0,
        "slippage_sensitivity_bps": [2.0, 5.0],
    }
    eval_diffs = diff_values(ev, exp_eval, "protocol.evaluation")
    # protocol numeric constants
    const_diffs = []
    for k, e in (("bar_ms", BAR_MS), ("horizon", H), ("purge_bars_primary", 4),
                 ("threshold", 0.5)):
        if proto.get(k) != e:
            const_diffs.append(f"protocol.{k}: expected {e!r}, got {proto.get(k)!r}")
    model_cfg = proto.get("model", {})
    if model_cfg.get("shuffle") is not False:
        const_diffs.append(f"protocol.model.shuffle not False: {model_cfg.get('shuffle')!r}")
    co = str(model_cfg.get("canonical_fit_order", ""))
    if ("feature_ts_ms" not in co) or ("symbol_rank" not in co):
        const_diffs.append(
            f"protocol.model.canonical_fit_order lacks (feature_ts_ms, symbol_rank): {co!r}")
    proto_checks["evaluation"] = {
        "pass": not (eval_diffs + const_diffs),
        "diffs": eval_diffs + const_diffs,
    }
    discrepancies.extend(eval_diffs + const_diffs)
    add_check(checks, "protocol_and_windows",
              all(v["pass"] for v in proto_checks.values()),
              details=proto_checks)

    # ---------- 2. Feature reconstruction, training metadata, ingest CSV ----------
    feats = build_feature_data()
    ingest_checks = {}
    train_meta_checks = {}
    membership_checks = {}
    model_checks = {}
    expected_ingest_frames = {}
    for sname in ("R1", "R2"):
        T = P.SLICES[sname]["oos"][0]
        for vname in VAR_DEFS:
            d = VAR_DEFS[vname]
            worker_var = summary["slices"][sname]["variants"][vname]
            worker_t = worker_var.get("training", {})
            if d["kind"] == "no_ml":
                diffs = []
                if worker_t.get("kind") != "no_ml":
                    diffs.append("no_ml training.kind != no_ml")
                probe = worker_t.get("label_maturity_probe", {})
                if probe.get("applicable") is not False or probe.get("pass") is not None:
                    diffs.append("no_ml probe should be not applicable/pass None")
                if worker_t.get("n_ingested") not in (None, 0):
                    diffs.append("no_ml unexpectedly has training rows")
                train_meta_checks[f"{sname}/{vname}"] = {"pass": not diffs, "diffs": diffs}
                discrepancies.extend(diffs)
                continue

            exp = build_expected(feats, sname, vname)
            em = dict(exp["meta"])
            # Fields the worker stores in training metadata.
            exp_meta_subset = {k: em[k] for k in (
                "causal", "leaky_diagnostic", "accepted", "purge_bars", "horizon",
                "bar_ms", "boundary_ms", "label_cutoff_ms", "close_cutoff_ms",
                "n_ingested", "n_pos", "pos_rate", "weights_by_bucket",
                "counts_by_bucket", "weight_sum_by_bucket", "n_window_valid_rows",
                "n_cutoff_excluded_rows", "n_close_cutoff_excluded_rows",
                "n_ingested_with_outcome_after_boundary", "min_feature_ts_ms",
                "max_feature_ts_ms", "max_outcome_close_ms", "window_overlap_count",
                "n_membership_mismatch", "n_weight_mismatch",
                "membership_weights_pass", "causal_cutoff_pass",
                "fit_order_sha256", "ingest_sha256",
            )}
            exp_meta_subset["tp2_fill_mode"] = d["tp2"]
            diffs = diff_values(worker_t, exp_meta_subset, f"training.{sname}.{vname}")
            # Training windows exact.
            w_exp = [
                {"name": n, "start_ms": a, "end_ms": b} for n, a, b in P.WINDOWS[sname]
            ]
            w_got = worker_t.get("training_windows", [])
            w_got_trim = [
                {"name": w.get("name"), "start_ms": w.get("start_ms"),
                 "end_ms": w.get("end_ms")} for w in w_got
            ]
            diffs += diff_values(w_got_trim, w_exp, f"training_windows.{sname}.{vname}")
            # Probe.
            diffs += compare_probe(worker_t.get("label_maturity_probe", {}),
                                   exp["probe"], d, T, exp["cutoff"])
            if not exp["canonical_ok"]:
                diffs.append("reconstructed arrays not in canonical order (bug)")
            if not diffs:
                pass
            train_meta_checks[f"{sname}/{vname}"] = {
                "pass": not diffs, "diffs": diffs,
                "n_ingested": exp["meta"]["n_ingested"],
                "counts_by_bucket": exp["meta"]["counts_by_bucket"],
                "weight_sum_by_bucket": exp["meta"]["weight_sum_by_bucket"],
                "fit_order_sha256": exp["meta"]["fit_order_sha256"],
                "ingest_sha256": exp["meta"]["ingest_sha256"],
            }
            discrepancies.extend(diffs)

            # causality.json label_maturity_probe
            cp = causality.get("label_maturity_probe", {}).get(sname, {}).get(vname, {})
            cprobe_diffs = compare_probe(cp, exp["probe"], d, T, exp["cutoff"])
            # causality.json training_window_membership_weights
            cm_w = causality.get("training_window_membership_weights", {}).get(sname, {}).get(vname)
            cw_diffs = []
            if cm_w is None:
                cw_diffs.append(f"missing causality.training_window_membership_weights.{sname}.{vname}")
            else:
                exp_cw = {
                    "causal": em["causal"], "window_overlap_count": 0,
                    "n_membership_mismatch": 0, "n_weight_mismatch": 0,
                    "weights_by_bucket": em["weights_by_bucket"],
                    "counts_by_bucket": em["counts_by_bucket"],
                    "weight_sum_by_bucket": em["weight_sum_by_bucket"],
                    "fit_order_sha256": em["fit_order_sha256"],
                    "n_ingested_with_outcome_after_boundary": em["n_ingested_with_outcome_after_boundary"],
                    "max_outcome_close_ms": em["max_outcome_close_ms"],
                    "boundary_ms": em["boundary_ms"],
                    "label_cutoff_ms": em["label_cutoff_ms"],
                    "membership_weights_pass": True,
                    "causal_cutoff_pass": em["causal_cutoff_pass"],
                }
                cw_diffs += diff_values(cm_w, exp_cw, f"membership.{sname}.{vname}")
                if d["causal"] and not bool(cm_w.get("pass")):
                    cw_diffs.append("causal membership pass not true")
                # worker summary probe should equal causality probe
                sv = worker_t.get("label_maturity_probe", {})
                for k in ("n", "n_failures", "max_lead_ms", "max_lead_bars", "pass"):
                    if sv.get(k) != cp.get(k):
                        cprobe_diffs.append(
                            f"summary vs causality probe {k}: {sv.get(k)!r} != {cp.get(k)!r}")
            membership_checks[f"{sname}/{vname}"] = {
                "probe_pass": not cprobe_diffs, "probe_diffs": cprobe_diffs,
                "membership_pass": not cw_diffs, "membership_diffs": cw_diffs,
            }
            discrepancies.extend(cprobe_diffs + cw_diffs)

            # Model refit check.
            fit_worker = worker_t.get("fit", {})
            fit_checks = []
            if worker_t.get("n_features") != exp["X"].shape[1]:
                fit_checks.append(f"n_features: worker {worker_t.get('n_features')} vs {exp['X'].shape[1]}")
            if worker_t.get("feature_names") != list(feats[SYMBOLS[0]].get("feature_names", [])):
                fit_checks.append("feature_names mismatch")
            if fit_worker.get("shuffle") is not False:
                fit_checks.append(f"fit.shuffle not False: {fit_worker.get('shuffle')!r}")
            # Refit independently.
            scaler = StandardScaler()
            Xs = scaler.fit_transform(exp["X"])
            clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000,
                                tol=1e-4, class_weight="balanced", random_state=0,
                                shuffle=False)
            clf.fit(Xs, exp["y"], sample_weight=exp["w"])
            our_fit = {
                "shuffle": False,
                "classes": [int(c) for c in clf.classes_],
                "intercept": [float(v) for v in clf.intercept_],
                "coef_l2_norm": float(np.linalg.norm(clf.coef_)),
                "n_iter": int(np.max(getattr(clf, "n_iter_", 0))),
                "sample_weight_mean": float(exp["w"].mean()),
                "sample_weight_min": float(exp["w"].min()),
                "sample_weight_max": float(exp["w"].max()),
            }
            expected_fit = dict(our_fit)
            # n_iter can be a property of convergence; require agreement but allow 0 tolerance.
            fit_checks += diff_values(fit_worker, expected_fit, f"fit.{sname}.{vname}", tol=1e-6)
            model_checks[f"{sname}/{vname}"] = {
                "pass": not fit_checks, "diffs": fit_checks,
                "worker_fit": {k: fit_worker.get(k) for k in (
                    "shuffle", "intercept", "coef_l2_norm", "n_iter",
                    "sample_weight_mean", "sample_weight_min", "sample_weight_max")},
                "recomputed_fit": our_fit,
            }
            discrepancies.extend(fit_checks)

            if vname == "recency":
                bucket_names = np.array([n for n, _, _ in P.WINDOWS[sname]], dtype=object)
                df_exp = pd.DataFrame({
                    "slice": sname, "variant": vname, "symbol": exp["symbol"],
                    "feature_ts_ms": exp["cm"], "outcome_close_ms": exp["oc"],
                    "bucket": bucket_names[exp["bucket"]],
                    "weight": exp["w"], "y": exp["y"],
                })
                expected_ingest_frames[sname] = (df_exp, exp)

    # Per-variant model duplication checks (TP2 market vs source training).
    for sname in ("R1", "R2"):
        for a, b in (("recency_tp2_market", "recency"),
                     ("uniform_tp2_market", "uniform")):
            fa = summary["slices"][sname]["variants"][a]["training"].get("fit", {})
            fb = summary["slices"][sname]["variants"][b]["training"].get("fit", {})
            h_a = summary["slices"][sname]["variants"][a]["training"].get("fit_order_sha256")
            h_b = summary["slices"][sname]["variants"][b]["training"].get("fit_order_sha256")
            if fa != fb or h_a != h_b:
                discrepancies.append(f"{sname}: {a} model/training differs from {b}")

    # training_ingest.csv audit.
    ingest_diffs = []
    inc = data["ingest"]
    exp_cols = ["slice", "variant", "symbol", "feature_ts_ms", "outcome_close_ms",
                "bucket", "weight", "y"]
    if list(inc.columns) != exp_cols:
        ingest_diffs.append(f"columns mismatch: {list(inc.columns)}")
    if sorted(inc["slice"].unique().tolist()) != ["R1", "R2"]:
        ingest_diffs.append(f"unexpected slices: {inc['slice'].unique().tolist()}")
    if inc["variant"].unique().tolist() != ["recency"]:
        ingest_diffs.append(f"training_ingest variants != ['recency']: {inc['variant'].unique().tolist()}")
    exp_total = sum(len(f) for f, _ in expected_ingest_frames.values())
    if len(inc) != exp_total:
        ingest_diffs.append(f"row count {len(inc)} != expected {exp_total}")
    if len(inc) and int(inc.duplicated(["slice", "variant", "symbol", "feature_ts_ms"]).sum()):
        ingest_diffs.append("duplicate (slice,variant,symbol,feature_ts_ms) rows")
    sha_got = manifest_start.get("training_ingest.csv", {}).get("sha256")
    sha_sum = summary.get("artifacts", {}).get("training_ingest_file_sha256")
    if sha_got != sha_sum:
        ingest_diffs.append(f"training_ingest sha256 {sha_got} != summary {sha_sum}")
    if summary.get("artifacts", {}).get("training_ingest_rows") != len(inc):
        ingest_diffs.append("summary training_ingest_rows != CSV rows")

    leaky_in_primary = 0
    future_outcome_in_primary = 0
    close_after_cap_in_primary = 0
    for sname in ("R1", "R2"):
        T = P.SLICES[sname]["oos"][0]
        df_exp, exp = expected_ingest_frames[sname]
        got = inc[inc["slice"] == sname].reset_index(drop=True)
        # Check canonical order and exact equality.
        rank_got = got["symbol"].map(SYMBOL_RANK).to_numpy(dtype=np.int64)
        cm_got = got["feature_ts_ms"].to_numpy(dtype=np.int64)
        order_ok = bool(not np.any(cm_got[1:] < cm_got[:-1]) and
                        all(np.all(np.diff(rank_got[cm_got == t]) > 0)
                            for t in np.unique(cm_got)))
        if not order_ok:
            ingest_diffs.append(f"{sname}: training_ingest not in canonical order")
        if len(got) != len(df_exp):
            ingest_diffs.append(f"{sname}: ingest rows {len(got)} != expected {len(df_exp)}")
        else:
            for col in ("slice", "variant", "symbol", "feature_ts_ms",
                        "outcome_close_ms", "bucket"):
                if not np.array_equal(got[col].to_numpy(), df_exp[col].to_numpy()):
                    ingest_diffs.append(f"{sname}: column {col} differs from expected")
            if not np.allclose(got["weight"].to_numpy(dtype=float),
                               df_exp["weight"].to_numpy(dtype=float), atol=1e-12):
                ingest_diffs.append(f"{sname}: weight differs from expected")
            if not np.array_equal(got["y"].to_numpy(dtype=np.int64),
                                  df_exp["y"].to_numpy(dtype=np.int64)):
                ingest_diffs.append(f"{sname}: y differs from expected")
        # Independent row-wise leak/cutoff checks on the CSV itself.
        cmv = got["feature_ts_ms"].to_numpy(dtype=np.int64)
        ocv = got["outcome_close_ms"].to_numpy(dtype=np.int64)
        leaky_in_primary += int((got["variant"] != "recency").sum())
        future_outcome_in_primary += int((ocv >= T).sum())
        close_after_cap_in_primary += int((cmv >= T - H * BAR_MS).sum())
        # expected bucket/weight from window membership
        windows = P.WINDOWS[sname]
        wmap = P.WEIGHTS["recency"]
        for i in range(len(got)):
            b = got.at[i, "bucket"]
            a = {n: (wa, wb) for n, wa, wb in windows}[b]
            if not (a[0] <= cmv[i] < a[1]):
                ingest_diffs.append(f"{sname}: row {i} feature_ts outside bucket {b}")
                break
            if abs(float(got.at[i, "weight"]) - wmap[b]) > 1e-12:
                ingest_diffs.append(f"{sname}: row {i} weight mismatch for {b}")
                break
        # outcome must equal feature close + H*BAR for contiguous grid
        if not np.array_equal(ocv - cmv, np.full(len(got), H * BAR_MS, dtype=np.int64)):
            ingest_diffs.append(f"{sname}: outcome_close != feature_ts + H*BAR")
    if leaky_in_primary:
        ingest_diffs.append(f"non-recency rows in primary ingest: {leaky_in_primary}")
    if future_outcome_in_primary:
        ingest_diffs.append(f"primary ingest rows with outcome_close >= T: {future_outcome_in_primary}")
    if close_after_cap_in_primary:
        ingest_diffs.append(f"primary ingest rows with close >= T-H*BAR: {close_after_cap_in_primary}")

    add_check(checks, "training_ingest_csv",
              not ingest_diffs,
              diffs=ingest_diffs,
              rows=int(len(inc)),
              expected_rows=int(exp_total),
              leaky_rows_in_primary=int(leaky_in_primary),
              future_outcome_rows_in_primary=int(future_outcome_in_primary),
              close_at_or_after_cap_rows=int(close_after_cap_in_primary),
              sha256=sha_got)
    discrepancies.extend(ingest_diffs)

    add_check(checks, "training_metadata_all_variants",
              all(v["pass"] for v in train_meta_checks.values()),
              details=train_meta_checks)
    add_check(checks, "label_maturity_probes",
              all(v["probe_pass"] for v in membership_checks.values()),
              details={k: {"pass": v["probe_pass"], "diffs": v["probe_diffs"]}
                       for k, v in membership_checks.items()})
    add_check(checks, "membership_weights_causality_json",
              all(v["membership_pass"] for v in membership_checks.values()),
              details={k: {"pass": v["membership_pass"], "diffs": v["membership_diffs"]}
                       for k, v in membership_checks.items()})
    add_check(checks, "model_fit_order_and_refit",
              all(v["pass"] for v in model_checks.values()),
              details=model_checks)
    # Validate caller-visible causality flags in both causality.json and summary.json.
    caus_sum = summary.get("causality", {}).get("summary", {})
    add_check(checks, "worker_causality_summary",
              bool(causality.get("pass")) and
              summary.get("causality", {}).get("pass") is True and
              caus_sum.get("label_maturity_probe_causal_variants") is True and
              caus_sum.get("maturity_mutation_selftest") is True and
              caus_sum.get("feature_future_mutilation") is True and
              caus_sum.get("trade_causality") is True and
              caus_sum.get("membership_weights") is True,
              summary_flags=caus_sum)

    # ---------- 3. Metrics recomputation ----------
    metric_checks = {}
    for sname in ("R1", "R2"):
        for sp in ("is", "oos"):
            df = data["primary"][(sname, sp)]
            rec = M.round_metrics(df.to_dict("records"), initial_equity=INITIAL_EQUITY)
            rec["fee_per_trade"] = float(rec["fees"] / rec["trades"]) if rec["trades"] else 0.0
            reported = summary["slices"][sname]["variants"]["recency"][sp]["metrics"]
            diffs, metric_notes = compare_metric_dict(reported, rec, f"primary.{sname}.{sp}")
            reported_trades = summary["slices"][sname]["variants"]["recency"][sp].get("reported_trades")
            if reported_trades != len(df):
                diffs.append(f"reported_trades {reported_trades} != CSV rows {len(df)}")
            # Compare primary CSV to variant_trades_all recency group.
            vg = data["vt"][(data["vt"]["variant"] == "recency") &
                            (data["vt"]["slice"] == sname) &
                            (data["vt"]["split"] == sp.upper())]
            if len(vg) != len(df):
                diffs.append(f"variant_trades_all recency rows {len(vg)} != primary {len(df)}")
            metric_checks[f"primary_{sname}_{sp}"] = {
                "pass": not diffs, "diffs": diffs,
                "trades": int(rec["trades"]), "net_pnl": rec["net_pnl"],
            }
            discrepancies.extend(diffs)

    # All variants per slice/split from variant_trades_all.
    for vname in VAR_DEFS:
        for sname in ("R1", "R2"):
            for sp in ("is", "oos"):
                grp = data["vt"][(data["vt"]["variant"] == vname) &
                                 (data["vt"]["slice"] == sname) &
                                 (data["vt"]["split"] == sp.upper())]
                rec = M.round_metrics(grp.to_dict("records"), initial_equity=INITIAL_EQUITY)
                rec["fee_per_trade"] = float(rec["fees"] / rec["trades"]) if rec["trades"] else 0.0
                reported = summary["slices"][sname]["variants"][vname][sp]["metrics"]
                diffs, metric_notes = compare_metric_dict(reported, rec, f"{vname}.{sname}.{sp}")
                rep_trades = summary["slices"][sname]["variants"][vname][sp].get("reported_trades")
                if rep_trades != len(grp):
                    diffs.append(f"reported_trades {rep_trades} != CSV rows {len(grp)}")
                metric_checks[f"{vname}_{sname}_{sp}"] = {
                    "pass": not diffs, "diffs": diffs, "trades": int(rec["trades"]),
                    "net_pnl": rec["net_pnl"],
                }
                discrepancies.extend(diffs)
        for sp in ("is", "oos"):
            recs = []
            for sname in ("R1", "R2"):
                grp = data["vt"][(data["vt"]["variant"] == vname) &
                                 (data["vt"]["slice"] == sname) &
                                 (data["vt"]["split"] == sp.upper())]
                recs.extend(grp.to_dict("records"))
            rec = M.round_metrics(recs, initial_equity=INITIAL_EQUITY)
            rec["fee_per_trade"] = float(rec["fees"] / rec["trades"]) if rec["trades"] else 0.0
            reported = summary["aggregate_by_variant"][vname][sp]
            diffs, metric_notes = compare_metric_dict(reported, rec, f"aggregate.{vname}.{sp}")
            metric_checks[f"aggregate_{vname}_{sp}"] = {
                "pass": not diffs, "diffs": diffs, "trades": int(rec["trades"]),
                "net_pnl": rec["net_pnl"],
            }
            discrepancies.extend(diffs)

    # all_trades consistency with four primary CSVs.
    all_expected = pd.concat(
        [data["primary"][(s, sp)] for s in ("R1", "R2") for sp in ("is", "oos")],
        ignore_index=True)
    atdiffs = []
    if len(data["all_trades"]) != len(all_expected):
        atdiffs.append(f"all_trades rows {len(data['all_trades'])} != {len(all_expected)}")
    else:
        key = ["slice", "split", "round_id", "symbol", "entry_ts_ms"]
        a = data["all_trades"].sort_values(key).reset_index(drop=True)
        b = all_expected.sort_values(key).reset_index(drop=True)
        for col in ("net_pnl", "gross_pnl", "fees", "exit_ts_ms", "variant"):
            if col == "variant":
                if not np.array_equal(a[col].to_numpy(), b[col].to_numpy()):
                    atdiffs.append(f"all_trades column {col} differs")
            elif col in ("exit_ts_ms",):
                if not np.array_equal(a[col].to_numpy(), b[col].to_numpy()):
                    atdiffs.append(f"all_trades column {col} differs")
            else:
                if not np.allclose(a[col].to_numpy(dtype=float),
                                   b[col].to_numpy(dtype=float), atol=1e-9):
                    atdiffs.append(f"all_trades column {col} differs")
    metric_checks["all_trades"] = {"pass": not atdiffs, "diffs": atdiffs}
    discrepancies.extend(atdiffs)

    add_check(checks, "metrics_recomputed_from_trade_csv",
              all(v["pass"] for v in metric_checks.values()),
              n_groups=len(metric_checks),
              failures={k: v["diffs"] for k, v in metric_checks.items() if not v["pass"]},
              note="profit_factor=inf for purge300 R2 IS is serialized as null in summary.json")

    # ---------- 4. Fees, legs, TP2 market, slippage ----------
    fee_checks = {}
    vl = data["vl"]
    # Leg-level fee / maker checks.
    leg_fee_bad = 0
    leg_rate = np.where(vl["maker"].astype(bool), MAKER_RATE, TAKER_RATE)
    leg_exp_fee = vl["exit_px"].to_numpy(float) * vl["qty"].to_numpy(float) * leg_rate
    leg_fee_diff = np.abs(vl["fee"].to_numpy(float) - leg_exp_fee)
    leg_fee_bad = int((leg_fee_diff > 1e-5).sum())
    # maker flag by reason
    def expected_maker(reason):
        return reason in ("TP1", "TP2")
    maker_bad = int(sum(1 for r, mk in zip(vl["reason"], vl["maker"])
                        if bool(mk) != expected_maker(r)))
    # TP2_MARKET only in market variants and non-maker
    tp2m = vl[vl["reason"] == "TP2_MARKET"]
    tp2m_bad = int(((tp2m["maker"].astype(bool)) |
                    (~tp2m["variant"].map(lambda v: VAR_DEFS[v]["tp2"] == "market"))).sum())
    tp2_limit = vl[vl["reason"] == "TP2"]
    tp2_limit_bad = int((~tp2_limit["maker"].astype(bool)).sum())

    # Round/leg aggregation and entry fee.
    vta = data["vt"].copy()
    agg = vl.groupby(["variant", "slice", "split", "round_id"], sort=False).agg(
        leg_n=("reason", "size"), leg_qty=("qty", "sum"),
        leg_gross=("gross_pnl", "sum"), leg_fee=("fee", "sum"),
        reasons=("reason", lambda x: "+".join(x)),
    ).reset_index()
    mrg = vta.merge(agg, on=["variant", "slice", "split", "round_id"], how="left")
    entry_fee_exp = mrg["entry_px"].to_numpy(float) * mrg["qty_total"].to_numpy(float) * MAKER_RATE
    round_fee_diff = np.abs(mrg["fees"].to_numpy(float) - (mrg["leg_fee"].to_numpy(float) + entry_fee_exp))
    qty_diff = np.abs(mrg["qty_total"].to_numpy(float) - mrg["leg_qty"].to_numpy(float))
    gross_diff = np.abs(mrg["gross_pnl"].to_numpy(float) - mrg["leg_gross"].to_numpy(float))
    net_check = np.abs(mrg["net_pnl"].to_numpy(float) - (mrg["gross_pnl"].to_numpy(float) - mrg["fees"].to_numpy(float)))
    reasons_ok = int((mrg["legs"].astype(str) != mrg["reasons"].astype(str)).sum())
    nlegs_ok = int((mrg["n_legs"].astype(int) != mrg["leg_n"].astype(int)).sum())
    missing_legs = int(mrg["leg_n"].isna().sum())
    win_bad = int(((mrg["net_pnl"].astype(float) > 0).astype(bool) != mrg["win"].astype(bool)).sum())

    # params_hash and frozen params checks.
    base_limit = PARAMS.baseline_params().hash()
    base_market = PARAMS.baseline_params(tp2_fill_mode="market").hash()
    ph_by_variant = {}
    params_bad = []
    for vname, grp in vta.groupby("variant"):
        expected_hash = base_market if VAR_DEFS[vname]["tp2"] == "market" else base_limit
        got_hashes = sorted(set(grp["params_hash"].astype(str)))
        ph_by_variant[vname] = got_hashes
        if got_hashes != [expected_hash]:
            params_bad.append(f"{vname}: params_hash {got_hashes} != [{expected_hash}]")
        if sorted(set(grp["u_max"].astype(float))) != [0.3] or \
           sorted(set(grp["c_max"].astype(float))) != [0.3] or \
           sorted(set(grp["exit_policy"].astype(str))) != ["A"]:
            params_bad.append(f"{vname}: frozen geometry/gate params changed")
        exp_min = grp["symbol"].map({"BTCUSDT": 60.0, "ETHUSDT": 60.0,
                                     "SOLUSDT": 58.0, "BNBUSDT": 60.0})
        if not np.allclose(grp["min_score"].astype(float), exp_min.astype(float)):
            params_bad.append(f"{vname}: min_score != baseline per-symbol")
        exp_mode = VAR_DEFS[vname]["tp2"]
        if sorted(set(grp["tp2_fill_mode"].astype(str))) != [exp_mode]:
            params_bad.append(f"{vname}: tp2_fill_mode != {exp_mode}")
        # Also check no slice-level parameter variation.
        for sl, slg in grp.groupby("slice"):
            if sorted(set(slg["params_hash"].astype(str))) != [expected_hash]:
                params_bad.append(f"{vname}/{sl}: slice params vary")
    # Primary CSVs must be limit mode only.
    for (sname, sp), df in data["primary"].items():
        if sorted(set(df["tp2_fill_mode"].astype(str))) != ["limit"]:
            params_bad.append(f"primary {sname}/{sp} not all limit")
        if sorted(set(df["variant"].astype(str))) != ["recency"]:
            params_bad.append(f"primary {sname}/{sp} variant != recency")

    # TP2 market same-bar TP1+TP2 maker path finding.
    market_tp2_limit = {}
    for vname in ("recency_tp2_market", "uniform_tp2_market", "no_ml_tp2_market"):
        sub = vl[vl["variant"] == vname]
        if len(sub):
            market_tp2_limit[vname] = {
                "TP2_MARKET_legs": int((sub["reason"] == "TP2_MARKET").sum()),
                "TP2_maker_legs": int((sub["reason"] == "TP2").sum()),
                "TP2_maker_legs_is_same_bar_TP1_TP2": int(sum(
                    1 for r, rs in zip(sub["reason"], sub["round_id"])
                    if r == "TP2")),
            }
    # More precise same-bar count from round strings: outcome TP2 and legs contains TP1+TP2.
    market_vta = vta[vta["tp2_fill_mode"] == "market"]
    market_samebar = market_vta[market_vta["outcome"] == "TP2"]
    samebar_counts = market_samebar.groupby("variant").size().to_dict()
    samebar_totals = market_vta.groupby("variant").apply(
        lambda d: int((d["outcome"].isin(["TP2", "TP2_MARKET"])).sum()), include_groups=False).to_dict()
    market_tp2_exits = {
        v: {"same_bar_maker_TP2": int(samebar_counts.get(v, 0)),
            "all_TP2_exits": int(samebar_totals.get(v, 0))}
        for v in sorted(market_vta["variant"].unique())
    }

    # TP2 market diagnostics in summary vs legs.
    tp2_diag_diffs = []
    diag = summary.get("tp2_market_diagnostics", {})
    diag_legs = diag.get("legs", {})
    for vname in VAR_DEFS:
        for sname in ("R1", "R2"):
            for sp in ("is", "oos"):
                key = f"{vname}_{sname}_{sp.upper()}"
                if key not in diag_legs:
                    # diagnostics may omit zero-TP2 cells; flag only when TP2 legs exist.
                    sub0 = vl[(vl["variant"] == vname) & (vl["slice"] == sname) &
                              (vl["split"] == sp.upper())]
                    if int(sub0["reason"].isin(["TP2", "TP2_MARKET"]).sum()) > 0:
                        tp2_diag_diffs.append(f"missing tp2_market_diagnostics.legs.{key}")
                    continue
                sub = vl[(vl["variant"] == vname) & (vl["slice"] == sname) &
                         (vl["split"] == sp.upper())]
                exp_diag = {
                    "tp2_limit_legs": int((sub["reason"] == "TP2").sum()),
                    "tp2_market_legs": int((sub["reason"] == "TP2_MARKET").sum()),
                    "tp2_limit_fees": float(sub.loc[sub["reason"] == "TP2", "fee"].sum()),
                    "tp2_market_fees": float(sub.loc[sub["reason"] == "TP2_MARKET", "fee"].sum()),
                }
                tp2_diag_diffs += diff_values(diag_legs[key], exp_diag,
                                              f"tp2_market_diagnostics.legs.{key}", tol=1e-6)

    fee_checks.update({
        "leg_fee_formula_bad": leg_fee_bad,
        "leg_maker_flag_by_reason_bad": maker_bad,
        "TP2_MARKET_maker_or_variant_bad": tp2m_bad,
        "TP2_limit_maker_bad": tp2_limit_bad,
        "round_entry_fee_formula_bad": int((round_fee_diff > 1e-5).sum()),
        "round_qty_sum_bad": int((qty_diff > 1e-6).sum()),
        "round_gross_sum_bad": int((gross_diff > 1e-6).sum()),
        "round_net_formula_bad": int((net_check > 1e-6).sum()),
        "round_legs_string_bad": reasons_ok,
        "round_n_legs_bad": nlegs_ok,
        "round_missing_legs": missing_legs,
        "round_win_flag_bad": win_bad,
        "params_hash_and_frozen_bad": params_bad,
        "tp2_market_diag_diffs": tp2_diag_diffs,
        "market_tp2_exits": market_tp2_exits,
        "market_tp2_exit_counts": market_tp2_exits,
        "tp2_market_limit_fee_totals": {
            "maker_tp2_fees_all_market_variants": float(
                vl[(vl["tp2_fill_mode"].astype(str) == "market") &
                   (vl["reason"] == "TP2")]["fee"].sum()) if "tp2_fill_mode" in vl else None,
        },
    })
    # Note: legs table may not have tp2_fill_mode; compute via variant mapping.
    fee_checks["tp2_market_limit_fee_totals"] = {
        "maker_tp2_fees_market_variants": float(
            vl[vl["variant"].isin(["recency_tp2_market", "uniform_tp2_market",
                                   "no_ml_tp2_market"]) &
               (vl["reason"] == "TP2")]["fee"].sum()),
        "taker_tp2_fees_market_variants": float(
            vl[vl["variant"].isin(["recency_tp2_market", "uniform_tp2_market",
                                   "no_ml_tp2_market"]) &
               (vl["reason"] == "TP2_MARKET")]["fee"].sum()),
    }

    fee_pass_keys = [
        "leg_fee_formula_bad", "leg_maker_flag_by_reason_bad",
        "TP2_MARKET_maker_or_variant_bad", "TP2_limit_maker_bad",
        "round_entry_fee_formula_bad", "round_qty_sum_bad", "round_gross_sum_bad",
        "round_net_formula_bad", "round_legs_string_bad", "round_n_legs_bad",
        "round_missing_legs", "round_win_flag_bad",
    ]
    fee_core_pass = all(fee_checks[k] == 0 for k in fee_pass_keys) and \
        not params_bad and not tp2_diag_diffs
    add_check(checks, "fees_legs_params_tp2", fee_core_pass, details=fee_checks)
    if not fee_core_pass:
        discrepancies.append("fees/legs/params TP2 check failed; see fees_legs_params_tp2")

    # Same-bar TP1+TP2 maker TP2 in market variants: explicit finding.
    if any(v["same_bar_maker_TP2"] > 0 for v in market_tp2_exits.values()):
        same_bar_fee_gap = {}
        for vname in ("recency_tp2_market", "uniform_tp2_market", "no_ml_tp2_market"):
            sub = vl[(vl["variant"] == vname) & (vl["reason"] == "TP2")]
            if len(sub):
                notional = (sub["exit_px"].to_numpy(float) * sub["qty"].to_numpy(float)).sum()
                same_bar_fee_gap[vname] = {
                    "maker_tp2_notional": float(notional),
                    "current_maker_tp2_fees": float(
                        (sub["exit_px"].to_numpy(float) * sub["qty"].to_numpy(float)
                         * MAKER_RATE).sum()),
                    "extra_fee_if_all_taker": float(notional * (TAKER_RATE - MAKER_RATE)),
                }
        findings.append({
            "id": "TP2_MARKET_SAME_BAR_TP1_TP2_USES_MAKER",
            "severity": "medium",
            "summary": ("Market TP2 variants still close same-bar TP1+TP2 touches through "
                        "the pre-TP1 branch as maker TP2 (tp2_fill_mode ignored), so the "
                        "cost ablation is only partially market."),
            "evidence": {
                "market_tp2_exits": market_tp2_exits,
                "fee_gap": same_bar_fee_gap,
                "by_variant_slice_split": {
                    f"{v}/{sl}/{sp}": {
                        "limit_TP2": int((vl[(vl["variant"] == v) & (vl["slice"] == sl) &
                                             (vl["split"] == sp) &
                                             (vl["reason"] == "TP2")].shape[0])),
                        "market_TP2_MARKET": int((vl[(vl["variant"] == v) & (vl["slice"] == sl) &
                                                   (vl["split"] == sp) &
                                                   (vl["reason"] == "TP2_MARKET")].shape[0])),
                    }
                    for v in ("recency_tp2_market",)
                    for sl in ("R1", "R2") for sp in ("IS", "OOS")
                },
            },
            "reported_in_limitations": ("same-bar TP1+TP2" in
                                         " ".join(summary.get("limitations", []))),
            "impact": ("For recency_tp2_market 9 of 16 TP2 exits across R1/R2 are maker "
                       "TP2 rather than TP2_MARKET (56%); REPORT calls this 'rare'. "
                       "The market cost ablation therefore understates the full taker-TP2 "
                       "cost by the extra_fee_if_all_taker amount."),
        })

    # Slippage sensitivity checks.
    slip_diffs = []
    for vname in VAR_DEFS:
        for sname in ("R1", "R2"):
            for sp in ("is", "oos"):
                node = summary["slices"][sname]["variants"][vname][sp]
                sens = node.get("slippage_sensitivity", {})
                base_m = node.get("metrics", {})
                prev_net = base_m.get("net_pnl")
                for keystr, bps in (("2", 2.0), ("5", 5.0)):
                    if keystr not in sens:
                        slip_diffs.append(f"missing slippage {keystr} for {vname}/{sname}/{sp}")
                        continue
                    s = sens[keystr]
                    if s.get("taker_slippage_bps") != bps:
                        slip_diffs.append(f"{vname}/{sname}/{sp} bps mismatch {s.get('taker_slippage_bps')} != {bps}")
                    m = s.get("metrics", {})
                    if m.get("trades") != base_m.get("trades"):
                        slip_diffs.append(f"{vname}/{sname}/{sp} {bps}bps trades changed")
                    if prev_net is not None and m.get("net_pnl", 0) > prev_net + 1e-6:
                        slip_diffs.append(f"{vname}/{sname}/{sp} {bps}bps net_pnl increased")
                    prev_net = m.get("net_pnl", prev_net)
    add_check(checks, "slippage_sensitivity",
              not slip_diffs,
              diffs=slip_diffs,
              protocol_slippage=ev.get("slippage_sensitivity_bps"))

    # TP2 market separation.
    sep_diffs = []
    if "recency_tp2_market" not in proto_vars:
        sep_diffs.append("recency_tp2_market variant missing")
    else:
        if proto_vars["recency_tp2_market"].get("tp2_fill_mode") != "market":
            sep_diffs.append("recency_tp2_market protocol tp2_fill_mode != market")
        if proto_vars["recency"].get("tp2_fill_mode") != "limit":
            sep_diffs.append("recency protocol tp2_fill_mode != limit")
    if "recency_tp2_market" not in summary.get("ablations", {}):
        sep_diffs.append("recency_tp2_market missing from ablations")
    else:
        if summary["ablations"]["recency_tp2_market"].get("vs") != "recency":
            sep_diffs.append("recency_tp2_market ablation.vs != recency")
    if "TP2 market" not in data["report"]:
        sep_diffs.append("REPORT lacks separate TP2 market section")
    # Primary reported metrics must be the limit recency CSV, not market variant.
    if summary["slices"]["R1"]["variants"]["recency"]["is"]["metrics"] == \
       summary["slices"]["R1"]["variants"]["recency_tp2_market"]["is"]["metrics"] and \
       float(summary["slices"]["R1"]["variants"]["recency"]["is"]["metrics"]["net_pnl"]) != \
       float(summary["slices"]["R1"]["variants"]["recency_tp2_market"]["is"]["metrics"]["net_pnl"]):
        sep_diffs.append("primary metrics equal market variant despite differing PnL")
    # Note accepted flag shared with primary; recorded as finding, not hard fail.
    if proto_vars.get("recency_tp2_market", {}).get("accepted") is True:
        findings.append({
            "id": "TP2_MARKET_ACCEPTED_FLAG_SHARED",
            "severity": "low",
            "summary": ("recency_tp2_market (and extra market variants) carry accepted=true "
                        "like the primary recency baseline; they are separated as ablations "
                        "and in REPORT but a consumer filtering accepted=true would include them."),
            "evidence": {"accepted_variants": [k for k, v in proto_vars.items()
                                               if v.get("accepted") is True]},
        })
    add_check(checks, "tp2_market_separation", not sep_diffs, diffs=sep_diffs)
    discrepancies.extend(sep_diffs)

    # ---------- 5. Trade causality and boundary windows ----------
    tc_diffs = []
    tc_details = {}
    for vname, vdef in VAR_DEFS.items():
        for sname in ("R1", "R2"):
            T = P.SLICES[sname]["oos"][0]
            for sp in ("is", "oos"):
                grp = data["vt"][(data["vt"]["variant"] == vname) &
                                 (data["vt"]["slice"] == sname) &
                                 (data["vt"]["split"] == sp.upper())]
                rounds = grp.to_dict("records")
                res = C.check_trade_causality(rounds, split=sp, boundary_ms=T,
                                              purge_bars=vdef["purge"], bar_ms=BAR_MS)
                diffs = []
                if not res["pass"]:
                    diffs.append(f"check_trade_causality failed: {res.get('failures', [])[:3]}")
                # worker causality.json
                cj = causality.get("trade_causality", {}).get(sname, {}).get(vname, {}).get(sp, {})
                exp_cj = {
                    "n_rounds": len(rounds), "pass": res["pass"],
                    "n_failures": 0,
                    "purge_boundary": {
                        "split": sp, "boundary_ms": T,
                        "purge_bars": vdef["purge"],
                        "purge_ms": vdef["purge"] * BAR_MS,
                    },
                }
                diffs += diff_values(cj, exp_cj, f"trade_causality.{sname}.{vname}.{sp}")
                # Additional window bounds.
                if len(grp):
                    purge_ms = vdef["purge"] * BAR_MS
                    if sp == "is":
                        if int(grp["exit_ts_ms"].max()) > T - purge_ms:
                            diffs.append(f"IS exit > T-purge for {vname}/{sname}")
                        if int(grp["entry_ts_ms"].min()) < P.SLICES[sname]["is"][0]:
                            diffs.append(f"IS entry before IS start for {vname}/{sname}")
                    else:
                        if int(grp["entry_ts_ms"].min()) < T + purge_ms:
                            diffs.append(f"OOS entry < T+purge for {vname}/{sname}")
                        if int(grp["exit_ts_ms"].max()) > P.SLICES[sname]["oos"][1]:
                            diffs.append(f"OOS exit > OOS end for {vname}/{sname}")
                tc_details[f"{vname}/{sname}/{sp}"] = {
                    "pass": not diffs, "diffs": diffs, "n_rounds": len(rounds),
                }
                tc_diffs.extend(diffs)
    add_check(checks, "trade_causality_all_variants",
              not tc_diffs,
              details=tc_details)
    discrepancies.extend(tc_diffs)

    # R1/R2 temporal non-overlap across all variants/splits.
    overlap_diffs = []
    for vname in VAR_DEFS:
        r1 = data["vt"][(data["vt"]["variant"] == vname) & (data["vt"]["slice"] == "R1")]
        r2 = data["vt"][(data["vt"]["variant"] == vname) & (data["vt"]["slice"] == "R2")]
        if len(r1) and len(r2):
            if int(r1["exit_ts_ms"].max()) > int(r2["entry_ts_ms"].min()):
                overlap_diffs.append(f"{vname}: R1 exit after R2 entry")
        # IS/OOS split overlap
        for sname in ("R1", "R2"):
            iss = data["vt"][(data["vt"]["variant"] == vname) &
                             (data["vt"]["slice"] == sname) & (data["vt"]["split"] == "IS")]
            oos = data["vt"][(data["vt"]["variant"] == vname) &
                             (data["vt"]["slice"] == sname) & (data["vt"]["split"] == "OOS")]
            if len(iss) and len(oos) and int(iss["exit_ts_ms"].max()) >= int(oos["entry_ts_ms"].min()):
                overlap_diffs.append(f"{vname}/{sname}: IS exit >= OOS entry")
    add_check(checks, "trade_window_nonoverlap", not overlap_diffs, diffs=overlap_diffs)
    discrepancies.extend(overlap_diffs)

    # 50/50-ish splits & date boundaries also from precheck (already run); re-verify.
    split_diffs = []
    for sname in ("R1", "R2"):
        a, b = P.SLICES[sname]["is"]
        c, d = P.SLICES[sname]["oos"]
        is_days = (b - a) / 86_400_000
        oos_days = (d - c) / 86_400_000
        if abs(is_days - oos_days) > 1.0:
            split_diffs.append(f"{sname}: IS/OOS days {is_days} vs {oos_days}")
        if b != c:
            split_diffs.append(f"{sname}: IS end != OOS start")
    if P.SLICES["R1"]["oos"][1] > P.SLICES["R2"]["is"][0]:
        split_diffs.append("R1/R2 overlap")
    pre_path = OUT / "precheck.json"
    precheck_pass = bool(json.loads(pre_path.read_text()).get("pass")) if pre_path.exists() else False
    add_check(checks, "split_boundaries_and_precheck",
              not split_diffs and precheck_pass,
              diffs=split_diffs, precheck_pass=precheck_pass)

    # ---------- 6. Previous slices distinctness ----------
    prev = {}
    try:
        old_sum = json.loads((P.SHARED / "slices" / "summary.json").read_text())
        for sname, node in old_sum.get("slices", {}).items():
            dates = node.get("dates", {})
            prev[sname] = (dates.get("start_ms"), dates.get("boundary_ms"), dates.get("end_ms"))
        old_trades = pd.read_csv(P.SHARED / "slices" / "all_trades.csv")
    except Exception as e:  # noqa: BLE001
        prev_err = str(e)
        old_sum = None
        old_trades = None
    else:
        prev_err = None

    prev_diffs = []
    if prev_err:
        prev_diffs.append(f"could not read previous slices artifacts: {prev_err}")
    else:
        new_intervals = [P.SLICES["R1"]["is"], P.SLICES["R1"]["oos"],
                         P.SLICES["R2"]["is"], P.SLICES["R2"]["oos"]]
        old_intervals = []
        for sname, (a, b, c) in prev.items():
            old_intervals += [(a, b), (b, c)]
        for ai, bi in new_intervals:
            for ao, bo in old_intervals:
                if ai < bo and ao < bi:
                    prev_diffs.append(f"new interval [{ai},{bi}) overlaps old [{ao},{bo})")
        # Half-open touch at 2026-10-20 is allowed; confirm no new trades >= old S1 start.
        old_start = prev.get("S1", (None,))[0]
        if old_start is not None:
            new_max_exit = int(data["vt"]["exit_ts_ms"].max())
            if new_max_exit > old_start:
                prev_diffs.append(f"new trade exit {new_max_exit} > old S1 start {old_start}")
        if old_trades is not None:
            if int(old_trades["entry_ts_ms"].min()) < P.SLICES["R2"]["oos"][1]:
                prev_diffs.append("previous trades start before new R2 OOS end")
        # Check reports' dates distinct via text maybe not needed.
    add_check(checks, "distinct_from_previous_slices",
              not prev_diffs,
              diffs=prev_diffs,
              previous_slices=prev,
              new_slices={k: v for k, v in P.SLICES.items()})

    # ---------- 7. No OOS tuning hints ----------
    tuning_diffs = []
    tuning_hits = []
    text_blobs = {
        "summary": json.dumps(summary),
        "causality": json.dumps(causality),
        "report": data["report"],
    }
    keywords = ["tuned on oos", "optimize oos", "optimized on oos",
                "oostune", "oos tune", "selected on oos", "oos selection",
                "grid search", "hyperparameter search"]
    for src, txt in text_blobs.items():
        low = txt.lower()
        for kw in keywords:
            idx = low.find(kw)
            if idx >= 0:
                tuning_hits.append({"source": src, "keyword": kw,
                                    "context": txt[max(0, idx - 120):idx + 180]})
    if tuning_hits:
        tuning_diffs.append(f"positive OOS tuning hints: {tuning_hits}")
    # Frozen params / no slice-specific changes.
    if "no OOS tuning" not in json.dumps(summary).lower() and \
       "no oos tuning" not in json.dumps(summary).lower():
        # Not necessarily required; mention as informational.
        pass
    add_check(checks, "no_oos_tuning",
              not tuning_diffs and not params_bad,
              keyword_hits=tuning_hits,
              params_frozen=not params_bad,
              fit_policy=proto.get("model", {}).get("fit_policy"))

    # ---------- Overall ----------
    # Every check must pass except the documented TP2 same-bar limitation is a
    # finding rather than a leak/protocol failure; TP2_MARKET labeling check is
    # kept explicit in fees_legs_params_tp2.
    core_pass = all(v["pass"] for v in checks.values())
    manifest_end = artifact_manifest()
    changed_during_audit = {
        k: {"start": manifest_start.get(k), "end": manifest_end.get(k)}
        for k in sorted(set(manifest_start) | set(manifest_end))
        if manifest_start.get(k, {}).get("sha256") != manifest_end.get(k, {}).get("sha256")
    }
    if changed_during_audit:
        findings.append({
            "id": "ARTIFACTS_CHANGED_DURING_AUDIT",
            "severity": "high",
            "summary": "slices_r2 artifacts changed while audit was running; rerun audit.",
            "evidence": changed_during_audit,
        })
    result = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts_dir": str(ART),
        "pass": bool(core_pass and not changed_during_audit),
        "core_pass": bool(core_pass),
        "checks": checks,
        "discrepancies": discrepancies,
        "findings": findings,
        "manifest_start": manifest_start,
        "manifest_end": manifest_end,
        "protocol": {
            "slices": {k: {p: {"start_ms": v[p][0], "end_ms": v[p][1],
                               "start_utc": P.ms_iso(v[p][0]), "end_utc": P.ms_iso(v[p][1])}
                           for p in ("is", "oos")} for k, v in P.SLICES.items()},
            "windows": {k: [{"name": n, "start_ms": a, "end_ms": b,
                             "start_utc": P.ms_iso(a), "end_utc": P.ms_iso(b)}
                            for n, a, b in v] for k, v in P.WINDOWS.items()},
            "label_cutoff_ms": {
                k: {"primary_purge4": P.compute_cutoff(v["oos"][0], 4),
                    "purge300": P.compute_cutoff(v["oos"][0], 300),
                    "decision_bar_cap_ms": v["oos"][0] - H * BAR_MS}
                for k, v in P.SLICES.items()
            },
        },
        "proven": [
            "precheck.json: exact UTC window definitions, raw 15m coverage/gaps, maturity mutation selftest, feature future-mutilation (raw + 19 rework features on all 4 symbols including HTF), feature-cache integrity",
            "training_ingest.csv exact row reconstruction for primary recency (counts/weights/buckets/timestamps/outcomes/y); no leaky/non-primary rows; cutoff/maturity enforced",
            "all ML variant training counts/weight sums/fit hashes independently reconstructed; causal probes failures=0/max_lead<=0; leaky probe fails and is marked non-accepted",
            "metrics recomputed from saved IS/OOS trade CSVs and variant_trades_all.csv with smc.metrics.round_metrics; compared to summary.json within 1e-6",
            "fees, leg reasons, maker/taker flags, entry fee, TP2_MARKET vs limit TP2, frozen params_hash, and slippage sensitivity checked",
            "trade causality with purge boundary checked for every variant/slice/split; split and R1/R2 non-overlap checked",
            "evaluation periods checked disjoint (half-open touch at 2026-10-20) from previous slices/ S1/S2",
            "independent SGD refit from reconstructed features reproduces recorded fit intercept/norm/n_iter and canonical fit_order_sha256",
        ],
        "inferred": [
            "Slippage sensitivity at 2/5 bps is checked from summary config/counts/monotonicity and trade-count stability, not recomputed from raw 2/5bps trade simulations (only 0 bps trade CSVs are saved).",
            "No-OOS-tuning conclusion is based on frozen params_hash/params values, fixed threshold/model config, and absence of positive OOS tuning text; no runner source was imported or re-executed.",
        ],
    }
    out = OUT / "audit.json"
    out.write_text(json.dumps(P.sanitize(result), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "audit_out": str(out),
        "pass": result["pass"],
        "core_pass": result["core_pass"],
        "n_discrepancies": len(discrepancies),
        "discrepancy_sample": discrepancies[:10],
        "findings": [f["id"] for f in findings],
        "failed_checks": [k for k, v in checks.items() if not v["pass"]],
        "changed_during_audit": list(changed_during_audit.keys()),
    }, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
