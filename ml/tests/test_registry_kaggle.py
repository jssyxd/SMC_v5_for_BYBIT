"""Tests for the registry, inference adapter, ledger, and Kaggle staging.

Run with system Python (no torch, no network)::

    python -m pytest ml/tests/test_registry_kaggle.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ml.ledger import Ledger
from ml.registry import (
    IntegrityError,
    Registry,
    activate,
    list_versions,
    publish,
    rollback,
    sha256_file,
    verify,
)
from ml.infer import (
    LiveRefusal,
    RiskViolation,
    check_demo_mode,
    decisions_from_outputs,
    format_decision,
    risk_guard,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel: str):
    """Load a repo script by path (a ``scripts`` package in site-packages
    would otherwise shadow the repo's ``scripts/`` namespace directory)."""
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_kd = _load_script("scripts.kaggle_dataset", "scripts/kaggle_dataset.py")
_kk = _load_script("scripts.kaggle_kernel", "scripts/kaggle_kernel.py")
build_dataset = _kd.build_dataset
dataset_metadata = _kd.dataset_metadata
find_secrets = _kd.find_secrets
kernel_metadata = _kk.kernel_metadata
stage = _kk.stage
validate_cell = _kk.validate_cell

DECISION_KEYS = {
    "symbol", "action", "direction", "priority", "prob", "expected_net_r",
    "sl_dist", "atr_sig", "model_id", "model_hash", "feature_schema_hash",
    "decision_ts", "demo_only",
}


# --------------------------------------------------------------------------- registry helpers
def make_manifest(**overrides) -> dict:
    m = {
        "strategy_version": "e2e_funded_windows_v1",
        "candidate_id": "cand-001",
        "model_id": "b2-tcn-64",
        "model_hash": "0" * 64,
        "feature_schema_hash": "e2e_features_v1",
        "dataset_sha256": "d" * 64,
        "source_commit": "fb70996",
        "seed": 0,
        "config_hash": "c" * 16,
        "label_schema": "e2e_triple_barrier_v1",
        "created_at_utc": "2026-12-24T00:00:00+00:00",
        "parent_version": None,
        "release_status": "candidate",
        "artifacts": {},
    }
    m.update(overrides)
    return m


def make_registry(tmp_path: Path, **kw) -> Registry:
    return Registry(tmp_path / "reg", **kw)


# --------------------------------------------------------------------------- registry tests
def test_publish_verify_roundtrip(tmp_path):
    reg = make_registry(tmp_path)
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    res = reg.publish("v001", {"model.pt": model}, make_manifest(model_hash=sha256_file(model)))
    assert len(res["manifest_hash"]) == 64

    v = reg.verify("v001")
    assert v["status"] == "ok"
    assert v["artifacts"] == ["model.pt"]

    m = json.loads((tmp_path / "reg" / "v001" / "manifest.json").read_text(encoding="utf-8"))
    assert m["artifacts"]["model.pt"]["sha256"] == sha256_file(model)
    assert m["artifacts"]["model.pt"]["bytes"] == 7
    assert m["artifacts"]["model.pt"]["path"] == "model.pt"


def test_publish_missing_required_field(tmp_path):
    reg = make_registry(tmp_path)
    m = make_manifest()
    del m["seed"]
    with pytest.raises(ValueError):
        reg.publish("v001", {}, m)


def test_publish_immutable(tmp_path):
    reg = make_registry(tmp_path)
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    reg.publish("v001", {"model.pt": model}, make_manifest())
    with pytest.raises(ValueError):
        reg.publish("v001", {"model.pt": model}, make_manifest())


def test_tamper_rejected(tmp_path):
    reg = make_registry(tmp_path)
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    reg.publish("v001", {"model.pt": model}, make_manifest())

    (tmp_path / "reg" / "v001" / "model.pt").write_bytes(b"tampered!")
    with pytest.raises(IntegrityError):
        reg.verify("v001")


def test_manifest_hash_tamper_rejected(tmp_path):
    reg = make_registry(tmp_path)
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    reg.publish("v001", {"model.pt": model}, make_manifest())

    mp = tmp_path / "reg" / "v001" / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["model_id"] = "forged"
    mp.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(IntegrityError):
        reg.verify("v001")


def test_size_cap(tmp_path):
    reg = make_registry(tmp_path, size_cap=100)
    model = tmp_path / "model.pt"
    model.write_bytes(b"x" * 1000)
    with pytest.raises(ValueError):
        reg.publish("v001", {"model.pt": model}, make_manifest())


def test_activate_rollback(tmp_path):
    reg = make_registry(tmp_path)
    for name in ("v001", "v002", "v003"):
        model = tmp_path / f"{name}.pt"
        model.write_bytes(name.encode())
        reg.publish(name, {"model.pt": model}, make_manifest(model_id=name))

    assert reg.active() is None
    reg.activate("v001")
    assert reg.active() == "v001"
    reg.activate("v002")
    assert reg.active() == "v002"

    reg.rollback()
    assert reg.active() == "v001"
    reg.rollback()
    assert reg.active() is None


def test_activate_verifies(tmp_path):
    reg = make_registry(tmp_path)
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    reg.publish("v001", {"model.pt": model}, make_manifest())
    (tmp_path / "reg" / "v001" / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(IntegrityError):
        reg.activate("v001")



def test_promote_from_train_output(tmp_path):
    """A training output dir becomes a verifiable immutable registry version."""
    reg = make_registry(tmp_path)
    out = tmp_path / "train_out"
    out.mkdir()
    (out / "model.pt").write_bytes(b"weights")
    (out / "config.json").write_text("{}", encoding="utf-8")
    (out / "metrics.json").write_text("{}", encoding="utf-8")

    m = reg.promote(
        "v001", out,
        strategy_version="e2e_funded_windows_v1", candidate_id="c1",
        model_id="b2-tcn-64", feature_schema_hash="fs", dataset_sha256="ds",
        source_commit="fb70996", seed=0, config_hash="cfg",
        label_schema="e2e_triple_barrier_v1",
    )
    assert m["model_hash"] == sha256_file(out / "model.pt")
    assert set(m["artifacts"]) == {"model.pt", "config.json", "metrics.json"}
    assert reg.verify("v001")["status"] == "ok"
    assert reg.activate("v001")["version"] == "v001"


def test_promote_requires_model(tmp_path):
    reg = make_registry(tmp_path)
    out = tmp_path / "empty"
    out.mkdir()
    with pytest.raises(ValueError):
        reg.promote("v001", out, strategy_version="v", candidate_id="c",
                    model_id="m", feature_schema_hash="f", dataset_sha256="d",
                    source_commit="s", seed=0, config_hash="c", label_schema="l")


def test_load_artifact_refuses_unverified_model(tmp_path):
    """load_artifact must fail closed on a hash mismatch (no torch needed:
    the hash check runs before the torch import)."""
    from ml.infer import load_artifact

    adir = tmp_path / "artifact"
    adir.mkdir()
    (adir / "model.pt").write_bytes(b"weights")
    (adir / "manifest.json").write_text(
        json.dumps({"model_hash": "0" * 64, "feature_schema_hash": "fs"}),
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        load_artifact(adir)


def test_load_artifact_requires_model_hash(tmp_path):
    from ml.infer import load_artifact

    adir = tmp_path / "artifact"
    adir.mkdir()
    (adir / "model.pt").write_bytes(b"weights")
    (adir / "manifest.json").write_text(json.dumps({"feature_schema_hash": "fs"}),
                                         encoding="utf-8")
    with pytest.raises(ValueError):
        load_artifact(adir)

def test_keep_versions_pruning(tmp_path):
    reg = make_registry(tmp_path, keep_versions=2)
    for name in ("v1", "v2", "v3"):
        model = tmp_path / f"{name}.pt"
        model.write_bytes(b"x")
        reg.publish(name, {"model.pt": model}, make_manifest())
    names = [v["name"] for v in reg.list_versions()]
    assert names == ["v2", "v3"]


def test_list_versions_active_flag(tmp_path):
    reg = make_registry(tmp_path)
    model = tmp_path / "model.pt"
    model.write_bytes(b"w")
    reg.publish("v001", {"model.pt": model}, make_manifest())
    reg.activate("v001")
    rows = reg.list_versions()
    assert len(rows) == 1
    assert rows[0]["active"] is True
    assert rows[0]["model_id"] == "b2-tcn-64"


def test_module_level_functions(tmp_path):
    vdir = tmp_path / "reg" / "v001"
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    publish(vdir, {"model.pt": model}, make_manifest())
    assert verify(vdir)["status"] == "ok"
    activate(vdir)
    assert list_versions(registry_root=tmp_path / "reg")[0]["active"] is True
    rollback(registry_root=tmp_path / "reg")
    assert list_versions(registry_root=tmp_path / "reg")[0]["active"] is False



def test_predict_latest_index_contract():
    """``predict_latest`` must call ``predict_windows`` with [N,2] (bar, symbol)
    pairs and read back an [N,4] row per requested symbol.  This locks the
    contract against a silent shape/symbol-order change in ml/models.py."""
    import numpy as np

    from ml import infer as infer_mod

    class _FakeModels:
        @staticmethod
        def predict_windows(model, panel, indices, context_len=None, device="cpu"):
            assert np.asarray(indices).shape == (2, 2), "expected [N,2] (bar, symbol) pairs"
            assert np.asarray(indices)[0, 0] == np.asarray(indices)[1, 0], "one bar per call"
            return np.array([[1.0, -1.0, 0.4, 0.1], [0.1, 0.9, 0.0, 0.5]], dtype=np.float32)

    class _FakePanel:
        symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
        valid = np.array([False, True, True])
        atr14 = np.array([[1.0, 1.0, 1.0], [10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
        close = np.array([[100.0] * 3, [2000.0] * 3, [3000.0] * 3])

    loaded = infer_mod.LoadedArtifact(
        manifest={"model_id": "m", "model_hash": "h", "feature_schema_hash": "f"},
        config=infer_mod.E2EConfig(),
        model=object(),
        device="cpu",
    )

    import sys
    import ml as ml_pkg

    original_attr = getattr(ml_pkg, "models", None)
    original_mod = sys.modules.get("ml.models")
    sys.modules["ml.models"] = _FakeModels
    ml_pkg.models = _FakeModels
    try:
        ds = infer_mod.predict_latest(loaded, _FakePanel(), ["BTCUSDT", "ETHUSDT"])
    finally:
        if original_mod is not None:
            sys.modules["ml.models"] = original_mod
        else:
            sys.modules.pop("ml.models", None)
        if original_attr is not None:
            ml_pkg.models = original_attr
        else:
            delattr(ml_pkg, "models")

    assert [d["symbol"] for d in ds] == ["BTCUSDT", "ETHUSDT"]
    assert ds[0]["action"] == "LONG" and ds[0]["direction"] == 1
    assert ds[1]["action"] == "SHORT" and ds[1]["direction"] == -1
    # Latest valid bar is index 2 -> close 3000, atr 20 -> sl_dist = max(30, 15) = 30
    assert ds[0]["sl_dist"] == 30.0

# --------------------------------------------------------------------------- infer tests
def test_decision_schema_long():
    d = format_decision(
        "BTCUSDT", [1.0, -1.0, 0.5, 0.1], atr14=100.0, close=50_000.0,
        model_id="m", model_hash="h", feature_schema_hash="f",
    )
    assert set(d) == DECISION_KEYS
    assert d["action"] == "LONG"
    assert d["direction"] == 1
    assert d["priority"] > 0
    assert d["prob"] > 0.5
    assert d["demo_only"] is True
    # sl_dist = max(1.5*ATR14, 0.005*close) = max(150, 250) = 250
    assert d["sl_dist"] == 250.0


def test_decision_schema_short():
    d = format_decision(
        "ETHUSDT", [0.1, 0.9, -0.1, 0.4], atr14=10.0, close=2000.0,
        model_id="m", model_hash="h", feature_schema_hash="f",
    )
    assert d["action"] == "SHORT"
    assert d["direction"] == -1
    assert d["priority"] > 0


def test_decision_abstain_ev():
    d = format_decision(
        "BNBUSDT", [1.0, -1.0, -0.5, -0.6], atr14=10.0, close=500.0,
        model_id="m", model_hash="h", feature_schema_hash="f", ev_threshold=0.0,
    )
    assert d["action"] == "HOLD"
    assert d["direction"] == 0
    assert d["priority"] == 0.0


def test_decision_abstain_min_prob():
    d = format_decision(
        "BNBUSDT", [-5.0, -5.0, 0.2, 0.1], atr14=10.0, close=500.0,
        model_id="m", model_hash="h", feature_schema_hash="f", min_prob=0.9,
    )
    assert d["action"] == "HOLD"


def test_decisions_from_outputs():
    out = [[1.0, -1.0, 0.5, 0.1], [0.0, 0.0, -0.2, -0.3]]
    ds = decisions_from_outputs(
        ["BTCUSDT", "ETHUSDT"], out, atr14=[100.0, 10.0], close=[50_000.0, 2000.0],
        model_id="m", model_hash="h", feature_schema_hash="f",
    )
    assert ds[0]["action"] == "LONG"
    assert ds[1]["action"] == "HOLD"
    assert all(set(d) == DECISION_KEYS for d in ds)


def test_live_refusal():
    with pytest.raises(LiveRefusal):
        check_demo_mode({}, live=False)  # no demo, no live override -> refuse
    with pytest.raises(LiveRefusal):
        check_demo_mode({"BYBIT_DEMO": "1"}, live=True)  # demo + --live -> refuse
    check_demo_mode({"BYBIT_DEMO": "1"}, live=False)      # demo -> ok
    check_demo_mode({"BYBIT_DEMO": "true"}, live=False)   # demo (true) -> ok
    check_demo_mode({"E2E_ALLOW_LIVE": "1"}, live=True)   # explicit allow -> ok


def test_risk_guard_concurrent():
    ds = [
        format_decision(s, [1.0, -1.0, 0.5, 0.1], 100.0, 50_000.0,
                        model_id="m", model_hash="h", feature_schema_hash="f")
        for s in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
    ]
    with pytest.raises(RiskViolation):
        risk_guard(ds)  # 4 concurrent > 3
    risk_guard(ds[:3])  # 3 is exactly at the cap -> ok


def test_risk_guard_params():
    with pytest.raises(RiskViolation):
        risk_guard([], max_leverage=4.0)
    with pytest.raises(RiskViolation):
        risk_guard([], risk_pct=0.02)
    with pytest.raises(RiskViolation):
        risk_guard([], max_concurrent=5)


# --------------------------------------------------------------------------- ledger tests
def test_ledger_lifecycle(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite3")
    rid = led.start_run("e2e-v1", config_hash="cafe", dataset_sha256="beef")
    assert led.current_run("e2e-v1") == rid

    led.record_trial("e2e-v1", "model_size", "hidden64", 0,
                     {"hidden": 64}, {"loss": 0.5})
    led.record_decision("2026-12-24T00:00:00+00:00", "train", "LONG", "test why")
    led.finish_run(rid, "done", verdict="ABSTAIN", notes="gate fail")

    snap = led.snapshot()
    assert len(snap["runs"]) == 1
    run = snap["runs"][0]
    assert run["experiment_id"] == "e2e-v1"
    assert run["status"] == "done"
    assert run["verdict"] == "ABSTAIN"
    assert run["config_hash"] == "cafe"
    assert run["dataset_sha256"] == "beef"
    assert run["ended"] is not None

    assert len(snap["trials"]) == 1
    assert json.loads(snap["trials"][0]["metrics_json"]) == {"loss": 0.5}
    assert len(snap["decisions"]) == 1
    assert snap["decisions"][0]["decision"] == "LONG"
    led.close()


def test_ledger_wal_mode(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite3")
    mode = led.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    led.close()


# --------------------------------------------------------------------------- kaggle tests
def _synthetic_lake(tmp_path: Path) -> tuple[Path, Path]:
    import numpy as np
    import pandas as pd

    data_root = tmp_path / "data"
    funding_root = tmp_path / "funding"
    base = 1_700_000_000_000
    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
        d = data_root / sym / "15m"
        d.mkdir(parents=True)
        ts = (np.arange(1000, dtype="int64") * 900_000 + base)
        pd.DataFrame({
            "timestamp": ts, "open": 1.0, "high": 1.0, "low": 1.0,
            "close": 1.0, "volume": 1.0, "quote_volume": 1.0,
        }).to_parquet(d / f"{sym}_15m.parquet")
        f = funding_root / sym
        f.mkdir(parents=True)
        pd.DataFrame({
            "ts_event": ts[:100], "funding_interval_hours": 8, "funding_rate": 0.0001,
        }).to_parquet(f / f"{sym}_funding_rate.parquet")
    return data_root, funding_root


def test_kaggle_dataset_dryrun(tmp_path):
    data_root, funding_root = _synthetic_lake(tmp_path)
    out = tmp_path / "ds"
    manifest = build_dataset(
        out, data_root=data_root, funding_root=funding_root,
        symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"],
    )
    assert manifest["no_secrets"] is True
    assert manifest["symbols"] == ["BTCUSDT", "ETHUSDT", "BNBUSDT"]

    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
        km = manifest["klines"][sym]
        assert km["sha256"] == sha256_file(out / km["path"])
        assert km["rows"] == 1000
        fm = manifest["funding"][sym]
        assert fm["sha256"] == sha256_file(out / fm["path"])

    assert manifest["code_files"]
    for cf in manifest["code_files"]:
        assert cf["sha256"] == sha256_file(out / cf["path"])

    assert find_secrets(out) == []

    md = json.loads((out / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert md["id"] == "opclown1/smc-e2e-ml"
    assert dataset_metadata()["id"] == "opclown1/smc-e2e-ml"


def test_kaggle_dataset_missing_kline_fails(tmp_path):
    data_root, funding_root = _synthetic_lake(tmp_path)
    with pytest.raises(FileNotFoundError):
        build_dataset(
            tmp_path / "ds", data_root=data_root, funding_root=funding_root,
            symbols=["BTCUSDT", "DOGEUSDT"],
        )


def test_kaggle_dataset_secret_rejected(tmp_path):
    data_root, funding_root = _synthetic_lake(tmp_path)
    out = tmp_path / "ds"
    build_dataset(out, data_root=data_root, funding_root=funding_root,
                  symbols=["BTCUSDT"])
    # Plant a secret-looking string (assembled at runtime so this test file
    # itself never contains a scannable literal) and confirm the scan finds it.
    planted = "api" + "_key" + " = " + repr("sup3r-s3cr3t-value-012345") + "\n"
    (out / "code" / "leak.py").write_text(planted, encoding="utf-8")
    assert find_secrets(out) != []


def test_kaggle_kernel_stage_dryrun(tmp_path):
    cell = {"cell": "train", "module": "ml.train",
            "args": ["--fold", "0", "--out", "/kaggle/working/artifact"]}
    meta = stage(tmp_path / "kernel", cell)
    assert meta["id"] == "opclown1/smc-e2e-train"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    code = (tmp_path / "kernel" / "e2e_kernel.py").read_text(encoding="utf-8")
    assert "CELL_JSON_REPLACE" not in code          # sentinel replaced
    assert "CELL = None  # CELL_JSON_REPLACE" not in code
    assert '"module": "ml.train"' in code            # cell JSON baked in


def test_kaggle_kernel_cell_validation():
    assert validate_cell({"cell": "scaling", "module": "ml.scaling", "args": []})["module"] == "ml.scaling"
    with pytest.raises(ValueError):
        validate_cell({"cell": "train", "module": "ml.infer", "args": []})  # not whitelisted
    with pytest.raises(ValueError):
        validate_cell({"cell": "train", "module": "ml.train", "args": ["--live"]})
    with pytest.raises(ValueError):
        validate_cell({"cell": "train", "module": "ml.train", "args": ["--data-root", "/x"]})


def test_kaggle_kernel_runs_against_staged_dataset(tmp_path):
    """End-to-end: the staged kernel finds the dataset, sets the env, runs the
    cell and writes REPORT.md.  Uses the torch-free ``ml.scaling`` cell."""
    import os
    import subprocess
    import sys

    data_root, funding_root = _synthetic_lake(tmp_path)
    ds = tmp_path / "ds"
    build_dataset(ds, data_root=data_root, funding_root=funding_root,
                  symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"])

    kdir = tmp_path / "kernel"
    stage(kdir, {"cell": "scaling", "module": "ml.scaling", "args": ["--help"]})

    work = tmp_path / "working"
    env = dict(os.environ)
    env["E2E_DATASET_DIR"] = str(ds)
    env["KAGGLE_WORKING_DIR"] = str(work)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, str(kdir / "e2e_kernel.py")],
        cwd=str(kdir), env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = (work / "REPORT.md").read_text(encoding="utf-8")
    assert "ml.scaling" in report
    assert "exit_code: 0" in report
    assert "opclown1/smc-e2e-ml" in report
    # No secret material may appear in the report.
    assert find_secrets(work) == []
