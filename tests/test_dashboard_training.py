import json
import sqlite3
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from dashboard import snapshot_server as sv


SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    cycle_date_local TEXT NOT NULL,
    started_utc REAL NOT NULL,
    ended_utc REAL,
    status TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    dataset_id TEXT,
    champion_version TEXT,
    candidate_id TEXT,
    verdict TEXT,
    blocker_codes TEXT,
    notes TEXT
);
CREATE TABLE stage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    started_utc REAL NOT NULL,
    ended_utc REAL,
    detail TEXT
);
CREATE TABLE trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    hypothesis_id TEXT NOT NULL,
    family TEXT,
    created_utc REAL NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT,
    metrics TEXT
);
"""


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def state(tmp_path):
    root = tmp_path / "smc-auto"
    root.mkdir()
    conn = sqlite3.connect(root / "ledger.db")
    try:
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO runs (run_id, cycle_date_local, started_utc, ended_utc, status,"
            " config_hash, dataset_id, champion_version, candidate_id, verdict, blocker_codes)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("2026-12-24-runabc", "2026-12-24", 1000.0, 1100.0, "COMPLETE",
             "cfg", "ds", "v-ds-cand1", "cand1", "PASS", "[]"),
        )
        conn.executemany(
            "INSERT INTO stage_events (run_id, stage, status, started_utc, ended_utc)"
            " VALUES (?,?,?,?,?)",
            [
                ("2026-12-24-runabc", "RESEARCH", "COMPLETE", 1000.0, 1010.0),
                ("2026-12-24-runabc", "GATEKEEPER", "COMPLETE", 1010.0, 1020.0),
            ],
        )
        conn.executemany(
            "INSERT INTO trials (run_id, hypothesis_id, family, created_utc, decision, reason)"
            " VALUES (?,?,?,?,?,?)",
            [
                ("2026-12-24-runabc", "H1", "momentum", 1005.0, "evaluated", "why 1"),
                ("2026-12-24-runabc", "H2", "volatility", 1006.0, "evaluated", "why 2"),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    run_dir = root / "runs" / "2026-12-24" / "2026-12-24-runabc"
    _write_json(run_dir / "research_outcome.json", {
        "status": "COMPLETED",
        "candidate_id": "cand1",
        "parameter_diff": {"u_max": 0.40, "min_score": {"BTCUSDT": 0.55}},
        "hypotheses": [
            {"id": "H1", "family": "momentum", "expected_mechanism": "trend follow"},
            {"id": "H2", "family": "volatility", "expected_mechanism": "quiet range"},
        ],
    })
    _write_json(run_dir / "gate_report.json", {
        "candidate_id": "cand1",
        "verdict": "PASS",
        "checks": [
            {"name": "pooled_oos_ev_lcb_gt_zero", "status": "PASS",
             "observed": 0.012, "threshold": 0.0},
            {"name": "holdout_ev_lcb_gt_zero", "status": "FAIL",
             "observed": -0.004, "threshold": 0.0},
            {"name": "pooled_oos_min_trades", "status": "PASS",
             "observed": 120, "threshold": 30},
        ],
        "blocker_codes": [],
    })
    _write_json(root / "runs" / "2026-12-24" / "environment.json", {
        "cycle_date_local": "2026-12-24",
        "agent_cli": {
            "available": True, "binary": "omp", "version": "omp/18.0.11",
        },
    })

    # First version of the day: params live directly in the manifest.
    v1_dir = root / "registry" / "versions" / "v-ds-cand1"
    _write_json(v1_dir / "manifest.json", {
        "strategy_version": "v-ds-cand1",
        "candidate_id": "cand1",
        "created_at_utc": "2026-12-24T03:00:00+00:00",
        "parameter_diff": {"u_max": 0.40, "min_score": {"BTCUSDT": 0.55}},
        "release_status": "APPROVED",
    })
    _write_json(v1_dir / "gate_report.json", {
        "candidate_id": "cand1", "verdict": "PASS",
        "checks": [{"name": "pooled_oos_ev_lcb_gt_zero", "status": "PASS",
                    "observed": 0.012, "threshold": 0.0}],
    })

    # Second version of the day: manifest has no params, fallback to research_outcome.
    _write_json(root / "runs" / "2026-12-24" / "2026-12-24-rundef" / "research_outcome.json", {
        "status": "COMPLETED",
        "candidate_id": "cand2",
        "parameter_diff": {"u_max": 0.45},
        "hypotheses": [],
    })
    _write_json(root / "registry" / "versions" / "v-ds-cand2" / "manifest.json", {
        "strategy_version": "v-ds-cand2",
        "candidate_id": "cand2",
        "created_at_utc": "2026-12-24T04:00:00+00:00",
        "parameter_hash": "abc123",
        "release_status": "APPROVED",
    })
    _write_json(root / "registry" / "active.json", {
        "strategy_version": "v-ds-cand2",
        "activated_at_utc": "2026-12-24T04:05:00+00:00",
    })

    components = tmp_path / "components_status.json"
    _write_json(components, {
        "generated_at": "2026-12-24T04:00:00+00:00",
        "tools": {
            "kaggle": {
                "installed": True, "version": "kagglehub 1.2.3",
                "used_in_cycle": True, "note": "downloaded public dataset",
            },
            "rd_agent": {
                "installed": False, "version": None,
                "used_in_cycle": False, "note": "not installed",
            },
        },
        "workflows": [],
        "prompts": [],
    })
    return root, components


def test_build_training_returns_today_versions_and_components(state):
    root, components = state
    data = sv.build_training(root, components)

    assert data["generated_at"]
    assert data["date"] == "2026-12-24"
    assert data["active_version"] == "V20261224-2"
    assert data["current_params"] == {"u_max": 0.45}

    today = data["today"]
    assert today["cycle_date"] == "2026-12-24"
    assert today["run_id"] == "2026-12-24-runabc"
    assert today["status"] == "COMPLETE"
    assert today["verdict"] == "REJECT"
    assert today["verdict_conflict"] is True
    assert today["gate_checks"] == {
        "total": 3, "failed": 1, "failed_names": ["holdout_ev_lcb_gt_zero"]}
    assert today["candidate_id"] == "cand1"
    assert today["stages"] == [
        {"stage": "RESEARCH", "status": "COMPLETE", "started_utc": 1000.0, "ended_utc": 1010.0},
        {"stage": "GATEKEEPER", "status": "COMPLETE", "started_utc": 1010.0, "ended_utc": 1020.0},
    ]
    assert today["trials"] == 2
    assert today["lcb_rounds"] == 2
    assert today["lcb_checks"] == [
        {"name": "pooled_oos_ev_lcb_gt_zero", "value": 0.012, "threshold": 0.0, "passed": True},
        {"name": "holdout_ev_lcb_gt_zero", "value": -0.004, "threshold": 0.0, "passed": False},
    ]
    assert [h["id"] for h in today["hypotheses"]] == ["H1", "H2"]

    assert today["kaggle"] == {
        "used": True, "installed": True,
        "detail": "kagglehub 1.2.3; downloaded public dataset",
    }
    assert today["rd_agent"] == {
        "used": False, "installed": False,
        "detail": "not installed",
    }
    ra = today["research_agent"]
    assert ra["engine"] == "omp" and ra["installed"] is True and ra["used"] is True
    assert ra["version"] == "omp/18.0.11" and ra["binary"] == "omp"

    versions = data["versions"]
    assert [v["version_label"] for v in versions] == ["V20261224-2", "V20261224"]
    assert [v["strategy_version"] for v in versions] == ["v-ds-cand2", "v-ds-cand1"]
    assert [v["active"] for v in versions] == [True, False]
    assert versions[0]["params"] == {"u_max": 0.45}
    assert versions[0]["verdict"] == "APPROVED"
    assert versions[0]["created_at"] == "2026-12-24T04:00:00+00:00"
    assert versions[1]["params"] == {"u_max": 0.40, "min_score": {"BTCUSDT": 0.55}}
    assert versions[1]["verdict"] == "PASS"
    assert versions[1]["lcb"]["rounds"] == 1
    assert versions[1]["lcb"]["checks"][0]["passed"] is True


def test_build_training_handles_missing_components_and_empty_registry(tmp_path):
    empty = tmp_path / "empty-state"
    empty.mkdir()
    missing_components = tmp_path / "does-not-exist.json"
    data = sv.build_training(empty, missing_components)

    assert data["active_version"] is None
    assert data["current_params"] is None
    assert data["versions"] == []
    assert data["today"]["run_id"] is None
    assert data["today"]["status"] is None
    assert data["today"]["stages"] == []
    assert data["today"]["trials"] == 0
    assert data["today"]["lcb_rounds"] == 0
    assert data["today"]["lcb_checks"] == []
    assert data["today"]["kaggle"]["used"] is False
    assert data["today"]["kaggle"]["installed"] is False
    assert "not found" in data["today"]["kaggle"]["detail"]
    assert data["today"]["rd_agent"]["used"] is False
    assert data["today"]["rd_agent"]["installed"] is False
    assert data["today"]["research_agent"]["engine"] == "omp"


def test_normalize_lcb_checks_accepts_value_threshold_passed_shape():
    checks = sv._normalize_lcb_checks({
        "checks": {
            "ev_lcb_block5d": {"value": 0.02, "threshold": 0.0, "passed": True},
            "ev_lcb_month_cluster": {"value": -0.01, "threshold": 0.0, "passed": False},
            "min_trades": {"value": 100, "threshold": 30, "passed": True},
        }
    })
    assert checks == [
        {"name": "ev_lcb_block5d", "value": 0.02, "threshold": 0.0, "passed": True},
        {"name": "ev_lcb_month_cluster", "value": -0.01, "threshold": 0.0, "passed": False},
    ]
    top_level = sv._normalize_lcb_checks({
        "ev_lcb_block5d": {"value": 0.03, "threshold": 0.0, "passed": True},
    })
    assert top_level == [
        {"name": "ev_lcb_block5d", "value": 0.03, "threshold": 0.0, "passed": True},
    ]


def _get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode())


def test_empty_token_is_denied_by_default(monkeypatch, state):
    root, components = state
    monkeypatch.setenv("SMC_AUTO_STATE", str(root))
    monkeypatch.setenv("SMC_AUTO_COMPONENTS", str(components))
    monkeypatch.delenv("SNAPSHOT_ALLOW_UNAUTH", raising=False)
    monkeypatch.setattr(sv, "TOKEN", "")
    server = sv.make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for path in ("/training", "/status", "/runtime"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                _get(port, path)
            assert exc.value.code == 401
        code, body = _get(port, "/health")
        assert code == 200 and body.get("ok") is True
    finally:
        server.shutdown()
        server.server_close()


def test_empty_token_allowed_only_with_explicit_optin(monkeypatch, state):
    root, components = state
    monkeypatch.setenv("SMC_AUTO_STATE", str(root))
    monkeypatch.setenv("SMC_AUTO_COMPONENTS", str(components))
    monkeypatch.setenv("SNAPSHOT_ALLOW_UNAUTH", "1")
    monkeypatch.setattr(sv, "TOKEN", "")
    server = sv.make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, body = _get(port, "/training")
        assert code == 200 and body["date"] == "2026-12-24"
    finally:
        server.shutdown()
        server.server_close()

def test_allow_unauth_optin_opens_access_even_when_token_is_set(monkeypatch, state):
    root, components = state
    monkeypatch.setenv("SMC_AUTO_STATE", str(root))
    monkeypatch.setenv("SMC_AUTO_COMPONENTS", str(components))
    monkeypatch.setenv("SNAPSHOT_ALLOW_UNAUTH", "1")
    monkeypatch.setattr(sv, "TOKEN", "secret-token")
    server = sv.make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, body = _get(port, "/training")
        assert code == 200 and body["date"] == "2026-12-24"
    finally:
        server.shutdown()
        server.server_close()


def test_missing_state_is_surfaced_in_state_errors(tmp_path):
    empty = tmp_path / "empty-state"
    empty.mkdir()
    data = sv.build_training(empty, tmp_path / "missing.json")
    assert any("ledger.db" in e for e in data["state_errors"])


def test_training_endpoint_uses_token_auth(monkeypatch, state):
    root, components = state
    monkeypatch.setenv("SMC_AUTO_STATE", str(root))
    monkeypatch.setenv("SMC_AUTO_COMPONENTS", str(components))
    monkeypatch.setattr(sv, "TOKEN", "secret-token")
    server = sv.make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            _get(port, "/training")
        assert exc.value.code == 401

        code, body = _get(port, "/training", headers={"Authorization": "Bearer secret-token"})
        assert code == 200
        assert body["date"] == "2026-12-24"
        assert body["active_version"] == "V20261224-2"

        code, root_body = _get(port, "/", headers={"Authorization": "Bearer secret-token"})
        assert code == 200 and "/training" in root_body["endpoints"]
    finally:
        server.shutdown()
        server.server_close()
