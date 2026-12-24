"""Minimal SQLite (WAL) experiment ledger.

Three tables::

    runs       -- one row per experiment run lifecycle
    trials     -- one row per (axis, cell, seed) trial with params/metrics
    decisions  -- one row per recorded decision (audit trail)

The ledger is append-mostly: ``runs`` is the only table whose rows are
mutated (status/ended/verdict on ``finish_run``).  WAL mode keeps concurrent
readers/writers safe.  ``params`` and ``metrics_json`` are stored as JSON text.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    started TEXT NOT NULL,
    ended TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    config_hash TEXT NOT NULL DEFAULT '',
    dataset_sha256 TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    axis TEXT NOT NULL,
    cell TEXT NOT NULL,
    seed INTEGER NOT NULL,
    params TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    recorded TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    phase TEXT NOT NULL,
    decision TEXT NOT NULL,
    why TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trials_experiment ON trials(experiment_id);
CREATE INDEX IF NOT EXISTS idx_decisions_ts ON decisions(ts);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Ledger:
    """SQLite WAL ledger.  Opens lazily and keeps one connection per instance."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------ runs
    def start_run(
        self,
        experiment_id: str,
        *,
        config_hash: str = "",
        dataset_sha256: str = "",
        notes: str = "",
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO runs (experiment_id, started, status, config_hash, dataset_sha256, notes)"
                " VALUES (?, ?, 'running', ?, ?, ?)",
                (experiment_id, utc_now(), config_hash, dataset_sha256, notes),
            )
        return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        status: str,
        *,
        verdict: str = "",
        notes: str = "",
    ) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET status = ?, ended = ?, verdict = ?, notes = notes || ? WHERE id = ?",
                (status, utc_now(), verdict, notes, run_id),
            )

    def current_run(self, experiment_id: str) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM runs WHERE experiment_id = ? AND status = 'running' ORDER BY id DESC LIMIT 1",
            (experiment_id,),
        ).fetchone()
        return int(row["id"]) if row else None

    # ---------------------------------------------------------------- trials
    def record_trial(
        self,
        experiment_id: str,
        axis: str,
        cell: str,
        seed: int,
        params: dict,
        metrics: dict,
    ) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO trials (experiment_id, axis, cell, seed, params, metrics_json, recorded)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    experiment_id,
                    axis,
                    cell,
                    int(seed),
                    json.dumps(params, sort_keys=True, ensure_ascii=False),
                    json.dumps(metrics, sort_keys=True, ensure_ascii=False),
                    utc_now(),
                ),
            )
        return int(cur.lastrowid)

    # -------------------------------------------------------------- decisions
    def record_decision(self, ts: str, phase: str, decision: str, why: str) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO decisions (ts, phase, decision, why) VALUES (?, ?, ?, ?)",
                (ts, phase, decision, why),
            )
        return int(cur.lastrowid)

    # ---------------------------------------------------------------- snapshot
    def snapshot(self) -> dict[str, Any]:
        def rows(table: str) -> list[dict]:
            out = []
            for r in self.conn.execute(f"SELECT * FROM {table} ORDER BY id"):
                out.append(dict(r))
            return out

        return {
            "runs": rows("runs"),
            "trials": rows("trials"),
            "decisions": rows("decisions"),
        }


def _cli() -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m ml.ledger", description=__doc__)
    ap.add_argument("--db", type=Path, default=".cache/e2e_ledger.sqlite3")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("start", help="start a run")
    sp.add_argument("experiment_id")
    sp.add_argument("--config-hash", default="")
    sp.add_argument("--dataset-sha256", default="")
    sp.add_argument("--notes", default="")

    sf = sub.add_parser("finish", help="finish a run")
    sf.add_argument("run_id", type=int)
    sf.add_argument("status")
    sf.add_argument("--verdict", default="")
    sf.add_argument("--notes", default="")

    st = sub.add_parser("record-trial", help="record a trial")
    st.add_argument("experiment_id")
    st.add_argument("axis")
    st.add_argument("cell")
    st.add_argument("seed", type=int)
    st.add_argument("--params", default="{}")
    st.add_argument("--metrics", default="{}")

    sd = sub.add_parser("record-decision", help="record a decision")
    sd.add_argument("phase")
    sd.add_argument("decision")
    sd.add_argument("--why", default="")
    sd.add_argument("--ts", default=None)

    sub.add_parser("status", help="dump a full snapshot as JSON")

    args = ap.parse_args()
    ledger = Ledger(args.db)
    try:
        if args.cmd == "start":
            rid = ledger.start_run(
                args.experiment_id,
                config_hash=args.config_hash,
                dataset_sha256=args.dataset_sha256,
                notes=args.notes,
            )
            print(json.dumps({"run_id": rid}))
        elif args.cmd == "finish":
            ledger.finish_run(args.run_id, args.status, verdict=args.verdict, notes=args.notes)
            print(json.dumps({"run_id": args.run_id, "status": args.status}))
        elif args.cmd == "record-trial":
            tid = ledger.record_trial(
                args.experiment_id,
                args.axis,
                args.cell,
                args.seed,
                json.loads(args.params),
                json.loads(args.metrics),
            )
            print(json.dumps({"trial_id": tid}))
        elif args.cmd == "record-decision":
            did = ledger.record_decision(
                args.ts or utc_now(), args.phase, args.decision, args.why
            )
            print(json.dumps({"decision_id": did}))
        elif args.cmd == "status":
            print(json.dumps(ledger.snapshot(), indent=2, ensure_ascii=False))
    finally:
        ledger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
