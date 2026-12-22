#!/usr/bin/env python3
"""12-hour VPS watchdog for the SMC v5 Bybit live deployment.

Every 60 seconds checks systemd services/processes, scans strategy log errors,
validates runtime_state.json freshness, and probes the local read-only snapshot
API. Appends one JSON record per cycle to ``monitor.jsonl`` and anomalies to
``bugs.jsonl``. Restarts failed services with rate limiting.

No secrets are logged. Supports ``--hours 12`` (default), ``--once`` and
``--dry-run``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SERVICES = "smc-v5-live.service,smc-v5-snapshot.service,nginx"
PROCESS_PATTERNS = {
    "smc-v5-live.service": "bybit_smc_v5_live.py",
    "smc-v5-snapshot.service": "snapshot_server.py",
    "nginx": "nginx: master process",
}
ERROR_RE = re.compile(r"\b(ERROR|CRITICAL|Traceback|Exception|ORDER_REJECTED|SL_MISSING|HYDRATE_UNCERTAIN|UNTRACKED_POSITION)\b")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str, sort_keys=True) + "\n")


class RestartLimiter:
    """Allow at most ``max_per_hour`` restarts per service, min spacing."""

    def __init__(self, max_per_hour: int = 3, min_interval: float = 120.0):
        self.max_per_hour = int(max_per_hour)
        self.min_interval = float(min_interval)
        self._history: dict[str, list[float]] = {}

    def allow(self, service: str, now: float | None = None) -> tuple[bool, str]:
        now = time.time() if now is None else float(now)
        hist = [t for t in self._history.get(service, []) if now - t < 3600.0]
        self._history[service] = hist
        if hist and now - hist[-1] < self.min_interval:
            return False, f"min_interval {self.min_interval:.0f}s not elapsed"
        if len(hist) >= self.max_per_hour:
            return False, f"max_per_hour {self.max_per_hour} reached"
        hist.append(now)
        return True, "allowed"


def service_active(name: str) -> bool | None:
    try:
        proc = subprocess.run(
            ["systemctl", "is-active", name],
            capture_output=True, text=True, timeout=10,
        )
        return proc.stdout.strip() == "active"
    except FileNotFoundError:
        return None
    except Exception:
        return False


def process_running(pattern: str) -> bool | None:
    try:
        proc = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=10)
        return proc.returncode == 0
    except FileNotFoundError:
        return None
    except Exception:
        return None


def restart_service(name: str) -> tuple[bool, str]:
    try:
        proc = subprocess.run(["systemctl", "restart", name], capture_output=True, text=True, timeout=30)
        if proc.returncode == 0:
            return True, "restarted"
        return False, (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:200]
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


class LogScanner:
    def __init__(self, path: Path, max_lines: int = 20):
        self.path = Path(path)
        self.max_lines = int(max_lines)
        self.offset = 0
        try:
            if self.path.exists():
                self.offset = self.path.stat().st_size
        except Exception:
            self.offset = 0

    def scan(self) -> list[str]:
        try:
            if not self.path.exists():
                return []
            size = self.path.stat().st_size
            if size < self.offset:
                self.offset = 0  # rotated/truncated
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read(512 * 1024)
            if chunk:
                self.offset += len(chunk)
            text = chunk.decode("utf-8", errors="replace")
            errors = []
            for line in text.splitlines():
                if ERROR_RE.search(line):
                    errors.append(line.strip()[:300])
            return errors[-self.max_lines:]
        except Exception:
            return []


def http_json(url: str, token: str = "", timeout: float = 8.0) -> dict:
    headers = {"Accept": "application/json", "User-Agent": "smc-v5-monitor/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_snapshot(base_url: str, token: str = "") -> tuple[dict, list[dict]]:
    bugs = []
    info: dict = {"health": None, "status": None}
    base = base_url.rstrip("/")
    try:
        health = http_json(base + "/health", token=token)
        info["health"] = bool(health.get("ok"))
        if not health.get("ok"):
            bugs.append({"kind": "snapshot_health", "severity": "error", "detail": str(health)[:300]})
    except Exception as exc:  # noqa: BLE001
        info["health"] = False
        bugs.append({"kind": "snapshot_health", "severity": "critical",
                     "detail": f"{type(exc).__name__}: {exc}"[:300]})
        return info, bugs
    try:
        status = http_json(base + "/status", token=token)
        info["status"] = {
            "ts": status.get("ts"),
            "environment": (status.get("account") or {}).get("environment"),
            "zero_balance": (status.get("account") or {}).get("zero_balance"),
            "totalEquity": (status.get("wallet") or {}).get("totalEquity"),
            "positions": (status.get("counts") or {}).get("positions"),
            "open_orders": (status.get("counts") or {}).get("open_orders"),
        }
        errors = status.get("errors") or {}
        if errors:
            bugs.append({"kind": "snapshot_status_partial", "severity": "warning",
                         "detail": "; ".join(f"{k}: {v}" for k, v in errors.items())[:300]})
    except Exception as exc:  # noqa: BLE001
        info["status"] = None
        bugs.append({"kind": "snapshot_status", "severity": "error",
                     "detail": f"{type(exc).__name__}: {exc}"[:300]})
    return info, bugs


def check_runtime(log_dir: Path, max_age_sec: float = 600.0) -> tuple[dict, list[dict]]:
    bugs = []
    path = log_dir / "runtime_state.json"
    info: dict = {"exists": path.exists()}
    if not path.exists():
        bugs.append({"kind": "runtime_missing", "severity": "warning", "detail": str(path)})
        return info, bugs
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        info["exists"] = True
        info["version"] = data.get("version")
        info["updated_at"] = data.get("updated_at")
        info["account_mode"] = data.get("account_mode")
        info["positions"] = len(data.get("positions") or {})
        info["pending"] = len(data.get("pending") or {})
        age = None
        if data.get("updated_at_ms"):
            age = time.time() - float(data["updated_at_ms"]) / 1000.0
        info["age_sec"] = round(age, 1) if age is not None else None
        if age is not None and age > max_age_sec:
            bugs.append({"kind": "runtime_stale", "severity": "warning",
                         "detail": f"runtime_state age {age:.0f}s > {max_age_sec:.0f}s"})
        for sym, st in (data.get("symbols") or {}).items():
            if st.get("blocked_uncertain"):
                bugs.append({"kind": "blocked_uncertain", "severity": "critical",
                             "detail": f"{sym} blocked_uncertain=true"})
        if not data.get("sizing_mode"):
            bugs.append({"kind": "runtime_missing_sizing_mode", "severity": "warning",
                         "detail": "sizing_mode missing"})
    except Exception as exc:  # noqa: BLE001
        bugs.append({"kind": "runtime_invalid", "severity": "error",
                     "detail": f"{type(exc).__name__}: {exc}"[:300]})
    return info, bugs


def run_monitor(hours: float, interval: float, log_dir: Path, snapshot_url: str,
                services: list[str], limiter: RestartLimiter, dry_run: bool,
                once: bool = False) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("SNAPSHOT_TOKEN", "")
    scanner = LogScanner(log_dir / "strategy.log")
    end_at = time.time() + max(0.0, hours) * 3600.0
    cycle = 0
    while True:
        cycle += 1
        started = time.time()
        record: dict = {"ts": now_iso(), "cycle": cycle, "checks": {}, "restarts": []}
        bugs: list[dict] = []

        for svc in services:
            active = service_active(svc)
            pattern = PROCESS_PATTERNS.get(svc)
            running = process_running(pattern) if pattern else None
            svc_info = {"active": active, "process_running": running}
            if active is False or (active is None and running is False):
                bugs.append({"kind": "service_down", "severity": "critical",
                             "detail": f"{svc} active={active} process_running={running}"})
                allowed, why = limiter.allow(svc, started)
                if allowed and not dry_run:
                    ok, msg = restart_service(svc)
                    svc_info.update(restart_attempted=True, restart_ok=ok, restart_msg=msg)
                    if not ok:
                        bugs.append({"kind": "service_restart_failed", "severity": "critical",
                                     "detail": f"{svc}: {msg}"})
                elif not allowed:
                    svc_info.update(restart_attempted=False, restart_denied=why)
                    bugs.append({"kind": "service_restart_rate_limited", "severity": "warning",
                                 "detail": f"{svc}: {why}"})
                else:
                    svc_info.update(restart_attempted=False, dry_run=True)
                record["restarts"].append({"service": svc, **{k: v for k, v in svc_info.items() if k.startswith("restart")}})
            elif active is True and running is False:
                bugs.append({"kind": "service_process_missing", "severity": "warning",
                             "detail": f"{svc} systemd active but process pattern not found"})
            record["checks"][svc] = svc_info

        log_errors = scanner.scan()
        record["checks"]["strategy_log"] = {"errors": len(log_errors), "sample": log_errors[-3:]}
        for line in log_errors:
            bugs.append({"kind": "log_error", "severity": "error", "detail": line})

        runtime_info, runtime_bugs = check_runtime(log_dir)
        record["checks"]["runtime"] = runtime_info
        bugs.extend(runtime_bugs)

        snap_info, snap_bugs = check_snapshot(snapshot_url, token=token)
        record["checks"]["snapshot"] = snap_info
        bugs.extend(snap_bugs)

        record["bug_count"] = len(bugs)
        append_jsonl(log_dir / "monitor.jsonl", record)
        for bug in bugs:
            entry = {"ts": record["ts"], "cycle": cycle, **bug}
            append_jsonl(log_dir / "bugs.jsonl", entry)

        if once or time.time() >= end_at:
            break
        sleep_for = max(1.0, min(float(interval), max(1.0, end_at - time.time())))
        time.sleep(sleep_for)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SMC v5 VPS 12h watchdog")
    parser.add_argument("--hours", type=float, default=12.0)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--log-dir", default=os.environ.get("SMC_LOG_DIR", "/opt/smc-v5/logs"))
    parser.add_argument("--snapshot-url", default=os.environ.get("SMC_SNAPSHOT_URL", "http://127.0.0.1:8787"))
    parser.add_argument("--services", default=DEFAULT_SERVICES)
    parser.add_argument("--max-restarts-per-hour", type=int, default=3)
    parser.add_argument("--min-restart-interval", type=float, default=120.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    services = [s.strip() for s in args.services.split(",") if s.strip()]
    limiter = RestartLimiter(args.max_restarts_per_hour, args.min_restart_interval)
    return run_monitor(
        hours=args.hours, interval=args.interval, log_dir=Path(args.log_dir),
        snapshot_url=args.snapshot_url, services=services, limiter=limiter,
        dry_run=args.dry_run, once=args.once,
    )


if __name__ == "__main__":
    raise SystemExit(main())
