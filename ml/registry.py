"""Immutable, fail-closed model registry.

Layout (registry root ``R``)::

    R/active.json           # atomic pointer to the active version
    R/<version>/manifest.json
    R/<version>/<artifact files...>

A version directory is immutable: once published it is never modified.  The
``active`` pointer is swapped atomically (tmp file + ``os.replace``).  Every
artifact is sha256-hashed and the manifest itself is hashed with
``manifest_hash``; :func:`verify` recomputes all hashes and fails closed on any
mismatch (tamper, truncation, corruption).

This module is torch-free and depends only on the standard library, so it can
be imported from data/registry scripts without pulling in PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SIZE_CAP = 50 * 1024 * 1024  # 50 MiB
DEFAULT_ROOT = Path(os.environ.get("E2E_REGISTRY_ROOT", ".cache/e2e_registry"))

# Required top-level manifest fields.  Missing any of these is a hard publish
# failure (fail-closed); there is no implicit default.
REQUIRED_FIELDS: tuple[str, ...] = (
    "strategy_version",
    "candidate_id",
    "model_id",
    "model_hash",
    "feature_schema_hash",
    "dataset_sha256",
    "source_commit",
    "seed",
    "config_hash",
    "label_schema",
    "created_at_utc",
    "parent_version",
    "release_status",
    "artifacts",
)

_RESERVED_NAMES = {"manifest.json", "active.json"}


class IntegrityError(RuntimeError):
    """A version failed hash verification (tamper or corruption)."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_manifest_hash(manifest_without_hash: dict) -> str:
    """sha256 over the canonical JSON of the manifest *without* manifest_hash."""
    return hashlib.sha256(canonical_json(manifest_without_hash).encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Registry:
    """Immutable model registry rooted at ``root``.

    Parameters
    ----------
    root:
        Directory holding ``active.json`` and one subdirectory per version.
    size_cap:
        Maximum total bytes of a single version (artifacts + manifest).
    keep_versions:
        If set, prune to at most this many versions after each publish (the
        active version is always retained).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        size_cap: int = DEFAULT_SIZE_CAP,
        keep_versions: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.size_cap = int(size_cap)
        self.keep_versions = keep_versions
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def _version_dir(self, version: str | Path) -> Path:
        return self.root / Path(version).name

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _validate_manifest(manifest: dict) -> dict:
        if not isinstance(manifest, dict):
            raise ValueError("manifest must be a dict")
        missing = [f for f in REQUIRED_FIELDS if f not in manifest]
        if missing:
            raise ValueError(f"manifest missing required fields: {missing}")
        if not isinstance(manifest["seed"], int):
            raise ValueError("manifest.seed must be an int")
        if not isinstance(manifest["release_status"], str) or not manifest["release_status"]:
            raise ValueError("manifest.release_status must be a non-empty string")
        if not isinstance(manifest["artifacts"], dict):
            raise ValueError("manifest.artifacts must be a dict")
        return dict(manifest)

    def _validate_artifact_name(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"artifact name must be a non-empty string: {name!r}")
        if name != Path(name).name or name in _RESERVED_NAMES or name.startswith("."):
            raise ValueError(f"artifact name not allowed: {name!r}")

    def _read_active(self) -> dict:
        p = self.root / "active.json"
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:  # fail closed on a corrupt pointer
            raise IntegrityError(f"active.json is corrupt: {e}") from e
        return data if isinstance(data, dict) else {}

    # ------------------------------------------------------------------ core
    def publish(
        self,
        version: str | Path,
        artifacts: dict[str, Path],
        manifest: dict,
        *,
        activate: bool = False,
    ) -> dict:
        """Publish an immutable version directory atomically.

        ``artifacts`` maps artifact name -> source file on disk.  Files are
        copied into the version directory, hashed, and recorded in
        ``manifest["artifacts"]`` as ``{name: {sha256, bytes, path}}``.  The
        returned manifest includes ``manifest_hash``.
        """
        name = Path(version).name
        dest = self._version_dir(name)
        if dest.exists():
            raise ValueError(f"version already exists (immutable): {name}")

        manifest = self._validate_manifest(manifest)
        for aname in artifacts:
            self._validate_artifact_name(aname)
        for aname, src in artifacts.items():
            if not Path(src).is_file():
                raise ValueError(f"artifact {aname!r} is not a file: {src}")

        staging = self.root / f".staging.{name}.{os.getpid()}.{secrets.token_hex(4)}"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            total = 0
            artifacts_meta: dict[str, dict] = {}
            provided = manifest.get("artifacts") or {}
            for aname, src in artifacts.items():
                dst = staging / aname
                shutil.copy2(Path(src), dst)
                total += dst.stat().st_size
                h = sha256_file(dst)
                # Fail closed if the caller pre-supplied a hash that disagrees
                # with the actual bytes (never trust, always recompute).
                if provided.get(aname, {}).get("sha256") and provided[aname]["sha256"] != h:
                    raise ValueError(f"artifact {aname!r}: provided sha256 does not match computed")
                artifacts_meta[aname] = {
                    "sha256": h,
                    "bytes": dst.stat().st_size,
                    "path": aname,
                }
            manifest["artifacts"] = artifacts_meta

            if total > self.size_cap:
                raise ValueError(
                    f"version size {total} bytes exceeds cap {self.size_cap} bytes"
                )
            manifest["manifest_hash"] = compute_manifest_hash(manifest)

            (staging / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            os.replace(staging, dest)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        if self.keep_versions is not None:
            self._prune()
        if activate:
            self.activate(name)
        return manifest

    def promote(
        self,
        version: str | Path,
        artifact_dir: str | Path,
        *,
        strategy_version: str,
        candidate_id: str,
        model_id: str,
        feature_schema_hash: str,
        dataset_sha256: str,
        source_commit: str,
        seed: int,
        config_hash: str,
        label_schema: str,
        release_status: str = "candidate",
        parent_version: str | None = None,
        gate_report: dict | None = None,
        activate: bool = False,
    ) -> dict:
        """Promote a training output directory into an immutable registry version.

        ``artifact_dir`` must contain ``model.pt`` plus any of ``config.json`` /
        ``metrics.json`` / ``manifest.json``.  Every copied file is hashed and
        recorded, and the manifest is sealed with ``manifest_hash`` so the
        version can be verified (and activated) later.
        """
        src = Path(artifact_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"artifact dir not found: {src}")
        # ``manifest.json`` is reserved for the registry's own sealed manifest,
        # so the training manifest is stored under a distinct name.
        name_map = {"model.pt": "model.pt", "config.json": "config.json",
                    "metrics.json": "metrics.json",
                    "manifest.json": "train_manifest.json"}
        names = [n for n in ("model.pt", "config.json", "metrics.json", "manifest.json")
                 if (src / n).is_file()]
        if "model.pt" not in names:
            raise ValueError(f"{src}: no model.pt to promote")
        artifacts = {name_map[n]: src / n for n in names}
        model_hash = sha256_file(src / "model.pt")
        manifest = {
            "strategy_version": strategy_version,
            "candidate_id": candidate_id,
            "model_id": model_id,
            "model_hash": model_hash,
            "feature_schema_hash": feature_schema_hash,
            "dataset_sha256": dataset_sha256,
            "source_commit": source_commit,
            "seed": int(seed),
            "config_hash": config_hash,
            "label_schema": label_schema,
            "created_at_utc": utc_now(),
            "parent_version": parent_version,
            "release_status": release_status,
            "artifacts": {},
        }
        if gate_report is not None:
            manifest["gate_report"] = gate_report
        return self.publish(version, artifacts, manifest, activate=activate)

    def verify(self, version: str | Path) -> dict:
        """Recompute every hash and fail closed on any mismatch."""
        name = Path(version).name
        vdir = self._version_dir(name)
        mpath = vdir / "manifest.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"version {name!r} has no manifest.json")
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise IntegrityError(f"version {name!r} manifest is corrupt: {e}") from e
        if not isinstance(manifest, dict):
            raise IntegrityError(f"version {name!r} manifest is not a dict")

        stored_hash = manifest.get("manifest_hash")
        body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
        recomputed = compute_manifest_hash(body)
        if stored_hash is None or stored_hash != recomputed:
            raise IntegrityError(f"version {name!r}: manifest_hash mismatch")

        artifacts_meta = manifest.get("artifacts") or {}
        for aname, meta in artifacts_meta.items():
            rel = meta.get("path", aname)
            p = vdir / rel
            if not p.is_file():
                raise IntegrityError(f"version {name!r}: artifact {aname!r} missing")
            if sha256_file(p) != meta.get("sha256"):
                raise IntegrityError(f"version {name!r}: artifact {aname!r} sha256 mismatch")
            if p.stat().st_size != meta.get("bytes"):
                raise IntegrityError(f"version {name!r}: artifact {aname!r} byte count mismatch")

        return {
            "version": name,
            "status": "ok",
            "manifest_hash": stored_hash,
            "artifacts": sorted(artifacts_meta),
            "size_bytes": sum((vdir / a["path"]).stat().st_size for a in artifacts_meta.values()),
        }

    def activate(self, version: str | Path) -> dict:
        """Atomically swap the active pointer (verifies first)."""
        name = Path(version).name
        self.verify(name)
        info = self._read_active()
        history = list(info.get("history") or [])
        if not history or history[-1] != name:
            history = history + [name]
        active = {
            "version": name,
            "activated_at_utc": utc_now(),
            "history": history[-100:],
        }
        _atomic_write_json(self.root / "active.json", active)
        return active

    def rollback(self) -> dict:
        """Point the active pointer at the previous version (pop the stack).

        If there is no previous version, the active pointer is cleared.
        """
        info = self._read_active()
        history = list(info.get("history") or [])
        current = info.get("version")
        if current and history and history[-1] == current:
            history.pop()
        if not history:
            active = {"version": None, "activated_at_utc": utc_now(), "history": []}
        else:
            prev = history[-1]
            self.verify(prev)
            active = {"version": prev, "activated_at_utc": utc_now(), "history": history}
        _atomic_write_json(self.root / "active.json", active)
        return active

    def active(self) -> str | None:
        v = self._read_active().get("version")
        return v if v else None

    def list_versions(self) -> list[dict]:
        active_name = self.active()
        out: list[dict] = []
        for p in sorted(self.root.iterdir()):
            if not p.is_dir() or p.name.startswith("."):
                continue
            mp = p / "manifest.json"
            if not mp.is_file():
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            out.append({
                "name": p.name,
                "model_id": m.get("model_id"),
                "candidate_id": m.get("candidate_id"),
                "release_status": m.get("release_status"),
                "created_at_utc": m.get("created_at_utc"),
                "model_hash": m.get("model_hash"),
                "manifest_hash": m.get("manifest_hash"),
                "active": p.name == active_name,
            })
        out.sort(key=lambda d: (d["created_at_utc"] or "", d["name"]))
        return out

    def _prune(self) -> None:
        versions = self.list_versions()
        if len(versions) <= self.keep_versions:
            return
        active_name = self.active()
        versions.sort(key=lambda d: (d["created_at_utc"] or "", d["name"]), reverse=True)
        keep = {v["name"] for v in versions[: self.keep_versions]}
        if active_name:
            keep.add(active_name)
        for v in versions:
            if v["name"] not in keep:
                shutil.rmtree(self.root / v["name"], ignore_errors=True)


# ---------------------------------------------------------------------------
# Module-level conveniences (spec parity).  ``version_dir`` may be a bare
# version name or a full path; when it is a full path its parent is used as
# the registry root unless ``registry_root`` is given explicitly.
# ---------------------------------------------------------------------------

def _resolve(version: str | Path, registry_root: str | Path | None) -> tuple[Path, str]:
    if registry_root is not None:
        return Path(registry_root), Path(version).name
    vp = Path(version)
    parent = vp.parent
    if str(parent) not in ("", "."):
        return parent, vp.name
    return DEFAULT_ROOT, vp.name


def publish(
    version_dir: str | Path,
    artifacts: dict[str, Path],
    manifest: dict,
    *,
    registry_root: str | Path | None = None,
    size_cap: int = DEFAULT_SIZE_CAP,
    keep_versions: int | None = None,
    activate: bool = False,
) -> dict:
    root, name = _resolve(version_dir, registry_root)
    return Registry(root, size_cap=size_cap, keep_versions=keep_versions).publish(
        name, artifacts, manifest, activate=activate
    )


def verify(version_dir: str | Path, *, registry_root: str | Path | None = None) -> dict:
    root, name = _resolve(version_dir, registry_root)
    return Registry(root).verify(name)


def activate(version: str | Path, *, registry_root: str | Path | None = None) -> dict:
    root, name = _resolve(version, registry_root)
    return Registry(root).activate(name)


def rollback(*, registry_root: str | Path | None = None) -> dict:
    root = Path(registry_root) if registry_root is not None else DEFAULT_ROOT
    return Registry(root).rollback()


def list_versions(*, registry_root: str | Path | None = None) -> list[dict]:
    root = Path(registry_root) if registry_root is not None else DEFAULT_ROOT
    return Registry(root).list_versions()


# --------------------------------------------------------------------------- CLI
def _cli() -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m ml.registry", description=__doc__)
    ap.add_argument("--registry", type=Path, default=DEFAULT_ROOT, help="registry root")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("publish", help="publish a new immutable version")
    sp.add_argument("version", help="version name or directory")
    sp.add_argument("--artifact", action="append", default=[], metavar="NAME=PATH",
                    help="artifact name=source path (repeatable)")
    sp.add_argument("--manifest", required=True, metavar="JSON", help="path to manifest JSON")
    sp.add_argument("--size-cap", type=int, default=DEFAULT_SIZE_CAP)
    sp.add_argument("--keep-versions", type=int, default=None)
    sp.add_argument("--activate", action="store_true")

    sv = sub.add_parser("verify", help="verify a version")
    sv.add_argument("version")

    sa = sub.add_parser("activate", help="activate a version")
    sa.add_argument("version")

    sub.add_parser("rollback", help="roll back to the previous active version")
    sub.add_parser("list", help="list versions")

    args = ap.parse_args()
    reg = Registry(
        args.registry,
        size_cap=getattr(args, "size_cap", DEFAULT_SIZE_CAP),
        keep_versions=getattr(args, "keep_versions", None),
    )

    if args.cmd == "publish":
        artifacts: dict[str, Path] = {}
        for item in args.artifact:
            if "=" not in item:
                ap.error(f"--artifact must be NAME=PATH, got {item!r}")
            name, _, path = item.partition("=")
            artifacts[name] = Path(path)
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        res = reg.publish(args.version, artifacts, manifest, activate=args.activate)
        print(json.dumps({"published": Path(args.version).name, "manifest_hash": res["manifest_hash"]}, indent=2))
    elif args.cmd == "verify":
        print(json.dumps(reg.verify(args.version), indent=2))
    elif args.cmd == "activate":
        print(json.dumps(reg.activate(args.version), indent=2))
    elif args.cmd == "rollback":
        print(json.dumps(reg.rollback(), indent=2))
    elif args.cmd == "list":
        print(json.dumps(reg.list_versions(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
