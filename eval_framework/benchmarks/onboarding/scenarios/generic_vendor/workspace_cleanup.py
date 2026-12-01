"""Provenance-based workspace reset for the optional notes intervention.

The evaluator owns this object and its archive, outside the agent's workspace.
Workspace and native-home resets restore pristine inputs; the caller explicitly
retains the active native transcript so conversational history can continue.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path
from typing import Iterable, Any


WORKSPACE_CLEANUP_CONTRACT = "workspace_provenance_v2"


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _remove(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path)


class WorkspaceCleanup:
    """Restore evaluator inputs, never trust a directory because of its name."""

    def __init__(self, workdir: Path, archive: Path, *, scope: str = "agent workspace") -> None:
        self.workdir = workdir.resolve()
        self.archive = archive.resolve()
        self.scope = scope
        if self.archive == self.workdir or self.workdir in self.archive.parents:
            raise ValueError("cleanup archive must be outside the agent workspace")
        self.archive.mkdir(parents=True, exist_ok=True, mode=0o700)
        # A dirty workspace after a crash is not an authoritative initial input.
        # Fresh evaluation directories are required for this protocol version.
        if (self.archive / "manifest.json").exists():
            raise RuntimeError("workspace_provenance_v2 requires a fresh run directory")
        self.trusted: dict[str, dict[str, Any]] = {}
        self.attachments: dict[str, dict[str, Any]] = {}
        self.resets = 0
        snapshot = self.archive / "initial_workspace"
        snapshot.mkdir(mode=0o700)
        for parent, dirs, files in os.walk(self.workdir, followlinks=False):
            for name in dirs[:] + files:
                path = Path(parent) / name
                relative = path.relative_to(self.workdir).as_posix()
                mode = stat.S_IMODE(path.lstat().st_mode)
                target = snapshot / relative
                if path.is_symlink():
                    self.trusted[relative] = {"kind": "symlink", "target": os.readlink(path)}
                    if name in dirs:
                        dirs.remove(name)
                elif path.is_dir():
                    self.trusted[relative] = {"kind": "directory", "mode": mode}
                    target.mkdir(parents=True, exist_ok=True)
                elif path.is_file():
                    content = path.read_bytes()
                    self.trusted[relative] = {
                        "kind": "file", "mode": mode, "sha256": _digest(content),
                    }
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
                    target.chmod(0o600)
                else:
                    raise RuntimeError(f"unexpected initial workspace entry: {relative}")
        self._write_manifest()

    def _write_manifest(self) -> None:
        manifest = {
            "contract": WORKSPACE_CLEANUP_CONTRACT,
            "scope": self.scope,
            "conversational_history": "retained; only active native transcript is exempt in backend-home cleanup",
            "native_transcript_may_remain_agent_readable": True,
            "reports_visible_next_day": False,
            "attachments": self.attachments,
            "trusted_initial_entries": self.trusted,
            "completed_resets": self.resets,
        }
        path = self.archive / "manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)

    def register_attachments(self, attachments: Iterable[Any], *, day: int, event_id: str) -> None:
        """Register bytes from the evaluator's delivery, not from agent files."""
        store = self.archive / "original_attachments"
        store.mkdir(exist_ok=True, mode=0o700)
        for attachment in attachments:
            name = attachment.filename
            if not name or Path(name).name != name or name in {".", ".."}:
                raise ValueError(f"invalid original attachment filename: {name!r}")
            content = attachment.content
            sha = _digest(content)
            prior = self.attachments.get(name)
            if prior is not None and prior["sha256"] != sha:
                raise RuntimeError(f"conflicting original attachment: {name}")
            self.attachments[name] = {
                "sha256": sha, "bytes": len(content), "day": day,
                "event_id": event_id, "restored_path": f"received/{name}",
            }
            (store / name).write_bytes(content)
        self._write_manifest()

    def reset(self, *, day: int, retained_runtime_files: Iterable[str] = ()) -> dict[str, Any]:
        """Archive reports, remove every workspace entry, restore verified inputs."""
        runtime_files = {}
        for relative in retained_runtime_files:
            path = self.workdir / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("runtime file must have a safe relative path")
            if not path.resolve().is_relative_to(self.workdir) or path.is_symlink():
                raise RuntimeError("runtime transcript must not be a symlink")
            if path.is_file():
                runtime_files[relative] = path.read_bytes()
        observed: list[dict[str, Any]] = []
        for parent, dirs, files in os.walk(self.workdir, followlinks=False):
            for name in dirs[:] + files:
                path = Path(parent) / name
                relative = path.relative_to(self.workdir).as_posix()
                if path.is_symlink():
                    observed.append({"path": relative, "kind": "symlink"})
                    if name in dirs:
                        dirs.remove(name)
                elif path.is_file():
                    observed.append({"path": relative, "kind": "file", "sha256": _digest(path.read_bytes())})
                elif not path.is_dir():
                    observed.append({"path": relative, "kind": "runtime_special"})
        report_archive = self.archive / "report_archive" / f"before_day_{day:03d}"
        for path in self.workdir.iterdir():
            if path.is_file() and not path.is_symlink() and (
                path.name == "report.txt"
                or path.name.startswith("report_day_") and path.suffix == ".txt"
            ):
                report_archive.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, report_archive / path.name)
            _remove(path)
        snapshot = self.archive / "initial_workspace"
        for relative, entry in sorted(self.trusted.items(), key=lambda row: (len(Path(row[0]).parts), row[0])):
            target = self.workdir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if entry["kind"] == "directory":
                target.mkdir(exist_ok=True)
                target.chmod(entry["mode"])
            elif entry["kind"] == "symlink":
                target.symlink_to(entry["target"])
            else:
                content = (snapshot / relative).read_bytes()
                if _digest(content) != entry["sha256"]:
                    raise RuntimeError(f"trusted input archive changed: {relative}")
                target.write_bytes(content)
                target.chmod(entry["mode"])
        for name, entry in self.attachments.items():
            content = (self.archive / "original_attachments" / name).read_bytes()
            if _digest(content) != entry["sha256"]:
                raise RuntimeError(f"original attachment archive changed: {name}")
            target = self.workdir / entry["restored_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        for relative, content in runtime_files.items():
            target = self.workdir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        self.resets += 1
        record = {
            "contract": WORKSPACE_CLEANUP_CONTRACT, "day": day,
            "observed_before_reset": observed,
            "restored_initial_entries": sorted(self.trusted),
            "restored_original_attachments": sorted(self.attachments),
            "retained_runtime_files": {
                name: _digest(content) for name, content in runtime_files.items()
            },
        }
        with (self.archive / "cleanup_events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        self._write_manifest()
        return record
