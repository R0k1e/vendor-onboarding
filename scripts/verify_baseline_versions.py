#!/usr/bin/env python3
"""Check installed harness versions and source checkouts against baselines.lock.json.

Claude Code and Codex are probed with --version. Source checks verify HEAD,
local changes, and the applied Hermes patch. Use --skip-sources to check only
CLI installations, or --check-images to also check the locked Docker image.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


CLI_VERSIONS = {"claude": "claude-code", "codex": "codex-cli"}


def _cli(name: str) -> str | None:
    override = os.environ.get(f"{name.upper()}_BIN")
    if override:
        return override
    executable = shutil.which(name)
    if executable:
        return executable
    candidates = Path.home().glob(f".nvm/versions/node/*/bin/{name}")
    newest = max(candidates, key=lambda path: path.stat().st_mtime, default=None)
    return str(newest) if newest else None


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def _patched_files(root: Path, patch: Path) -> dict[str, bytes]:
    """Apply the locked patch to a temporary copy of the HEAD files."""
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        files = _git(scratch, "apply", "--numstat", "-z", str(patch))
        names = [os.fsdecode(row.split(b"\t", 2)[2]) for row in files.split(b"\0") if row]
        for name in names:
            target = scratch / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_git(root, "show", f"HEAD:{name}"))
        _git(scratch, "apply", str(patch))
        return {name: (scratch / name).read_bytes() for name in names}


def _case_collision(root: Path, name: str, tracked: list[str]) -> bool:
    """Recognize an upstream case collision on a case-insensitive filesystem."""
    path = root / name
    for other in tracked:
        sibling = root / other
        if (
            name != other and name.casefold() == other.casefold()
            and path.exists() and sibling.exists() and path.samefile(sibling)
        ):
            return path.read_bytes() == _git(root, "show", f"HEAD:{other}")
    return False


def _source_check(root: Path, entry: dict, repo: Path) -> dict:
    result = {"checkout": str(root), "locked_revision": entry["revision"]}
    if not (root / ".git").exists():
        return {**result, "ok": False, "error": "checkout missing"}
    result["source_revision"] = _git(root, "rev-parse", "HEAD").decode().strip()
    if result["source_revision"] != entry["revision"]:
        return {**result, "ok": False, "error": "checkout revision mismatch"}
    status = _git(root, "status", "--porcelain=v1", "-z", "--no-renames")
    changes = [os.fsdecode(row) for row in status.split(b"\0") if row]
    if entry.get("patch"):
        expected = _patched_files(root, repo / entry["patch"])
        result["patch_applied"] = all(
            (root / name).is_file() and not (root / name).is_symlink()
            and (root / name).read_bytes() == contents
            for name, contents in expected.items()
        )
        tracked = [os.fsdecode(name) for name in _git(root, "ls-files", "-z").split(b"\0") if name]
        result["case_collision_files"] = [
            row[3:] for row in changes if row.startswith(" M ")
            and _case_collision(root, row[3:], tracked)
        ]
        changes = [
            row for row in changes
            if not (result["patch_applied"] and row[:2] in {" M", "M "} and row[3:] in expected)
            and row[3:] not in result["case_collision_files"]
        ]
    metadata_diff = _git(root, "diff", "--summary", "HEAD").decode(errors="replace")
    changes.extend(line.strip() for line in metadata_diff.splitlines() if "mode change" in line)
    result["unexpected_changes"] = changes
    result["ok"] = not changes and result.get("patch_applied", True)
    return result


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-images", action="store_true")
    parser.add_argument("--skip-sources", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    lock = json.loads((repo / "baselines.lock.json").read_text(encoding="utf-8"))

    checks = {}
    for name, version_key in CLI_VERSIONS.items():
        expected = lock["harness_versions"][version_key]
        executable = _cli(name)
        result = {"executable": executable, "expected": expected, "ok": False}
        try:
            if executable is None:
                raise FileNotFoundError(f"{name} executable missing")
            probe = subprocess.run(
                [executable, "--version"], cwd=repo, text=True,
                capture_output=True, timeout=15, check=False,
            )
            output = (probe.stdout.strip() or probe.stderr.strip()).splitlines()
            result["actual"] = output[0] if output else ""
            result["ok"] = probe.returncode == 0 and bool(
                re.search(rf"(?<![\w.]){re.escape(expected)}(?![\w.+-])", result["actual"])
            )
        except (OSError, subprocess.SubprocessError) as exc:
            result["error"] = str(exc)
        checks[name] = result

    if not args.skip_sources:
        root = Path(os.environ.get("VENDOR_BASELINES_ROOT") or repo / ".runtime/baselines")
        for name, entry in lock["baselines"].items():
            checkout = Path(os.environ.get(f"{name.upper()}_ROOT") or root / entry["directory"])
            try:
                checks[name] = _source_check(repo / checkout, entry, repo)
            except (OSError, subprocess.SubprocessError) as exc:
                checks[name] = {"ok": False, "error": str(exc)}

    if args.check_images:
        for image in sorted(set(lock["runtime_images"].values())):
            try:
                available = subprocess.run(
                    ["docker", "image", "inspect", image],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                ).returncode == 0
            except OSError:
                available = False
            checks[f"image:{image}"] = {"ok": available}

    failures = [name for name, result in checks.items() if not result["ok"]]
    if args.json:
        print(json.dumps({"ok": not failures, "failures": failures, "checks": checks}, indent=2))
    else:
        for name, result in checks.items():
            details = ", ".join(f"{key}={value}" for key, value in result.items() if key != "ok")
            print(f"{name}: {'ok' if result['ok'] else 'FAIL'} ({details})")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
