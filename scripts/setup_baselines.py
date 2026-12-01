"""Check out the locked source baselines (OpenClaw, Hermes) under .runtime/baselines.

Each entry of ``baselines.lock.json`` names a public repository and an exact
revision. The checkout is shallow-fetched at that revision and, when the entry
names a ``patch``, the patch is applied on top. Re-running the script is
idempotent: a checkout already at the locked revision is left alone (and an
already-applied patch is detected), and a checkout carrying uncommitted edits
to tracked files is never moved.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def run(*argv: str, cwd: Path | None = None) -> None:
    subprocess.run(argv, cwd=cwd, check=True)


def apply_patch(patch: Path, target: Path) -> None:
    forward = subprocess.run(
        ["git", "apply", "--check", str(patch)],
        cwd=target,
        check=False,
        capture_output=True,
    )
    if forward.returncode == 0:
        run("git", "apply", str(patch), cwd=target)
        print(f"  applied {patch.name}")
        return
    reverse = subprocess.run(
        ["git", "apply", "--reverse", "--check", str(patch)],
        cwd=target,
        check=False,
        capture_output=True,
    )
    if reverse.returncode != 0:
        raise RuntimeError(f"patch does not apply cleanly: {patch}")
    print(f"  {patch.name} already applied")


def _head(target: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _modified_tracked_files(target: Path) -> tuple[str, ...]:
    """Tracked files with uncommitted changes (build output is ignored)."""

    result = subprocess.run(
        ["git", "-C", str(target), "status", "--porcelain", "--untracked-files=no"],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return ()
    return tuple(line[3:] for line in result.stdout.splitlines() if line.strip())


def _guard_destructive_checkout(name: str, target: Path, revision: str) -> None:
    """Refuse to move a checkout that carries uncommitted edits."""

    head = _head(target)
    if head == revision:
        return
    modified = _modified_tracked_files(target)
    if modified:
        listed = ", ".join(modified[:8]) + (" ..." if len(modified) > 8 else "")
        raise RuntimeError(
            f"{name}: refusing to move {target} from {head} to {revision}; it "
            f"has uncommitted changes to {len(modified)} tracked file(s): "
            f"{listed}. Commit, stash or discard them first."
        )


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=repo / ".runtime" / "baselines",
        help="checkout root (default: .runtime/baselines)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="restrict to these lock entries (default: all)",
    )
    args = parser.parse_args()
    lock = json.loads((repo / "baselines.lock.json").read_text())
    args.root.mkdir(parents=True, exist_ok=True)
    for name, item in lock["baselines"].items():
        if args.only and name not in args.only:
            continue
        target = args.root / item["directory"]
        revision = item["revision"]
        if not (target / ".git").exists():
            run("git", "init", "--quiet", str(target))
            run("git", "remote", "add", "origin", item["url"], cwd=target)
        _guard_destructive_checkout(name, target, revision)
        if _head(target) != revision:
            run("git", "fetch", "--depth", "1", "origin", revision, cwd=target)
            run("git", "checkout", "--quiet", "--detach", revision, cwd=target)
        print(f"{name}: {target} @ {revision} ({item.get('tag', item.get('version'))})")
        if item.get("patch"):
            apply_patch(repo / item["patch"], target)


if __name__ == "__main__":
    main()
