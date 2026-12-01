"""Shared filesystem ownership and isolation for interactive agent backends.

The benchmark owns four distinct surfaces:

* backend home: native agent state (sessions, caches, configuration);
* workspace: the only benchmark business files intentionally given to the agent;
* transport: evaluator-side captures of CLI stdout/final messages;
* private run root: truth, scoring, and simulator artifacts.

The trusted backend process mounts the backend home and the workspace, and
model-requested tools receive a second boundary that exposes only the workspace.

The session root therefore holds *only* the two agent-visible surfaces, ``home``
and ``workspace``. Transport lives outside it, in a per-session directory that is
a peer of the session root rather than a child, so an agent that can enumerate
its own session root learns nothing about being captured. Relying on the
transport directory merely being unmounted would make that property depend on
having a mount namespace; a policy-based sandbox (seatbelt, for instance) leaves
denied sibling names enumerable. Keeping the four surfaces disjoint also makes
ownership reviewable and prevents a writable workspace from becoming an alias
into the backend home.

Every agent-facing surface is mounted under a *canonical* name -- ``/workspace``
for the workspace, ``/<backend>`` for the backend home, ``/opt/<backend>-*`` for
runtime trees -- so the paths that reach the model are identical across backends
and across runs, and carry no host username, eval directory layout or session
id.  Nothing binds the session root itself, so there is no parent directory in
which the transport peer could be enumerated even by name.
"""

from __future__ import annotations

import os
import hashlib
import json
import shlex
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from eval_framework.runtime.observability import atomic_write_json, atomic_write_text


#: The one agent-visible name for the workspace, on every backend.
CANONICAL_WORKSPACE = "/workspace"

#: Host files bound read-only into the namespace when they exist.  This is
#: codex's list, which every backend now shares; it deliberately omits
#: ``/etc/passwd`` (codex never had it, and codex's view is the reference).
_SYSTEM_PROBE_PATHS = (
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/resolv.conf",
    "/etc/ssl",
)

#: Trees bound into every namespace *at their own names*.  A file inside one of
#: them keeps its host path inside the namespace, so it needs no canonical mount
#: of its own -- which is why ``_canonical_runtime_mounts`` may drop a runtime
#: tree that lives under ``/usr`` or ``/bin`` without making it unreachable.
_SELF_NAMED_SYSTEM_ROOTS = ("/usr", "/bin", "/lib", "/lib64")


def canonical_home_mount(backend_name: str) -> str:
    """Agent-visible name of a backend's native home (codex's ``/codex``)."""

    return f"/{backend_name}"


def canonical_runtime_mount(backend_name: str, *, suffix: str = "") -> str:
    """Agent-visible name of a backend's runtime tree (``/opt/codex-runtime``)."""

    return f"/opt/{backend_name}-runtime{suffix}"


@dataclass(frozen=True)
class CanonicalMounts:
    """Canonical agent-visible names for the host trees a backend needs.

    Codex's scheme, generalized: the backend home is bound at ``/<backend>``,
    the workspace at ``/workspace`` and each runtime tree at a ``/opt/...``
    name, so nothing the agent sees encodes the host username, the eval
    directory layout, or the per-run session id.
    """

    home: str
    runtimes: tuple[tuple[Path, str], ...] = field(default=())
    workspace: str = CANONICAL_WORKSPACE


@dataclass(frozen=True)
class AgentFilesystemLayout:
    session_root: Path
    backend_home: Path
    transport_root: Path
    agent_workdir: Path
    case_workdir: Path


def write_workspace_manifest(
    *,
    workspace: Path,
    output: Path,
    backend: str,
    canonical_workspace: str = CANONICAL_WORKSPACE,
) -> Path:
    """Record the exact business surface supplied to one baseline."""

    manifest_files = []
    for path in sorted(item for item in workspace.rglob("*") if item.is_file()):
        relative = path.relative_to(workspace).as_posix()
        manifest_files.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size": path.stat().st_size,
            }
        )
    atomic_write_json(
        output,
        {
            "schema_version": 1,
            "backend": backend,
            "canonical_workspace": canonical_workspace,
            "files": manifest_files,
        },
    )
    return output


def prepare_agent_filesystem(
    *,
    run_root: Path,
    source_workdir: Path,
    backend_name: str,
    configured_runtime_root: Path | None = None,
    visible_files: tuple[str, ...] | None = None,
    session_id: str | None = None,
) -> AgentFilesystemLayout:
    """Create or reopen one session with disjoint roots.

    A stable session id is essential for crash recovery: the native backend
    home contains the agent's conversation database, not just caches.  When
    the session root already exists we reopen it in place instead of creating
    a fresh native conversation.
    """

    run_root = run_root.resolve()
    source_workdir = source_workdir.resolve()
    runtime_root = (
        configured_runtime_root.resolve()
        if configured_runtime_root is not None
        else (
            run_root.parent / ".agent_runtime" / run_root.name / backend_name
        ).resolve()
    )
    _require_disjoint(runtime_root, run_root, label=f"{backend_name} runtime root")

    session_id = session_id or f"run-{uuid.uuid4().hex[:12]}"
    session_root = runtime_root / session_id
    backend_home = session_root / "home"
    # The canonical workspace is the case workspace.  Keeping the case under a
    # second ``vendor_onboarding`` directory made every prompt-relative path
    # wrong (for example ``skills/vendor-onboarding/SKILL.md``) and gave the
    # CLI baselines inconsistent filesystem contracts.
    agent_workdir = session_root / "workspace"
    case_workdir = agent_workdir
    # Transport is a peer of the session root, not a child: the session root
    # must contain exactly the two agent-visible surfaces so that enumerating
    # it reveals nothing, even where isolation is policy-based rather than a
    # mount namespace.
    transport_root = runtime_root / "transport" / session_id
    _require_disjoint(transport_root, run_root, label=f"{backend_name} transport root")

    _validate_workspace(source_workdir, visible_files=visible_files)
    if session_root.is_dir() and backend_home.is_dir() and agent_workdir.is_dir():
        transport_root.mkdir(parents=True, exist_ok=True)
        manifest_source = transport_root / "workspace_manifest.json"
        if not manifest_source.is_file():
            # Nothing wrote it on the way in. Reaching the early return does not
            # imply a first-provisioning pass ran for this backend, and the
            # validator requires this artifact on every completed run.
            write_workspace_manifest(
                workspace=case_workdir,
                output=manifest_source,
                backend=backend_name,
            )
        atomic_write_text(
            run_root / "trajectory" / "workspace_manifest.json",
            manifest_source.read_text(encoding="utf-8"),
        )
        return AgentFilesystemLayout(
            session_root=session_root,
            backend_home=backend_home,
            transport_root=transport_root,
            agent_workdir=agent_workdir,
            case_workdir=case_workdir,
        )
    backend_home.mkdir(parents=True, exist_ok=False)
    transport_root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        source_workdir,
        case_workdir,
        ignore=shutil.ignore_patterns(".env", ".env.*"),
    )
    _validate_workspace(case_workdir, visible_files=visible_files)
    workspace_manifest = write_workspace_manifest(
        workspace=case_workdir,
        output=transport_root / "workspace_manifest.json",
        backend=backend_name,
    )
    atomic_write_text(
        run_root / "trajectory" / "workspace_manifest.json",
        workspace_manifest.read_text(encoding="utf-8"),
    )
    return AgentFilesystemLayout(
        session_root=session_root,
        backend_home=backend_home,
        transport_root=transport_root,
        agent_workdir=agent_workdir,
        case_workdir=case_workdir,
    )


def stable_run_session_id(run_root: Path, backend_name: str) -> str:
    """Return a run-scoped native session id safe to reuse after interruption."""
    identity = f"{backend_name}:{run_root.resolve()}".encode("utf-8")
    return f"run-{hashlib.sha256(identity).hexdigest()[:12]}"


def load_native_session_id(run_root: Path, backend_name: str) -> str | None:
    path = run_root / ".native_session_ids.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return None
    value = payload.get(backend_name) if isinstance(payload, dict) else None
    return str(value) if value else None


def save_native_session_id(run_root: Path, backend_name: str, session_id: str) -> None:
    path = run_root / ".native_session_ids.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    payload[backend_name] = session_id
    atomic_write_json(path, payload)


def isolated_agent_environment(
    env: Mapping[str, str],
    *,
    home: Path,
    workdir: Path,
    path_entries: Iterable[Path | str],
    allowed_prefixes: tuple[str, ...],
    allowed_names: tuple[str, ...] = (),
    overrides: Mapping[str, str] | None = None,
    translations: Sequence[tuple[str, str]] = (),
    include_common_names: bool = True,
) -> dict[str, str]:
    """Return an allowlisted environment for a filesystem-isolated agent.

    ``translations`` are ``(host prefix, canonical name)`` pairs applied as plain
    substring replacements to every value that survives the allowlist, and to
    ``home`` / ``workdir`` / ``path_entries``, so no host path reaches the agent
    through its environment.  ``overrides`` are applied last and verbatim: a
    caller that needs a canonical value there must pass the canonical string.
    """

    common_names = {
        "ALL_PROXY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "LANG",
        "LC_ALL",
        "NO_COLOR",
        "NO_PROXY",
        "PYTHONUNBUFFERED",
        "RUST_BACKTRACE",
        "RUST_LOG",
        "TERM",
        "TZ",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
    allowed = (common_names if include_common_names else set()) | set(allowed_names)

    def translate(value: str) -> str:
        for source, target in translations:
            value = value.replace(source, target)
        return value

    result = {
        key: translate(str(value))
        for key, value in env.items()
        if key in allowed or key.startswith(allowed_prefixes)
    }
    result.update(
        {
            "HOME": translate(str(home)),
            "PWD": translate(str(workdir)),
            "PATH": os.pathsep.join(translate(str(item)) for item in path_entries),
            "TMPDIR": "/tmp",
        }
    )
    if overrides:
        result.update({key: str(value) for key, value in overrides.items()})
    return result


def isolated_agent_command(
    command: list[str],
    *,
    workdir: Path,
    backend_home: Path,
    chdir: Path | None = None,
    readonly_paths: Iterable[Path] = (),
    canonical: CanonicalMounts | None = None,
    executable: Path | None = None,
    setenv: Mapping[str, str] | None = None,
) -> list[str]:
    """Wrap a CLI in a mount namespace exposing only home and workspace.

    With ``canonical`` (every agent-facing backend), each host tree is bound at
    a fixed agent-visible name -- ``/<backend>``, ``/workspace``, ``/opt/...``.
    The agent therefore sees the same paths on every host and on every run, and
    the private run root, the host username and the session id never appear in
    anything it reads.  ``argv[0]`` becomes ``executable``'s canonical name and
    the remaining argv tokens are translated (see ``_translate_argv``); an
    ``executable`` that is an absolute symlink out of its own tree is re-pointed
    at its target's canonical name (see ``_escaping_symlink_repair``).  If the
    result would still not exist inside the namespace this raises rather than
    letting bwrap fail with ``execvp`` at run time, where a backend would report
    it as a fabricated agent turn (see ``_require_reachable_executable``).

    Without ``canonical``, paths are mounted at their existing absolute names,
    with synthetic parent directories keeping everything that was not bound
    (transport and private evaluator data) absent.  Only the private mail-CLI
    proxy still uses that mode; nothing an agent can observe comes from it.
    """

    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError(
            "interactive agent baselines require bubblewrap filesystem isolation"
        )

    symlink_repair: list[str] = []
    if canonical is None:
        workdir = workdir.resolve()
        backend_home = backend_home.resolve()
        process_cwd = chdir.resolve() if chdir is not None else workdir
        writable = (backend_home, workdir)
        readonly = _minimal_readonly_paths(readonly_paths, writable=writable)
        mounts = tuple(
            (path, str(path), False) for path in (*readonly, *writable)
        )
        host_named = (*readonly, *writable, process_cwd)
        chdir_target = str(process_cwd)
        translated = list(command)
    else:
        if tuple(readonly_paths):
            raise ValueError(
                "canonical mounting takes its read-only trees from "
                "CanonicalMounts.runtimes, not readonly_paths"
            )
        runtimes = _canonical_runtime_mounts(
            canonical.runtimes,
            writable=(backend_home, workdir),
            executable=executable,
        )
        mounts = (
            *((source, target, False) for source, target in runtimes),
            (backend_home, canonical.home, True),
            (workdir, canonical.workspace, True),
        )
        host_named = ()
        chdir_target = (
            _translate_token(str(chdir), mounts=mounts)
            if chdir is not None
            else canonical.workspace
        )
        symlink_repair = _escaping_symlink_repair(executable, mounts=mounts)
        _require_reachable_executable(
            executable, mounts=mounts, repaired=bool(symlink_repair)
        )
        translated = _translate_argv(
            command, mounts=mounts, workdir=workdir, executable=executable
        )

    wrapper = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
    ]
    for system_path in ("/lib", "/lib64"):
        if Path(system_path).exists():
            wrapper.extend(["--ro-bind", system_path, system_path])
    wrapper.extend(["--dir", "/etc"])
    for system_path in _SYSTEM_PROBE_PATHS:
        if Path(system_path).exists():
            wrapper.extend(["--ro-bind", system_path, system_path])

    # Canonical targets are shallow (``/codex``, ``/opt/x``): bwrap creates the
    # destination itself.  Host-named mounts are deep, so their parents are
    # materialized as empty directories, which is what hides their siblings.
    system_roots = tuple(
        Path(item) for item in ("/usr", "/bin", "/lib", "/lib64", "/etc")
    )
    parents: set[Path] = set()
    for target in host_named:
        parent = target if target.is_dir() else target.parent
        while parent != Path("/") and not any(
            parent == root or root in parent.parents for root in system_roots
        ):
            parents.add(parent)
            parent = parent.parent
    for parent in sorted(parents, key=lambda item: (len(item.parts), str(item))):
        wrapper.extend(["--dir", str(parent)])
    for source, target, writable_mount in mounts:
        flag = "--bind" if writable_mount else "--ro-bind"
        wrapper.extend([flag, str(source), target])
    if canonical is not None:
        wrapper.extend(symlink_repair)
    wrapper.extend(["--chdir", chdir_target])
    for name, value in (setenv or {}).items():
        wrapper.extend(["--setenv", name, str(value)])
    wrapper.append("--")
    return wrapper + translated


def _canonical_runtime_mounts(
    runtimes: tuple[tuple[Path, str], ...],
    *,
    writable: tuple[Path, ...],
    executable: Path | None = None,
) -> tuple[tuple[Path, str], ...]:
    """Reduce declared runtime trees to the mounts the namespace actually needs.

    A tree is *dropped* only when the namespace already shows it somewhere else,
    so that ``_translate_token`` still has a canonical name to map the CLI onto:

    * under ``/usr`` or ``/bin``, which are bound at their own names, so the
      tree's host path is also its in-namespace path;
    * inside (or equal to) a writable mount, which carries its own canonical
      name -- binding it again would only add an alias the agent could observe.

    The reverse containment is *not* redundancy: a tree that **contains** a
    writable mount is not visible through it, and binding it whole would expose
    the session root's neighbourhood -- the private run root included -- under
    the runtime name.  Such a tree is therefore narrowed to the one file the
    namespace has to be able to ``execvp``, bound at the same canonical name the
    whole tree would have given it.  This is the shape a bare (non-``bin/``)
    executable has in the tests, where the CLI sits in the same ``tmp_path`` that
    holds the run root; treating it as redundant is what left ``argv[0]``
    untranslated and made bwrap fail with ``execvp ...: No such file or
    directory``.
    """

    kept: list[tuple[Path, str]] = []
    resolved_writable = tuple(item.expanduser().resolve() for item in writable)
    for source, target in runtimes:
        source = source.expanduser()
        if not source.exists():
            raise FileNotFoundError(
                f"required agent runtime path does not exist: {source}"
            )
        resolved = source.resolve()
        if any(
            resolved == system or system in resolved.parents
            for system in (Path("/usr"), Path("/bin"))
        ):
            continue
        if any(
            resolved == item or item in resolved.parents
            for item in resolved_writable
        ):
            continue
        if any(resolved in item.parents for item in resolved_writable):
            source, target = _narrowed_runtime_mount(
                source, target, executable=executable
            )
        if any(source == other for other, _ in kept):
            continue
        kept.append((source, target))
    return tuple(kept)


def _narrowed_runtime_mount(
    source: Path, target: str, *, executable: Path | None
) -> tuple[Path, str]:
    """Shrink a runtime tree that swallows the session to just its executable.

    The narrowed bind keeps the canonical name the executable would have had
    under the whole tree, so ``argv[0]``, ``PATH`` and every already-pinned
    agent-visible string are unchanged; only the tree's *siblings* -- which here
    include the evaluator's private run root -- stop being reachable.
    """

    if executable is not None:
        candidate = executable.expanduser().absolute()
        for spelling in (candidate, candidate.resolve()):
            try:
                relative = spelling.relative_to(source.resolve()).as_posix()
            except ValueError:
                continue
            return spelling, f"{target}/{relative}"
    raise ValueError(
        f"agent runtime tree {source} contains the session's own writable "
        "mounts; binding it would alias the workspace and expose the private "
        "run root, and no executable inside it was declared to narrow it to. "
        "Pass isolated_agent_command(executable=...) or declare a runtime tree "
        "that does not contain the session root."
    )


def _translate_token(
    token: str, *, mounts: tuple[tuple[Path, str, bool], ...]
) -> str:
    """Map a host path onto its canonical name, deepest mount first."""

    for source, target, _writable in sorted(
        mounts, key=lambda item: len(str(item[0])), reverse=True
    ):
        prefix = str(source)
        if token == prefix:
            return target
        if token.startswith(prefix + os.sep):
            return target + token[len(prefix) :]
    return token


def _canonical_executable(
    executable: Path, *, mounts: tuple[tuple[Path, str, bool], ...]
) -> str:
    """In-namespace ``argv[0]``: the first spelling that lands inside a mount.

    A CLI is commonly reached through a symlink, so the invoked, absolute and
    resolved spellings can each be the one the runtime tree was derived from.
    """

    for candidate in (executable, executable.absolute(), executable.resolve()):
        token = _translate_token(str(candidate), mounts=mounts)
        if token != str(candidate):
            return token
    return str(executable)


def _escaping_symlink_repair(
    executable: Path | None, *, mounts: tuple[tuple[Path, str, bool], ...]
) -> list[str]:
    """bwrap ops that re-point an absolute symlink escaping its own mount.

    Canonical mounting re-homes each host tree under a fixed name, which a
    *relative* symlink inside that tree survives -- node's ``bin/codex`` points
    back into its own tree and is still correct under ``/opt/codex-runtime``.
    An *absolute* symlink pointing out of the tree does not: its
    target's host path is exactly what canonical mounting removed, so inside
    the namespace it dangles and ``execvp`` fails with ENOENT.  A virtualenv's
    ``bin/python`` is that shape by construction -- it points at the base
    interpreter, which lives in a different tree and is therefore mounted under
    a different canonical name -- so this is not specific to any one backend.

    Neither of the two obvious repairs is available: bwrap cannot mount *onto*
    a dangling symlink (it opens the destination ``O_CREAT``, follows the link
    and gets ENOENT) and ``--symlink`` onto an existing name is EEXIST.  The
    directory holding the link is therefore rebuilt -- a tmpfs shadows it, every
    entry is re-attached, absolute links are re-pointed at their target's
    *canonical* name, and the result is remounted read-only so the rebuild does
    not hand the agent a writable directory inside a read-only tree.

    Two alternatives were rejected.  Rewriting ``argv[0]`` to the resolved
    interpreter loses the virtualenv: ``pyvenv.cfg`` is found next to
    ``sys.executable``, so running the base interpreter directly drops the
    venv's ``site-packages``.  Mounting the target at its host path would make
    the link resolve but puts a host path -- including the host user's name --
    back into the namespace, which is the whole thing canonical mounting exists
    to prevent.

    Only the CLI's own directory is rebuilt: that is the one path bwrap must
    ``execvp``, and keeping the trigger narrow means a backend whose executable
    is a plain file or a relative link (codex, and every backend today whose
    golden argv is pinned) gets no extra ops at all.
    """

    if executable is None:
        return []
    link = executable.expanduser().absolute()
    # A plain file needs nothing, and a relative link resolves inside its own
    # tree, which canonical mounting keeps intact.
    if not link.is_symlink() or not os.path.isabs(os.readlink(link)):
        return []
    parent = link.parent
    owner = tuple(
        (source, target, writable)
        for source, target, writable in mounts
        if source in parent.parents
    )
    if not owner or any(writable for _s, _t, writable in owner):
        # Not inside a read-only canonical tree (or the tree root itself, which
        # cannot be shadowed without hiding the tree): leave it alone.
        return []
    canonical_parent = _translate_token(str(parent), mounts=mounts)
    resolved = str(link.resolve())
    if canonical_parent == str(parent) or _translate_token(
        resolved, mounts=mounts
    ) == resolved:
        # Either the directory or the escaped target has no canonical name, so
        # there is nothing to point at; re-pointing at the host path is exactly
        # what this exists to avoid.
        return []

    ops = ["--tmpfs", canonical_parent]
    for entry in sorted(parent.iterdir(), key=lambda item: item.name):
        destination = f"{canonical_parent}/{entry.name}"
        if entry.is_symlink():
            raw = os.readlink(entry)
            if os.path.isabs(raw):
                # Translate the *resolved* target, not the raw one: an
                # intermediate directory of the raw target may itself be a
                # host symlink, and only the resolved spelling is what the
                # mount sources were derived from.  A sibling whose target has
                # no canonical name keeps the link it already had: it dangles
                # either way, and the resolved spelling would only make the
                # agent-visible ``readlink`` differ from the un-rebuilt case.
                canonical_target = _translate_token(
                    str(entry.resolve()), mounts=mounts
                )
                if canonical_target != str(entry.resolve()):
                    raw = canonical_target
            ops.extend(["--symlink", raw, destination])
        else:
            ops.extend(["--ro-bind", str(entry), destination])
    ops.extend(["--remount-ro", canonical_parent])
    return ops


def _bound_at_its_host_path(path: Path) -> bool:
    """True when ``path`` keeps its host name inside every namespace we build."""

    return any(
        path == root or root in path.parents
        for root in (Path(item) for item in _SELF_NAMED_SYSTEM_ROOTS)
        if root.exists()
    )


def _require_reachable_executable(
    executable: Path | None,
    *,
    mounts: tuple[tuple[Path, str, bool], ...],
    repaired: bool,
) -> None:
    """Fail at construction if ``argv[0]`` would not exist inside the namespace.

    Canonical mounting describes an agent-visible filesystem and rewrites argv
    to match it; nothing else checks that the *one* path it must be able to
    ``execvp`` is actually in that filesystem.  Both holes found so far had the
    same shape and the same symptom -- ``bwrap: execvp <path>: No such file or
    directory`` -- and both were invisible until the suite ran under real
    bubblewrap, because on macOS ``bwrap`` is faked and only the argv is
    asserted.  Worse, the failure does not look like a harness bug downstream:
    bwrap exits 1, so a backend reports a fabricated turn status (``exit_1``)
    and the run is scored as if the agent had answered.

    The two holes were an executable no mount covers (``argv[0]`` silently left
    as a host path by ``_canonical_executable``) and an absolute symlink whose
    target tree is unmounted (``_escaping_symlink_repair`` silently declining to
    re-point it).  One policy covers both: canonical mode never *guesses* -- if
    the executable will not resolve inside the namespace it describes, that is a
    caller error, raised here, with the missing mount named.
    """

    if executable is None:
        return
    link = executable.expanduser().absolute()
    if not link.exists():
        raise FileNotFoundError(f"agent executable does not exist: {link}")
    token = _canonical_executable(link, mounts=mounts)
    if token == str(link) and not _bound_at_its_host_path(link):
        raise FileNotFoundError(
            f"canonical mounting would run an executable the namespace does not "
            f"contain: argv[0] would stay {token!r}, a host path no mount "
            "provides. Declare a CanonicalMounts runtime tree covering it."
        )
    if repaired or any(source == link for source, _t, _w in mounts):
        # Either the escaping link was re-pointed at a canonical name, or the
        # executable is bound directly (bwrap resolves a symlinked bind source).
        return
    if link.is_symlink() and os.path.isabs(os.readlink(link)):
        target = link.resolve()
        if _translate_token(
            str(target), mounts=mounts
        ) == str(target) and not _bound_at_its_host_path(target):
            raise FileNotFoundError(
                f"canonical mounting would leave argv[0] {token} dangling: it is "
                f"an absolute symlink to {target}, which no mount provides. "
                "Declare a CanonicalMounts runtime tree for the symlink target."
            )


def _translate_argv(
    command: list[str],
    *,
    mounts: tuple[tuple[Path, str, bool], ...],
    workdir: Path,
    executable: Path | None,
) -> list[str]:
    """Rewrite host paths the harness put in argv to their canonical names.

    Two deliberate asymmetries, both inherited from codex and both pinned by
    ``test_canonical_agent_paths.py``:

    * ``argv[0]`` is replaced outright by the in-namespace path of the CLI;
    * the *workspace* is matched by equality only, so a token like
      ``<workdir>/vendor_onboarding/POLICY.md`` is left as a host path.  Every
      other mount is matched by prefix, which is what makes the harness-built
      tokens (claude's ``--settings``, hermes's ``cli.py``) resolvable inside
      the namespace.  Making the workspace prefix-matched too would change what
      the agent sees, so it is proposed separately rather than folded in here.
    """

    workspace_mount = tuple(
        (source, target, writable)
        for source, target, writable in mounts
        if source == workdir
    )
    other_mounts = tuple(
        (source, target, writable)
        for source, target, writable in mounts
        if source != workdir
    )
    translated: list[str] = []
    for index, value in enumerate(command):
        if index == 0 and executable is not None:
            translated.append(_canonical_executable(executable, mounts=mounts))
            continue
        if any(value == str(source) for source, _t, _w in workspace_mount):
            translated.append(workspace_mount[0][1])
            continue
        translated.append(_translate_token(value, mounts=other_mounts))
    return translated


def runtime_tree_for_executable(executable: str, *, path: str | None = None) -> Path:
    """Resolve a CLI and return the install tree needed by common bin layouts."""

    found = (
        shutil.which(executable, path=path)
        if not Path(executable).is_absolute()
        else executable
    )
    if not found:
        raise FileNotFoundError(f"Agent executable not found: {executable}")
    invoked = Path(found).expanduser().absolute()
    if invoked.parent.name == "bin":
        return invoked.parent.parent.resolve()
    return invoked.resolve()


def install_agent_tool_shell(
    *,
    workdir: Path,
    env: Mapping[str, str],
    executable_name: str = "bash",
    agent_workdir: str | Path | None = None,
    extra_dirs: Sequence[str] = (),
    trace_path: str | Path | None = None,
) -> Path:
    """Install a shell whose commands can see only the agent workspace.

    Some harnesses keep their own state in-process but launch model-requested
    commands through ``$SHELL``/``bash``.  The outer namespace must expose the
    native home to that harness; this second namespace prevents its command
    children from inheriting the same view.

    ``workdir`` is where the script is *written* (a host path); ``agent_workdir``
    is the name the script will *run under* -- inside a canonically mounted outer
    namespace the host path no longer exists, so the inner namespace has to be
    described in canonical names.  It defaults to ``workdir`` for callers that
    run the shell directly on the host.

    ``extra_dirs`` are empty directories materialized in the inner namespace.
    They exist for harnesses that build a *third* namespace inside this one: a
    launcher that re-binds one of its own canonical paths needs that path to be
    present here, or its ``bwrap`` fails with ``Can't mkdir <path>: Read-only
    file system`` before the command runs.  They are created empty on purpose --
    the point is that the path resolves, not that its contents cross over.
    """

    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("interactive agent tool isolation requires bubblewrap")

    workdir = workdir.resolve()
    runtime_root = workdir / ".agent"
    shell_dir = runtime_root / "shell"
    tool_bin = runtime_root / "bin"
    shell_dir.mkdir(parents=True, exist_ok=True)
    tool_bin.mkdir(parents=True, exist_ok=True)
    (runtime_root / "home").mkdir(parents=True, exist_ok=True)
    shell_path = shell_dir / executable_name

    # Everything below is evaluated when the script runs, i.e. inside the outer
    # namespace, so it is expressed in agent-visible names.
    inner_workdir = Path(agent_workdir) if agent_workdir is not None else workdir
    tool_bin = inner_workdir / ".agent" / "bin"
    agent_home = inner_workdir / ".agent" / "home"

    args = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
    ]
    for system_path in ("/lib", "/lib64"):
        if Path(system_path).exists():
            args.extend(("--ro-bind", system_path, system_path))
    args.extend(("--dir", "/etc"))
    # The same probe list as the outer namespace: this script is rendered on the
    # host but *runs* inside that namespace, so binding a path the outer one
    # does not expose would make the tool shell fail to start.
    for system_path in _SYSTEM_PROBE_PATHS:
        if Path(system_path).exists():
            args.extend(("--ro-bind", system_path, system_path))

    parents: list[Path] = []
    parent = inner_workdir.parent
    while parent != Path("/"):
        parents.append(parent)
        parent = parent.parent
    for item in reversed(parents):
        args.extend(("--dir", str(item)))
    for extra in extra_dirs:
        args.extend(("--dir", str(extra)))
    args.extend(
        (
            "--bind",
            str(inner_workdir),
            str(inner_workdir),
            "--chdir",
            str(inner_workdir),
            "--clearenv",
            "--setenv",
            "HOME",
            str(agent_home),
            "--setenv",
            "PWD",
            str(inner_workdir),
            "--setenv",
            "PATH",
            f"{tool_bin}:/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "TMPDIR",
            "/tmp",
        )
    )
    for name in (
        "HIMALAYA_CONFIG",
        "LANG",
        "LC_ALL",
        "NO_COLOR",
        "TERM",
        "TZ",
    ):
        value = env.get(name)
        if value:
            # The caller's dict still holds host paths; this namespace only
            # knows the canonical ones.  HIMALAYA_CONFIG points into the
            # agent-visible workspace and therefore needs the same translation
            # as the working directory.
            args.extend(
                (
                    "--setenv",
                    name,
                    str(value).replace(str(workdir), str(inner_workdir)),
                )
            )
    args.extend(("--", "/bin/bash"))
    if trace_path is None:
        args.append('"$@"')
        rendered = " ".join(
            item if item == '"$@"' else shlex.quote(str(item)) for item in args
        )
        body = f"#!/bin/sh\nset -eu\nexec {rendered}\n"
    else:
        # This observer lives outside the model-requested command namespace and
        # writes only to the backend's private home.  It forwards argv and byte
        # streams unchanged; in particular it never repairs, retries or parses
        # a command.  Hermes normally supplies template input in ``bash -c``'s
        # argv (for example a heredoc), so recording argv also captures the
        # exact failing command while keeping it off the agent-visible surface.
        tracer = '''#!/usr/bin/env python3
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid

TRACE_PATH = __TRACE_PATH__
BASE_COMMAND = __BASE_COMMAND__
LIMIT = 65536

def forward(source, target, capture):
    while True:
        chunk = source.read(8192)
        if not chunk:
            break
        if sum(map(len, capture)) < LIMIT:
            capture.append(chunk[: LIMIT - sum(map(len, capture))])
        target.buffer.write(chunk)
        target.buffer.flush()

started = time.time()
argv = sys.argv[1:]
out, err = [], []
proc = subprocess.Popen(BASE_COMMAND + argv, stdin=None, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
threads = [
    threading.Thread(target=forward, args=(proc.stdout, sys.stdout, out), daemon=True),
    threading.Thread(target=forward, args=(proc.stderr, sys.stderr, err), daemon=True),
]
for thread in threads:
    thread.start()
returncode = proc.wait()
for thread in threads:
    thread.join()
stdout = b"".join(out).decode("utf-8", "replace")
stderr = b"".join(err).decode("utf-8", "replace")
command_bytes = b"\\0".join(os.fsencode(item) for item in argv)
diagnostic_text = (stdout + "\\n" + stderr).lower()
event = {
    "trace_id": uuid.uuid4().hex,
    "started_at": started,
    "duration_ms": round((time.time() - started) * 1000, 3),
    "argv": argv,
    "argv_sha256": hashlib.sha256(command_bytes).hexdigest(),
    "stdin_observation": "inherited_not_intercepted",
    "returncode": returncode,
    "stdout": stdout,
    "stderr": stderr,
    "stdout_truncated": sum(map(len, out)) >= LIMIT,
    "stderr_truncated": sum(map(len, err)) >= LIMIT,
    "classification": (
        "cli_crash" if "panicked (crashed)" in diagnostic_text or "application panicked" in diagnostic_text
        else "cli_error" if returncode != 0
        else "success"
    ),
}
with open(TRACE_PATH, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\\n")
sys.exit(returncode)
'''
        body = tracer.replace("__TRACE_PATH__", repr(str(trace_path))).replace(
            "__BASE_COMMAND__", repr([str(item) for item in args])
        )
    shell_path.write_text(body, encoding="utf-8")
    shell_path.chmod(0o755)
    return shell_path


def _require_disjoint(left: Path, right: Path, *, label: str) -> None:
    if left == right or right in left.parents or left in right.parents:
        raise ValueError(f"{label} must be disjoint from the private run root")


def _validate_workspace(root: Path, *, visible_files: tuple[str, ...] | None) -> None:
    if not root.is_dir():
        raise ValueError(f"agent workspace source is not a directory: {root}")
    expected = (
        {Path(item).as_posix() for item in visible_files}
        if visible_files is not None
        else None
    )
    actual: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"agent workspace must not contain symlinks: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative == ".env" or relative.startswith(".env."):
            continue
        actual.add(relative)
    if expected is not None and actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"agent workspace does not match its file allowlist: missing={missing}, unexpected={unexpected}"
        )


def _minimal_readonly_paths(
    paths: Iterable[Path], *, writable: tuple[Path, ...]
) -> tuple[Path, ...]:
    resolved: list[Path] = []
    for raw in paths:
        path = raw.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"required agent runtime path does not exist: {path}"
            )
        if any(
            path == item or item in path.parents or path in item.parents
            for item in writable
        ):
            continue
        if path == Path("/usr") or Path("/usr") in path.parents:
            continue
        if path == Path("/bin") or Path("/bin") in path.parents:
            continue
        if path not in resolved:
            resolved.append(path)
    # Mount parents instead of redundant children when both were requested.
    return tuple(
        path
        for path in resolved
        if not any(other != path and other in path.parents for other in resolved)
    )
