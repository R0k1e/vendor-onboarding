"""A2 acceptance: all four backends show the agent the same canonical paths.

This test pins that Codex's agent-visible surface did
not change when A2 moved it onto the shared helper.  This file asserts the other
half of A2: that claude, openclaw and hermes now produce *codex's* view rather
than their own.

For one plan, every backend must

* bind the agent workspace at ``/workspace`` and chdir into a canonical name;
* report ``PWD=/workspace`` and a ``HOME`` under its own ``/<backend>`` mount;
* resolve the same plan file to the same agent-visible path; and
* leak no host path -- not the private run root, not the agent runtime root, not
  the per-run session id -- into anything the agent process can read.

Construction only: bubblewrap does not exist on macOS, so ``shutil.which`` is
faked for ``bwrap`` and the generated argv is asserted, never executed.  Real
execution needs a Linux host (plan risk #2).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_framework.backends import (
    claude_code_backend,
    codex_backend,
    openclaw_backend,
)
from eval_framework.runtime.workspace import (
    CANONICAL_WORKSPACE,
    CanonicalMounts,
    isolated_agent_command,
)
from eval_framework.backends.claude_code_backend import ClaudeCodeBackend
from eval_framework.backends.codex_backend import CodexBackend
from eval_framework.backends.hermes_backend import HermesBackend
from eval_framework.backends.openclaw_backend import OpenClawBackend

FAKE_BWRAP = "/fake/usr/bin/bwrap"

#: Written into the workspace and referenced through an ``EMAIL_``-prefixed
#: variable, which is the one env allowlist rule all four backends share.
PLAN_FILE = "vendor_onboarding/POLICY.md"
AGENT_PLAN_FILE = f"{CANONICAL_WORKSPACE}/{PLAN_FILE}"


@pytest.fixture
def fake_bwrap(monkeypatch):
    """Answer only the ``bwrap`` lookup; every other CLI is resolved for real."""

    real_which = shutil.which

    def _which(name, *args, **kwargs):
        if name == "bwrap":
            return FAKE_BWRAP
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", _which)


class _FakePopen:
    def __init__(self, stdout: str) -> None:
        self.returncode = 0
        self._stdout = stdout

    def communicate(self, timeout=None):
        del timeout
        return self._stdout, ""
    def poll(self):
        # ``None`` means still running.  OpenClaw's resident gateway is polled
        # for liveness while the backend waits for it to listen.
        return None

    def terminate(self):
        listener = getattr(self, "_listener", None)
        if listener is not None:
            listener.close()
            self._listener = None
        self.returncode = 0

    kill = terminate

    def wait(self, timeout=None):
        del timeout
        return self.returncode



class _CaptureSubprocess:
    """Stands in for the ``subprocess`` module, recording argv and env."""

    DEVNULL = subprocess.DEVNULL
    PIPE = subprocess.PIPE
    # A stub of a module has to carry the attributes its callers use:
    # OpenClaw's resident gateway folds stderr into its log with
    # ``subprocess.STDOUT``, and without this the stub raises
    # AttributeError before any argv is recorded.
    STDOUT = subprocess.STDOUT
    TimeoutExpired = subprocess.TimeoutExpired
    CompletedProcess = subprocess.CompletedProcess

    def __init__(self, stdout: str = "") -> None:
        self.stdout = stdout
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def _record(self, cmd, kwargs) -> None:
        self.calls.append((list(cmd), dict(kwargs.get("env") or {})))


    def run(self, cmd, **kwargs):
        self._record(cmd, kwargs)
        return subprocess.CompletedProcess(
            args=list(cmd), returncode=0, stdout=self.stdout, stderr=""
        )

    def Popen(self, cmd, **kwargs):
        self._record(cmd, kwargs)
        process = _FakePopen(self.stdout)
        return process


@dataclass(frozen=True)
class _Isolated:
    """One backend's generated turn, as the agent process would receive it."""

    name: str
    argv: list[str]
    env: dict[str, str]
    host_paths: tuple[Path, ...]
    cli_config: str

    @property
    def agent_argv(self) -> list[str]:
        return self.argv[self.argv.index("--") + 1 :]

    def mount_target(self, source: Path) -> str:
        return self.argv[self.argv.index(str(source)) + 1]

    @property
    def chdir_target(self) -> str:
        return self.argv[self.argv.index("--chdir") + 1]

    @property
    def agent_visible_strings(self) -> tuple[str, ...]:
        return (*self.agent_argv, *self.env.values(), self.cli_config)


#: bwrap ops that make a path exist inside the namespace, and where in the op
#: the *in-namespace* name sits.
_NAMESPACE_OPS = {
    "--bind": 2,
    "--ro-bind": 2,
    "--symlink": 2,
    "--dir": 1,
    "--tmpfs": 1,
    "--proc": 1,
    "--dev": 1,
}


def _namespace_paths(argv: list[str]) -> tuple[str, ...]:
    """Every path the argv itself promises will exist inside the namespace."""

    end = argv.index("--")
    return tuple(
        argv[index + offset]
        for index, item in enumerate(argv[:end])
        if (offset := _NAMESPACE_OPS.get(item)) is not None
    )


def _provided_by_the_namespace(argv: list[str], path: str) -> bool:
    return any(
        path == provided or path.startswith(provided.rstrip("/") + "/")
        for provided in _namespace_paths(argv)
    )


def _plan(tmp_path: Path) -> SimpleNamespace:
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "private-canary.txt").write_text("private\n", encoding="utf-8")
    source_workdir = tmp_path / "source"
    (source_workdir / "vendor_onboarding").mkdir(parents=True)
    (source_workdir / PLAN_FILE).write_text("policy\n", encoding="utf-8")
    return SimpleNamespace(
        metadata={
            "run_root": str(run_root),
            "workdir": str(source_workdir),
            "scenario_id": "canonical-paths-scenario",
        }
    )


def _fake_cli(root: Path, name: str) -> Path:
    """A CLI in the ``<tree>/bin/<name>`` layout every backend understands."""

    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    executable = bin_dir / name
    executable.write_text(f"#!{sys.executable}\n", encoding="utf-8")
    executable.chmod(0o755)
    return executable


def _host_paths(layout_home: Path, workdir: Path, run_root: Path) -> tuple[Path, ...]:
    # The session root and its id are the strings A2 exists to remove; the run
    # root is the private evaluator tree that must never have been visible.
    return (run_root, layout_home, workdir, layout_home.parent)


def _build_codex(tmp_path: Path, plan, monkeypatch) -> _Isolated:
    executable = _fake_cli(tmp_path / "codex-runtime", "codex")
    capture = _CaptureSubprocess(
        stdout=json.dumps({"type": "item.completed", "item": {"text": "ok"}}) + "\n"
    )
    monkeypatch.setattr(codex_backend, "subprocess", capture)
    backend = CodexBackend(model="test-model", codex_bin=str(executable))
    session = backend.start_vendor_onboarding_session(plan, mail_env={})
    session.env["EMAIL_PLAN_FILE"] = str(session.agent_workdir / PLAN_FILE)
    backend.run_turn(
        "probe",
        codex_home=session.codex_home,
        workdir=session.agent_workdir,
        env=session.env,
        filesystem_isolated=True,
    )
    argv, env = capture.calls[-1]
    return _Isolated(
        name="codex",
        argv=argv,
        env=env,
        host_paths=_host_paths(
            session.codex_home,
            session.agent_workdir,
            Path(str(plan.metadata["run_root"])),
        ),
        cli_config=(
            session.codex_home / "benchmark-workspace-only.config.toml"
        ).read_text(encoding="utf-8"),
    )


def _build_claude(tmp_path: Path, plan, monkeypatch) -> _Isolated:
    executable = _fake_cli(tmp_path / "claude-runtime", "claude")
    capture = _CaptureSubprocess(
        stdout=json.dumps({"type": "result", "result": "ok", "session_id": "s"}) + "\n"
    )
    monkeypatch.setattr(claude_code_backend, "subprocess", capture)
    backend = ClaudeCodeBackend(model="test-model", claude_bin=str(executable))
    session = backend.start_vendor_onboarding_session(plan, mail_env={})
    session.env["EMAIL_PLAN_FILE"] = str(session.agent_workdir / PLAN_FILE)
    backend.run_turn(
        "probe",
        claude_home=session.claude_home,
        transport_root=session.transport_root,
        workdir=session.agent_workdir,
        env=session.env,
        session_id=None,
    )
    argv, env = capture.calls[-1]
    return _Isolated(
        name="claude",
        argv=argv,
        env=env,
        host_paths=_host_paths(
            session.claude_home,
            session.agent_workdir,
            Path(str(plan.metadata["run_root"])),
        ),
        cli_config=(session.claude_home / "benchmark-settings.json").read_text(
            encoding="utf-8"
        ),
    )


def _build_openclaw(tmp_path: Path, plan, monkeypatch) -> _Isolated:
    executable = _fake_cli(tmp_path / "openclaw-runtime", "openclaw")
    capture = _CaptureSubprocess(
        stdout=json.dumps({"payloads": [{"text": "ok"}], "sessionId": "s"}) + "\n"
    )
    monkeypatch.setattr(openclaw_backend, "subprocess", capture)
    # The resident gateway never starts under a stubbed ``subprocess``, so
    # nothing would ever listen; these tests are about the argv and env a
    # turn is built from, not about the gateway coming up.
    monkeypatch.setattr(
        OpenClawBackend, "_gateway_is_listening", staticmethod(lambda port: True)
    )
    backend = OpenClawBackend(
        model="test-model",
        openclaw_bin=str(executable),
        openclaw_base_url="http://127.0.0.1:9",
        openclaw_api_key="test-key",
    )
    session = backend.start_vendor_onboarding_session(plan, mail_env={})
    session.env["EMAIL_PLAN_FILE"] = str(session.agent_workdir / PLAN_FILE)
    backend.run_turn(
        "probe",
        openclaw_home=session.openclaw_home,
        transport_root=session.transport_root,
        agent_workdir=session.agent_workdir,
        env=session.env,
        session_key="session-key",
    )
    argv, env = capture.calls[-1]
    return _Isolated(
        name="openclaw",
        argv=argv,
        env=env,
        host_paths=_host_paths(
            session.openclaw_home,
            session.agent_workdir,
            Path(str(plan.metadata["run_root"])),
        ),
        cli_config=(session.openclaw_home / "openclaw.json").read_text(
            encoding="utf-8"
        ),
    )




def _build_hermes(tmp_path: Path, plan, monkeypatch) -> _Isolated:
    hermes_root = tmp_path / "hermes-checkout"
    hermes_root.mkdir()
    (hermes_root / "cli.py").write_text("", encoding="utf-8")
    backend = HermesBackend(
        model="test-model", hermes_root=str(hermes_root), python=sys.executable
    )
    preparation = backend._prepare_gateway(
        plan, {"EMAIL_PLAN_FILE": f"<workspace>/{PLAN_FILE}"}
    )
    layout = preparation.layout
    # Hermes builds its own environment inside ``_prepare_gateway``, so the
    # workspace-derived probe is substituted after the layout exists and the
    # canonical translation is re-run over it the same way the backend does.
    env = dict(preparation.env)
    env["EMAIL_PLAN_FILE"] = env["EMAIL_PLAN_FILE"].replace(
        "<workspace>", str(layout.agent_workdir)
    )
    env["EMAIL_PLAN_FILE"] = env["EMAIL_PLAN_FILE"].replace(
        str(layout.agent_workdir), CANONICAL_WORKSPACE
    )
    return _Isolated(
        name="hermes",
        argv=preparation.cmd,
        env=env,
        host_paths=_host_paths(
            layout.backend_home,
            layout.agent_workdir,
            Path(str(plan.metadata["run_root"])),
        ),
        cli_config=(layout.backend_home / "config.yaml").read_text(encoding="utf-8"),
    )


_BUILDERS = {
    "codex": _build_codex,
    "claude": _build_claude,
    "openclaw": _build_openclaw,
    "hermes": _build_hermes,
}


@pytest.fixture
def isolated(tmp_path, fake_bwrap, monkeypatch):
    """Build all four backends' isolated turns from one plan."""

    del fake_bwrap
    monkeypatch.delenv("EMAIL_PLAN_FILE", raising=False)
    # Variables an outer Claude Code session exports (e.g. CLAUDE_CODE_EXECPATH,
    # the host path of its own binary) would otherwise flow into the probe
    # environment when the suite itself is launched from Claude Code.
    for name in list(os.environ):
        if name == "CLAUDECODE" or name.startswith("CLAUDE_CODE_"):
            monkeypatch.delenv(name, raising=False)
    built: dict[str, _Isolated] = {}
    for name, builder in _BUILDERS.items():
        root = tmp_path / name
        root.mkdir()
        built[name] = builder(root, _plan(root), monkeypatch)
    return built


def test_every_backend_binds_the_workspace_at_the_same_canonical_name(isolated):
    """The A2 goal: one workspace name, whatever backend is running."""

    for backend in isolated.values():
        workdir = backend.host_paths[2]
        assert backend.mount_target(workdir) == CANONICAL_WORKSPACE, backend.name
        assert backend.chdir_target.startswith("/"), backend.name
        assert backend.chdir_target in (
            CANONICAL_WORKSPACE,
            *[
                target
                for target in backend.argv
                if target.startswith("/opt/")
            ],
        ), backend.name


def test_every_backend_mounts_its_home_at_its_own_canonical_name(isolated):
    for name, backend in isolated.items():
        backend_home = backend.host_paths[1]
        assert backend.mount_target(backend_home) == f"/{name}"
        assert backend.env["HOME"].startswith(f"/{name}")
        assert backend.env["PWD"] == CANONICAL_WORKSPACE


def test_every_backend_resolves_the_plan_file_to_the_same_agent_path(isolated):
    """One plan file, one agent-visible path, on all four backends."""

    resolved = {
        name: backend.env["EMAIL_PLAN_FILE"] for name, backend in isolated.items()
    }
    assert set(resolved.values()) == {AGENT_PLAN_FILE}
    for backend in isolated.values():
        assert (
            f"{backend.env['PWD']}/{PLAN_FILE}" == AGENT_PLAN_FILE
        ), backend.name


def test_no_agent_visible_string_contains_a_host_path(isolated):
    """Nothing the agent reads may carry the run root, runtime root or run id."""

    for backend in isolated.values():
        leaks = [
            (str(host), value)
            for host in backend.host_paths
            for value in backend.agent_visible_strings
            if str(host) in value
        ]
        assert leaks == [], f"{backend.name}: {leaks}"
        session_id = backend.host_paths[1].parent.name
        assert session_id.startswith("run-")
        assert not [
            value for value in backend.agent_visible_strings if session_id in value
        ], backend.name
        assert not [
            value
            for value in backend.agent_visible_strings
            if os.path.expanduser("~") in value
        ], backend.name


# --------------------------------------------------------------------------
# argv[0] must exist in the namespace the same argv describes.
#
# A2 shipped with argv and env assertions that never checked the one path bwrap
# has to be able to ``execvp``.  Both isolation bugs found under real bubblewrap
# were that check missing: the argv named a CLI the mount list did not provide,
# and the only symptom was ``bwrap: execvp <path>: No such file or directory``
# -- which exits 1, so the backend reported a fabricated turn status instead of
# a harness error.  These two tests are that check, and they need no bwrap.
# --------------------------------------------------------------------------


def test_every_backend_argv0_is_reachable_inside_the_namespace_it_describes(isolated):
    """Cross-check argv[0] against the mount ops of the very same argv."""

    for backend in isolated.values():
        argv0 = backend.agent_argv[0]
        assert argv0.startswith("/"), f"{backend.name}: argv[0] is not absolute"
        assert _provided_by_the_namespace(backend.argv, argv0), (
            f"{backend.name}: argv[0] {argv0} is under none of "
            f"{sorted(set(_namespace_paths(backend.argv)))} -- bwrap would fail "
            "with execvp ENOENT"
        )


def test_a_bare_executable_beside_the_run_root_stays_reachable(
    tmp_path, fake_bwrap, monkeypatch
):
    """Regression: a CLI whose own directory contains the session and run root.

    ``_codex_runtime_mount`` maps an executable that is not under a ``bin/``
    directory to its *parent*, and in every test the parent is the ``tmp_path``
    that also holds the private run root and the agent runtime root.  Treating
    that tree as "already visible through the writable mounts" dropped it, left
    ``argv[0]`` as a host path, and broke every real-bubblewrap codex turn.  The
    tree must not be bound whole either -- that would publish the run root under
    the runtime name -- so it is narrowed to the executable itself.
    """

    del fake_bwrap
    root = tmp_path.resolve()
    source_workdir = root / "source"
    (source_workdir / "vendor_onboarding").mkdir(parents=True)
    (source_workdir / PLAN_FILE).write_text("policy\n", encoding="utf-8")
    run_root = root / "run"
    run_root.mkdir()
    (run_root / "private-canary.txt").write_text("private\n", encoding="utf-8")
    executable = root / "slow_codex"  # bare: no bin/ directory anywhere
    executable.write_text("#!/bin/sh\nsleep 20\n", encoding="utf-8")
    executable.chmod(0o755)

    capture = _CaptureSubprocess(
        stdout=json.dumps({"type": "item.completed", "item": {"text": "ok"}}) + "\n"
    )
    monkeypatch.setattr(codex_backend, "subprocess", capture)
    backend = CodexBackend(model="test-model", codex_bin=str(executable))
    session = backend.start_vendor_onboarding_session(
        SimpleNamespace(
            metadata={"run_root": str(run_root), "workdir": str(source_workdir)}
        ),
        mail_env={},
    )
    backend.run_turn(
        "probe",
        codex_home=session.codex_home,
        workdir=session.agent_workdir,
        env=session.env,
        filesystem_isolated=True,
    )
    argv, _env = capture.calls[-1]

    argv0 = argv[argv.index("--") + 1]
    # The same in-namespace argv[0] the whole-tree bind used to produce.
    assert argv0 == "/opt/codex-runtime/slow_codex"
    assert _provided_by_the_namespace(argv, argv0)
    # Only the executable is bound, so the run root next to it stays absent.
    assert (str(executable), argv0) in _pairs(argv, "--ro-bind")
    assert str(root) not in _values(argv, "--ro-bind")
    assert [op for op in argv if str(run_root) in op] == []


# --------------------------------------------------------------------------
# Escaping absolute symlinks.
#
# Canonical mounting re-homes each host tree under a fixed name.  A *relative*
# symlink inside a mounted tree survives that (codex's ``bin/codex``); an
# *absolute* one pointing out of the tree does not -- its target's host path is
# exactly what canonical mounting removed.  A virtualenv's ``bin/python`` is
# that shape by construction, and the first real-bubblewrap run of the isolation
# suite hit it as ``bwrap: execvp /opt/hermes-runtime/bin/python: No such file
# or directory``.
# --------------------------------------------------------------------------

RUNTIME_MOUNT = "/opt/probe-runtime"
RESOLVED_MOUNT = "/opt/probe-runtime-resolved"


def _venv_shaped_trees(root: Path) -> tuple[Path, Path]:
    """A venv whose ``bin/python`` is an absolute symlink to another tree."""

    base = root / "base-interpreter"
    (base / "bin").mkdir(parents=True)
    interpreter = base / "bin" / "python3.13"
    interpreter.write_text("#!/bin/sh\n", encoding="utf-8")
    interpreter.chmod(0o755)

    venv = root / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib").mkdir()
    (venv / "pyvenv.cfg").write_text(f"home = {base / 'bin'}\n", encoding="utf-8")
    (venv / "bin" / "python").symlink_to(interpreter)  # absolute, escaping
    (venv / "bin" / "python3").symlink_to("python")  # relative, self-contained
    (venv / "bin" / "activate").write_text("", encoding="utf-8")
    return venv, base


def _runtime_argv(tmp_path: Path, executable: Path, runtimes) -> list[str]:
    workdir = tmp_path / "workspace"
    workdir.mkdir(exist_ok=True)
    backend_home = tmp_path / "home"
    backend_home.mkdir(exist_ok=True)
    return isolated_agent_command(
        [str(executable), "cli.py"],
        workdir=workdir,
        backend_home=backend_home,
        canonical=CanonicalMounts(home="/probe", runtimes=runtimes),
        executable=executable,
    )


def _pairs(argv: list[str], flag: str) -> list[tuple[str, str]]:
    return [
        (argv[index + 1], argv[index + 2])
        for index, value in enumerate(argv)
        if value == flag
    ]


def _index_of(argv: list[str], flag: str, value: str) -> int:
    """Position of one ``flag value`` op -- ``--tmpfs /tmp`` is always present."""

    return next(
        index
        for index, item in enumerate(argv)
        if item == flag and argv[index + 1] == value
    )


def _values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, item in enumerate(argv) if item == flag]


def test_an_absolute_symlink_out_of_its_tree_is_repointed_at_a_canonical_name(
    tmp_path, fake_bwrap
):
    """The venv keeps its own prefix; only the escaping link is re-pointed."""

    del fake_bwrap
    root = tmp_path.resolve()
    venv, base = _venv_shaped_trees(root)

    argv = _runtime_argv(
        root, venv / "bin" / "python", ((venv, RUNTIME_MOUNT), (base, RESOLVED_MOUNT))
    )

    # argv[0] still names the *venv*'s interpreter: running the base one instead
    # would put ``sys.executable`` outside the venv and drop its site-packages.
    assert argv[argv.index("--") + 1] == f"{RUNTIME_MOUNT}/bin/python"
    # The escaping link now points at the resolved tree's canonical name, never
    # at its host path.
    assert (
        f"{RESOLVED_MOUNT}/bin/python3.13",
        f"{RUNTIME_MOUNT}/bin/python",
    ) in _pairs(argv, "--symlink")
    # A relative link is reproduced verbatim; it was never broken.
    assert ("python", f"{RUNTIME_MOUNT}/bin/python3") in _pairs(argv, "--symlink")
    # Every other entry of the rebuilt directory is still there.
    assert (
        str(venv / "bin" / "activate"),
        f"{RUNTIME_MOUNT}/bin/activate",
    ) in _pairs(argv, "--ro-bind")
    # The rebuild uses a tmpfs, so it must not leave a writable directory inside
    # an otherwise read-only runtime tree.
    tmpfs = _index_of(argv, "--tmpfs", f"{RUNTIME_MOUNT}/bin")
    remount = _index_of(argv, "--remount-ro", f"{RUNTIME_MOUNT}/bin")
    assert tmpfs > argv.index(RUNTIME_MOUNT)  # after the tree it shadows
    assert remount > tmpfs
    # The repair is only worth having if it introduces no host path of its own.
    repair = argv[tmpfs : argv.index("--chdir")]
    assert [value for value in repair if str(base) in value] == []


def test_a_relative_symlink_executable_needs_no_repair(tmp_path, fake_bwrap):
    """Codex's shape: nothing extra is emitted, so its golden argv is untouched."""

    del fake_bwrap
    root = tmp_path.resolve()
    tree = root / "node-runtime"
    (tree / "bin").mkdir(parents=True)
    (tree / "lib").mkdir()
    (tree / "lib" / "cli.js").write_text("", encoding="utf-8")
    (tree / "bin" / "codex").symlink_to(Path("..") / "lib" / "cli.js")

    argv = _runtime_argv(root, tree / "bin" / "codex", ((tree, RUNTIME_MOUNT),))

    assert _values(argv, "--tmpfs") == ["/tmp"]
    assert "--remount-ro" not in argv
    assert "--symlink" not in argv
    assert argv[argv.index("--") + 1] == f"{RUNTIME_MOUNT}/bin/codex"


def test_an_unmounted_symlink_target_is_rejected_at_construction(tmp_path, fake_bwrap):
    """With no canonical name to point at, the namespace is simply wrong.

    Re-pointing the link at the host path is not an option -- that is what
    canonical mounting exists to remove -- so the repair has nothing to emit.
    It used to return no ops and let the caller build the argv anyway, which
    only moved the failure to bwrap's ``execvp`` at run time, where a backend
    turns it into a fabricated agent turn.  The same policy that covers an
    executable no mount provides covers this: raise, and name what is missing.
    """

    del fake_bwrap
    root = tmp_path.resolve()
    venv, base = _venv_shaped_trees(root)

    with pytest.raises(FileNotFoundError, match="dangling"):
        _runtime_argv(root, venv / "bin" / "python", ((venv, RUNTIME_MOUNT),))

    # Declaring the missing tree is the fix, and then no repair is skipped.
    argv = _runtime_argv(
        root, venv / "bin" / "python", ((venv, RUNTIME_MOUNT), (base, RESOLVED_MOUNT))
    )
    assert argv[argv.index("--") + 1] == f"{RUNTIME_MOUNT}/bin/python"
