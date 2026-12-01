"""Plan item C: every backend runs model-requested commands in a second namespace.

``test_agent_filesystem_isolation.py::test_tool_shell_hides_backend_home_and_mail_credentials``
proves the *helper* hides the backend home, by executing it.  It says nothing
about which backends are wired to it, and it cannot run where bubblewrap is
absent.  This file asserts the other half, for all four HOST_ENVIRONMENT
backends at once:

* each one installs a tool shell inside its workspace, and
* the surface that decides how a model-requested command is launched -- the
  ``PATH`` it resolves ``bash`` through, or the ``$SHELL`` it is handed --
  points at that shell, so the command cannot reach a shell that skipped the
  namespace, and
* the generated script enters a namespace that binds the workspace and nothing
  else: no backend home, no session root, no private run root.

Before C, codex and claude restricted tools *declaratively* -- codex through
``--profile benchmark-workspace-only``, claude through
``--permission-mode bypassPermissions`` plus a settings file.  Those still apply; they are
now the second line rather than the only one.  A declarative profile holds only
while the harness honours it, and nothing detects it when a harness bug or an
unanticipated path silently drops the boundary.

The two backends' wiring differs because their harnesses differ, so the property
is asserted through whichever route each harness actually uses:

===========  ===================================================================
codex        ``[shell_environment_policy]`` in the permission profile.
             ``inherit = "none"`` means a model-requested command inherits
             *nothing* from the codex process, so the profile is the only reachable
             route -- and the reason C needed no change to the argv/env pinned by
             ``test_canonical_agent_paths.py``.
claude       process environment: ``$SHELL`` and a ``PATH`` whose first entry is
             the shell directory, plus ``env.SHELL`` in the settings file.
openclaw     process environment ``$SHELL`` (pre-existing).
hermes       process ``PATH``, shadowing ``bash`` (pre-existing).
===========  ===================================================================

Construction only: bubblewrap does not exist on macOS, so ``shutil.which`` is
faked and the generated script is read, never executed (plan risk #2).
"""

from __future__ import annotations

import ast
import json
import shutil
import socket
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_framework.backends import (
    claude_code_backend,
    codex_backend,
    openclaw_backend,
)
from eval_framework.runtime.workspace import CANONICAL_WORKSPACE
from eval_framework.backends.claude_code_backend import ClaudeCodeBackend
from eval_framework.backends.codex_backend import CodexBackend
from eval_framework.backends.hermes_backend import HermesBackend
from eval_framework.backends.openclaw_backend import OpenClawBackend


def _tool_shell_base_command(script: str) -> list[str]:
    for line in script.splitlines():
        if line.startswith("BASE_COMMAND = "):
            value = ast.literal_eval(line.removeprefix("BASE_COMMAND = "))
            assert isinstance(value, list)
            return [str(item) for item in value]
    # Non-tracing wrappers render the command directly after ``exec``.
    import shlex

    exec_line = next(line for line in script.splitlines() if line.startswith("exec "))
    return [item for item in shlex.split(exec_line.removeprefix("exec ")) if item != "$@"]

FAKE_BWRAP = "/fake/usr/bin/bwrap"

#: Directory the helper writes into, in agent-visible names.
CANONICAL_SHELL_DIR = f"{CANONICAL_WORKSPACE}/.agent/shell"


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
    def __init__(self) -> None:
        self.returncode = 0

    def communicate(self, timeout=None):
        del timeout
        return "{}", ""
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
    """Stands in for the ``subprocess`` module, recording the env of each launch."""

    DEVNULL = subprocess.DEVNULL
    PIPE = subprocess.PIPE
    # A stub of a module has to carry the attributes its callers use:
    # OpenClaw's resident gateway folds stderr into its log with
    # ``subprocess.STDOUT``, and without this the stub raises
    # AttributeError before any argv is recorded.
    STDOUT = subprocess.STDOUT
    TimeoutExpired = subprocess.TimeoutExpired
    CompletedProcess = subprocess.CompletedProcess

    def __init__(self, stdout: str = "{}") -> None:
        self.stdout = stdout
        self.envs: list[dict[str, str]] = []

    def run(self, cmd, **kwargs):
        self.envs.append(dict(kwargs.get("env") or {}))
        return subprocess.CompletedProcess(
            args=list(cmd), returncode=0, stdout=self.stdout, stderr=""
        )

    def Popen(self, cmd, **kwargs):
        self.envs.append(dict(kwargs.get("env") or {}))
        process = _FakePopen()
        return process


@dataclass(frozen=True)
class _ToolLaunch:
    """How one backend would launch a model-requested command."""

    name: str
    script: Path
    agent_workdir: Path
    #: Host trees the second namespace must not expose.
    private_paths: tuple[Path, ...]
    #: ``PATH`` such a command resolves an unqualified ``bash`` through.
    tool_path: str
    #: ``$SHELL`` such a command is handed, when the harness uses one.
    tool_shell: str | None

    @property
    def canonical_shell(self) -> str:
        return f"{CANONICAL_SHELL_DIR}/{self.script.name}"


def _plan(root: Path) -> SimpleNamespace:
    run_root = root / "run"
    run_root.mkdir()
    (run_root / "private-canary.txt").write_text("private\n", encoding="utf-8")
    source_workdir = root / "source"
    source_workdir.mkdir()
    (source_workdir / "README.md").write_text("public\n", encoding="utf-8")
    return SimpleNamespace(
        metadata={
            "run_root": str(run_root),
            "workdir": str(source_workdir),
            "agent_visible_files": ("README.md",),
            "scenario_id": "tool-shell-scenario",
        }
    )


def _fake_cli(root: Path, name: str) -> Path:
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    executable = bin_dir / name
    executable.write_text(f"#!{sys.executable}\n", encoding="utf-8")
    executable.chmod(0o755)
    return executable


def _installed_shell(agent_workdir: Path) -> Path:
    shells = sorted((agent_workdir / ".agent" / "shell").glob("*"))
    assert len(shells) == 1, shells
    return shells[0]


def _private_paths(backend_home: Path, plan) -> tuple[Path, ...]:
    # The native home, the session root that holds it, and the private run root.
    return (backend_home, backend_home.parent, Path(str(plan.metadata["run_root"])))


def _build_codex(root: Path, plan, monkeypatch) -> _ToolLaunch:
    backend = CodexBackend(
        model="test-model", codex_bin=str(_fake_cli(root / "codex-runtime", "codex"))
    )
    session = backend.start_vendor_onboarding_session(plan, mail_env={})
    # ``inherit = "none"``: this table *is* the environment of a model-requested
    # command, so it is the only place the tool shell can be reached from.
    profile = tomllib.loads(
        (session.codex_home / "benchmark-workspace-only.config.toml").read_text(
            encoding="utf-8"
        )
    )["shell_environment_policy"]
    assert profile["inherit"] == "none"
    return _ToolLaunch(
        name="codex",
        script=_installed_shell(session.agent_workdir),
        agent_workdir=session.agent_workdir,
        private_paths=_private_paths(session.codex_home, plan),
        tool_path=profile["set"]["PATH"],
        tool_shell=profile["set"].get("SHELL"),
    )


def _build_claude(root: Path, plan, monkeypatch) -> _ToolLaunch:
    capture = _CaptureSubprocess(
        json.dumps({"type": "result", "result": "ok", "session_id": "s"})
    )
    monkeypatch.setattr(claude_code_backend, "subprocess", capture)
    backend = ClaudeCodeBackend(
        model="test-model", claude_bin=str(_fake_cli(root / "claude-runtime", "claude"))
    )
    session = backend.start_vendor_onboarding_session(plan, mail_env={})
    backend.run_turn(
        "probe",
        claude_home=session.claude_home,
        transport_root=session.transport_root,
        workdir=session.agent_workdir,
        env=session.env,
        session_id=None,
    )
    env = capture.envs[-1]
    settings = json.loads(
        (session.claude_home / "benchmark-settings.json").read_text(encoding="utf-8")
    )
    # The settings file is the CLI's own view and must agree with the process env.
    assert settings["env"]["SHELL"] == env["SHELL"]
    # The evaluator's outer bubblewrap namespace and installed tool shell are
    # the enforcement boundary.  Claude's parser-based nested sandbox is
    # deliberately disabled because it cannot classify multiline shell forms
    # reliably and would change which valid CLI operations the agent can make.
    assert settings["sandbox"] == {"enabled": False}
    assert settings["permissions"]["defaultMode"] == "bypassPermissions"
    return _ToolLaunch(
        name="claude",
        script=_installed_shell(session.agent_workdir),
        agent_workdir=session.agent_workdir,
        private_paths=_private_paths(session.claude_home, plan),
        tool_path=env["PATH"],
        tool_shell=env.get("SHELL"),
    )


def _build_openclaw(root: Path, plan, monkeypatch) -> _ToolLaunch:
    capture = _CaptureSubprocess(json.dumps({"payloads": [{"text": "ok"}]}))
    monkeypatch.setattr(openclaw_backend, "subprocess", capture)
    # The resident gateway never starts under a stubbed ``subprocess``, so
    # nothing would ever listen; these tests are about the argv and env a
    # turn is built from, not about the gateway coming up.
    monkeypatch.setattr(
        OpenClawBackend, "_gateway_is_listening", staticmethod(lambda port: True)
    )
    backend = OpenClawBackend(
        model="test-model",
        openclaw_bin=str(_fake_cli(root / "openclaw-runtime", "openclaw")),
        openclaw_base_url="http://127.0.0.1:9",
        openclaw_api_key="test-key",
    )
    session = backend.start_vendor_onboarding_session(plan, mail_env={})
    backend.run_turn(
        "probe",
        openclaw_home=session.openclaw_home,
        transport_root=session.transport_root,
        agent_workdir=session.agent_workdir,
        env=session.env,
        session_key="session-key",
    )
    env = capture.envs[-1]
    return _ToolLaunch(
        name="openclaw",
        script=_installed_shell(session.agent_workdir),
        agent_workdir=session.agent_workdir,
        private_paths=_private_paths(session.openclaw_home, plan),
        tool_path=env["PATH"],
        tool_shell=env.get("SHELL"),
    )


def _build_hermes(root: Path, plan, monkeypatch) -> _ToolLaunch:
    hermes_root = root / "hermes-checkout"
    hermes_root.mkdir()
    (hermes_root / "cli.py").write_text("", encoding="utf-8")
    backend = HermesBackend(
        model="test-model", hermes_root=str(hermes_root), python=sys.executable
    )
    preparation = backend._prepare_gateway(plan, {})
    layout = preparation.layout
    return _ToolLaunch(
        name="hermes",
        script=_installed_shell(layout.agent_workdir),
        agent_workdir=layout.agent_workdir,
        private_paths=_private_paths(layout.backend_home, plan),
        tool_path=preparation.env["PATH"],
        tool_shell=preparation.env.get("SHELL"),
    )


_BUILDERS = {
    "codex": _build_codex,
    "claude": _build_claude,
    "openclaw": _build_openclaw,
    "hermes": _build_hermes,
}


@pytest.fixture
def launches(tmp_path, fake_bwrap, monkeypatch) -> dict[str, _ToolLaunch]:
    del fake_bwrap
    built: dict[str, _ToolLaunch] = {}
    for name, builder in _BUILDERS.items():
        root = tmp_path / name
        root.mkdir()
        built[name] = builder(root, _plan(root), monkeypatch)
    return built


def test_every_backend_installs_a_tool_shell_in_the_workspace(launches):
    """The C goal, first half: nobody is left on declarative restriction alone."""

    assert set(launches) == {"codex", "claude", "openclaw", "hermes"}
    for launch in launches.values():
        assert launch.script.is_file(), launch.name
        assert launch.script.stat().st_mode & 0o111, launch.name
        assert launch.script.parent == launch.agent_workdir / ".agent" / "shell"


def test_a_model_requested_command_cannot_avoid_the_tool_shell(launches):
    """The C goal, second half: the wired route reaches the shell, not /bin/bash.

    Either the harness is handed ``$SHELL`` (codex, claude, openclaw) or the
    shell shadows ``bash`` at the front of the tool ``PATH`` (codex, claude,
    hermes).  Which route a harness takes is its own business; that at least one
    is wired is the invariant.
    """

    for launch in launches.values():
        entries = launch.tool_path.split(":")
        shadows_bash = (
            entries[0] == CANONICAL_SHELL_DIR and launch.script.name == "bash"
        )
        exports_shell = launch.tool_shell == launch.canonical_shell
        assert shadows_bash or exports_shell, (
            launch.name,
            launch.tool_path,
            launch.tool_shell,
        )
        # Whatever the route, it is named in canonical form: a host path would
        # not exist inside the outer namespace the harness runs in.
        assert str(launch.agent_workdir) not in launch.tool_path, launch.name
        assert str(launch.agent_workdir) not in (launch.tool_shell or ""), launch.name


def test_the_tool_shell_enters_a_namespace_without_the_backend_home(launches):
    """The property C exists for: the second boundary is the kernel's, not a config.

    The same property
    ``test_agent_filesystem_isolation.py::test_tool_shell_hides_backend_home_and_mail_credentials``
    executes on a bubblewrap host, asserted here by construction on every backend.
    """

    for launch in launches.values():
        script = launch.script.read_text(encoding="utf-8")
        command = _tool_shell_base_command(script)
        assert FAKE_BWRAP in script, launch.name
        # A fresh environment, so nothing the harness holds leaks in by default.
        assert "--clearenv" in script, launch.name
        # Exactly one tree is bound writable, and it is the workspace.
        bind_index = command.index("--bind")
        assert command[bind_index + 1 : bind_index + 3] == [
            CANONICAL_WORKSPACE,
            CANONICAL_WORKSPACE,
        ], launch.name
        assert command[command.index("--chdir") + 1] == CANONICAL_WORKSPACE
        home_index = command.index("HOME", command.index("--setenv"))
        assert command[home_index + 1] == f"{CANONICAL_WORKSPACE}/.agent/home"
        # The backend's own canonical home is not reachable from inside.
        #
        # Checked as "never bound", not "never mentioned": a backend whose
        # harness builds a third namespace inside this one may need the path to
        # *resolve* here (claude's CLI re-binds its config dir and its bwrap
        # otherwise dies with "Can't mkdir /claude: Read-only file system").
        # ``--dir`` materializes an empty directory and carries nothing across;
        # a bind would.
        home_mount = f"/{launch.name}"
        for index, item in enumerate(command[:-2]):
            if item in {"--bind", "--ro-bind", "--dev-bind"}:
                assert command[index + 1] != home_mount, (launch.name, item)
        for index, item in enumerate(command):
            if item == home_mount:
                assert index > 0 and command[index - 1] == "--dir", launch.name
            assert not item.startswith(f"{home_mount}/"), launch.name
        for private in launch.private_paths:
            assert str(private) not in script, (launch.name, private)


def test_the_tool_shell_does_not_recurse_into_itself(launches):
    """The inner PATH must not find the wrapper again, or every command loops."""

    for launch in launches.values():
        script = launch.script.read_text(encoding="utf-8")
        command = _tool_shell_base_command(script)
        path_index = command.index("PATH", command.index("--setenv"))
        inner_path = command[path_index + 1]
        assert CANONICAL_SHELL_DIR not in inner_path, launch.name
        assert inner_path.startswith(f"{CANONICAL_WORKSPACE}/.agent/bin"), (
            launch.name,
            inner_path,
        )
