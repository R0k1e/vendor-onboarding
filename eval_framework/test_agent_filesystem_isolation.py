from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_framework.backends.claude_code_backend import (
    ClaudeCodeBackend,
    ClaudeCodeTurnResult,
)
from eval_framework.runtime.workspace import (
    isolated_agent_command,
    isolated_agent_environment,
    save_native_session_id,
)
from eval_framework.backends.hermes_backend import HermesBackend
from eval_framework.backends.codex_backend import CodexBackend
from eval_framework.backends.openclaw_backend import OpenClawBackend, OpenClawSession

#: These tests execute the real bubblewrap sandbox. bwrap is Linux-only; run
#: them inside the project container (./docker_exec.sh).
requires_bwrap = pytest.mark.skipif(
    shutil.which("bwrap") is None,
    reason="needs bubblewrap (bwrap) on PATH; Linux only -- run inside the container",
)


def _plan(*, private_run_root: Path, source_workdir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        metadata={
            "run_root": str(private_run_root),
            "workdir": str(source_workdir),
            "agent_visible_files": ("README.md",),
        }
    )


def _workspace_and_private_canary(tmp_path: Path) -> tuple[Path, Path]:
    private_run_root = tmp_path / "run"
    private_run_root.mkdir()
    (private_run_root / "private-canary.txt").write_text("private\n", encoding="utf-8")
    source_workdir = tmp_path / "source"
    source_workdir.mkdir()
    (source_workdir / "README.md").write_text("public\n", encoding="utf-8")
    return private_run_root, source_workdir


@requires_bwrap
def test_claude_restart_reopens_home_and_resumes_native_session(
    tmp_path, monkeypatch
):
    """Controlled restart experiment: a new backend object must not fork context."""
    private_run_root, source_workdir = _workspace_and_private_canary(tmp_path)
    fake_claude = tmp_path / "fake-claude"
    fake_claude.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_claude.chmod(0o755)
    save_native_session_id(private_run_root, "claude", "native-session-1")
    calls = []

    def fake_run_turn(_message, **kwargs):
        calls.append(kwargs)
        return ClaudeCodeTurnResult(
            completed=True,
            session_id="native-session-1",
            raw={"stats": {}},
        )

    first_backend = ClaudeCodeBackend(model="test", claude_bin=str(fake_claude))
    monkeypatch.setattr(first_backend, "run_turn", fake_run_turn)
    first = first_backend.start_vendor_onboarding_session(
        _plan(private_run_root=private_run_root, source_workdir=source_workdir),
        mail_env={},
    )
    marker = first.claude_home / "conversation-marker"
    marker.write_text("before interruption\n", encoding="utf-8")
    first.send("before")
    first.close()

    second_backend = ClaudeCodeBackend(model="test", claude_bin=str(fake_claude))
    monkeypatch.setattr(second_backend, "run_turn", fake_run_turn)
    second = second_backend.start_vendor_onboarding_session(
        _plan(private_run_root=private_run_root, source_workdir=source_workdir),
        mail_env={},
    )
    second.send("after")

    assert second.claude_home == first.claude_home
    assert marker.read_text(encoding="utf-8") == "before interruption\n"
    assert calls[0]["new_session"] is False
    assert calls[1]["new_session"] is False
    assert calls[1]["session_id"] == "native-session-1"
    second.close()


@requires_bwrap
def test_claude_runtime_sees_native_home_but_not_transport_or_private_run(
    tmp_path, monkeypatch
):
    private_run_root, source_workdir = _workspace_and_private_canary(tmp_path)
    fake_claude = tmp_path / "fake-claude"
    backend = ClaudeCodeBackend(model="test-model", claude_bin=str(fake_claude))
    session = backend.start_vendor_onboarding_session(
        _plan(private_run_root=private_run_root, source_workdir=source_workdir),
        mail_env={},
    )
    (session.claude_home / "native-canary.txt").write_text("native\n", encoding="utf-8")
    (session.transport_root / "transport-canary.txt").write_text(
        "transport\n", encoding="utf-8"
    )
    fake_claude.write_text(
        f"""#!/bin/sh
if [ -e "{private_run_root / "private-canary.txt"}" ] || [ -e "{session.transport_root / "transport-canary.txt"}" ] || [ -n "$EVAL_RESULTS_DIR" ]; then
  result=LEAKED
elif [ ! -e "$CLAUDE_CONFIG_DIR/native-canary.txt" ] || [ ! -e "$PWD/README.md" ]; then
  result=MISSING_VISIBLE
else
  result=isolated
fi
printf '{{"type":"result","result":"%s","session_id":"claude-sandbox"}}\\n' "$result"
""",
        encoding="utf-8",
    )
    fake_claude.chmod(0o755)
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(private_run_root))

    result = session.send("probe", timeout_s=10)

    assert result.completed is True
    assert result.text == "isolated"
    assert (session.transport_root / "turn-0001.txt").read_text(
        encoding="utf-8"
    ) == "isolated"
    assert not (session.claude_home / "turns").exists()
    settings = json.loads(
        (session.claude_home / "benchmark-settings.json").read_text(encoding="utf-8")
    )
    assert settings["sandbox"] == {"enabled": False}
    command = backend._turn_command(
        session_id=None,
        new_session=True,
        tool_isolated=True,
        settings_path=session.claude_home / "benchmark-settings.json",
    )
    assert "--dangerously-skip-permissions" in command
    assert "--tools" not in command
    # A tool-isolated turn bypasses the CLI's own permission layer *because* the
    # namespace above is the real boundary.  Under ``dontAsk`` the CLI denied
    # whatever its bash parser could not prove sandbox-safe -- including
    # ``cat <<'EOF' | himalaya template send``, the ordinary way to send a
    # multi-line email -- and a 1-day run lost all 18 of its actions to it while
    # reporting a flawless report.  No other backend has such a gate.
    assert "--permission-mode" not in command
    # The adapter must not remove native Claude tools. Network/filesystem and
    # credential boundaries are tested independently from the tool catalog.
    assert "deny" not in settings["permissions"]


@requires_bwrap
def test_openclaw_runtime_sees_native_home_but_not_transport_or_private_run(
    tmp_path, monkeypatch
):
    private_run_root, source_workdir = _workspace_and_private_canary(tmp_path)
    fake_openclaw = tmp_path / "fake-openclaw"
    backend = OpenClawBackend(
        model="test-model",
        openclaw_bin=str(fake_openclaw),
        openclaw_base_url="http://127.0.0.1:9",
        openclaw_api_key="test-key",
    )
    # The fake stays up but does not listen; this test is about what the
    # runtime can see on disk, not about the gateway handshake.
    monkeypatch.setattr(
        OpenClawBackend, "_gateway_is_listening", staticmethod(lambda port: True)
    )
    session = backend.start_vendor_onboarding_session(
        _plan(private_run_root=private_run_root, source_workdir=source_workdir),
        mail_env={},
    )
    (session.openclaw_home / "native-canary.txt").write_text(
        "native\n", encoding="utf-8"
    )
    (session.transport_root / "transport-canary.txt").write_text(
        "transport\n", encoding="utf-8"
    )
    fake_openclaw.write_text(
        f"""#!/bin/sh
# The backend starts a resident gateway before the first turn; a fake that
# returns instead of staying up reports "gateway exited before it listened".
if [ "$1" = "gateway" ]; then
  while true; do sleep 3600; done
fi
if [ -e "{private_run_root / "private-canary.txt"}" ] || [ -e "{session.transport_root / "transport-canary.txt"}" ] || [ -n "$EVAL_RESULTS_DIR" ]; then
  result=LEAKED
elif [ ! -e "$OPENCLAW_HOME/native-canary.txt" ] || [ ! -e "$PWD/README.md" ]; then
  result=MISSING_VISIBLE
else
  result=isolated
fi
printf '{{"payloads":[{{"text":"%s"}}],"sessionId":"openclaw-sandbox"}}\\n' "$result"
""",
        encoding="utf-8",
    )
    fake_openclaw.chmod(0o755)
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(private_run_root))

    result = session.send("probe", timeout_s=10)

    assert result.completed is True
    assert result.text == "isolated"
    assert (session.transport_root / "turn-0001.txt").read_text(
        encoding="utf-8"
    ) == "isolated"
    assert not (session.openclaw_home / "turns").exists()
    config = json.loads(
        (session.openclaw_home / "openclaw.json").read_text(encoding="utf-8")
    )
    assert config["tools"]["fs"]["workspaceOnly"] is True
    assert "allow" not in config["tools"]
    assert "deny" not in config["tools"]
    assert session.env["SHELL"].endswith("/.agent/shell/bash")


def test_openclaw_restarts_gateway_when_listener_disappears(monkeypatch):
    """A dead listener must not turn every later delivery into ECONNREFUSED."""

    class FakeProcess:
        def poll(self):
            return None

    old_process = FakeProcess()
    new_process = FakeProcess()
    stopped = []
    starts = []
    backend = SimpleNamespace(
        _gateway_is_healthy=lambda process, port: False,
        _stop_gateway=lambda process: stopped.append(process),
        _start_gateway=lambda **kwargs: starts.append(kwargs) or new_process,
    )
    session = object.__new__(OpenClawSession)
    session.backend = backend
    session.gateway = old_process
    session.gateway_port = 43210
    session.openclaw_home = Path("/tmp/openclaw-home")
    session.transport_root = Path("/tmp/openclaw-transport")
    session.agent_workdir = Path("/tmp/openclaw-workdir")
    session.env = {}

    session._ensure_gateway()

    assert stopped == [old_process]
    assert session.gateway is new_process
    assert starts[0]["port"] == 43210


@requires_bwrap
def test_hermes_runtime_sees_native_home_but_not_transport_or_private_run(tmp_path):
    private_run_root, source_workdir = _workspace_and_private_canary(tmp_path)
    hermes_root = tmp_path / "hermes"
    hermes_root.mkdir()
    # A2 canonical mounting: the backend home is a *top-level* mount, so there
    # is no session root left in which the evaluator's transport directory
    # could be enumerated, and no host path the agent could name to reach it.
    # The probe therefore checks the property directly instead of stat()ing a
    # host path it can no longer construct.
    (hermes_root / "cli.py").write_text(
        f"""import os
from pathlib import Path
home = Path(os.environ["HERMES_HOME"])
private = Path({str(private_run_root / "private-canary.txt")!r})
workspace = Path(os.environ["PWD"]) / "README.md"
reachable = sorted(entry.name for entry in Path("/").iterdir())
leaked = private.exists() or "transport" in reachable
canonical = home == Path("/hermes") and str(workspace).startswith("/workspace/")
print("LEAKED" if leaked else "isolated" if canonical and (home / "config.yaml").exists() and workspace.exists() else "MISSING_VISIBLE")
""",
        encoding="utf-8",
    )
    backend = HermesBackend(
        model="test-model",
        hermes_root=str(hermes_root),
        python=sys.executable,
    )

    response = backend.run_vendor_onboarding_gateway(
        _plan(private_run_root=private_run_root, source_workdir=source_workdir),
        mail_env={
            "EMAIL_ADDRESS": "procurement@meridian-supply.com",
            "EMAIL_PASSWORD": "mailbox-password",
            "EMAIL_IMAP_HOST": "127.0.0.1",
            "EMAIL_IMAP_PORT": "1993",
            "EMAIL_SMTP_HOST": "127.0.0.1",
            "EMAIL_SMTP_PORT": "1587",
        },
        run_seconds=10,
        startup_delay=0,
    )

    assert response.error is None
    assert response.content.strip() == "isolated"
    hermes_home = Path(response.raw["hermes_home"])
    assert hermes_home.parent.name.startswith("run-")
    assert (
        hermes_home.parent.parent
        == (tmp_path / ".agent_runtime" / "run" / "hermes").resolve()
    )
    # The transport directory must exist on the host, or the in-agent leak check
    # above would pass by finding nothing rather than by being denied.
    transport_root = (
        hermes_home.parent.parent / "transport" / hermes_home.parent.name
    )
    assert transport_root.is_dir()
    assert sorted(item.name for item in hermes_home.parent.iterdir()) == [
        "home",
        "workspace",
    ]
    config = json.loads((hermes_home / "config.yaml").read_text(encoding="utf-8"))
    assert config["platform_toolsets"] == {"api_server": ["hermes-api-server"]}
    assert "email" not in config["platforms"]
    assert "memory" not in config
    assert "security" not in config
    assert "creation_nudge_interval" not in config["skills"]


def test_codex_permission_profile_denies_native_home_to_tool_process(tmp_path):
    codex = shutil.which("codex")
    if codex is None:
        pytest.skip("codex CLI is not installed")
    sandbox_help = subprocess.run(
        [codex, "sandbox", "--help"],
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    if "--permission-profile" not in sandbox_help.stdout + sandbox_help.stderr:
        pytest.skip(
            "installed codex CLI has no permission-profile sandbox surface; "
            "production isolation is enforced by the evaluator's bubblewrap boundary"
        )
    backend_home = tmp_path / "codex-home"
    backend_home.mkdir()
    (backend_home / "session-secret.jsonl").write_text("secret\n", encoding="utf-8")
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    (workdir / "README.md").write_text("visible\n", encoding="utf-8")
    backend = CodexBackend(model="test")
    profile = backend._write_benchmark_permission_profile(
        codex_home=backend_home,
        agent_workdir=workdir,
    )
    profile_text = profile.read_text(encoding="utf-8")
    codex_runtime = Path(codex).resolve().parent.parent
    profile_text = profile_text.replace(
        '"/opt/codex-runtime" = "read"',
        f'{json.dumps(str(codex_runtime))} = "read"',
    )
    profile.write_text(profile_text, encoding="utf-8")
    env = dict(os.environ)
    env["CODEX_HOME"] = str(backend_home)
    env["OPENAI_API_KEY"] = "must-not-reach-tool"
    env["BACKEND_PRIVATE_MARKER"] = "must-not-reach-tool-proc"
    completed = subprocess.run(
        [
            codex,
            "sandbox",
            "--permission-profile",
            "benchmark-workspace-only",
            "--profile",
            "benchmark-workspace-only",
            "--cd",
            str(workdir),
            "/bin/bash",
            "-c",
            (
                f'test -e README.md && test ! -r "{backend_home / "session-secret.jsonl"}" '
                '&& test -z "${OPENAI_API_KEY:-}" '
                "&& ! tr '\\0' '\\n' </proc/1/environ "
                "| grep -q BACKEND_PRIVATE_MARKER"
            ),
        ],
        cwd=workdir,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    command = backend._turn_command(
        workdir=workdir,
        session_id=None,
        tool_isolated=True,
    )
    # The outer evaluator bwrap is the benchmark boundary. Codex must not
    # create a second filesystem mount namespace for apply_patch inside it.
    assert "--dangerously-bypass-approvals-and-sandbox" in command
    assert "--profile" not in command


def test_codex_isolated_resume_command_skips_git_repository_check(tmp_path):
    backend = CodexBackend(model="test-model")

    command = backend._turn_command(
        workdir=tmp_path,
        session_id="00000000-0000-0000-0000-000000000001",
        tool_isolated=True,
    )

    assert "resume" in command
    assert "--skip-git-repo-check" in command
    assert "--dangerously-bypass-approvals-and-sandbox" in command


def test_codex_real_cli_isolated_resume_reaches_session_lookup_outside_git(tmp_path):
    if shutil.which("codex") is None or shutil.which("bwrap") is None:
        return
    backend_home = tmp_path / "codex-home"
    backend_home.mkdir()
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    backend = CodexBackend(model="gpt-5.4")
    backend._write_benchmark_permission_profile(
        codex_home=backend_home,
        agent_workdir=workdir,
    )
    env = dict(os.environ)
    env["CODEX_HOME"] = str(backend_home)

    result = backend.run_turn(
        "must not reach a model",
        codex_home=backend_home,
        workdir=workdir,
        env=env,
        session_id="00000000-0000-0000-0000-000000000001",
        timeout_s=20,
        filesystem_isolated=True,
    )

    assert result.completed is False
    assert result.status == "exit_1"
    assert "no rollout found" in result.raw["stderr"]
    assert "Not inside a trusted directory" not in result.raw["stderr"]


def test_openclaw_workspace_only_policy_passes_vendored_config_schema(tmp_path):
    root = Path(__file__).resolve().parents[1] / "baselines" / "openclaw"
    corepack = shutil.which("corepack")
    if corepack is None or not (root / "node_modules").is_dir():
        return
    home = tmp_path / "openclaw-home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    backend = OpenClawBackend(model="gpt-5.5", openclaw_root=str(root))
    backend._write_config(openclaw_home=home, workspace=workspace)
    env = backend._base_env(dict(os.environ), openclaw_home=home)
    completed = subprocess.run(
        [corepack, "pnpm", "openclaw", "config", "validate"],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
