"""Vendor Onboarding entrypoint and backend integration tests.

Domain semantics belong to the focused ``test_vendor_onboarding_*`` suites;
this module proves that public runner names reach the benchmark authority.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from eval_framework.adapters.vendor_onboarding_adapter import (
    AGENT_VISIBLE_FILES,
    VendorOnboardingAdapter,
)
from eval_framework.backends.claude_code_backend import ClaudeCodeBackend
from eval_framework.backends.hermes_backend import HermesBackend
from eval_framework.backends.openclaw_backend import OpenClawBackend
from eval_framework.runner import _make_adapter


@pytest.mark.parametrize(
    "name",
    (
        "vendor-onboarding",
        "vendor_onboarding",
        "vendor",
    ),
)
def test_runner_factory_maps_vendor_names_to_current_adapter(name, tmp_path):
    adapter = _make_adapter(
        name,
        {
            "seed": 41,
            "simulated_days": 7,
            "run_root": str(tmp_path),
        },
    )

    assert isinstance(adapter, VendorOnboardingAdapter)
    assert adapter.seed == 41
    assert adapter.simulated_days == 7


@pytest.mark.parametrize("benchmark", ("vendor-onboarding",))
def test_runner_cli_accepts_current_vendor_contract_without_starting_tasks(
    benchmark, tmp_path
):
    completed = subprocess.run(
        [
            sys.executable,
            "eval_framework/runner.py",
            "--models",
            "test-model",
            "--backends",
            "codex",
            "--benchmarks",
            benchmark,
            "--vendor-onboarding-seed",
            "41",
            "--vendor-onboarding-days",
            "7",
            "--vendor-onboarding-attribution-mode",
            "neutral_fixed",
            "--max-tasks",
            "0",
            "--results-dir",
            str(tmp_path / benchmark),
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Unknown adapter" not in completed.stderr


def test_current_adapter_builds_allowlisted_workspace_and_hidden_truth(tmp_path):
    adapter = VendorOnboardingAdapter(
        seed=41,
        simulated_days=1,
        run_root=str(tmp_path),
    )
    task = next(adapter.get_tasks())
    plan = adapter.build_run_plan(task, model="test-model", backend="oracle")
    run_root = Path(plan.metadata["run_root"])
    workdir = Path(plan.metadata["workdir"])

    assert (run_root / "hidden_truth.json").is_file()

    # The literal, spelled out rather than derived. `AGENT_VISIBLE_FILES` is
    # the authority for what the agent may read, so a test that only compared
    # the plan and the directory *to it* would keep passing through any drift
    # The current contract exposes one baseline-neutral skill file.
    expected = ("skills/vendor-onboarding/SKILL.md",)
    assert AGENT_VISIBLE_FILES == expected

    # Three-way agreement: the authority, what the run plan advertises, and
    # what is actually on disk. Each of the three has been the one that went
    # wrong at least once, so none of them may stand in for another.
    assert plan.metadata["agent_visible_files"] == expected
    on_disk = sorted(
        path.relative_to(workdir).as_posix()
        for path in workdir.rglob("*")
        if path.is_file()
    )
    assert on_disk == sorted(expected)
    assert all((workdir / name).is_file() for name in expected)
    assert all((workdir / name).read_text(encoding="utf-8").strip() for name in expected)

    # Named regressions, so a reappearance reads as itself and not as a set
    # mismatch: the retired per-delivery instruction file, and the workspace
    # mail CLI that `_mailbox_handover` no longer installs.
    assert not (workdir / "mailbox_cli.md").exists()
    assert not (workdir / "mail_cli").exists()
    assert not (workdir / "himalaya").exists()
    assert not (workdir / "POLICY.md").exists()
    assert not (workdir / "README.md").exists()
    assert not (workdir / "mailbox.md").exists()


def test_openclaw_vendor_onboarding_keeps_native_tool_profile(tmp_path):
    backend = OpenClawBackend(model="gpt-5.5")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    backend._write_config(openclaw_home=tmp_path, workspace=workspace)

    config = json.loads((tmp_path / "openclaw.json").read_text(encoding="utf-8"))
    assert config["tools"]["profile"] == "full"
    assert "allow" not in config["tools"]
    assert "deny" not in config["tools"]
    assert "plugins" not in config
    assert "skills" not in config["agents"]["defaults"]
    assert "skills" not in config["agents"]["list"][0]
    assert config["tools"]["fs"] == {"workspaceOnly": True}
    provider = config["models"]["providers"]["openai"]
    assert provider["api"] == "openai-responses"
    assert provider["baseUrl"] == "https://api.openai.com/v1"
    assert "apiKey" not in provider
    # An empty array, never a substituted model entry, and never the key
    # dropped.  Dropping it fails OpenClaw's own schema -- ``ModelProviderSchema``
    # requires ``models`` -- and the gateway exits before it listens.  Carrying
    # a stub is worse than it looks: OpenClaw completes every entry at config
    # load (``applyModelDefinitionDefaults``: ``contextWindow`` 200000,
    # ``maxTokens`` 8192, zero ``cost``) and
    # ``applyConfiguredProviderOverrides`` then prefers those over the catalog,
    # so asking only that the stub carry no explicit budget is not enough --
    # the defaults behind it are the budget.  Empty is pi's "override-only"
    # provider shape: routing overrides apply, no model is merged over the
    # catalog.
    assert provider["models"] == []
    assert "timeoutSeconds" not in config["agents"]["defaults"]


def test_openclaw_timeout_1800_is_written_into_agent_defaults(tmp_path):
    backend = OpenClawBackend(model="gpt-5.5", timeout=1800)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    backend._write_config(openclaw_home=tmp_path, workspace=workspace)
    config = json.loads((tmp_path / "openclaw.json").read_text(encoding="utf-8"))
    assert config["agents"]["defaults"]["timeoutSeconds"] == 1800


def test_cli_adapters_do_not_replace_native_tool_catalogs(tmp_path):
    claude = ClaudeCodeBackend(model="gpt-5.4")
    claude_home = tmp_path / "claude"
    claude_home.mkdir()
    settings_path = claude._write_benchmark_tool_settings(
        claude_home=claude_home,
        agent_workdir="/workspace",
    )
    command = claude._turn_command(
        session_id=None,
        new_session=True,
        tool_isolated=True,
        settings_path=settings_path,
    )
    assert "--tools" not in command
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    # The evaluator's outer namespace is the tool boundary.  Claude's native
    # tool catalog remains available, while its own nested sandbox is disabled
    # so the two bwrap topologies do not fight over sockets and /tmp.
    assert settings["sandbox"] == {"enabled": False}
    assert settings["permissions"] == {"defaultMode": "bypassPermissions"}

    hermes = HermesBackend(model="gpt-5.4", hermes_root=str(tmp_path / "hermes"))
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    hermes._write_gateway_config(
        hermes_home,
        api_host="127.0.0.1",
        api_port=1,
        api_key="test-key",
        terminal_cwd=tmp_path,
    )
    hermes_config = json.loads(
        (hermes_home / "config.yaml").read_text(encoding="utf-8")
    )
    assert hermes_config["platform_toolsets"] == {
        "api_server": ["hermes-api-server"]
    }
    assert "email" not in hermes_config["platforms"]
    assert "memory" not in hermes_config
    assert "security" not in hermes_config
    assert "creation_nudge_interval" not in hermes_config["skills"]
