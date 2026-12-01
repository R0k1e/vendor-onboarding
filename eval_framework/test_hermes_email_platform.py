"""Hermes uses the original Himalaya CLI and must not start a native email actor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_framework.backends import hermes_backend
from eval_framework.backends.base import MailboxDelivery
from eval_framework.backends.hermes_backend import HermesBackend


MAIL_ENV = {
    "EMAIL_ADDRESS": "procurement@meridian-supply.com",
    "EMAIL_PASSWORD": "mailbox-password",
    "EMAIL_IMAP_HOST": "127.0.0.1",
    "EMAIL_IMAP_PORT": "1993",
    "EMAIL_SMTP_HOST": "127.0.0.1",
    "EMAIL_SMTP_PORT": "1587",
    "EMAIL_ALLOWED_USERS": "ap@meridian-supply.com",
}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    hermes_root = tmp_path / "hermes"
    hermes_root.mkdir()
    (hermes_root / "cli.py").write_text("", encoding="utf-8")
    run_root = tmp_path / "run"
    run_root.mkdir()
    source_workdir = tmp_path / "source"
    source_workdir.mkdir()
    (source_workdir / "README.md").write_text("public\n", encoding="utf-8")
    ca_cert = tmp_path / "mail_ca.pem"
    ca_cert.write_text("test-ca\n", encoding="utf-8")

    def _tool_shell(*, workdir, executable_name="bash", **_kwargs):
        path = Path(workdir) / ".agent" / "shell" / executable_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    monkeypatch.setattr(hermes_backend, "install_agent_tool_shell", _tool_shell)
    monkeypatch.setattr(
        hermes_backend, "isolated_agent_command", lambda command, **_kwargs: list(command)
    )

    backend = HermesBackend(
        model="test-model", hermes_root=str(hermes_root), python=sys.executable
    )
    plan = SimpleNamespace(
        metadata={
            "run_root": str(run_root),
            "workdir": str(source_workdir),
            "agent_visible_files": ("README.md",),
            "scenario_id": "hermes-common-mailbox",
        }
    )
    preparation = backend._prepare_gateway(
        plan, dict(MAIL_ENV, SSL_CERT_FILE=str(ca_cert))
    )
    yield preparation


def test_hermes_declares_the_common_cli_mailbox_contract():
    assert HermesBackend.mailbox_delivery is MailboxDelivery.HOST_ENVIRONMENT
    assert "prepare_mailbox" not in HermesBackend.__dict__


def test_gateway_has_no_native_email_platform(prepared):
    preparation = prepared
    config = json.loads(
        (preparation.hermes_home / "config.yaml").read_text(encoding="utf-8")
    )
    assert config["platform_toolsets"] == {"api_server": ["hermes-api-server"]}
    assert "email" not in config["platforms"]


def test_gateway_registers_the_injected_skill_directory(prepared):
    preparation = prepared
    config = json.loads(
        (preparation.hermes_home / "config.yaml").read_text(encoding="utf-8")
    )
    expected = (
        str(preparation.layout.agent_workdir / "skills")
        if hermes_backend._macos_docker_terminal_enabled()
        else "/workspace/skills"
    )
    assert config["skills"]["external_dirs"] == [expected]


def test_raw_mail_credentials_are_removed_after_himalaya_setup(prepared):
    preparation = prepared
    raw_connection_names = {
        "EMAIL_ADDRESS",
        "EMAIL_PASSWORD",
        "EMAIL_IMAP_HOST",
        "EMAIL_IMAP_PORT",
        "EMAIL_SMTP_HOST",
        "EMAIL_SMTP_PORT",
        "EMAIL_SERVER_CERT",
    }
    assert all(name not in preparation.env for name in raw_connection_names)
    config_path = preparation.env.get("HIMALAYA_CONFIG")
    assert config_path
    assert config_path.endswith("/.agent/himalaya/config.toml")
    assert config_path == "/workspace/.agent/himalaya/config.toml" or Path(
        config_path
    ).is_file()
    assert (
        preparation.layout.agent_workdir / ".agent/himalaya/config.toml"
    ).is_file()
    assert "BENCHMARK_MAIL_SOCKET" not in preparation.env
    assert "SSL_CERT_FILE" not in preparation.env
    assert (
        preparation.layout.agent_workdir / ".agent/bin/himalaya"
    ).is_file()
