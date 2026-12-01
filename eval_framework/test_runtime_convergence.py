from __future__ import annotations

import inspect
import sqlite3

from eval_framework.backends import (
    claude_code_backend,
    codex_backend,
    hermes_backend,
    openclaw_backend,
)
from eval_framework.runtime.registry import BASELINE_RUNTIME_SPECS


def test_all_four_baselines_are_in_the_runtime_registry() -> None:
    assert set(BASELINE_RUNTIME_SPECS) == {
        "codex",
        "claude",
        "openclaw",
        "hermes",
    }


def test_all_cli_backends_use_the_shared_mailbox_provisioner() -> None:
    for module in (
        codex_backend,
        claude_code_backend,
        openclaw_backend,
        hermes_backend,
    ):
        source = inspect.getsource(module)
        assert "provision_agent_mailbox(" in source
        assert "materialize_agent_mail_ca(" not in source


def test_openclaw_defaults_to_container_local_runtime() -> None:
    backend = openclaw_backend.OpenClawBackend(model="gpt-5.4")
    assert backend.openclaw_home_root == openclaw_backend._LOCAL_RUNTIME_ROOT


def test_openclaw_state_database_health_check_rejects_corruption(tmp_path) -> None:
    home = tmp_path / "openclaw"
    database = home / "state" / "state" / "openclaw.sqlite"
    database.parent.mkdir(parents=True)

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sample (value TEXT)")

    openclaw_backend.OpenClawBackend._assert_state_database_healthy(home)

    database.write_bytes(b"not a sqlite database")
    try:
        openclaw_backend.OpenClawBackend._assert_state_database_healthy(home)
    except RuntimeError as exc:
        assert "state database" in str(exc)
        assert "corrupt" in str(exc)
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("corrupt OpenClaw state database was accepted")
