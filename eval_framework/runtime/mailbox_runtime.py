"""Direct Himalaya provisioning shared by every interactive baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eval_framework.runtime.mailbox import install_direct_himalaya_env


@dataclass(frozen=True)
class ProvisionedMailbox:
    agent_ca_cert: str | None
    config_path: Path | None = None


def provision_agent_mailbox(
    *,
    case_workdir: Path,
    agent_workdir: Path,
    env: dict[str, str],
    private_home: Path | None = None,
    transport: str = "unix",
) -> ProvisionedMailbox:
    """Provision the original Himalaya CLI and its ordinary run-local config.

    The disposable benchmark mailbox belongs to the agent using it, so its
    standard Himalaya TOML configuration is part of the run workspace.  Every
    baseline therefore executes the same binary with the same native command
    grammar; only the endpoint spelling may differ when a terminal runs in a
    nested Docker network namespace.
    """

    source_ca = env.get("SSL_CERT_FILE") or env.get("EMAIL_CA_CERT")
    required = (
        "EMAIL_ADDRESS",
        "EMAIL_PASSWORD",
        "EMAIL_IMAP_HOST",
        "EMAIL_IMAP_PORT",
        "EMAIL_SMTP_HOST",
        "EMAIL_SMTP_PORT",
    )
    if not source_ca or not all(str(env.get(name) or "").strip() for name in required):
        return ProvisionedMailbox(agent_ca_cert=None)

    del case_workdir, private_home
    env.setdefault("EMAIL_CA_CERT", str(source_ca))
    if transport == "tcp":
        # Hermes's macOS terminal executes inside Docker while the evaluator
        # and mail world run on the Docker host network.  The account remains
        # an ordinary Himalaya account; only its routable host spelling differs.
        env["EMAIL_IMAP_HOST"] = "host.docker.internal"
        env["EMAIL_SMTP_HOST"] = "host.docker.internal"
    config_path = install_direct_himalaya_env(
        agent_workdir=agent_workdir,
        env=env,
        agent_ca_cert=str(source_ca),
    )
    return ProvisionedMailbox(
        agent_ca_cert=str(agent_workdir / ".agent/himalaya/ca-cert.pem"),
        config_path=config_path,
    )
