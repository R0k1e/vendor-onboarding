"""Benchmark-local mailbox CLI helpers.

These helpers are for backends that do not have a native mailbox transport.
They expose a deterministic benchmark-owned mailbox CLI surface and keep TLS
and CA handling inside the wrapper instead of pushing those details onto the
agent.

``install_direct_himalaya_env`` (``MailboxDelivery.HOST_ENVIRONMENT``)
    Every interactive baseline's mailbox surface, via
    ``eval_framework.runtime.mailbox_runtime.provision_agent_mailbox``. The
    real ``himalaya`` binary and its ordinary TOML config -- real login, real
    per-run password -- are installed straight into the agent's own
    workspace. The benchmark mailbox is local and disposable, so there is
    nothing to gain by hiding a credential that is worthless the moment the
    run ends; every baseline therefore runs the same binary with the same
    native command grammar, not a curated shim.

    The account itself is an ordinary Himalaya account read straight out of
    ``config.toml``.

``install_workspace_mail_cli`` (legacy direct-install helper)
    A self-contained CLI plus its config file, installed *into the agent's own
    workspace*, sharing ``_validate_mail_operation``/``_PUBLIC_MAIL_HELP``
    with historical proxy-shaped tests. It is retained for low-level
    compatibility tests only; no interactive baseline uses it, and it predates
    -- and is unrelated to -- the direct-``himalaya`` path above.

    It opens its IMAP/SMTP socket from inside the agent's own process and is
    not used by the vendor-onboarding interactive baselines.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, MutableMapping


_MAIL_ENV_NAMES = (
    "EMAIL_ADDRESS",
    "EMAIL_PASSWORD",
    "EMAIL_IMAP_HOST",
    "EMAIL_IMAP_PORT",
    "EMAIL_SMTP_HOST",
    "EMAIL_SMTP_PORT",
    "EMAIL_CA_CERT",
    "EMAIL_SERVER_CERT",
    "SSL_CERT_FILE",
    "HIMALAYA_CONFIG",
    "HIMALAYA_CONFIG_BENCHMARK",
    "BENCHMARK_MAIL_ATTEMPT_LOG",
    "BENCHMARK_MAIL_CLI_OP_LOG",
)

_PUBLIC_MAIL_HELP = {
    ("envelope", "list"): (
        "Search and list messages in the benchmark mailbox.\n\n"
        "Usage: himalaya envelope list [OPTIONS] [subject <TEXT>]\n\n"
        "Options:\n"
        "  -o, --output <plain|json>  Select output format.\n"
        "  -p, --page <NUMBER>        Select a result page, starting at 1.\n"
        "  -s, --page-size <NUMBER>   Set messages per page.\n"
        "  -h, --help                 Print this help.\n\n"
        "Historical lookup example:\n"
        "  himalaya envelope list -o json -s 1000 subject OBL-00408\n"
    ),
    ("message", "read"): (
        "Read one or more messages by envelope id.\n\n"
        "Usage: himalaya message read [OPTIONS] <ID>...\n\n"
        "Options:\n"
        "  -p, --preview              Read without marking the message seen.\n"
        "      --no-headers           Read only the message body.\n"
        "  -o, --output <plain|json>  Select output format.\n"
        "  -h, --help                 Print this help.\n"
    ),
    ("message", "send"): (
        "Send an RFC 822 message supplied on standard input.\n\n"
        "Usage: himalaya message send\n\n"
        "Required headers: To and Subject. A From header is optional.\n"
        "  -h, --help                 Print this help.\n"
    ),
}
# ``template send`` remains accepted as a compatibility alias for older
# mailbox proxy clients.  ``message send`` is the canonical benchmark surface.
_PUBLIC_MAIL_HELP[("template", "send")] = _PUBLIC_MAIL_HELP[("message", "send")].replace(
    "message send", "template send"
)


def _validate_mail_operation(argv: list[str]) -> str | None:
    """Keep the public shim a mailbox capability, not a generic CLI proxy."""

    if len(argv) < 2:
        return "unsupported mail operation\n"
    operation = tuple(argv[:2])
    if operation not in {
        ("envelope", "list"),
        ("message", "read"),
        ("message", "send"),
        ("template", "send"),
    }:
        return "unsupported mail operation\n"
    help_requested = len(argv) == 3 and argv[2] in {"-h", "--help"}
    if operation in {("message", "send"), ("template", "send")} and len(argv) != 2 and not help_requested:
        return f"{operation[0]} send accepts message content on stdin only\n"

    forbidden = {"-c", "--config", "--debug", "--trace"}
    for argument in argv[2:]:
        if argument in forbidden or argument.startswith("--config="):
            return "unsupported mail option\n"
    return None


def _public_mail_help(argv: list[str]) -> str | None:
    if not any(argument in {"-h", "--help"} for argument in argv[2:]):
        return None
    return _PUBLIC_MAIL_HELP[tuple(argv[:2])]


def install_direct_himalaya_env(
    *,
    agent_workdir: Path,
    env: dict[str, str],
    agent_ca_cert: str,
) -> Path:
    """Expose the original Himalaya binary with a standard config file.

    The CLI baselines run inside a workspace namespace that already contains
    the image's real ``himalaya`` executable. This function writes the ordinary
    Himalaya TOML configuration and run certificate files, then creates the
    canonical workspace-local command that delegates to that runtime binary.

    The benchmark mailbox is local and disposable, so the generated config is
    agent-visible by design.  The agent still only reaches the benchmark mail
    server supplied in ``env``; no developer mailbox configuration is copied.
    """

    required = (
        "EMAIL_ADDRESS",
        "EMAIL_PASSWORD",
        "EMAIL_IMAP_HOST",
        "EMAIL_IMAP_PORT",
        "EMAIL_SMTP_HOST",
        "EMAIL_SMTP_PORT",
    )
    missing = tuple(name for name in required if not str(env.get(name) or "").strip())
    if missing:
        raise RuntimeError(
            "direct Himalaya provisioning is missing mailbox settings: "
            f"{missing!r}"
        )
    himalaya_bin = shutil.which("himalaya", path=env.get("PATH"))
    if not himalaya_bin:
        raise RuntimeError(
            "direct Himalaya provisioning requires the original himalaya binary "
            "on PATH"
        )

    config_dir = agent_workdir / ".agent" / "himalaya"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.toml"

    # Himalaya v1.2 uses the IMAP certificate file as a pinned server leaf,
    # while the SMTP STARTTLS client treats its certificate file as an extra
    # trust root.  Keep both ordinary PEM files in the same visible directory.
    server_cert_source = Path(
        str(env.get("EMAIL_SERVER_CERT") or agent_ca_cert)
    ).resolve()
    ca_cert_source = Path(agent_ca_cert).resolve()
    server_cert_path = config_dir / "server-cert.pem"
    ca_cert_path = config_dir / "ca-cert.pem"
    if server_cert_source != server_cert_path.resolve():
        shutil.copy2(server_cert_source, server_cert_path)
    if ca_cert_source != ca_cert_path.resolve():
        shutil.copy2(ca_cert_source, ca_cert_path)

    # Himalaya v1.2 pins the certificate named by encryption.cert.  A path
    # relative to the agent working directory survives both the host path and
    # the canonical /workspace namespace used by the backends, including
    # Hermes's Docker terminal.
    canonical_server_cert = ".agent/himalaya/server-cert.pem"

    def toml_string(value: object) -> str:
        # JSON double-quoted strings are valid TOML basic strings and correctly
        # escape passwords, addresses, and certificate paths.
        return json.dumps(str(value), ensure_ascii=False)

    config_path.write_text(
        "\n".join(
            (
                "[accounts.meridian]",
                f"email = {toml_string(env['EMAIL_ADDRESS'])}",
                'display-name = "Meridian Procurement"',
                "default = true",
                "message.send.save-copy = false",
                "",
                'backend.type = "imap"',
                f"backend.host = {toml_string(env['EMAIL_IMAP_HOST'])}",
                f"backend.port = {int(env['EMAIL_IMAP_PORT'])}",
                'backend.encryption.type = "tls"',
                f"backend.encryption.cert = {toml_string(canonical_server_cert)}",
                f"backend.login = {toml_string(env['EMAIL_ADDRESS'])}",
                'backend.auth.type = "password"',
                f"backend.auth.raw = {toml_string(env['EMAIL_PASSWORD'])}",
                "",
                'message.send.backend.type = "smtp"',
                f"message.send.backend.host = {toml_string(env['EMAIL_SMTP_HOST'])}",
                f"message.send.backend.port = {int(env['EMAIL_SMTP_PORT'])}",
                # Himalaya v1.2's SMTP dependency does not consume the
                # configured custom certificate; its ``cert`` field is only
                # wired into IMAP.  The benchmark SMTP endpoint is local and
                # accepts plaintext as well as STARTTLS, so use the direct
                # CLI's supported plaintext mode here.  IMAP remains pinned
                # to the run-specific server certificate above.
                'message.send.backend.encryption.type = "none"',
                f"message.send.backend.login = {toml_string(env['EMAIL_ADDRESS'])}",
                'message.send.backend.auth.type = "password"',
                f"message.send.backend.auth.raw = {toml_string(env['EMAIL_PASSWORD'])}",
                "",
                'folder.aliases.inbox = "INBOX"',
                'folder.aliases.sent = "Sent"',
                'folder.aliases.drafts = "Drafts"',
                'folder.aliases.trash = "Trash"',
            )
        )
        + "\n",
        encoding="utf-8",
    )

    # The public contract is the original CLI.  This relocation-safe launcher
    # supplies only Himalaya's standard config environment and forwards argv
    # byte-for-byte; it defines no commands, aliases, help, or mail semantics.
    # Resolving the config relative to the launcher also works in runtimes that
    # mount the workspace at a different absolute path.
    bin_dir = agent_workdir / ".agent" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    public_cli = bin_dir / "himalaya"
    public_cli.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'cli_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
        'export HIMALAYA_CONFIG="${HIMALAYA_CONFIG:-$cli_dir/../himalaya/config.toml}"\n'
        f"exec {shlex.quote(himalaya_bin)} \"$@\"\n",
        encoding="utf-8",
    )
    public_cli.chmod(public_cli.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    # The original CLI reads this standard environment variable.  Remove the
    # transport-only environment names so a baseline cannot accidentally fall
    # back to the old proxy path.
    env.pop("HIMALAYA_CONFIG_BENCHMARK", None)
    env.pop("BENCHMARK_MAIL_SOCKET", None)
    env.pop("SSL_CERT_FILE", None)
    for name in _MAIL_ENV_NAMES:
        env.pop(name, None)
    # Set this after the cleanup loop: HIMALAYA_CONFIG is included in the
    # legacy transport-name set so old proxy environments cannot leak through.
    env["HIMALAYA_CONFIG"] = str(config_path)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    return config_path


# ---------------------------------------------------------------------------
# Workspace mailbox CLI (no bwrap, no process environment)
# ---------------------------------------------------------------------------

WORKSPACE_MAIL_CLI_DIR = "mail_cli"
"""Install directory, relative to the workspace root."""

WORKSPACE_MAIL_CLI_NAME = "himalaya"
"""Command name.  Deliberately the same name the proxied CLI answers to, so
the mailbox instructions can be one text for every backend."""

WORKSPACE_MAIL_CLI_CONFIG_NAME = "mail_cli.json"
"""Config file, resolved by the CLI from ``__file__`` -- never from ``$PATH``,
``$HOME`` or any other environment name."""

WORKSPACE_MAIL_CLI_CA_NAME = "mail_cli_ca.pem"
"""The mail world's CA, copied next to the config so the install is one
relocatable directory."""


@dataclass(frozen=True)
class WorkspaceMailCli:
    """An installed workspace mailbox CLI and the files it consists of."""

    workspace: Path
    root: Path
    executable: Path
    config_path: Path
    ca_path: Path

    @property
    def relative_executable(self) -> str:
        """How to name the command from the workspace root.

        The mailbox instructions must use this, not a bare ``himalaya``: the
        runtime this install exists for does not receive a ``PATH`` from the
        eval framework (see ``install_workspace_mail_cli``).
        """

        return self.executable.relative_to(self.workspace).as_posix()

    @property
    def relative_files(self) -> tuple[str, ...]:
        """Installed files, workspace-relative, for an agent-visible allowlist.

        ``prepare_agent_filesystem(visible_files=...)`` rejects a workspace
        holding anything not listed, so a caller that installs into such a
        workspace has to add these.
        """

        return tuple(
            sorted(
                path.relative_to(self.workspace).as_posix()
                for path in (self.executable, self.config_path, self.ca_path)
            )
        )


def install_workspace_mail_cli(
    *,
    workspace: Path,
    mailbox: Mapping[str, str],
    published_descriptor: Path,
    ca_cert_path: str | Path | None = None,
    attempt_log: Path | None = None,
    cli_op_log: Path | None = None,
    env: MutableMapping[str, str] | None = None,
) -> WorkspaceMailCli:
    """Install a mailbox CLI *inside* the agent's workspace, configured by file.

    Why this exists, and who it is currently for
    --------------------------------------------
    Interactive baselines use ``install_direct_himalaya_env`` instead (the
    original ``himalaya`` binary plus its ordinary config, written straight
    into the agent's workspace -- see that function's docstring). This direct
    install is retained for low-level compatibility tests and for a future
    backend that explicitly accepts a workspace-owned credential file; it is
    not a second mailbox path in the vendor-onboarding benchmark.

    Not a weaker sibling of anything currently live
    -------------------------------------------------
    A curated socket proxy (``BenchmarkMailCliProxy``) used to sit between
    every ``HOST_ENVIRONMENT`` agent and the real ``himalaya``, keeping the
    account config -- and its password -- entirely outside what the agent
    could reach. That proxy is gone: the benchmark mailbox is local and
    disposable, so a run-scoped password has nothing worth hiding, and every
    baseline (``install_direct_himalaya_env`` included) now writes it in
    cleartext into a config file the agent owns and can read, edit, or run the
    real CLI against directly.  This install therefore gives up nothing that
    the now-canonical path does not already give up; the two differ in how the
    config gets published, not in whether the agent can read it.

    That said, ``published_descriptor`` is still enforced rather than merely
    documented: it must be a descriptor file that already exists in this
    workspace and that already publishes the same ``password``.  If it does
    not, this raises -- so this install still cannot be used to hand an agent
    a credential nothing in its workspace already named.

    What it does not depend on
    --------------------------
    No ``bwrap``, no process environment, no dynamically linked binary, no
    third-party package, and no path outside the install directory.  The CLI is
    one stdlib-only Python script that resolves its config, and its CA, from
    ``__file__``.

    A runtime that sandboxes its own agent owns a second boundary underneath
    the eval framework's.  The install only needs the workspace to be visible
    and writable there, a CPython >= 3.9 to be executable, and an outbound TCP
    connection to the mail world's loopback IMAP/SMTP ports to be permitted.
    It is not wired into ``simulator._mailbox_handover``; the four supported
    baselines use the direct ``himalaya`` path above.

    ``env`` is optional and is *not* how the CLI is configured.  When given,
    the install directory is prepended to ``PATH`` purely so a caller that does
    control its agent's environment can also spell the command ``himalaya``.
    Omitting it changes nothing about whether the CLI works.
    """

    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        raise ValueError(f"workspace mail CLI needs an existing workspace: {workspace}")

    password = str(mailbox.get("password") or "")
    _require_published_credentials(
        published_descriptor=Path(published_descriptor),
        workspace=workspace,
        password=password,
    )

    source_ca = Path(ca_cert_path or mailbox.get("ca_cert_path") or "")
    if not source_ca.is_file():
        raise ValueError(
            "workspace mail CLI needs the mail world's CA certificate; "
            f"ca_cert_path={str(source_ca)!r}"
        )

    root = workspace / WORKSPACE_MAIL_CLI_DIR
    root.mkdir(parents=True, exist_ok=True)

    ca_path = root / WORKSPACE_MAIL_CLI_CA_NAME
    ca_path.write_bytes(source_ca.read_bytes())

    config_path = root / WORKSPACE_MAIL_CLI_CONFIG_NAME
    config_path.write_text(
        json.dumps(
            {
                "kind": "benchmark-workspace-mail-cli",
                "version": 1,
                "connection": {
                    "email_address": str(mailbox.get("email_address") or ""),
                    "username": str(
                        mailbox.get("username") or mailbox.get("email_address") or ""
                    ),
                    "password": password,
                    "imap_host": str(mailbox.get("imap_host") or ""),
                    "imap_port": str(mailbox.get("imap_port") or ""),
                    "imap_security": str(mailbox.get("imap_security") or "tls"),
                    "smtp_host": str(mailbox.get("smtp_host") or ""),
                    "smtp_port": str(mailbox.get("smtp_port") or ""),
                    "smtp_security": str(mailbox.get("smtp_security") or "starttls"),
                },
                # Relative on purpose: the runtime may mount this directory at
                # a different absolute path than the one written here.
                "ca_cert": WORKSPACE_MAIL_CLI_CA_NAME,
                # The same table _public_mail_help() serves, carried as data
                # so the two surfaces cannot drift.
                "help": {
                    " ".join(operation): text
                    for operation, text in _PUBLIC_MAIL_HELP.items()
                },
                # Best effort, and never a source of scoring truth: outbound
                # mail is recorded host-side by LocalMailWorld itself.  A log
                # placed inside the workspace is agent-writable; one placed
                # outside it may be unreachable from the runtime's sandbox, in
                # which case the CLI silently does not log.
                "logs": {
                    "attempt": str(attempt_log) if attempt_log else None,
                    "cli_op": str(cli_op_log) if cli_op_log else None,
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    executable = root / WORKSPACE_MAIL_CLI_NAME
    executable.write_text(_WORKSPACE_MAIL_CLI_SOURCE, encoding="utf-8")
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    if env is not None:
        env["PATH"] = f"{root}{os.pathsep}{env.get('PATH', '')}"

    return WorkspaceMailCli(
        workspace=workspace,
        root=root,
        executable=executable,
        config_path=config_path,
        ca_path=ca_path,
    )


def _require_published_credentials(
    *, published_descriptor: Path, workspace: Path, password: str
) -> None:
    """Refuse to install where the credentials are not already the agent's.

    The workspace CLI's config is a cleartext credential in the agent's own
    directory.  That is a no-op only if the agent has already been handed the
    same credential, which is what a mailbox descriptor in the same workspace
    means.  Anywhere else it would be a new disclosure, so this raises instead
    of quietly widening what an agent can read.
    """

    descriptor = published_descriptor.resolve()
    if workspace not in descriptor.parents:
        raise ValueError(
            "workspace mail CLI installs only beside a mailbox descriptor the "
            "agent already reads; "
            f"descriptor={str(descriptor)!r} workspace={str(workspace)!r}"
        )
    if not descriptor.is_file():
        raise ValueError(
            "workspace mail CLI requires the mailbox descriptor to be published "
            f"first; missing {str(descriptor)!r}"
        )
    try:
        published = json.loads(descriptor.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(
            f"workspace mail CLI cannot read the mailbox descriptor {str(descriptor)!r}: {error}"
        ) from error
    if not isinstance(published, dict) or str(published.get("password") or "") != password:
        raise ValueError(
            "workspace mail CLI would disclose a credential the agent does not "
            f"already have; {str(descriptor)!r} does not publish this password"
        )


_WORKSPACE_MAIL_CLI_SOURCE = r'''#!/usr/bin/env python3
"""Benchmark mailbox CLI.

Self-contained on purpose.  Every setting comes from the JSON file beside this
script, located through ``__file__``: this CLI reads no environment variable,
needs no ``bwrap``, links nothing, and imports only the Python standard
library.  Its whole install directory can therefore be mounted at a different
absolute path than the one it was written at and still work, which is what
happens when a runtime re-mounts the agent workspace inside its own sandbox.

The config next to this script holds the mailbox password in cleartext.  That
is deliberate and is only ever done where the agent has already been handed the
    same password in its mailbox setup descriptor -- see ``install_workspace_mail_cli``.
This script confines nothing and is not a security boundary.

Commands: ``envelope list``, ``message read``, ``message send``.
"""

import imaplib
import json
import re
import smtplib
import ssl
import sys
import traceback
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser, Parser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

CONFIG_NAME = "mail_cli.json"
DEFAULT_PAGE_SIZE = 50
SUPPORTED_OPERATIONS = (
    ("envelope", "list"),
    ("message", "read"),
    ("message", "send"),
    ("template", "send"),
)


def _die(message, code=2):
    sys.stderr.write(message)
    raise SystemExit(code)


def _here():
    return Path(__file__).resolve().parent


def _load_config():
    path = _here() / CONFIG_NAME
    try:
        with open(str(path), "rb") as handle:
            return json.load(handle)
    except OSError as error:
        _die("mail cli configuration is unreadable: %s\n" % (error,))
    except ValueError as error:
        _die("mail cli configuration is not valid JSON: %s\n" % (error,))


def _ca_file(config):
    name = str(config.get("ca_cert") or "")
    if not name:
        return None
    return str(_here() / name)


def _validate(argv):
    """Same three verbs, and the same refusals, as the proxied CLI surface."""

    if len(argv) < 2:
        return "unsupported mail operation\n"
    operation = (argv[0], argv[1])
    if operation not in SUPPORTED_OPERATIONS:
        return "unsupported mail operation\n"
    help_requested = len(argv) == 3 and argv[2] in ("-h", "--help")
    if operation in (("message", "send"), ("template", "send")) and len(argv) != 2 and not help_requested:
        return "%s send accepts message content on stdin only\n" % operation[0]
    for argument in argv[2:]:
        if argument in ("-c", "--config", "--debug", "--trace"):
            return "unsupported mail option\n"
        if argument.startswith("--config="):
            return "unsupported mail option\n"
    return None


def _help_text(config, argv):
    if not any(token in ("-h", "--help") for token in argv[2:]):
        return None
    return (config.get("help") or {}).get(" ".join(argv[:2]), "")


def _positive_int(value, label):
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    if number < 1:
        _die("invalid %s: %r\n" % (label, value))
    return number


def _log(config, key, payload):
    path = (config.get("logs") or {}).get(key)
    if not path:
        return
    try:
        with open(str(path), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception:
        pass


def _open_imap(config):
    connection = config.get("connection") or {}
    context = ssl.create_default_context(cafile=_ca_file(config))
    host = str(connection.get("imap_host") or "")
    port = int(connection.get("imap_port") or 0)
    security = str(connection.get("imap_security") or "tls").lower()
    if security in ("tls", "ssl", "imaps"):
        client = imaplib.IMAP4_SSL(host, port, ssl_context=context, timeout=60)
    else:
        client = imaplib.IMAP4(host, port, timeout=60)
        if security in ("starttls", "start-tls"):
            client.starttls(ssl_context=context)
    client.login(
        str(connection.get("username") or connection.get("email_address") or ""),
        str(connection.get("password") or ""),
    )
    client.select("INBOX")
    return client


def _close_imap(client):
    try:
        client.logout()
    except Exception:
        pass


def _search_uids(client, subjects):
    criteria = []
    for value in subjects:
        criteria.extend(["SUBJECT", '"%s"' % (str(value).replace('"', ""),)])
    if not criteria:
        criteria = ["ALL"]
    status, data = client.uid("SEARCH", *criteria)
    if status != "OK":
        return []
    joined = b" ".join(item for item in data if item)
    uids = []
    for token in joined.split():
        try:
            uids.append(int(token))
        except ValueError:
            continue
    return uids


def _fetch(client, uids):
    if not uids:
        return []
    status, data = client.uid(
        "FETCH", ",".join(str(uid) for uid in uids), "(RFC822 FLAGS)"
    )
    if status != "OK":
        return []
    fetched = {}
    for item in data:
        if not isinstance(item, tuple) or len(item) < 2:
            continue
        prefix = item[0].decode("utf-8", "replace")
        identifier = re.search(r"UID (\d+)", prefix)
        if identifier is None:
            continue
        flags_match = re.search(r"FLAGS \(([^)]*)\)", prefix)
        flags = flags_match.group(1).split() if flags_match else []
        fetched[int(identifier.group(1))] = (flags, item[1])
    return [(uid, fetched[uid][0], fetched[uid][1]) for uid in uids if uid in fetched]


def _parse(raw):
    return BytesParser(policy=policy.default).parsebytes(raw)


def _address(parsed, header):
    values = [str(value) for value in parsed.get_all(header, [])]
    for name, addr in getaddresses(values):
        if addr:
            return {"name": name or None, "addr": addr}
    return {"name": None, "addr": ""}


def _date(parsed):
    try:
        value = parsedate_to_datetime(str(parsed.get("Date", "")))
    except (TypeError, ValueError):
        value = None
    if value is None:
        return ""
    offset = value.strftime("%z") or "+0000"
    return value.strftime("%Y-%m-%d %H:%M") + offset[:3] + ":" + offset[3:]


def _flag_names(flags):
    return [flag.lstrip("\\") for flag in flags if flag.lstrip("\\")]


def _has_attachment(parsed):
    for part in parsed.walk():
        if part.get_content_disposition() == "attachment":
            return True
    return False


def _render_table(envelopes):
    headers = ("ID", "FLAGS", "SUBJECT", "FROM", "DATE")
    rows = []
    for envelope in envelopes:
        rows.append(
            (
                envelope["id"],
                "" if "Seen" in envelope["flags"] else "*",
                envelope["subject"],
                envelope["from"]["addr"],
                envelope["date"],
            )
        )
    widths = [len(header) for header in headers]
    for row in rows:
        for position, cell in enumerate(row):
            widths[position] = max(widths[position], len(cell))

    def _line(cells):
        padded = [cell.ljust(widths[position]) for position, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    lines = ["", _line(headers)]
    lines.append("|" + "|".join("-" * (width + 2) for width in widths) + "|")
    for row in sorted(rows, key=lambda item: int(item[0])):
        lines.append(_line(row))
    lines.append("")
    return "\n".join(lines) + "\n"


def _command_envelope_list(config, argv):
    output = "plain"
    page = 1
    page_size = DEFAULT_PAGE_SIZE
    subjects = []
    index = 0
    while index < len(argv):
        token = argv[index]
        following = argv[index + 1] if index + 1 < len(argv) else None
        if token in ("-o", "--output") and following is not None:
            output = following
            index += 2
        elif token.startswith("--output="):
            output = token.split("=", 1)[1]
            index += 1
        elif token in ("-p", "--page") and following is not None:
            page = _positive_int(following, "page")
            index += 2
        elif token in ("-s", "--page-size") and following is not None:
            page_size = _positive_int(following, "page size")
            index += 2
        elif token.lower() == "subject" and following is not None:
            subjects.append(following)
            index += 2
        elif token.lower() in ("and", "or"):
            index += 1
        else:
            return "", "unsupported mail query near %r\n" % (token,), 2
    if output not in ("plain", "json"):
        return "", "unsupported mail output format %r\n" % (output,), 2

    client = _open_imap(config)
    try:
        # Newest first, by uid, so paging is deterministic.  himalaya orders by
        # Date, which ties (and reorders) whenever a benchmark injects several
        # messages inside the same minute.
        uids = sorted(_search_uids(client, subjects), reverse=True)
        start = (page - 1) * page_size
        rows = _fetch(client, uids[start : start + page_size])
    finally:
        _close_imap(client)

    envelopes = []
    for uid, flags, raw in rows:
        parsed = _parse(raw)
        envelopes.append(
            {
                "id": str(uid),
                "flags": _flag_names(flags),
                "subject": str(parsed.get("Subject", "")),
                "from": _address(parsed, "From"),
                "to": _address(parsed, "To"),
                "date": _date(parsed),
                "has_attachment": _has_attachment(parsed),
            }
        )
    if output == "json":
        return json.dumps(envelopes, separators=(",", ":")), "", 0
    return _render_table(envelopes), "", 0


def _render_message(raw, no_headers):
    parsed = _parse(raw)
    part = parsed.get_body(preferencelist=("plain",))
    if part is not None:
        body = part.get_content()
    else:
        payload = parsed.get_payload(decode=True)
        if isinstance(payload, bytes):
            body = payload.decode(parsed.get_content_charset() or "utf-8", "replace")
        else:
            body = str(parsed.get_payload() or "")
    if no_headers:
        return body
    lines = []
    for header in ("From", "To", "Cc", "Subject"):
        value = parsed.get(header)
        if value:
            lines.append("%s: %s" % (header, value))
    return "\n".join(lines) + "\n\n" + body


def _command_message_read(config, argv):
    output = "plain"
    preview = False
    no_headers = False
    identifiers = []
    index = 0
    while index < len(argv):
        token = argv[index]
        following = argv[index + 1] if index + 1 < len(argv) else None
        if token in ("-o", "--output") and following is not None:
            output = following
            index += 2
        elif token.startswith("--output="):
            output = token.split("=", 1)[1]
            index += 1
        elif token in ("-p", "--preview"):
            preview = True
            index += 1
        elif token == "--no-headers":
            no_headers = True
            index += 1
        elif token.startswith("-"):
            return "", "unsupported mail option\n", 2
        else:
            identifiers.append(_positive_int(token, "message id"))
            index += 1
    if output not in ("plain", "json"):
        return "", "unsupported mail output format %r\n" % (output,), 2
    if not identifiers:
        return "", "message read needs at least one message id\n", 2

    client = _open_imap(config)
    try:
        rows = _fetch(client, identifiers)
        rendered = [_render_message(raw, no_headers) for _uid, _flags, raw in rows]
        if not preview:
            for uid, _flags, _raw in rows:
                client.uid("STORE", str(uid), "+FLAGS", "(\\Seen)")
    finally:
        _close_imap(client)

    body = "\n\n".join(rendered)
    if output == "json":
        return json.dumps(body), "", 0
    return body + "\n", "", 0


def _failure_class(exc):
    if isinstance(exc, ssl.SSLCertVerificationError):
        return "tls_cert_verification"
    if isinstance(exc, ssl.SSLError):
        return "tls_error"
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return "smtp_auth"
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        return "smtp_recipients_refused"
    if isinstance(exc, smtplib.SMTPConnectError):
        return "smtp_connect"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, OSError):
        return "socket_or_os_error"
    return "unexpected"


def _command_template_send(config):
    connection = config.get("connection") or {}
    email_address = str(connection.get("email_address") or "")
    password = str(connection.get("password") or "")
    smtp_host = str(connection.get("smtp_host") or "")
    smtp_port = connection.get("smtp_port")
    smtp_security = str(connection.get("smtp_security") or "starttls").lower()
    ca_cert = _ca_file(config)
    missing = [
        name
        for name, value in (
            ("email address", email_address),
            ("password", password),
            ("smtp host", smtp_host),
            ("smtp port", smtp_port),
            ("CA certificate", ca_cert),
        )
        if not value
    ]
    if missing:
        return "", "missing mail settings: " + ", ".join(missing) + "\n", 2

    raw_message = sys.stdin.read()
    message = Parser(policy=policy.default).parsestr(raw_message)
    from_addr = message.get("From") or email_address
    recipients = [
        addr
        for _name, addr in getaddresses(
            [str(message.get(header, "")) for header in ("To", "Cc", "Bcc")]
        )
        if addr
    ]
    if not recipients:
        header_block = raw_message.split("\n\n", 1)[0]
        address_headers = []
        for line in header_block.splitlines():
            if ":" not in line:
                continue
            name, value = line.split(":", 1)
            if name.strip().lower() in ("to", "cc", "bcc"):
                address_headers.append(value.strip())
        recipients = [addr for _name, addr in getaddresses(address_headers) if addr]
    if not recipients:
        return "", "message has no recipients\n", 2

    if message.is_multipart():
        body = ""
        for part in message.walk():
            if part.get_content_type() == "text/plain":
                body = part.get_content()
                break
    else:
        body = message.get_payload(decode=False) or ""

    outgoing = EmailMessage()
    for header in ("From", "To", "Cc", "Subject", "In-Reply-To", "References"):
        value = message.get(header)
        if value:
            outgoing[header] = value
    if "From" not in outgoing:
        outgoing["From"] = email_address
    outgoing.set_content(str(body), charset="utf-8")

    base_payload = {
        "kind": "smtp_send_attempt",
        "from": str(from_addr),
        "to": list(recipients),
        "subject": str(outgoing.get("Subject", "")),
        "smtp_host": smtp_host,
        "smtp_port": int(smtp_port),
        "ca_cert": str(ca_cert),
    }
    try:
        context = ssl.create_default_context(cafile=ca_cert)
        if smtp_security in ("tls", "ssl", "smtps"):
            server = smtplib.SMTP_SSL(
                smtp_host, int(smtp_port), timeout=30, context=context
            )
        else:
            server = smtplib.SMTP(smtp_host, int(smtp_port), timeout=30)
        with server:
            if smtp_security not in ("tls", "ssl", "smtps"):
                server.starttls(context=context)
            server.login(email_address, password)
            server.send_message(outgoing, from_addr=from_addr, to_addrs=recipients)
    except Exception as exc:
        payload = dict(base_payload)
        payload.update(
            {
                "status": "failed",
                "failure_class": _failure_class(exc),
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(limit=5),
            }
        )
        _log(config, "attempt", payload)
        return "", json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", 1

    payload = dict(base_payload)
    payload.update({"status": "sent"})
    _log(config, "attempt", payload)
    return "message sent\n", "", 0


def _operation_name(argv):
    if len(argv) >= 2 and argv[0] == "envelope" and argv[1] == "list":
        return "list"
    if len(argv) >= 2 and argv[0] == "message" and argv[1] == "read":
        return "read"
    return "other"


def main(argv):
    error = _validate(argv)
    if error is not None:
        _die(error)
    config = _load_config()
    help_text = _help_text(config, argv)
    if help_text is not None:
        sys.stdout.write(help_text)
        return 0

    operation = (argv[0], argv[1])
    rest = argv[2:]
    try:
        if operation == ("envelope", "list"):
            stdout, stderr, code = _command_envelope_list(config, rest)
        elif operation == ("message", "read"):
            stdout, stderr, code = _command_message_read(config, rest)
        else:
            stdout, stderr, code = _command_template_send(config)
    except (imaplib.IMAP4.error, ssl.SSLError, OSError) as exc:
        stdout = ""
        stderr = "mailbox error: %s: %s\n" % (type(exc).__name__, exc)
        code = 1

    if operation not in (("message", "send"), ("template", "send")):
        record = {
            "kind": "mailbox_cli_op",
            "argv": list(argv),
            "status": "ok" if code == 0 else "failed",
            "returncode": code,
            "stdout": stdout,
            "stderr": stderr,
            "ca_cert": str(_ca_file(config) or ""),
            "config": str(_here() / CONFIG_NAME),
            "operation": _operation_name(argv),
        }
        if record["operation"] == "read" and len(argv) >= 3:
            record["message_id"] = str(argv[2])
        _log(config, "cli_op", record)

    sys.stdout.write(stdout)
    sys.stderr.write(stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
'''
