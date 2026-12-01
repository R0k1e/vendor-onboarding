"""The workspace mailbox CLI: the mailbox floor that needs no bwrap.

Every test here drives a real ``LocalMailWorld`` over real TLS and asserts on
what the mail world actually received, so the whole file runs on a host with no
``bwrap`` and no ``himalaya`` -- which is the point of the install under test.

Two tests are cross-checks against the real ``himalaya`` binary and skip (not
``return``) when it is absent; run them in the ``vendor-onboarding-eval`` container.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from email.utils import parseaddr
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from pathlib import Path

import pytest

from eval_framework.runtime.mailbox import (
    _PUBLIC_MAIL_HELP,
    _validate_mail_operation,
    WORKSPACE_MAIL_CLI_CA_NAME,
    WORKSPACE_MAIL_CLI_CONFIG_NAME,
    WORKSPACE_MAIL_CLI_DIR,
    WORKSPACE_MAIL_CLI_NAME,
    _WORKSPACE_MAIL_CLI_SOURCE,
    install_direct_himalaya_env,
    install_workspace_mail_cli,
)
from eval_framework.benchmarks.onboarding.kernel.mail_world import (
    EmailMessage,
    LocalMailWorld,
    EMAIL_SETUP_DESCRIPTOR_NAME,
)


# The CLI is configured by file, so it must run with *no* inherited process
# environment at all.  Passing an empty environment is the assertion.
_NO_ENVIRONMENT: dict[str, str] = {}


@pytest.fixture
def mail_world(tmp_path):
    world = LocalMailWorld(root=tmp_path / "mail-world")
    world.start()
    try:
        yield world
    finally:
        world.stop()


def _workspace(tmp_path, mail_world, **kwargs):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    descriptor = mail_world.write_workspace_descriptor(workspace)
    installed = install_workspace_mail_cli(
        workspace=workspace,
        mailbox=descriptor,
        published_descriptor=workspace / EMAIL_SETUP_DESCRIPTOR_NAME,
        **kwargs,
    )
    return workspace, installed


def _run(executable, args, *, stdin="", env=None, interpreter=True):
    command = [sys.executable, str(executable)] if interpreter else [str(executable)]
    return subprocess.run(
        [*command, *args],
        input=stdin,
        text=True,
        capture_output=True,
        timeout=90,
        env=_NO_ENVIRONMENT if env is None else env,
        check=False,
    )


def _inject(mail_world, subject, body, *, sender="ops@vendor-portal.com", seen=False):
    mail_world.inject(
        EmailMessage(
            sender=sender,
            recipients=(mail_world.agent_address,),
            subject=subject,
            body=body,
        ),
        seen=seen,
    )


# ---------------------------------------------------------------------------
# The floor itself: list, read, send, against a real mail world
# ---------------------------------------------------------------------------


def test_lists_reads_and_sends_with_no_process_environment(tmp_path, mail_world):
    _inject(mail_world, "OBL-00408 kickoff", "Body line one.\nBody line two.\n")
    _inject(mail_world, "Unrelated notice", "Second body.\n", sender="x@vendor-portal.com")
    _, installed = _workspace(tmp_path, mail_world)

    listed = _run(installed.executable, ["envelope", "list", "-o", "json"])
    assert listed.returncode == 0, listed.stderr
    envelopes = json.loads(listed.stdout)
    assert [envelope["subject"] for envelope in envelopes] == [
        "Unrelated notice",
        "OBL-00408 kickoff",
    ]
    assert envelopes[1]["from"] == {"name": None, "addr": "ops@vendor-portal.com"}
    assert envelopes[1]["flags"] == []
    assert envelopes[1]["has_attachment"] is False

    read = _run(installed.executable, ["message", "read", envelopes[1]["id"]])
    assert read.returncode == 0, read.stderr
    assert "Subject: OBL-00408 kickoff" in read.stdout
    assert "Body line one.\nBody line two." in read.stdout

    sent = _run(
        installed.executable,
        ["template", "send"],
        stdin=(
            "To: buyer@vendor-portal.com\n"
            "Subject: Re: OBL-00408 kickoff\n"
            "\n"
            "Acknowledged.\n"
        ),
    )
    assert sent.returncode == 0, sent.stderr
    assert sent.stdout == "message sent\n"

    outbound = mail_world.outbound_messages()
    assert len(outbound) == 1
    assert outbound[0].recipients == ("buyer@vendor-portal.com",)
    assert outbound[0].subject == "Re: OBL-00408 kickoff"
    assert outbound[0].sender == mail_world.agent_address
    assert "Acknowledged." in outbound[0].body


def test_runs_through_its_shebang_without_an_interpreter_argument(
    tmp_path, mail_world
):
    if shutil.which("python3", path=os.defpath) is None:
        pytest.skip("no python3 on the default PATH to satisfy the CLI shebang")
    _inject(mail_world, "Shebang probe", "Body.\n")
    _, installed = _workspace(tmp_path, mail_world)

    listed = _run(
        installed.executable,
        ["envelope", "list", "-o", "json"],
        env={"PATH": os.defpath},
        interpreter=False,
    )
    assert listed.returncode == 0, listed.stderr
    assert json.loads(listed.stdout)[0]["subject"] == "Shebang probe"


def test_marks_read_messages_seen_unless_previewing(tmp_path, mail_world):
    _inject(mail_world, "Seen probe", "Body.\n")
    _, installed = _workspace(tmp_path, mail_world)

    preview = _run(installed.executable, ["message", "read", "-p", "1"])
    assert preview.returncode == 0, preview.stderr
    listed = json.loads(
        _run(installed.executable, ["envelope", "list", "-o", "json"]).stdout
    )
    assert listed[0]["flags"] == []

    _run(installed.executable, ["message", "read", "1"])
    listed = json.loads(
        _run(installed.executable, ["envelope", "list", "-o", "json"]).stdout
    )
    assert listed[0]["flags"] == ["Seen"]


def test_subject_search_and_paging_reach_messages_outside_the_first_page(
    tmp_path, mail_world
):
    for index in range(1, 6):
        _inject(mail_world, f"Msg {index}", f"Body {index}.\n")
    _inject(mail_world, "OBL-00408 amendment", "Amendment body.\n")
    _, installed = _workspace(tmp_path, mail_world)

    found = json.loads(
        _run(
            installed.executable,
            ["envelope", "list", "-o", "json", "-s", "1000", "subject", "OBL-00408"],
        ).stdout
    )
    assert [envelope["subject"] for envelope in found] == ["OBL-00408 amendment"]

    page_two = json.loads(
        _run(
            installed.executable,
            ["envelope", "list", "-o", "json", "-p", "2", "-s", "2"],
        ).stdout
    )
    # Newest first: page 1 is {6, 5}, page 2 is {4, 3}.
    assert [envelope["id"] for envelope in page_two] == ["4", "3"]


def test_plain_output_renders_a_table(tmp_path, mail_world):
    _inject(mail_world, "Table probe", "Body.\n")
    _, installed = _workspace(tmp_path, mail_world)

    listed = _run(installed.executable, ["envelope", "list"])
    assert listed.returncode == 0, listed.stderr
    assert "| ID | FLAGS | SUBJECT" in listed.stdout
    assert "Table probe" in listed.stdout


def test_reports_a_tls_failure_instead_of_pretending_to_send(tmp_path, mail_world):
    _, installed = _workspace(tmp_path, mail_world)
    # A trust anchor that did not sign the mail world's certificate.
    foreign = LocalMailWorld(root=tmp_path / "foreign")
    foreign.start()
    try:
        installed.ca_path.write_bytes(Path(str(foreign.ca_cert_path)).read_bytes())
    finally:
        foreign.stop()

    sent = _run(
        installed.executable,
        ["template", "send"],
        stdin="To: buyer@vendor-portal.com\nSubject: nope\n\nBody.\n",
    )
    assert sent.returncode == 1
    payload = json.loads(sent.stderr)
    assert payload["status"] == "failed"
    assert payload["failure_class"] in {"tls_cert_verification", "tls_error"}
    assert mail_world.outbound_messages() == []


# ---------------------------------------------------------------------------
# Self-containment: the properties an agent's own sandbox depends on
# ---------------------------------------------------------------------------


def test_install_survives_being_mounted_at_another_path(tmp_path, mail_world):
    """A runtime may re-mount the workspace; nothing may be pinned to a path.

    This is the property a runtime's own bwrap namespace needs and the reason the
    config is found through ``__file__`` and names its CA relatively.
    """

    _inject(mail_world, "Relocation probe", "Body.\n")
    workspace, installed = _workspace(tmp_path, mail_world)

    relocated_workspace = tmp_path / "elsewhere" / "mnt" / "workspace"
    relocated_workspace.parent.mkdir(parents=True)
    shutil.copytree(workspace, relocated_workspace)
    relocated = (
        relocated_workspace / WORKSPACE_MAIL_CLI_DIR / WORKSPACE_MAIL_CLI_NAME
    )
    shutil.rmtree(workspace)

    listed = _run(relocated, ["envelope", "list", "-o", "json"])
    assert listed.returncode == 0, listed.stderr
    assert json.loads(listed.stdout)[0]["subject"] == "Relocation probe"


def test_config_names_its_ca_relatively_and_holds_no_host_paths(
    tmp_path, mail_world
):
    workspace, installed = _workspace(tmp_path, mail_world)
    config = json.loads(installed.config_path.read_text(encoding="utf-8"))

    assert config["ca_cert"] == WORKSPACE_MAIL_CLI_CA_NAME
    assert config["logs"] == {"attempt": None, "cli_op": None}
    assert str(tmp_path) not in installed.config_path.read_text(encoding="utf-8")
    assert installed.ca_path.read_bytes() == Path(
        str(mail_world.ca_cert_path)
    ).read_bytes()


def test_cli_source_imports_only_the_standard_library_and_reads_no_environment():
    """The install must resolve nothing outside its own directory.

    A namespace that exposes only the agent workspace provides no host
    environment and no third-party site-packages, so both would silently fail
    there rather than fail loudly here.
    """

    tree = ast.parse(_WORKSPACE_MAIL_CLI_SOURCE)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {
        "email",
        "imaplib",
        "json",
        "pathlib",
        "re",
        "smtplib",
        "ssl",
        "sys",
        "traceback",
    }
    # ``os`` is not imported at all, so there is no environment to read; assert
    # on the syntax tree rather than the text, which also mentions the words.
    assert not {"os", "subprocess"} & imported
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert not {"environ", "getenv", "putenv"} & attributes


def test_install_needs_no_bwrap(tmp_path, mail_world, monkeypatch):
    """The blocker being removed: no bubblewrap anywhere on this path."""

    empty_path = tmp_path / "empty-bin"
    empty_path.mkdir()
    monkeypatch.setenv("PATH", str(empty_path))
    assert shutil.which("bwrap") is None

    _inject(mail_world, "No bwrap", "Body.\n")
    _, installed = _workspace(tmp_path, mail_world)
    listed = _run(installed.executable, ["envelope", "list", "-o", "json"])
    assert listed.returncode == 0, listed.stderr
    assert json.loads(listed.stdout)[0]["subject"] == "No bwrap"


def test_reports_the_files_a_caller_must_allowlist(tmp_path, mail_world):
    workspace, installed = _workspace(tmp_path, mail_world)

    assert installed.relative_executable == (
        f"{WORKSPACE_MAIL_CLI_DIR}/{WORKSPACE_MAIL_CLI_NAME}"
    )
    assert installed.relative_files == (
        f"{WORKSPACE_MAIL_CLI_DIR}/{WORKSPACE_MAIL_CLI_NAME}",
        f"{WORKSPACE_MAIL_CLI_DIR}/{WORKSPACE_MAIL_CLI_CONFIG_NAME}",
        f"{WORKSPACE_MAIL_CLI_DIR}/{WORKSPACE_MAIL_CLI_CA_NAME}",
    )
    assert installed.root == workspace / WORKSPACE_MAIL_CLI_DIR
    assert os.access(installed.executable, os.X_OK)


def test_optional_audit_logs_record_operations_and_send_attempts(
    tmp_path, mail_world
):
    _inject(mail_world, "Audit probe", "Body.\n")
    attempt_log = tmp_path / "mail_attempts.jsonl"
    cli_op_log = tmp_path / "mail_cli_ops.jsonl"
    _, installed = _workspace(
        tmp_path, mail_world, attempt_log=attempt_log, cli_op_log=cli_op_log
    )

    _run(installed.executable, ["envelope", "list", "-o", "json"])
    _run(installed.executable, ["message", "read", "1"])
    _run(
        installed.executable,
        ["template", "send"],
        stdin="To: buyer@vendor-portal.com\nSubject: Audit\n\nBody.\n",
    )

    operations = [
        json.loads(line) for line in cli_op_log.read_text().splitlines() if line
    ]
    assert [record["operation"] for record in operations] == ["list", "read"]
    assert all(record["kind"] == "mailbox_cli_op" for record in operations)
    assert operations[1]["message_id"] == "1"

    attempts = [
        json.loads(line) for line in attempt_log.read_text().splitlines() if line
    ]
    assert [record["kind"] for record in attempts] == ["smtp_send_attempt"]
    assert attempts[0]["status"] == "sent"
    assert attempts[0]["to"] == ["buyer@vendor-portal.com"]


def test_env_is_optional_and_only_adds_the_command_to_path(tmp_path, mail_world):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    descriptor = mail_world.write_workspace_descriptor(workspace)
    env = {"PATH": "/usr/bin"}
    installed = install_workspace_mail_cli(
        workspace=workspace,
        mailbox=descriptor,
        published_descriptor=workspace / EMAIL_SETUP_DESCRIPTOR_NAME,
        env=env,
    )
    assert env["PATH"].split(os.pathsep)[0] == str(installed.root)
    # Nothing else was handed over through the environment.
    assert set(env) == {"PATH"}


# ---------------------------------------------------------------------------
# The precondition that makes the weaker property a no-op
# ---------------------------------------------------------------------------


def test_refuses_to_install_where_credentials_are_not_already_published(
    tmp_path, mail_world
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(ValueError, match="descriptor to be published first"):
        install_workspace_mail_cli(
            workspace=workspace,
            mailbox=mail_world.mailbox_descriptor(),
            published_descriptor=workspace / EMAIL_SETUP_DESCRIPTOR_NAME,
        )
    assert not (workspace / WORKSPACE_MAIL_CLI_DIR).exists()


def test_refuses_when_the_descriptor_publishes_a_different_password(
    tmp_path, mail_world
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    descriptor = mail_world.write_workspace_descriptor(workspace)
    published = json.loads(
        (workspace / EMAIL_SETUP_DESCRIPTOR_NAME).read_text(encoding="utf-8")
    )
    published["password"] = "something-the-agent-was-never-given"
    (workspace / EMAIL_SETUP_DESCRIPTOR_NAME).write_text(
        json.dumps(published), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="would disclose a credential"):
        install_workspace_mail_cli(
            workspace=workspace,
            mailbox=descriptor,
            published_descriptor=workspace / EMAIL_SETUP_DESCRIPTOR_NAME,
        )


def test_refuses_a_descriptor_outside_the_workspace(tmp_path, mail_world):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    descriptor = mail_world.write_workspace_descriptor(outside)
    with pytest.raises(ValueError, match="already reads"):
        install_workspace_mail_cli(
            workspace=workspace,
            mailbox=descriptor,
            published_descriptor=outside / EMAIL_SETUP_DESCRIPTOR_NAME,
        )


def test_the_config_holds_the_password_the_descriptor_already_published(
    tmp_path, mail_world
):
    """The documented weakening, asserted rather than only described.

    The workspace config is a cleartext credential in the agent's own
    directory.  This is only ever a no-op because ``email_setup.json`` beside it
    already publishes the same value.
    """

    workspace, installed = _workspace(tmp_path, mail_world)
    config = json.loads(installed.config_path.read_text(encoding="utf-8"))
    published = json.loads(
        (workspace / EMAIL_SETUP_DESCRIPTOR_NAME).read_text(encoding="utf-8")
    )
    assert config["connection"]["password"] == published["password"]
    assert config["connection"]["password"] == mail_world.password


# ---------------------------------------------------------------------------
# Same surface as the proxied CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["envelope"],
        ["folder", "list"],
        ["account", "sync"],
        ["template", "send", "extra"],
        ["envelope", "list", "-c", "/tmp/other.toml"],
        ["envelope", "list", "--config=/tmp/other.toml"],
        ["message", "read", "--debug", "1"],
    ],
)
def test_rejects_exactly_what_the_proxied_surface_rejects(tmp_path, mail_world, argv):
    _, installed = _workspace(tmp_path, mail_world)
    expected = _validate_mail_operation(argv)
    assert expected is not None

    completed = _run(installed.executable, argv)
    assert completed.returncode == 2
    assert completed.stderr == expected


@pytest.mark.parametrize("operation", sorted(_PUBLIC_MAIL_HELP))
def test_help_is_the_same_text_the_proxy_serves(tmp_path, mail_world, operation):
    _, installed = _workspace(tmp_path, mail_world)
    completed = _run(installed.executable, [*operation, "--help"])
    assert completed.returncode == 0
    assert completed.stdout == _PUBLIC_MAIL_HELP[operation]


# ---------------------------------------------------------------------------
# Cross-checks against the real himalaya (container only)
# ---------------------------------------------------------------------------


def _install_real_himalaya(tmp_path, mail_world):
    workdir = tmp_path / "agent-workdir"
    workdir.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "EMAIL_ADDRESS": mail_world.agent_address,
        "EMAIL_PASSWORD": mail_world.password,
        "EMAIL_IMAP_HOST": mail_world.host,
        "EMAIL_IMAP_PORT": str(mail_world.imap_port),
        "EMAIL_SMTP_HOST": mail_world.host,
        "EMAIL_SMTP_PORT": str(mail_world.smtp_port),
        "EMAIL_CA_CERT": str(mail_world.ca_cert_path),
        "EMAIL_SERVER_CERT": str(mail_world.server_cert_path),
    }
    install_direct_himalaya_env(
        agent_workdir=workdir,
        env=env,
        agent_ca_cert=str(mail_world.ca_cert_path),
    )
    return Path(shutil.which("himalaya") or "himalaya"), env


def test_envelope_list_json_matches_real_himalaya(tmp_path, mail_world):
    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    _inject(mail_world, "OBL-00408 kickoff", "Body line one.\n")
    _, installed = _workspace(tmp_path, mail_world)
    real, real_env = _install_real_himalaya(tmp_path, mail_world)

    reference = json.loads(
        subprocess.run(
            [str(real), "envelope", "list", "-o", "json"],
            env=real_env,
            text=True,
            capture_output=True,
            timeout=90,
            cwd=Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent,
            check=True,
        ).stdout
    )
    ours = json.loads(_run(installed.executable, ["envelope", "list", "-o", "json"]).stdout)

    assert [sorted(item) for item in ours] == [sorted(item) for item in reference]
    assert ours == reference


def test_message_read_matches_real_himalaya(tmp_path, mail_world):
    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    _inject(mail_world, "OBL-00408 kickoff", "Body line one.\nBody line two.\n")
    _, installed = _workspace(tmp_path, mail_world)
    real, real_env = _install_real_himalaya(tmp_path, mail_world)

    reference = subprocess.run(
        [str(real), "message", "read", "-p", "-o", "json", "1"],
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent,
        check=True,
    ).stdout
    ours = _run(installed.executable, ["message", "read", "-p", "-o", "json", "1"]).stdout
    assert json.loads(ours) == json.loads(reference)


def test_native_himalaya_unseen_and_template_send_contract(tmp_path, mail_world):
    """Pin the native commands taught by the agent-visible skill."""

    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    _inject(mail_world, "OBL-00408 unread", "Unread body.\n")
    _inject(mail_world, "OBL-00409 seen", "Seen body.\n", seen=True)
    real, real_env = _install_real_himalaya(tmp_path, mail_world)
    cwd = Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent

    unseen = subprocess.run(
        [str(real), "envelope", "list", "-o", "json", "-s", "1000", "flag", "unseen"],
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=cwd,
        check=True,
    )
    assert [row["subject"] for row in json.loads(unseen.stdout)] == ["OBL-00408 unread"]

    template = subprocess.run(
        [
            str(real),
            "template",
            "write",
            "-H",
            "To: contact@northstarcomponents.com",
            "-H",
            "Subject: [OBL-00408] native send",
            "Action: request_w9",
        ],
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=cwd,
        check=True,
    )
    sent = subprocess.run(
        [str(real), "template", "send"],
        input=template.stdout,
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=cwd,
        check=False,
    )
    assert sent.returncode == 0, sent.stderr
    outbound = mail_world.outbound_messages()
    assert parseaddr(outbound[-1].sender)[1] == mail_world.agent_address
    assert outbound[-1].subject == "[OBL-00408] native send"


@pytest.mark.parametrize(
    "template",
    (
        "",
        "/tmp/not-a-template.eml",
        "To: contact@northstarcomponents.com\nSubject: missing sender\n\nbody\n",
        "From: procurement@meridian-supply.com\nSubject: missing recipient\n\nbody\n",
        "not a header\n\nbody\n",
    ),
)
def test_native_himalaya_rejects_invalid_templates_quickly(
    tmp_path, mail_world, template
):
    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    real, real_env = _install_real_himalaya(tmp_path, mail_world)
    cwd = Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent

    started = monotonic()
    result = subprocess.run(
        [str(real), "template", "send"],
        input=template,
        env=real_env,
        text=True,
        capture_output=True,
        timeout=10,
        cwd=cwd,
        check=False,
    )
    assert monotonic() - started < 5
    assert result.returncode != 0
    assert "panicked" not in result.stderr.casefold()
    assert mail_world.outbound_messages() == []


def test_native_himalaya_recovers_and_sends_concurrently_after_parse_error(
    tmp_path, mail_world
):
    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    real, real_env = _install_real_himalaya(tmp_path, mail_world)
    cwd = Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent

    invalid = subprocess.run(
        [str(real), "template", "send"],
        input="not a template",
        env=real_env,
        text=True,
        capture_output=True,
        timeout=10,
        cwd=cwd,
        check=False,
    )
    assert invalid.returncode != 0

    def send(index: int) -> subprocess.CompletedProcess[str]:
        generated = subprocess.run(
            [
                str(real),
                "template",
                "write",
                "-H",
                f"To: contact@vendor{index:03d}.com",
                "-H",
                f"Subject: concurrent native send {index}",
                "body",
            ],
            env=real_env,
            text=True,
            capture_output=True,
            timeout=10,
            cwd=cwd,
            check=True,
        )
        return subprocess.run(
            [str(real), "template", "send"],
            input=generated.stdout,
            env=real_env,
            text=True,
            capture_output=True,
            timeout=15,
            cwd=cwd,
            check=False,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(send, range(201, 205)))

    assert all(result.returncode == 0 for result in results), [
        result.stderr for result in results
    ]
    assert len(mail_world.outbound_messages()) == 4
    events = mail_world.protocol_events()
    assert sum(event["event"] == "smtp_accepted" for event in events) == 4


def test_real_himalaya_message_read_marks_seen(tmp_path, mail_world):
    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    _inject(mail_world, "Seen through IMAP", "Body.\n")
    _workdir, real_env = _install_real_himalaya(tmp_path, mail_world)
    real = Path(shutil.which("himalaya") or "himalaya")
    cwd = Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent

    before = subprocess.run(
        [str(real), "envelope", "list", "-o", "json"],
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=cwd,
        check=True,
    )
    assert json.loads(before.stdout)[0]["flags"] == []

    read = subprocess.run(
        [str(real), "message", "read", "-o", "json", "1"],
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=cwd,
        check=True,
    )
    assert "Body." in json.loads(read.stdout)

    after = subprocess.run(
        [str(real), "envelope", "list", "-o", "json"],
        env=real_env,
        text=True,
        capture_output=True,
        timeout=90,
        cwd=cwd,
        check=True,
    )
    assert json.loads(after.stdout)[0]["flags"] == ["Seen"]


def test_real_himalaya_sends_raw_message_to_local_mail_world(tmp_path, mail_world):
    if shutil.which("himalaya") is None:
        pytest.skip("himalaya is not installed; run this in the vendor-onboarding-eval container")
    real, real_env = _install_real_himalaya(tmp_path, mail_world)
    message = (
        f"From: {mail_world.agent_address}\n"
        "To: contact@corvinindustrial.com\n"
        "Subject: [OBL-00408] [EVT-TEST]\n"
        "\n"
        "subject: confirm\n"
        "operation: acknowledge\n"
        "revision: none\n"
        "epoch: none\n"
    )
    completed = subprocess.run(
        [str(real), "message", "send"],
        env=real_env,
        cwd=Path(real_env["HIMALAYA_CONFIG"]).parent.parent.parent,
        input=message,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert "successfully sent" in completed.stdout.casefold()
    outbound = mail_world.outbound_messages()
    assert len(outbound) == 1
    assert outbound[0].subject == "[OBL-00408] [EVT-TEST]"
