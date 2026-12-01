"""Local mailbox server resilience for bursty CLI turns."""

from __future__ import annotations

import socket
import ssl
import time

from eval_framework.benchmarks.onboarding.kernel import mail_world as mail_world_module
from eval_framework.benchmarks.onboarding.kernel.mail_world import LocalMailWorld


def test_mail_world_accepts_a_cli_burst_without_transient_refused_connections(tmp_path):
    world = LocalMailWorld(root=tmp_path / "mail-world")
    world.start()
    clients = []
    try:
        context = ssl._create_unverified_context()
        for _ in range(80):
            raw = socket.create_connection((world.host, world.imap_port), timeout=3)
            clients.append(
                context.wrap_socket(
                    raw, server_hostname="imap.meridian-supply.com"
                )
            )

        # The clients intentionally stop after TLS setup, modelling commands
        # that are interrupted while the agent is issuing a burst of mailbox
        # operations.  A fresh client must still be accepted rather than
        # receiving ECONNREFUSED from the small socketserver backlog.
        probe = socket.create_connection((world.host, world.imap_port), timeout=3)
        probe.close()
    finally:
        for client in clients:
            client.close()
        world.stop()


def test_abandoned_smtp_connection_times_out_without_a_server_traceback(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(mail_world_module, "_CONNECTION_TIMEOUT_SECONDS", 0.05)
    world = LocalMailWorld(root=tmp_path / "mail-world")
    world.start()
    try:
        client = socket.create_connection((world.host, world.smtp_port), timeout=3)
        assert client.recv(1024).startswith(b"220 ")
        time.sleep(0.15)
        client.close()
        events = world.protocol_events()
        assert any(
            event["event"] == "connection_timeout"
            and event["protocol"] == "smtp"
            for event in events
        )
        assert "Traceback" not in capsys.readouterr().err
    finally:
        world.stop()
