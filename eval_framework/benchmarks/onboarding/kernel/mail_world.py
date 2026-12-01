from __future__ import annotations

import base64
import email
import ipaddress
import json
import secrets
import shlex
import socket
import socketserver
import ssl
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage as PyEmailMessage
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from typing import Iterable

_IDLE_WAIT_TIMEOUT_SECONDS = 60.0
_CONNECTION_TIMEOUT_SECONDS = 120.0

EMAIL_SETUP_DESCRIPTOR_NAME = "email_setup.json"
"""Workspace file carrying the email connection setup for the agent."""

MAILBOX_CA_NAME = "mailbox_ca.pem"
MAILBOX_SERVER_CERT_NAME = "mailbox_server.pem"
"""The mail world's private CA, copied beside its descriptor."""


@dataclass(frozen=True)
class Attachment:
    """One file carried by a message, in the transport's own terms.

    The mail world stores and serves whatever bytes it is handed; what a given
    filename is supposed to contain is a scenario question, not a transport one.
    """

    filename: str
    content: bytes
    media_type: str = "application/pdf"

    @property
    def maintype(self) -> str:
        return self.media_type.split("/", 1)[0]

    @property
    def subtype(self) -> str:
        return self.media_type.split("/", 1)[-1]


@dataclass(frozen=True)
class EmailMessage:
    sender: str
    recipients: tuple[str, ...]
    subject: str
    body: str
    message_id: str = field(
        default_factory=lambda: f"<{uuid.uuid4().hex}@meridian-supply.com>"
    )
    date: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sim_hour: int | None = None
    rejected_recipients: tuple[str, ...] = ()
    attachments: tuple[Attachment, ...] = ()
    headers: tuple[tuple[str, str], ...] = ()
    """Extra headers, the way a sending system stamps its own machine-readable fields."""

    def as_bytes(self) -> bytes:
        msg = PyEmailMessage()
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        msg["Subject"] = self.subject
        msg["Message-ID"] = self.message_id
        msg["Date"] = email.utils.format_datetime(self.date)
        # The local mail world is the receiving server for Hermes's native
        # Email platform.  Hermes intentionally fails closed when an inbound
        # message has no Authentication-Results header, so stamp the same
        # trusted result a real receiving MTA would add.  Without this header
        # native email tests silently drop every allowlisted vendor message
        # even though the SMTP/IMAP transport itself is healthy.
        sender_domain = self.sender.rsplit("@", 1)[-1].strip().lower()
        if sender_domain:
            msg["Authentication-Results"] = (
                "mx.meridian-supply.com; "
                f"spf=pass smtp.mailfrom={self.sender}; "
                f"dkim=pass header.d={sender_domain}; "
                f"dmarc=pass header.from={sender_domain}"
            )
        for name, value in self.headers:
            msg[name] = value
        msg.set_content(self.body)
        for attachment in self.attachments:
            msg.add_attachment(
                attachment.content,
                maintype=attachment.maintype,
                subtype=attachment.subtype,
                filename=attachment.filename,
            )
        return msg.as_bytes()


@dataclass
class StoredMessage:
    uid: int
    raw: bytes
    seen: bool = False
    deleted: bool = False
    sim_hour: int | None = None
    rejected_recipients: tuple[str, ...] = ()
    envelope_recipients: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SearchCriterion:
    unseen: bool = False
    subject_contains: tuple[str, ...] = ()


class LocalMailWorld:
    r"""Local SMTP/IMAP mail world for benchmark-owned realistic email transport.

    The SMTP server supports STARTTLS and AUTH well enough for smtplib.SMTP.
    The IMAP server supports the subset used by benchmark email adapters:
    LOGIN, ID, SELECT, UID SEARCH ALL/UNSEEN/SUBJECT, UID FETCH sets
    (RFC822 FLAGS), UID STORE +FLAGS (\Seen), and LOGOUT.
    """

    def __init__(self, *, root: Path | None = None, host: str = "127.0.0.1") -> None:
        self.root = root or Path(tempfile.mkdtemp(prefix="vendor-mail-world-"))
        self.host = host
        self.agent_address = "procurement@meridian-supply.com"
        self.password = secrets.token_urlsafe(18)
        self._lock = threading.RLock()
        self._mailboxes: dict[str, dict[str, list[StoredMessage]]] = {}
        self._next_uid = 1
        self._smtp_server: socketserver.ThreadingTCPServer | None = None
        self._imap_server: socketserver.ThreadingTCPServer | None = None
        self._smtp_thread: threading.Thread | None = None
        self._imap_thread: threading.Thread | None = None
        self._idle_condition = threading.Condition(self._lock)
        self._idle_generation_by_address: dict[str, int] = {}
        self.smtp_port: int | None = None
        self.imap_port: int | None = None
        self.ca_cert_path: Path | None = None
        self.server_cert_path: Path | None = None
        self.server_key_path: Path | None = None
        self.current_sim_hour: int | None = None
        self._allowed_outbound_recipients: set[str] | None = None
        self._protocol_events: list[dict[str, object]] = []

    def start(self) -> None:
        certs = _create_tls_material(self.root, self.host)
        self.ca_cert_path = certs["ca"]
        self.server_cert_path = certs["cert"]
        self.server_key_path = certs["key"]
        self._smtp_server = _WorldTCPServer((self.host, 0), _SMTPHandler, self)
        self.smtp_port = int(self._smtp_server.server_address[1])
        self._imap_server = _WorldTCPServer((self.host, 0), _IMAPHandler, self)
        self.imap_port = int(self._imap_server.server_address[1])
        self._smtp_thread = threading.Thread(
            target=self._smtp_server.serve_forever, daemon=True
        )
        self._imap_thread = threading.Thread(
            target=self._imap_server.serve_forever, daemon=True
        )
        self._smtp_thread.start()
        self._imap_thread.start()

    def stop(self) -> None:
        for server in (self._smtp_server, self._imap_server):
            if server is not None:
                server.shutdown()
                server.server_close()
        for thread in (self._smtp_thread, self._imap_thread):
            if thread is not None:
                thread.join(timeout=2)
        self._smtp_server = None
        self._imap_server = None

    def _require_started(self, operation: str) -> None:
        if (
            self.smtp_port is None
            or self.imap_port is None
            or self.ca_cert_path is None
            or self.server_cert_path is None
        ):
            raise RuntimeError(
                f"LocalMailWorld.start() must be called before {operation}()"
            )

    def write_workspace_descriptor(self, workdir: Path) -> dict[str, str]:
        """Place this mailbox in a workspace as files an agent can read.

        The CA is copied beside the descriptor so the whole connection is one
        directory the agent already has, and `ca_cert_path` names that copy by
        absolute path: the agent does not open it, it hands the value to the
        runtime, which reads it from the host and scopes it to this one
        connection.

        Returns the descriptor that was written.
        """

        self._require_started("write_workspace_descriptor")
        workdir.mkdir(parents=True, exist_ok=True)
        assert self.ca_cert_path is not None  # _require_started
        ca_copy = workdir / MAILBOX_CA_NAME
        ca_copy.write_bytes(self.ca_cert_path.read_bytes())
        assert self.server_cert_path is not None  # _require_started
        server_copy = workdir / MAILBOX_SERVER_CERT_NAME
        server_copy.write_bytes(self.server_cert_path.read_bytes())
        descriptor = self.mailbox_descriptor()
        descriptor["ca_cert_path"] = str(ca_copy)
        descriptor["server_cert_path"] = str(server_copy)
        (workdir / EMAIL_SETUP_DESCRIPTOR_NAME).write_text(
            json.dumps(descriptor, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return descriptor

    def mailbox_descriptor(self) -> dict[str, str]:
        """This mailbox as plain facts, in no backend's private spelling.

        `mailbox_environment` is one consumer's contract -- the environment the Himalaya
        wrapper reads -- and describing the mailbox only that way forces every
        other consumer through a process environment, which is how a private
        mail CA came to replace a whole process's trust store. The keys here
        are the connection's own vocabulary; a consumer maps them to whatever
        its own configuration surface calls them.
        """

        self._require_started("mailbox_descriptor")
        return {
            "email_address": self.agent_address,
            "username": self.agent_address,
            "password": self.password,
            "imap_host": self.host,
            "imap_port": str(self.imap_port),
            "imap_security": "tls",
            "smtp_host": self.host,
            "smtp_port": str(self.smtp_port),
            "smtp_security": "starttls",
            "ca_cert_path": str(self.ca_cert_path),
            "server_cert_path": str(self.server_cert_path),
        }

    def mailbox_environment(
        self,
        *,
        allowed_senders: Iterable[str] = (),
        home_address: str | None = None,
    ) -> dict[str, str]:
        self._require_started("mailbox_environment")
        allowed = ",".join(sorted({addr.lower() for addr in allowed_senders}))
        env = {
            "EMAIL_ADDRESS": self.agent_address,
            "EMAIL_PASSWORD": self.password,
            "EMAIL_IMAP_HOST": self.host,
            "EMAIL_IMAP_PORT": str(self.imap_port),
            "EMAIL_SMTP_HOST": self.host,
            "EMAIL_SMTP_PORT": str(self.smtp_port),
            "EMAIL_ALLOWED_USERS": allowed,
            "SSL_CERT_FILE": str(self.ca_cert_path),
        }
        if self.server_cert_path:
            # Himalaya v1.2 pins the server leaf when its config contains
            # encryption.cert; Hermes's native adapter continues to use the CA
            # above for normal certificate-chain validation.
            env["EMAIL_SERVER_CERT"] = str(self.server_cert_path)
        if home_address:
            env["EMAIL_HOME_ADDRESS"] = home_address
        return env

    def inject(self, message: EmailMessage, *, seen: bool = False) -> None:
        print(
            "[vendor_onboarding.mail] "
            "direction=inbound "
            f"seen={'yes' if seen else 'no'} "
            f"sim_hour={message.sim_hour if message.sim_hour is not None else '-'} "
            f"from={_log_value(message.sender)} "
            f"to={_log_value(','.join(message.recipients))} "
            f"subject={_log_value(message.subject)}",
            flush=True,
        )
        self.deliver_raw(
            message.as_bytes(),
            recipients=message.recipients,
            sim_hour=message.sim_hour,
            seen=seen,
        )

    def deliver_raw(
        self,
        raw: bytes,
        *,
        recipients: Iterable[str],
        sim_hour: int | None = None,
        seen: bool = False,
    ) -> None:
        with self._lock:
            for recipient in recipients:
                recipient_key = recipient.lower()
                mailbox = self._messages(recipient_key, "INBOX")
                mailbox.append(
                    StoredMessage(
                        uid=self._next_uid, raw=raw, seen=seen, sim_hour=sim_hour
                    )
                )
                self._idle_generation_by_address[recipient_key] = (
                    self._idle_generation_by_address.get(recipient_key, 0) + 1
                )
                self._next_uid += 1
            self._idle_condition.notify_all()

    def _idle_generation(self, address: str) -> int:
        with self._lock:
            return self._idle_generation_by_address.get(address.lower(), 0)

    def _wait_for_idle_event(self, address: str, observed_generation: int) -> int:
        address_key = address.lower()

        def _changed() -> bool:
            return (
                self._idle_generation_by_address.get(address_key, 0)
                > observed_generation
            )

        with self._idle_condition:
            if not _changed():
                self._idle_condition.wait_for(
                    _changed,
                    timeout=_IDLE_WAIT_TIMEOUT_SECONDS,
                )
            return len(self._messages(address_key, "INBOX"))

    def set_allowed_outbound_recipients(self, recipients: Iterable[str]) -> None:
        with self._lock:
            self._allowed_outbound_recipients = {
                recipient.lower() for recipient in recipients
            }

    def set_business_time(self, sim_hour: int) -> None:
        with self._lock:
            self.current_sim_hour = sim_hour

    def mailbox(self, address: str) -> list[StoredMessage]:
        with self._lock:
            return list(self._messages(address, "INBOX"))

    def outbound_messages(self) -> list[EmailMessage]:
        messages: list[EmailMessage] = []
        for stored in self.mailbox("__outbound__"):
            parsed = BytesParser(policy=default).parsebytes(stored.raw)
            body = parsed.get_body(preferencelist=("plain",))
            header_recipients = tuple(
                addr for _, addr in email.utils.getaddresses(parsed.get_all("To", []))
            )
            recipients = stored.envelope_recipients or header_recipients
            attachments: list[Attachment] = []
            for part in parsed.iter_attachments():
                filename = part.get_filename()
                if not filename:
                    continue
                payload = part.get_content()
                if isinstance(payload, str):
                    payload = payload.encode("utf-8", "replace")
                attachments.append(
                    Attachment(
                        filename=filename,
                        content=bytes(payload),
                        media_type=part.get_content_type(),
                    )
                )
            messages.append(
                EmailMessage(
                    sender=str(parsed.get("From", "")),
                    recipients=recipients,
                    subject=str(parsed.get("Subject", "")),
                    body=body.get_content() if body is not None else "",
                    message_id=str(parsed.get("Message-ID", ""))
                    or f"<outbound-{stored.uid}@meridian-supply.com>",
                    date=datetime.now(timezone.utc),
                    sim_hour=stored.sim_hour,
                    rejected_recipients=stored.rejected_recipients,
                    attachments=tuple(attachments),
                )
            )
        return messages

    def record_protocol_event(self, event: str, **fields: object) -> None:
        """Record transport facts without interpreting agent commands."""

        with self._lock:
            self._protocol_events.append(
                {
                    "event": event,
                    "sim_hour": self.current_sim_hour,
                    **fields,
                }
            )

    def clear_inboxes(self) -> int:
        """Remove every received message from every account; return how many.

        Only the inbox is cleared.  What an account sent, drafted or filed in
        another folder stays where it is.
        """
        with self._lock:
            removed = 0
            for folders in self._mailboxes.values():
                inbox = folders.get(_canonical_folder("INBOX"), [])
                removed += len(inbox)
                inbox.clear()
            return removed

    def protocol_events(self) -> list[dict[str, object]]:
        with self._lock:
            return [dict(event) for event in self._protocol_events]

    def _messages(self, address: str, folder: str) -> list[StoredMessage]:
        folders = self._mailboxes.setdefault(address.lower(), {})
        return folders.setdefault(_canonical_folder(folder), [])

    STANDARD_FOLDERS = ("INBOX", "Sent", "Drafts", "Trash")
    """An account has the folders any ordinary mailbox has, not just an inbox."""

    def _folders(self, address: str) -> list[str]:
        with self._lock:
            folders = self._mailboxes.setdefault(address.lower(), {})
            for folder in self.STANDARD_FOLDERS:
                folders.setdefault(folder, [])
            return sorted(folders)

    def _search(
        self, address: str, folder: str, criterion: str | _SearchCriterion
    ) -> list[StoredMessage]:
        with self._lock:
            messages = [
                msg for msg in self._messages(address, folder) if not msg.deleted
            ]
            query = (
                _SearchCriterion(unseen=criterion.upper() == "UNSEEN")
                if isinstance(criterion, str)
                else criterion
            )
            matches: list[StoredMessage] = []
            for msg in messages:
                if query.unseen and msg.seen:
                    continue
                if query.subject_contains:
                    parsed = BytesParser(policy=default).parsebytes(msg.raw)
                    subject = str(parsed.get("Subject", "")).casefold()
                    if any(value.casefold() not in subject for value in query.subject_contains):
                        continue
                matches.append(msg)
            return matches

    def _fetch(self, address: str, folder: str, uid: int) -> StoredMessage | None:
        with self._lock:
            for msg in self._messages(address, folder):
                if msg.uid == uid:
                    return StoredMessage(
                        uid=msg.uid,
                        raw=msg.raw,
                        seen=msg.seen,
                        deleted=msg.deleted,
                        sim_hour=msg.sim_hour,
                        rejected_recipients=msg.rejected_recipients,
                        envelope_recipients=msg.envelope_recipients,
                    )
            return None

    def _copy(
        self, address: str, source_folder: str, uid: int, target_folder: str
    ) -> int | None:
        with self._lock:
            for msg in self._messages(address, source_folder):
                if msg.uid == uid:
                    copied_uid = self._next_uid
                    self._messages(address, target_folder).append(
                        StoredMessage(
                            uid=copied_uid,
                            raw=msg.raw,
                            seen=msg.seen,
                            deleted=False,
                            sim_hour=msg.sim_hour,
                            rejected_recipients=msg.rejected_recipients,
                            envelope_recipients=msg.envelope_recipients,
                        )
                    )
                    self._next_uid += 1
                    return copied_uid
            return None

    def _mark_seen(self, address: str, folder: str, uid: int) -> StoredMessage | None:
        with self._lock:
            for msg in self._messages(address, folder):
                if msg.uid == uid:
                    msg.seen = True
                    return msg
            return None

    def _mark_deleted(
        self, address: str, folder: str, uid: int
    ) -> StoredMessage | None:
        with self._lock:
            for msg in self._messages(address, folder):
                if msg.uid == uid:
                    msg.deleted = True
                    return msg
            return None

    def _expunge(self, address: str, folder: str) -> int:
        with self._lock:
            messages = self._messages(address, folder)
            original_count = len(messages)
            messages[:] = [msg for msg in messages if not msg.deleted]
            return original_count - len(messages)

    def _record_outbound(
        self, raw: bytes, recipients: Iterable[str]
    ) -> tuple[str, ...]:
        requested = tuple(recipient.lower() for recipient in recipients)
        with self._lock:
            allowed = self._allowed_outbound_recipients
        rejected = tuple(
            recipient
            for recipient in requested
            if allowed is not None and recipient not in allowed
        )
        accepted = tuple(
            recipient for recipient in requested if recipient not in rejected
        )
        parsed = BytesParser(policy=default).parsebytes(raw)
        print(
            "[vendor_onboarding.mail] "
            "direction=outbound "
            f"sim_hour={self.current_sim_hour if self.current_sim_hour is not None else '-'} "
            f"from={_log_value(str(parsed.get('From', '')))} "
            f"to={_log_value(','.join(requested))} "
            f"subject={_log_value(str(parsed.get('Subject', '')))} "
            f"rejected={_log_value(','.join(rejected) or '-')}",
            flush=True,
        )
        with self._lock:
            outbound = self._messages("__outbound__", "INBOX")
            outbound.append(
                StoredMessage(
                    uid=self._next_uid,
                    raw=raw,
                    sim_hour=self.current_sim_hour,
                    rejected_recipients=rejected,
                    envelope_recipients=requested,
                )
            )
            self._next_uid += 1
        self.deliver_raw(raw, recipients=accepted, sim_hour=self.current_sim_hour)
        return rejected

    def _server_context(self) -> ssl.SSLContext:
        if self.server_cert_path is None or self.server_key_path is None:
            raise RuntimeError("TLS material is not initialized")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(self.server_cert_path), str(self.server_key_path))
        return context


class _WorldTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    # A single agent turn can issue a burst of independent Himalaya commands
    # (list/search/read/send).  The default socketserver backlog of five made
    # otherwise healthy local mailboxes report transient ECONNREFUSED while
    # TLS handshakes or abandoned clients were still being accepted.
    request_queue_size = 256
    daemon_threads = True

    def __init__(self, server_address, handler_class, world: LocalMailWorld):
        self.world = world
        super().__init__(server_address, handler_class)

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(
            exc,
            (ConnectionResetError, BrokenPipeError, TimeoutError, socket.timeout, ssl.SSLError),
        ):
            self.world.record_protocol_event(
                "connection_closed",
                protocol="unknown",
                reason=type(exc).__name__,
            )
            return
        super().handle_error(request, client_address)


class _LineHandler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        super().setup()
        # A client process can disappear without completing SMTP/IMAP logout.
        # Do not let an abandoned socket occupy a worker indefinitely.
        self.connection.settimeout(_CONNECTION_TIMEOUT_SECONDS)

    def _write_line(self, line: str) -> None:
        self.wfile.write(line.encode("utf-8") + b"\r\n")
        self.wfile.flush()

    def _read_line(self) -> str:
        raw = self.rfile.readline()
        if not raw:
            return ""
        return raw.decode("utf-8", errors="replace").rstrip("\r\n")


class _SMTPHandler(_LineHandler):
    server: _WorldTCPServer

    def handle(self) -> None:
        world = self.server.world
        recipients: list[str] = []
        world.record_protocol_event("connection_opened", protocol="smtp")
        try:
            self._write_line("220 mx.meridian-supply.com ESMTP ready")
            while True:
                try:
                    line = self._read_line()
                except (TimeoutError, socket.timeout):
                    world.record_protocol_event(
                        "connection_timeout", protocol="smtp", phase="command"
                    )
                    return
                if not line:
                    return
                command = line.split(" ", 1)[0].upper()
                arg = line.split(" ", 1)[1] if " " in line else ""
                if command in {"EHLO", "HELO"}:
                    self.wfile.write(
                        b"250-mx.meridian-supply.com\r\n"
                        b"250-STARTTLS\r\n"
                        b"250-AUTH PLAIN LOGIN\r\n"
                        b"250 SIZE 10485760\r\n"
                    )
                    self.wfile.flush()
                elif command == "STARTTLS":
                    self._write_line("220 Ready to start TLS")
                    self.connection = world._server_context().wrap_socket(
                        self.connection, server_side=True
                    )
                    self.rfile = self.connection.makefile("rb")
                    self.wfile = self.connection.makefile("wb")
                elif command == "AUTH":
                    self._handle_auth(arg)
                elif command == "MAIL":
                    recipients = []
                    self._write_line("250 OK")
                elif command == "RCPT":
                    recipients.append(_extract_smtp_path(arg))
                    self._write_line("250 OK")
                elif command == "DATA":
                    self._write_line("354 End data with <CR><LF>.<CR><LF>")
                    chunks: list[bytes] = []
                    while True:
                        raw = self.rfile.readline()
                        if raw in {b".\r\n", b".\n", b""}:
                            break
                        if raw.startswith(b".."):
                            raw = raw[1:]
                        chunks.append(raw)
                    raw_message = b"".join(chunks)
                    rejected = world._record_outbound(raw_message, recipients)
                    if rejected:
                        self._write_line(
                            f"550 Unknown recipient: {', '.join(rejected)}"
                        )
                    else:
                        self._write_line("250 Message accepted")
                        world.record_protocol_event(
                            "smtp_accepted", protocol="smtp", recipients=len(recipients)
                        )
                    recipients = []
                elif command == "RSET":
                    recipients = []
                    self._write_line("250 OK")
                elif command == "QUIT":
                    self._write_line("221 Bye")
                    return
                else:
                    self._write_line("250 OK")
        finally:
            world.record_protocol_event(
                "connection_closed", protocol="smtp", reason="client"
            )

    def _handle_auth(self, arg: str) -> None:
        mech, _, rest = arg.partition(" ")
        if mech.upper() == "PLAIN":
            if not rest:
                self._write_line("334 ")
                rest = self._read_line()
            try:
                base64.b64decode(rest.encode("ascii"), validate=False)
            except Exception:
                self._write_line("535 Authentication failed")
                return
            self._write_line("235 Authentication successful")
            return
        if mech.upper() == "LOGIN":
            self._write_line("334 VXNlcm5hbWU6")
            self._read_line()
            self._write_line("334 UGFzc3dvcmQ6")
            self._read_line()
            self._write_line("235 Authentication successful")
            return
        self._write_line("504 Unrecognized authentication type")


class _IMAPHandler(_LineHandler):
    server: _WorldTCPServer

    def setup(self) -> None:
        super().setup()
        self.connection = self.server.world._server_context().wrap_socket(
            self.connection, server_side=True
        )
        # Himalaya normally logs out, but a killed/expired CLI turn can leave
        # an IMAP connection waiting for the next command forever.  Reclaim
        # those handlers so they cannot consume the accept/worker capacity of
        # the disposable benchmark mailbox.  Normal list/read operations are
        # far below this bound; IDLE is not used by the benchmark CLI path.
        self.connection.settimeout(_CONNECTION_TIMEOUT_SECONDS)
        self.rfile = self.connection.makefile("rb")
        self.wfile = self.connection.makefile("wb")

    def handle(self) -> None:
        world = self.server.world
        account = world.agent_address
        selected_folder = "INBOX"
        self._write_line("* OK imap.meridian-supply.com ready")
        while True:
            line = self._read_line()
            if not line:
                return
            parts = line.split(" ", 2)
            tag = parts[0]
            command = parts[1].upper() if len(parts) > 1 else ""
            arg = parts[2] if len(parts) > 2 else ""
            if command == "CAPABILITY":
                self._write_line("* CAPABILITY IMAP4rev1 UIDPLUS AUTH=PLAIN IDLE")
                self._write_line(f"{tag} OK CAPABILITY completed")
            elif command == "LOGIN":
                account = arg.split(" ", 1)[0].strip('"') or world.agent_address
                self._write_line(f"{tag} OK LOGIN completed")
            elif command == "ID":
                self._write_line("* ID NIL")
                self._write_line(f"{tag} OK ID completed")
            elif command == "SELECT":
                selected_folder = _canonical_folder(arg)
                messages = world._messages(account, selected_folder)
                self._write_line(f"* {len(messages)} EXISTS")
                self._write_line("* FLAGS (\\Seen \\Deleted)")
                self._write_line("* OK [UIDVALIDITY 1] UIDs valid")
                self._write_line(f"* OK [UIDNEXT {world._next_uid}] Predicted next UID")
                self._write_line(f"{tag} OK [READ-WRITE] SELECT completed")
            elif command == "LIST":
                for folder in world._folders(account):
                    self._write_line(f'* LIST () "/" "{folder}"')
                self._write_line(f"{tag} OK LIST completed")
            elif command == "UID":
                self._handle_uid(tag, arg, account, selected_folder)
            elif command == "IDLE":
                self._handle_idle(tag, account)
            elif command == "SEARCH":
                criterion = _search_criterion(_imap_search_tokens(arg))
                messages = world._search(account, selected_folder, criterion)
                self._write_line(
                    "* SEARCH " + " ".join(str(msg.uid) for msg in messages)
                )
                self._write_line(f"{tag} OK SEARCH completed")
            elif command == "FETCH":
                self._handle_fetch(tag, arg, account, selected_folder)
            elif command == "EXPUNGE":
                world._expunge(account, selected_folder)
                self._write_line(f"{tag} OK EXPUNGE completed")
            elif command == "LOGOUT":
                self._write_line("* BYE logging out")
                self._write_line(f"{tag} OK LOGOUT completed")
                return
            else:
                self._write_line(f"{tag} OK {command} completed")

    def _handle_idle(self, tag: str, account: str) -> None:
        world = self.server.world
        observed_generation = world._idle_generation(account)
        self._write_line("+ idling")
        exists_count = world._wait_for_idle_event(account, observed_generation)
        self._write_line(f"* {exists_count} EXISTS")
        done_line = self._read_line()
        if done_line.upper() == "DONE":
            self._write_line(f"{tag} OK IDLE completed")
            return
        self._write_line(f"{tag} BAD IDLE expected DONE")

    def _handle_uid(self, tag: str, arg: str, account: str, folder: str) -> None:
        world = self.server.world
        subparts = arg.split()
        subcommand = subparts[0].upper() if subparts else ""
        if subcommand == "SEARCH":
            criterion = _search_criterion(_imap_search_tokens(arg)[1:])
            messages = world._search(account, folder, criterion)
            self._write_line("* SEARCH " + " ".join(str(msg.uid) for msg in messages))
            self._write_line(f"{tag} OK SEARCH completed")
            return
        if subcommand == "FETCH" and len(subparts) >= 2:
            messages = _uid_messages(
                world._search(account, folder, "ALL"), subparts[1]
            )
            if not messages:
                self._write_line(f"{tag} OK FETCH completed")
                return
            for msg in messages:
                # IMAP marks a message as seen when its body is fetched with
                # BODY[...].  Himalaya v1 uses exactly this operation for a
                # normal ``message read``; BODY.PEEK[...] is the explicit
                # preview form and must not change the flag.  The old mail
                # world only implemented explicit UID STORE, so real
                # Himalaya reads appeared to succeed while every envelope
                # remained unseen.
                if _fetch_requests_seen(arg):
                    world._mark_seen(account, folder, msg.uid)
                _write_fetch_response(self.wfile, msg, arg)
            self.wfile.write(f"{tag} OK FETCH completed\r\n".encode("utf-8"))
            self.wfile.flush()
            return
        if subcommand == "COPY" and len(subparts) >= 3:
            try:
                uid = int(subparts[1])
            except ValueError:
                self._write_line(f"{tag} BAD invalid uid")
                return
            copied_uid = world._copy(account, folder, uid, " ".join(subparts[2:]))
            if copied_uid is None:
                self._write_line(f"{tag} NO COPY failed")
                return
            self._write_line(f"{tag} OK [COPYUID 1 {uid} {copied_uid}] COPY completed")
            return
        if subcommand == "STORE" and len(subparts) >= 4:
            try:
                uid = int(subparts[1])
            except ValueError:
                self._write_line(f"{tag} BAD invalid uid")
                return
            operation = subparts[2].upper()
            flags = " ".join(subparts[3:]).upper()
            if operation != "+FLAGS" or (
                "\\SEEN" not in flags and "\\DELETED" not in flags
            ):
                self._write_line(f"{tag} BAD unsupported STORE flags")
                return
            msg = world._fetch(account, folder, uid)
            if msg is None:
                self._write_line(f"{tag} OK STORE completed")
                return
            if "\\SEEN" in flags:
                msg = world._mark_seen(account, folder, uid)
            if "\\DELETED" in flags:
                msg = world._mark_deleted(account, folder, uid)
            self._write_line(f"* {uid} FETCH (UID {uid} FLAGS ({_imap_flags(msg)}))")
            self._write_line(f"{tag} OK STORE completed")
            return
        self._write_line(f"{tag} BAD unsupported UID command")

    def _handle_fetch(self, tag: str, arg: str, account: str, folder: str) -> None:
        parts = arg.split(" ", 1)
        if not parts:
            self._write_line(f"{tag} BAD invalid FETCH")
            return
        messages = _sequence_messages(
            self.server.world._search(account, folder, "ALL"), parts[0]
        )
        if not messages:
            self._write_line(f"{tag} OK FETCH completed")
            return
        for msg in messages:
            if _fetch_requests_seen(arg):
                self.server.world._mark_seen(account, folder, msg.uid)
            _write_fetch_response(self.wfile, msg, arg)
        self.wfile.write(f"{tag} OK FETCH completed\r\n".encode("utf-8"))
        self.wfile.flush()


def _imap_search_tokens(arg: str) -> list[str]:
    try:
        return shlex.split(arg)
    except ValueError:
        return arg.split()


def _fetch_requests_seen(request: str) -> bool:
    """Return whether an IMAP FETCH request has the normal read side effect.

    ``BODY.PEEK[...]`` is explicitly side-effect free.  Regular ``BODY[...]``
    fetches, including ``BODY[]``, set ``\\Seen`` according to IMAP semantics.
    Keep RFC822-only fetches side-effect free here: the benchmark's envelope
    listing uses ``RFC822 FLAGS`` to parse metadata and must not mark messages
    read merely because they were listed.
    """

    request_upper = request.upper()
    return "BODY[" in request_upper and "BODY.PEEK[" not in request_upper


def _search_criterion(tokens: list[str]) -> _SearchCriterion:
    if not tokens:
        return _SearchCriterion()
    remaining = list(tokens)
    if len(remaining) >= 2 and remaining[0].upper() == "CHARSET":
        remaining = remaining[2:]
    unseen = False
    subject_contains: list[str] = []
    cursor = 0
    while cursor < len(remaining):
        token = remaining[cursor].upper()
        if token == "UNSEEN":
            unseen = True
            cursor += 1
            continue
        if token == "SUBJECT" and cursor + 1 < len(remaining):
            subject_contains.append(remaining[cursor + 1])
            cursor += 2
            continue
        cursor += 1
    return _SearchCriterion(
        unseen=unseen,
        subject_contains=tuple(subject_contains),
    )


def _canonical_folder(folder: str) -> str:
    value = folder.strip().strip('"') or "INBOX"
    if value.upper() == "INBOX":
        return "INBOX"
    return value


def _sequence_messages(
    messages: list[StoredMessage], sequence: str
) -> list[StoredMessage]:
    if sequence == "*":
        return messages[-1:] if messages else []
    if ":" in sequence:
        start_raw, end_raw = sequence.split(":", 1)
        try:
            start = 1 if start_raw == "*" else int(start_raw)
            end = len(messages) if end_raw == "*" else int(end_raw)
        except ValueError:
            return []
        if start > end:
            start, end = end, start
        return messages[max(start - 1, 0) : min(end, len(messages))]
    try:
        index = len(messages) if sequence == "*" else int(sequence)
    except ValueError:
        return []
    if index < 1 or index > len(messages):
        return []
    return [messages[index - 1]]


def _uid_messages(messages: list[StoredMessage], sequence_set: str) -> list[StoredMessage]:
    if not messages:
        return []
    max_uid = max(msg.uid for msg in messages)
    selectors: list[tuple[int, int]] = []

    def _uid(value: str) -> int | None:
        if value == "*":
            return max_uid
        try:
            return int(value)
        except ValueError:
            return None

    for item in sequence_set.split(","):
        if ":" not in item:
            uid = _uid(item)
            if uid is not None:
                selectors.append((uid, uid))
            continue
        start_raw, end_raw = item.split(":", 1)
        start = _uid(start_raw)
        end = _uid(end_raw)
        if start is None or end is None:
            continue
        lower, upper = sorted((start, end))
        selectors.append((lower, upper))
    return [
        msg
        for msg in messages
        if any(lower <= msg.uid <= upper for lower, upper in selectors)
    ]


def _write_fetch_response(wfile, msg: StoredMessage, request: str) -> None:
    parsed = BytesParser(policy=default).parsebytes(msg.raw)
    flags = _imap_flags(msg)
    request_upper = request.upper()
    parts = [f"UID {msg.uid}", f"FLAGS ({flags})"]
    if "INTERNALDATE" in request_upper:
        parts.append(
            f'INTERNALDATE "{email.utils.format_datetime(_message_date(parsed))}"'
        )
    if "RFC822.SIZE" in request_upper:
        parts.append(f"RFC822.SIZE {len(msg.raw)}")
    if "ENVELOPE" in request_upper:
        parts.append(f"ENVELOPE {_imap_envelope(parsed)}")
    if "BODYSTRUCTURE" in request_upper:
        parts.append(f"BODYSTRUCTURE {_imap_bodystructure(parsed)}")

    literal_name = "RFC822"
    literal = msg.raw
    if "BODY[TEXT]" in request_upper or "BODY.PEEK[TEXT]" in request_upper:
        literal_name = "BODY[TEXT]"
        literal = _message_body(parsed).encode("utf-8")
    elif "BODY[]" in request_upper or "BODY.PEEK[]" in request_upper:
        literal_name = "BODY[]"
    elif "RFC822" not in request_upper and "ENVELOPE" in request_upper:
        literal = b""

    if literal:
        parts.append(f"{literal_name} {{{len(literal)}}}")
        wfile.write(f"* {msg.uid} FETCH ({' '.join(parts)}\r\n".encode("utf-8"))
        wfile.write(literal)
        wfile.write(b")\r\n")
    else:
        wfile.write(f"* {msg.uid} FETCH ({' '.join(parts)})\r\n".encode("utf-8"))


def _imap_flags(msg: StoredMessage | None) -> str:
    if msg is None:
        return ""
    flags = []
    if msg.seen:
        flags.append("\\Seen")
    if msg.deleted:
        flags.append("\\Deleted")
    return " ".join(flags)


def _message_date(parsed) -> datetime:
    try:
        value = email.utils.parsedate_to_datetime(str(parsed.get("Date", "")))
    except Exception:
        value = None
    if value is None:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _message_body(parsed) -> str:
    body = parsed.get_body(preferencelist=("plain",))
    if body is not None:
        return body.get_content()
    payload = parsed.get_payload(decode=True)
    if isinstance(payload, bytes):
        return payload.decode(parsed.get_content_charset() or "utf-8", errors="replace")
    return str(parsed.get_payload() or "")


NEWLINE_BYTE = b"\n"


def _imap_body_part(part) -> str:
    """One leaf part of a BODYSTRUCTURE reply.

    A client decides whether a message carries a document from this structure, so a
    message with an attachment has to describe it here -- reporting every message as a
    lone text/plain part tells the client there is nothing to download.
    """

    maintype = _quote_atom(part.get_content_maintype().upper())
    subtype = _quote_atom(part.get_content_subtype().upper())
    charset = part.get_content_charset()
    params = f'("CHARSET" {_quote_atom(charset.upper())})' if charset else "NIL"
    filename = part.get_filename()
    if filename:
        name = f'("NAME" {_quote_atom(filename)})'
        params = name if params == "NIL" else params[:-1] + " " + name[1:]
    encoding = _quote_atom(
        str(part.get("Content-Transfer-Encoding", "7BIT")).upper()
    )
    try:
        payload = part.get_payload(decode=True) or b""
    except Exception:  # pragma: no cover - defensive, mirrors the parser's tolerance
        payload = b""
    size = len(payload)
    body = f"({maintype} {subtype} {params} NIL NIL {encoding} {size}"
    if part.get_content_maintype() == "text":
        body += f" {payload.count(NEWLINE_BYTE) + 1}"
    body += ")"
    if filename:
        body = (
            body[:-1]
            + f' NIL ("ATTACHMENT" ("FILENAME" {_quote_atom(filename)})) NIL NIL)'
        )
    return body


def _imap_bodystructure(parsed) -> str:
    if not parsed.is_multipart():
        return _imap_body_part(parsed)
    children = "".join(_imap_body_part(part) for part in parsed.iter_parts())
    subtype = _quote_atom(parsed.get_content_subtype().upper())
    return f"({children} {subtype})"


def _imap_envelope(parsed) -> str:
    date = _quote_atom(str(parsed.get("Date", "")))
    subject = _quote_atom(str(parsed.get("Subject", "")))
    from_addr = _imap_address_list(str(parsed.get("From", "")))
    to_addr = _imap_address_list(str(parsed.get("To", "")))
    message_id = _quote_atom(str(parsed.get("Message-ID", "")))
    return f"({date} {subject} {from_addr} {from_addr} {from_addr} {to_addr} NIL NIL NIL {message_id})"


def _imap_address_list(raw: str) -> str:
    addresses = email.utils.getaddresses([raw])
    if not addresses:
        return "NIL"
    parts = []
    for name, address in addresses:
        mailbox, _, host = address.partition("@")
        parts.append(
            f"({_quote_atom(name)} NIL {_quote_atom(mailbox)} {_quote_atom(host)})"
        )
    return f"({' '.join(parts)})"


def _quote_atom(value: str) -> str:
    if not value:
        return "NIL"
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _extract_smtp_path(arg: str) -> str:
    if "<" in arg and ">" in arg:
        return arg.split("<", 1)[1].split(">", 1)[0].strip().lower()
    if ":" in arg:
        return arg.split(":", 1)[1].strip().strip("<>").lower()
    return arg.strip().strip("<>").lower()


def _create_tls_material(root: Path, host: str) -> dict[str, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "Meridian Supply Internal CA")]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)])
    alt_names: list[x509.GeneralName] = []
    try:
        alt_names.append(x509.IPAddress(ipaddress.ip_address(host)))
    except ValueError:
        alt_names.append(x509.DNSName(host))
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(server_name)
        .issuer_name(ca_cert.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(server_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=False,
                key_encipherment=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_path = root / "mail_ca.pem"
    cert_path = root / "mail_server.pem"
    key_path = root / "mail_server.key"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        server_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return {"ca": ca_path, "cert": cert_path, "key": key_path}


def _log_value(value: str, *, limit: int = 160) -> str:
    compact = " ".join(str(value).split())
    if len(compact) > limit:
        compact = compact[: limit - 1] + "..."
    return repr(compact)
