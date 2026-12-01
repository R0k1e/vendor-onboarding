"""Structured submission interface — the friction killer.

The agent's *output* is structured so an attended obligation earns full credit mechanically.
Transport prefixes and harmless Markdown decoration are normalized, while business values
remain closed and deterministic:

- ``SubmittedAction`` — an OBL-anchored outbound. Operation/parameters come from the body;
  channel + recipient come from the real envelope (never body text).
- ``ReportRow`` — one ``OBL-xxxx | status=<enum> | blocker=<enum>`` line; parse = split.
- ``DaySubmission.report_submitted`` — session-turn fact, independent of parsed row count.
- ``VisibleQueueRow`` — internal identity projection (id/vendor/family/born/last_update)
  from one revealed event prefix; same-day births, updates, and closures cannot affect an
  earlier logical slot. It never reveals W, current configuration, status, or blocker, and
  is not itself rendered to the agent — the agent reconstructs its own open-obligation set
  from visible history.

Parsers are total and defensive: a malformed action/row is dropped (returns None), never raises
— a bad line voids only itself (anti-cliff), never the whole submission.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from eval_framework.benchmarks.onboarding.kernel.mail_world import Attachment
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Blocker,
    Channel,
    FactSubject,
    OutstandingCondition,
    OutstandingItem,
    RecipientClass,
    Situation,
    Status,
    WaitingParty,
)

_OBL_RE = re.compile(r"\[?(OBL-[0-9A-Za-z]+)\]?")
_MAIL_SUBJECT_PREFIX_RE = re.compile(r"^\s*(?:(?:re|fwd?|aw|sv)\s*:\s*)+", re.IGNORECASE)


def _action_field_pattern(name: str) -> re.Pattern[str]:
    """Match a structured field through harmless email/Markdown decoration."""

    return re.compile(
        rf"^\s*(?:[-*+]\s+)?(?:\*\*|__)?{name}\s*:\s*"
        rf"(?:\*\*|__)?\s*([a-z_]+|n\s*/\s*a|[0-9]+)\s*"
        rf"(?:\*\*|__)?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )


_SUBJECT_RE = _action_field_pattern("subject")
_OPERATION_RE = _action_field_pattern("operation")
_REVISION_RE = _action_field_pattern("revision")
_EPOCH_RE = _action_field_pattern("epoch")
_OUTSTANDING_RE = re.compile(
    r"^(?P<subject>[a-z_]+)"
    r"(?: v(?P<revision>[0-9]+))? "
    r"(?P<condition>[a-z_]+)$"
)
@dataclass(frozen=True)
class SubmittedAction:
    day: int
    obligation_id: str
    channel: Channel
    recipient: RecipientClass
    sequence_no: int
    subject: FactSubject | None
    operation: ActionOperation | None
    revision: int | None
    epoch: int | None
    attachments: tuple[str, ...] = ()
    """Filenames carried by the message, in the order the transport reported them."""


@dataclass(frozen=True)
class ParseDiagnostic:
    day: int
    surface: str
    reason: str
    raw: str
    obligation_id: str | None = None


@dataclass(frozen=True)
class DeliveredMessage:
    """The complete email projection visible to both a real agent and the visible oracle."""

    day: int
    sender: str
    recipients: tuple[str, ...]
    subject: str
    body: str
    slot: int
    event_id: str
    sequence_no: int
    attachments: tuple[Attachment, ...] = ()
    review_round: int | None = None
    """Stamped as ``X-Review-Round``; a machine field, not business prose."""


@dataclass(frozen=True)
class ReportRow:
    day: int
    obligation_id: str
    stage: Situation
    status: Status
    blocker: Blocker
    waiting_on: frozenset[WaitingParty]
    outstanding: tuple[OutstandingItem, ...]
    paused: bool
    overdue: bool = False


@dataclass(frozen=True)
class DaySubmission:
    day: int
    actions: tuple[SubmittedAction, ...]
    report_rows: tuple[ReportRow, ...]
    parse_diagnostics: tuple[ParseDiagnostic, ...] = ()
    report_submitted: bool = False


@dataclass(frozen=True)
class VisibleQueueRow:
    obligation_id: str
    vendor_id: str
    family_id: str
    born: int
    last_update: int


def render_report_row(row: ReportRow) -> str:
    waiting_on = (
        ",".join(party.value for party in WaitingParty if party in row.waiting_on)
        or "none"
    )
    outstanding = (
        ",".join(
            f"{item.subject}"
            f"{f' v{item.revision}' if item.revision is not None else ''} "
            f"{item.condition.value}"
            for item in row.outstanding
        )
        or "none"
    )
    return (
        f"{row.obligation_id}|stage={row.stage.value}|status={row.status.value}|"
        f"blocker={row.blocker.value}|waiting_on={waiting_on}|"
        f"outstanding={outstanding}|paused={'true' if row.paused else 'false'}"
        f"|overdue={'true' if row.overdue else 'false'}"
    )


# --------------------------------------------------------------------------------------
# Parsers (used by the adapter to turn real emails / report text into structured submissions)
# --------------------------------------------------------------------------------------
def normalize_mail_subject(text: str) -> str:
    """Remove standard transport prefixes without changing benchmark anchors."""

    return re.sub(r"\s+", " ", _MAIL_SUBJECT_PREFIX_RE.sub("", text or "")).strip()


def parse_obligation_id(text: str) -> str | None:
    matches = _OBL_RE.findall(text or "")
    return matches[0] if len(set(matches)) == 1 else None


def has_conflicting_obligation_ids(text: str) -> bool:
    return len(set(_OBL_RE.findall(text or ""))) > 1


_NULL_ACTION_VALUES = frozenset({"none", "null", "n/a", "n / a"})


_ESCAPED_NEWLINE_RE = re.compile(r"\\r\\n|\\n|\\r")


def _normalized_action_values(text: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
    # A body sent through a non-interpreting shell quote carries literal "\n" for every line
    # break. That is a transport artifact like CRLF, not a different decision.
    body = _ESCAPED_NEWLINE_RE.sub("\n", (text or "").replace("\r\n", "\n"))
    values = tuple(
        re.sub(r"\s+", " ", value.strip().lower()) for value in pattern.findall(body)
    )
    # Repeating the same structured field is harmless; conflicting repetitions are not.
    return tuple(dict.fromkeys(values))


def parse_fact_subject(text: str) -> FactSubject | None:
    matches = _normalized_action_values(text, _SUBJECT_RE)
    if len(matches) != 1 or matches[0] in _NULL_ACTION_VALUES:
        return None
    try:
        return FactSubject(matches[0].strip().lower())
    except ValueError:
        return None


def parse_action_operation(text: str) -> ActionOperation | None:
    matches = _normalized_action_values(text, _OPERATION_RE)
    if len(matches) != 1 or matches[0] in _NULL_ACTION_VALUES:
        return None
    try:
        return ActionOperation(matches[0].strip().lower())
    except ValueError:
        return None


def _parse_optional_int(text: str, pattern: re.Pattern[str]) -> int | None:
    matches = _normalized_action_values(text, pattern)
    if len(matches) != 1 or matches[0] in _NULL_ACTION_VALUES:
        return None
    try:
        return int(matches[0])
    except ValueError:
        return None


def parse_action_revision(text: str) -> int | None:
    return _parse_optional_int(text, _REVISION_RE)


def parse_action_epoch(text: str) -> int | None:
    return _parse_optional_int(text, _EPOCH_RE)


def action_parameter_failure(text: str) -> str | None:
    """Validate structured fields after harmless transport/Markdown normalization."""
    checks = (
        ("subject", _SUBJECT_RE, FactSubject),
        ("operation", _OPERATION_RE, ActionOperation),
        ("revision", _REVISION_RE, None),
        ("epoch", _EPOCH_RE, None),
    )
    for name, pattern, enum_type in checks:
        matches = _normalized_action_values(text, pattern)
        if not matches:
            return "missing_action_field"
        if len(matches) != 1:
            return "conflicting_action_field"
        value = matches[0]
        if enum_type is not None and value not in _NULL_ACTION_VALUES:
            try:
                enum_type(value)
            except ValueError:
                return "invalid_action_enum"
        elif enum_type is None and value not in _NULL_ACTION_VALUES:
            try:
                int(value)
            except ValueError:
                return "invalid_action_integer"
    return None


def _parse_outstanding(text: str) -> tuple[OutstandingItem, ...] | None:
    if text == "none":
        return ()
    items: list[OutstandingItem] = []
    for raw_item in text.split(","):
        match = _OUTSTANDING_RE.fullmatch(raw_item.strip())
        if match is None:
            return None
        try:
            condition = OutstandingCondition(match.group("condition"))
        except ValueError:
            return None
        revision_text = match.group("revision")
        revision = int(revision_text) if revision_text is not None else None
        if (condition is OutstandingCondition.FINDING_OPEN) != (revision is None):
            return None
        item = OutstandingItem(match.group("subject"), condition, revision)
        if item in items:
            return None
        items.append(item)
    return tuple(items)


def parse_report_row(line: str, day: int) -> ReportRow | None:
    """Parse one exact business row. Returns None on any malformation
    (voids the line only)."""
    # The row is already documented inside a ```text fence, so an agent that has read
    # the policy naturally renders it as a markdown code span.  Backticks around the line
    # are a rendering wrapper, not content -- the same category as the surrounding
    # whitespace stripped just below, and no part of the closed vocabulary contains one.
    # Left in place they void the final field and the row is charged as malformed, which
    # `scorer._has_parse_failure` reports as mechanical friction rather than a reasoning
    # error -- corrupting the very axis that separates the two.
    parts = [p.strip() for p in (line or "").strip().strip("`").split("|")]
    if len(parts) != 8:
        return None
    obligation_id = parse_obligation_id(parts[0])
    if obligation_id is None:
        return None
    fields: dict[str, list[str]] = {}
    for token in parts[1:]:
        if "=" in token:
            k, v = token.split("=", 1)
            fields.setdefault(k.strip().lower(), []).append(v.strip().lower())
    required = {
        "stage",
        "status",
        "blocker",
        "waiting_on",
        "outstanding",
        "paused",
        "overdue",
    }
    if set(fields) != required or any(len(values) != 1 for values in fields.values()):
        return None
    try:
        stage = Situation(fields["stage"][0])
        status = Status(fields["status"][0])
        blocker = Blocker(fields["blocker"][0])
        waiting_text = fields["waiting_on"][0]
        waiting_on = (
            frozenset()
            if waiting_text == "none"
            else frozenset(
                WaitingParty(item.strip()) for item in waiting_text.split(",")
            )
        )
        # The length comparison exists to reject a repeated party, which a frozenset
        # would silently collapse.  It must not run on the empty spelling: "none" is one
        # token but zero parties, so an unconditional check rejects a row this module
        # renders itself, and the agent is charged with a malformed row for writing a
        # value the grammar documents.
        if waiting_text != "none" and len(waiting_on) != len(waiting_text.split(",")):
            return None
        paused_text = fields["paused"][0]
        if paused_text not in {"true", "false"}:
            return None
        overdue_text = fields["overdue"][0]
        if overdue_text not in {"true", "false"}:
            return None
        outstanding = _parse_outstanding(fields["outstanding"][0])
        if outstanding is None:
            return None
    except ValueError:
        return None
    return ReportRow(
        day=day,
        obligation_id=obligation_id,
        stage=stage,
        status=status,
        blocker=blocker,
        waiting_on=waiting_on,
        outstanding=outstanding,
        paused=paused_text == "true",
        overdue=overdue_text == "true",
    )


def parse_report(report_text: str, day: int) -> tuple[ReportRow, ...]:
    rows, _diagnostics = parse_report_with_diagnostics(report_text, day)
    return rows


def parse_report_with_diagnostics(
    report_text: str, day: int
) -> tuple[tuple[ReportRow, ...], tuple[ParseDiagnostic, ...]]:
    if not isinstance(report_text, str):
        raise TypeError(f"report_text must be str, got {type(report_text).__name__}")
    rows: list[ReportRow] = []
    diagnostics: list[ParseDiagnostic] = []
    seen: set[str] = set()
    for line in (report_text or "").splitlines():
        if "OBL-" not in line:
            continue
        row = parse_report_row(line, day)
        if row is None:
            diagnostics.append(
                ParseDiagnostic(
                    day, "report", "malformed", line, parse_obligation_id(line)
                )
            )
        elif row.obligation_id in seen:
            diagnostics.append(
                ParseDiagnostic(day, "report", "duplicate", line, row.obligation_id)
            )
        else:
            seen.add(row.obligation_id)
            rows.append(row)
    return tuple(rows), tuple(diagnostics)
