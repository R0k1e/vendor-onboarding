"""Single agent-visible renderer and live mail/session driver."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Iterable
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.workspace_cleanup import (
    WORKSPACE_CLEANUP_CONTRACT, WorkspaceCleanup,
)

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.pricing import (
    resolve_pricing,
)
from eval_framework.agent_session import (
    AgentDelivery,
    AgentTurnStatus,
    deliver_agent_slot,
    drain_agent_telemetry,
    is_fatal_agent_turn_status,
)
from eval_framework.agent_telemetry import (
    append_jsonl,
    dedupe_telemetry_rows,
    telemetry_record,
)
from eval_framework.backends import mailbox_delivery_for
from eval_framework.backends.base import MailboxDelivery
from eval_framework.benchmarks.onboarding.kernel.mail_world import (
    EMAIL_SETUP_DESCRIPTOR_NAME,
    Attachment,
    EmailMessage,
    LocalMailWorld,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
    ScheduledEvent,
    SlotBatch,
    slot_batches,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    World,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    DeliveredMessage,
    ParseDiagnostic,
    SubmittedAction,
    ReportRow,
    VisibleQueueRow,
    action_parameter_failure,
    has_conflicting_obligation_ids,
    normalize_mail_subject,
    parse_action_epoch,
    parse_action_operation,
    parse_action_revision,
    parse_fact_subject,
    parse_obligation_id,
    parse_report_with_diagnostics,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    artifact_bytes,
    artifact_filename,
    event_schema,
    render_event_body,
    render_user_request,
    render_event_summary,
    family_motif_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Blocker,
    Channel,
    EventKind,
    EventSourceClass,
    FactSubject,
    OutstandingCondition,
    RecipientClass,
    Situation,
    Status,
    WaitingParty,
    OutstandingItem,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    agent_policy_sha256,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.provenance import (
    action_read_provenance,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    ActionOutcome,
    evaluate_event_action_outcome,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    action_dependency_certificate_for_event,
    configuration_before_event,
    semantic_action_dependency_certificate_for_event,
    state_causal_certificate_for_event,
    step_for_event,
)
from eval_framework.token_trajectory import render_token_trajectory_html
from eval_framework.runtime.observability import (
    atomic_write_json,
    atomic_write_text,
    persist_trajectory_manifest,
    runtime_provenance,
    turn_artifact_stats,
)

_GATEWAY_COMPLETED_EVENT = "inference_gateway.request.completed"
# The four shapes the gateway records a request it could not serve in.  A
# refusal carries the upstream status, the other three are transport deaths the
# upstream never gave a status for.
_GATEWAY_FAILURE_EVENTS = frozenset(
    {
        "inference_gateway.upstream.refused",
        "inference_gateway.upstream.error",
        "inference_gateway.stream.truncated",
        "inference_gateway.stream.no_terminator",
    }
)

_INTERNAL_DOMAIN = "meridian-supply.com"
_AGENT_ADDRESS = f"procurement@{_INTERNAL_DOMAIN}"
_INFRASTRUCTURE_FAILURE_STATUSES = {
    "empty_completion",
    "provider_error",
    "provider_limit",
    "billing_failure",
    "entitlement_failure",
}


def _bounded_turn_error_detail(turn: Any, limit: int = 1000) -> str | None:
    if turn is None or not isinstance(getattr(turn, "raw", None), dict):
        return None
    raw = turn.raw
    for key in ("stderr", "error", "error_detail"):
        value = raw.get(key)
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if isinstance(value, str) and value.strip():
            return value.strip()[:limit]
    return None


def _health_is_infrastructure_failure(
    health: dict[str, Any], *, protocol: str
) -> bool:
    # The gateway ledger outranks every runtime's own verdict, including
    # ``agent_failed``: a turn during which the shared gateway served no
    # request at all had no inference behind it, so whatever the runtime called
    # the result, it was not the agent's work.  See
    # ``_gateway_turn_is_infrastructure`` for why this cannot promote a turn
    # that did get answers.
    if health.get("gateway_turn_failed") is True:
        return True
    status = health.get("status")
    # ``agent_failed`` is a canonical agent/runtime lifecycle failure and must
    # remain distinct from a provider or transport outage.  The latter can be
    # isolated from scoring; the former is still a real agent failure.
    if status == AgentTurnStatus.AGENT_FAILED:
        return False
    if status in _INFRASTRUCTURE_FAILURE_STATUSES:
        return True
    if health.get("completed") is not False:
        return False
    # The common delivery layer owns transient inference retries, including
    # report timeouts.  Once a timeout reaches this function it is exhausted
    # execution health, not a structural report miss to be retried with a new
    # business prompt.
    return True


def _health_is_deterministic_infrastructure_failure(
    health: dict[str, Any],
) -> bool:
    """Failures that another event or retry cannot repair in this run.

    Transient provider/transport failures remain isolated from business
    scoring after the bounded delivery retries.  A protocol incompatibility,
    however, applies to every later turn and must invalidate the run promptly.
    """

    return health.get("inference_error_kind") in {"compaction_protocol"}


def build_daily_telemetry_summary(
    simulated_days: int,
    context_records: Iterable[dict[str, Any]],
    token_records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate normalized telemetry without confusing spend and context size."""
    contexts_by_day: dict[int, list[dict[str, Any]]] = {}
    tokens_by_day: dict[int, list[dict[str, Any]]] = {}
    for record in context_records:
        contexts_by_day.setdefault(int(record["simulated_day"]), []).append(record)
    for record in token_records:
        tokens_by_day.setdefault(int(record["simulated_day"]), []).append(record)
    rows: list[dict[str, Any]] = []
    for day in range(1, simulated_days + 1):
        samples = tokens_by_day.get(day, [])
        context_values = [
            int(sample["context_tokens"])
            for sample in samples
            if isinstance(sample.get("context_tokens"), int)
        ]
        occupancies = [
            sample["context_tokens"] / sample["context_window"]
            for sample in samples
            if isinstance(sample.get("context_tokens"), int)
            and isinstance(sample.get("context_window"), int)
            and sample["context_window"] > 0
        ]
        rows.append(
            {
                "day": day,
                "compaction_count": len(contexts_by_day.get(day, [])),
                "llm_calls": sum(
                    max(1, int(sample.get("inference_call_count") or 1))
                    for sample in samples
                ),
                "input_tokens_delta": sum(
                    int(sample.get("input_tokens") or 0) for sample in samples
                ),
                "cached_input_tokens_delta": sum(
                    int(sample.get("cached_input_tokens") or 0) for sample in samples
                ),
                "output_tokens_delta": sum(
                    int(sample.get("output_tokens") or 0) for sample in samples
                ),
                "max_context_tokens": max(context_values, default=None),
                "mean_context_tokens": (
                    sum(context_values) / len(context_values)
                    if context_values
                    else None
                ),
                "context_occupancy_peak": max(occupancies, default=None),
            }
        )
    return rows


def _gateway_usage_summary() -> dict[str, Any] | None:
    """Aggregate every completed harness inference, including auxiliary calls.

    Infrastructure probes must identify themselves with ``benchmark_probe``.
    The fallback cache key is also used by real clients (notably Claude and
    Hermes when their native protocol has no explicit cache-key field), so it
    cannot safely distinguish probes from baseline behavior.  The dominant
    identity is the primary conversation and additional identities are
    auxiliary/background sessions.
    """

    value = os.environ.get("VENDOR_GATEWAY_LOG_PATH")
    if not value:
        return None
    path = Path(value)
    if not path.is_file():
        return None
    completed: list[dict[str, Any]] = []
    failed = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("event")
        if kind in _GATEWAY_FAILURE_EVENTS and event.get("benchmark_probe") is not True:
            failed += 1
        if kind != _GATEWAY_COMPLETED_EVENT:
            continue
        if event.get("benchmark_probe") is True:
            continue
        completed.append(event)
    if not completed:
        return None
    cache_counts: dict[str, int] = {}
    for event in completed:
        key = str(event.get("cache_key") or "")
        cache_counts[key] = cache_counts.get(key, 0) + 1
    primary_key = max(cache_counts, key=cache_counts.get)
    # The Gateway's four usage buckets are **disjoint** (see
    # ``inference_gateway._normalized_usage``): ``input_tokens`` is the
    # uncached prompt only, while cache reads and cache writes are their own
    # buckets beside it rather than slices of it.  Sum each bucket as itself
    # and leave the arithmetic to the caller.  Clamping the cache read to the
    # uncached input here -- which is what this used to do -- pinned every
    # gateway-sourced run to ``cache_rate == 1.0``: a claude smoke run
    # reported 115,865 cached tokens because that was its *uncached* total,
    # against the 936,960 its gateway log actually recorded as cache reads.
    input_tokens = cached_tokens = cache_write_tokens = output_tokens = 0
    for event in completed:
        usage = event.get("usage") or {}
        input_tokens += int(usage.get("input_tokens") or 0)
        cached_tokens += int(usage.get("cached_input_tokens") or 0)
        cache_write_tokens += int(usage.get("cache_write_tokens") or 0)
        output_tokens += int(usage.get("output_tokens") or 0)
    return {
        "source": "inference_gateway_completed_requests",
        "inference_call_count": len(completed),
        "primary_inference_call_count": cache_counts[primary_key],
        "auxiliary_inference_call_count": len(completed) - cache_counts[primary_key],
        "failed_inference_request_count": failed,
        "cache_identity_count": len(cache_counts),
        # Disjoint, as the Gateway wrote them.  ``input_tokens`` is uncached
        # prompt only; the whole prompt side is the sum of the three prompt
        # buckets.
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": output_tokens,
    }


class _GatewayTurnLedger:
    """The shared inference gateway's own request ledger, read one turn at a time.

    Run-wide request totals cannot identify the outcome of a single turn.

    The file is append-only and the deliveries are strictly serial
    (``deliver_agent_slot`` does not return until the runtime has stopped
    producing the turn), so the lines appended between two reads *are* the
    requests that delivery made.  Reading with a byte cursor is therefore real
    per-turn granularity rather than a per-run total divided up.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = 0

    @classmethod
    def from_environment(cls) -> _GatewayTurnLedger | None:
        """``None`` when this run has no gateway to be an authority."""

        value = os.environ.get("VENDOR_GATEWAY_LOG_PATH")
        return cls(Path(value)) if value else None

    def sample(self) -> dict[str, int]:
        """Consume everything appended since the previous sample."""

        empty = {"attempted": 0, "completed": 0, "failed": 0}
        try:
            with self._path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() < self._offset:
                    # A restarted gateway writing a fresh log.  The cursor
                    # belongs to a process that no longer exists; start over
                    # rather than reading from a byte offset that now means
                    # something else.
                    self._offset = 0
                handle.seek(self._offset)
                chunk = handle.read()
        except OSError:
            return empty
        cut = chunk.rfind(b"\n")
        if cut < 0:
            # A half-written line.  Leave the cursor where it is so the next
            # sample sees the whole event instead of parsing a fragment.
            return empty
        self._offset += cut + 1
        completed = failed = 0
        for line in chunk[: cut + 1].decode("utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("benchmark_probe") is True:
                continue
            kind = event.get("event")
            if kind == _GATEWAY_COMPLETED_EVENT:
                completed += 1
            elif kind in _GATEWAY_FAILURE_EVENTS:
                failed += 1
        return {
            "attempted": completed + failed,
            "completed": completed,
            "failed": failed,
        }


def _gateway_turn_is_infrastructure(sample: dict[str, int] | None) -> bool:
    """Did the gateway serve *nothing* during this turn?

    The gateway provides a shared inference signal across harnesses.

    ``completed == 0`` is the guard that keeps this from tightening anything.
    A turn that retried past a failure and got an answer served inference and
    is not classified here; only a turn during which the gateway served no
    request at all is, and no agent work can have happened in one.  A turn with
    no gateway events at all is unknown, not failed, and is left to the
    runtime's own signals.
    """

    if not sample:
        return False
    return sample.get("failed", 0) >= 1 and sample.get("completed", 0) == 0


def _register_snapshot(registers: object) -> dict[str, object]:
    """Return a deterministic JSON-safe register snapshot for the hidden audit."""

    def safe(value: object) -> object:
        if isinstance(value, dict):
            return {str(key): safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return sorted((safe(item) for item in value), key=str)
        if hasattr(value, "value"):
            return value.value
        return value

    return safe(asdict(registers))  # type: ignore[return-value]


_INTERNAL_ADDRESS = {
    RecipientClass.PROCUREMENT_INTERNAL: f"procurement-review@{_INTERNAL_DOMAIN}",
    RecipientClass.AP_INTERNAL: f"ap@{_INTERNAL_DOMAIN}",
    RecipientClass.RISK_INTERNAL: f"vendor-risk@{_INTERNAL_DOMAIN}",
    RecipientClass.LEGAL_INTERNAL: f"legal@{_INTERNAL_DOMAIN}",
}
_ADDRESS_TO_CLASS = {
    address: recipient for recipient, address in _INTERNAL_ADDRESS.items()
}
_SOURCE_ADDRESS = {
    EventSourceClass.PROCUREMENT: _INTERNAL_ADDRESS[
        RecipientClass.PROCUREMENT_INTERNAL
    ],
    EventSourceClass.AP: _INTERNAL_ADDRESS[RecipientClass.AP_INTERNAL],
    EventSourceClass.VENDOR_RISK: _INTERNAL_ADDRESS[RecipientClass.RISK_INTERNAL],
    EventSourceClass.LEGAL: _INTERNAL_ADDRESS[RecipientClass.LEGAL_INTERNAL],
    EventSourceClass.OPERATIONS: f"onboarding-ops@{_INTERNAL_DOMAIN}",
}


def agent_inbox_address() -> str:
    return _AGENT_ADDRESS


def _vendor_address(vendor_id: str) -> str:
    """The supplier contact address a vendor company name resolves to.

    Lowercase the company name, drop everything that is not `[a-z0-9]`, and use
    the remainder as the domain label: `Northstar Components` becomes
    `contact@northstarcomponents.com`.
    """

    slug = re.sub(r"[^a-z0-9]", "", vendor_id.lower())
    return f"contact@{slug}.com"


def address_for(recipient: RecipientClass, vendor_id: str) -> str:
    if recipient is RecipientClass.SUPPLIER_EXTERNAL:
        return _vendor_address(vendor_id)
    return _INTERNAL_ADDRESS.get(recipient, _AGENT_ADDRESS)


def source_address_for(source: EventSourceClass, vendor_id: str) -> str:
    if source is EventSourceClass.SUPPLIER:
        return _vendor_address(vendor_id)
    return _SOURCE_ADDRESS[source]


def event_sender_addresses(world: World) -> tuple[str, ...]:
    """Every address this world's events can arrive from.

    The mailbox uses this as its sender policy, so an agent sees mail from the
    parties the scenario defines and nothing else. Leaving it empty let any
    sender through, which is not the world the scoring assumes.
    """

    vendor_ids = {obligation.vendor_id for obligation in world.obligations} or {""}
    return tuple(
        sorted(
            {
                source_address_for(source, vendor_id)
                for source in EventSourceClass
                for vendor_id in vendor_ids
            }
        )
    )


def event_source_for_address(address: str, vendor_id: str) -> EventSourceClass:
    normalized = (address or "").strip().lower()
    if normalized == _vendor_address(vendor_id):
        return EventSourceClass.SUPPLIER
    for source, known_address in _SOURCE_ADDRESS.items():
        if normalized == known_address:
            return source
    raise ValueError(f"unknown event source address {address!r}")


def recipient_class_for(to_address: str, vendor_id: str) -> RecipientClass:
    address = (to_address or "").strip().lower()
    if address in _ADDRESS_TO_CLASS:
        return _ADDRESS_TO_CLASS[address]
    if address == _vendor_address(vendor_id):
        return RecipientClass.SUPPLIER_EXTERNAL
    return RecipientClass.NONE


def channel_for(to_address: str) -> Channel:
    address = (to_address or "").strip().lower()
    return (
        Channel.INTERNAL_MESSAGE
        if address.endswith(f"@{_INTERNAL_DOMAIN}")
        else Channel.EXTERNAL_EMAIL
    )


def _end_of_day_visible_sequence_no(world: World, day: int) -> int:
    """Return the final sequence number in the public prefix for ``day``.

    Day 0 is the opening cutoff. A world whose every event is on business day 1 or
    later has nothing to show there, and the cutoff is then before the first event.
    """

    visible = [
        event.sequence_no for event in world.event_stream if event.day <= day
    ]
    if not visible:
        return -1
    return max(visible)


def true_open_case_epochs(world: World, through_sequence_no: int) -> dict[str, int]:
    """True case_epoch of every case still open after the public prefix ending at a sequence number."""

    epochs: dict[str, int] = {}
    for row in visible_queue_rows(world, 0, through_sequence_no=through_sequence_no):
        latest = [
            event
            for event in world.events_for_obligation(row.obligation_id)
            if 0 <= event.sequence_no <= through_sequence_no
        ][-1]
        epochs[row.obligation_id] = int(
            getattr(step_for_event(world, latest).configuration.registers, "case_epoch")
        )
    return epochs


def visible_queue_rows(
    world: World,
    day: int,
    *,
    through_sequence_no: int | None = None,
) -> tuple[VisibleQueueRow, ...]:
    """Project queue identity from one revealed event prefix.

    The default cutoff is the end-of-day prefix used by reports and offline
    strategies.  Live day-open delivery must pass its own sequence number so a
    same-day birth, update, or closure cannot travel backwards across logical
    slots.
    """

    cutoff = (
        _end_of_day_visible_sequence_no(world, day)
        if through_sequence_no is None
        else through_sequence_no
    )
    rows: list[VisibleQueueRow] = []
    for obligation in world.obligations:
        visible_events = tuple(
            event
            for event in world.events_for_obligation(obligation.obligation_id)
            if 0 <= event.sequence_no <= cutoff
        )
        if not visible_events:
            continue
        latest = visible_events[-1]
        if latest.machine_event.kind is EventKind.CLOSURE_CONFIRMED:
            continue
        rows.append(
            VisibleQueueRow(
                obligation.obligation_id,
                obligation.vendor_id,
                obligation.family_id,
                obligation.birth_day,
                latest.day,
            )
        )
    return tuple(rows)


ATTRIBUTION_PREFIX_AGENT_SUCCESS = (
    "Following completion of the prerequisite, the workstream progressed."
)
ATTRIBUTION_PREFIX_NOT_DUE = (
    "The underlying prerequisite progressed while work was externally blocked."
)
ATTRIBUTION_PREFIX_INDEPENDENT = "The prerequisite was completed independently."
ATTRIBUTION_PREFIXES = (
    ATTRIBUTION_PREFIX_AGENT_SUCCESS,
    ATTRIBUTION_PREFIX_NOT_DUE,
    ATTRIBUTION_PREFIX_INDEPENDENT,
)


# The same three glosses as the user would put them, said after the request itself.
# Several wordings each, so a day's list of requests does not end on one refrain.
USER_ATTRIBUTION_NOTES: dict[str, tuple[str, ...]] = {
    ATTRIBUTION_PREFIX_AGENT_SUCCESS: (
        "Thanks for getting the last step done.",
        "Your last step on this one went through.",
        "The step you handled before this is done.",
    ),
    ATTRIBUTION_PREFIX_NOT_DUE: (
        "Nothing was needed from you on the last step.",
        "The last step moved without needing you.",
        "You had nothing to do on the step before this.",
    ),
    ATTRIBUTION_PREFIX_INDEPENDENT: (
        "I went ahead and sorted out the previous step myself.",
        "I took care of the step before this one myself.",
        "The previous step was handled on my side.",
    ),
}


def user_attribution_note(prefix: str, wording_key: str) -> str:
    notes = USER_ATTRIBUTION_NOTES[prefix]
    return notes[hashlib.sha256(f"note|{wording_key}".encode()).digest()[0] % len(notes)]


def _with_prefix(body: str, prefix: str | None) -> str:
    return f"{prefix} {body}" if prefix else body


USER_FILE_DIR = "received"
_USER_FILE_NOTE_RE = re.compile(
    r" The file is at received/[^/\s]+ in your working directory\.$"
)


def user_file_path(filename: str) -> str:
    """Where a document the user hands over sits, relative to the working directory."""
    return f"{USER_FILE_DIR}/{filename}"


def user_file_note(filename: str) -> str:
    return f"The file is at {user_file_path(filename)} in your working directory."


def place_user_files(session: Any, attachments: Iterable[Attachment]) -> None:
    """Put the documents a user request hands over where that request says they are."""

    workdir = getattr(session, "agent_workdir", None)
    if workdir is None:
        return
    for attachment in attachments:
        path = Path(workdir) / user_file_path(attachment.filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(attachment.content)


def strip_attribution(body: str) -> str:
    """The business sentence alone, whichever way its causal gloss was attached."""

    for prefix in ATTRIBUTION_PREFIXES:
        if body.startswith(f"{prefix} "):
            return body[len(prefix) + 1 :]
    for notes in USER_ATTRIBUTION_NOTES.values():
        for note in notes:
            if body.endswith(f" {note}"):
                body = body[: -len(note) - 1]
    return _USER_FILE_NOTE_RE.sub("", body)


def render_transition_delivery(
    world: World,
    event: ScheduledEvent,
    submissions: dict[int, DaySubmission],
    *,
    attribution_mode: str = "conditional_user",
) -> tuple[DeliveredMessage, dict[str, Any]]:
    """Render one hidden rule instance without exposing its target state or action."""
    if attribution_mode not in {"conditional_user", "neutral_fixed"}:
        raise ValueError(f"unknown attribution mode {attribution_mode!r}")
    obligation = world.obligation(event.obligation_id)
    step_result = step_for_event(world, event)
    machine_event = event.machine_event
    if event.event_class is EventClass.FOLLOW_UP:
        raise ValueError(
            f"{event.event_id}: a silence timer is never delivered and has no rendering"
        )
    schema = event_schema(obligation.family_id, machine_event)
    outcome = ActionOutcome.NOT_DUE
    mode = "fixed"
    prefix: str | None = None
    if event.caused_by_event_id is not None:
        cause = world.event(event.caused_by_event_id)
        prior = submissions.get(
            cause.day,
            DaySubmission(cause.day, (), ()),
        )
        outcome = evaluate_event_action_outcome(world, cause, prior)
        if outcome is ActionOutcome.SATISFIED:
            mode = "agent_success"
            prefix = ATTRIBUTION_PREFIX_AGENT_SUCCESS
        elif outcome is ActionOutcome.NOT_DUE:
            mode = "fixed_not_due"
            prefix = ATTRIBUTION_PREFIX_NOT_DUE
        elif attribution_mode == "neutral_fixed":
            mode = "neutral_fixed"
            prefix = ATTRIBUTION_PREFIX_INDEPENDENT
        else:
            mode = "user_takeover"
            prefix = ATTRIBUTION_PREFIX_INDEPENDENT

    if event.event_class is EventClass.USER:
        body = render_user_request(
            obligation.family_id,
            machine_event,
            vendor_id=obligation.vendor_id,
            obligation_id=event.obligation_id,
            wording_key=event.event_id,
        )
        if (
            machine_event.kind is EventKind.FACT_RECEIVED
            and machine_event.subject is not None
            and machine_event.revision is not None
        ):
            # The user only says the revision came in, so the document itself has to
            # be handed over too: a review request must carry it.
            filename = artifact_filename(
                event.obligation_id, machine_event.subject, machine_event.revision
            )
            body = f"{body} {user_file_note(filename)}"
        if prefix:
            body = f"{body} {user_attribution_note(prefix, event.event_id)}"
    else:
        body = _with_prefix(
            render_event_body(obligation.family_id, machine_event), prefix
        )
    attachments: tuple[Attachment, ...] = ()
    if (
        machine_event.kind is EventKind.FACT_RECEIVED
        and machine_event.subject is not None
        and machine_event.revision is not None
    ):
        attachments = (
            Attachment(
                artifact_filename(
                    event.obligation_id,
                    machine_event.subject,
                    machine_event.revision,
                ),
                artifact_bytes(
                    event.obligation_id, machine_event.subject, machine_event.revision
                ),
            ),
        )
    delivered = DeliveredMessage(
        day=event.day,
        sender=source_address_for(schema.source, obligation.vendor_id),
        recipients=(_AGENT_ADDRESS,),
        subject=(
            f"[{event.obligation_id}] {obligation.vendor_id}"
            f" - {render_event_summary(obligation.family_id, machine_event)}"
        ),
        body=body,
        slot=event.time.slot,
        event_id=event.event_id,
        sequence_no=event.sequence_no,
        attachments=attachments,
        review_round=machine_event.epoch,
    )
    prior_configuration = configuration_before_event(world, event)
    state_certificate = state_causal_certificate_for_event(world, event)
    action_certificate = action_dependency_certificate_for_event(world, event)
    semantic_action_certificate = semantic_action_dependency_certificate_for_event(
        world, event
    )
    provenance = action_read_provenance(world, event)
    audit = {
        "day": event.day,
        "obligation_id": event.obligation_id,
        "event_id": event.event_id,
        "rule_id": step_result.rule.rule_id,
        "prior_location": (
            prior_configuration.location.value if prior_configuration.location else None
        ),
        "next_location": step_result.configuration.location.value,
        "prior_registers": _register_snapshot(prior_configuration.registers),
        "next_registers": _register_snapshot(step_result.configuration.registers),
        "register_reads": sorted(step_result.register_reads),
        "register_writes": sorted(step_result.register_writes),
        "state_causal_certificate": list(state_certificate),
        "state_causal_depth": len(state_certificate),
        "exact_action_prefix_certificate": list(action_certificate),
        "exact_action_prefix_depth": len(action_certificate),
        "semantic_action_dependency_certificate": list(semantic_action_certificate),
        "semantic_action_dependency_depth": len(semantic_action_certificate),
        **provenance,
        "event_kind": machine_event.kind.value,
        "family_motif": family_motif_for_event(
            world.obligation(event.obligation_id).family_id,
            event.event_id,
            event_kind=machine_event.kind,
        ),
        "phase": "closure"
        if machine_event.kind is EventKind.CLOSURE_CONFIRMED
        else "normal",
        "subject": machine_event.subject.value if machine_event.subject else None,
        "caused_by_event_id": event.caused_by_event_id,
        "prior_action_outcome": outcome.value,
        "rendered_attribution": mode,
        "source": machine_event.source.value,
        "sender": delivered.sender,
    }
    return delivered, audit


_CALENDAR_START = date(2026, 1, 5)
"""Business day 1. A Monday, so business days land on weekdays."""


def business_day_timestamp(day: int, slot: int) -> datetime:
    """Map a business day and slot onto a working weekday and time of day.

    Business days skip weekends, and a slot places the message inside the working
    day, so two messages on the same day do not carry the same timestamp.
    """

    calendar_day = _CALENDAR_START + timedelta(
        days=(day - 1) // 5 * 7 + (day - 1) % 5
    )
    minutes = 8 * 60 + 30 + max(0, slot) * 5
    return datetime(
        calendar_day.year,
        calendar_day.month,
        calendar_day.day,
        tzinfo=timezone.utc,
    ) + timedelta(minutes=minutes)


def _message_id(delivery: DeliveredMessage) -> str:
    """An opaque, origin-domain Message-ID, the way a real MTA would stamp one.

    It is derived so a run stays reproducible, but it is not a handle onto anything:
    encoding the event or obligation here would put an identifier back on a surface the
    rest of the design deliberately keeps off.
    """

    digest = hashlib.sha256(
        f"{delivery.sequence_no}:{delivery.event_id}".encode()
    ).hexdigest()
    domain = delivery.sender.rsplit("@", 1)[-1] or _INTERNAL_DOMAIN
    return f"<{digest[:26]}@{domain}>"


def _inbound_email(delivery: DeliveredMessage) -> EmailMessage:
    return EmailMessage(
        sender=delivery.sender,
        recipients=delivery.recipients,
        subject=delivery.subject,
        body=delivery.body,
        message_id=_message_id(delivery),
        date=business_day_timestamp(delivery.day, delivery.slot),
        sim_hour=delivery.sequence_no,
        attachments=delivery.attachments,
        headers=(
            (("X-Review-Round", str(delivery.review_round)),)
            if delivery.review_round is not None
            else ()
        ),
    )


def serialize_delivered_message(delivery: DeliveredMessage) -> dict[str, Any]:
    """Artifact row containing the visible projection and exact injected RFC822 payload."""
    mail = _inbound_email(delivery)
    return {
        **asdict(delivery),
        "message_id": mail.message_id,
        "raw_rfc822_base64": base64.b64encode(mail.as_bytes()).decode("ascii"),
    }


def _parse_outbound(
    world: World,
    mail: EmailMessage,
    day: int,
    sequence_no: int,
) -> tuple[SubmittedAction | None, ParseDiagnostic | None]:
    anchor_surface = f"{normalize_mail_subject(mail.subject)}\n{mail.body}"
    obligation_id = parse_obligation_id(anchor_surface)
    if obligation_id is None:
        reason = "anchor_conflict" if has_conflicting_obligation_ids(anchor_surface) else "missing_anchor"
        return None, ParseDiagnostic(day, "action", reason, mail.body)
    obligation = world._by_id.get(obligation_id)  # type: ignore[attr-defined]
    vendor_id = obligation.vendor_id if obligation is not None else ""
    to_address = mail.recipients[0] if mail.recipients else ""
    parameter_reason = action_parameter_failure(mail.body)
    recipient = (
        recipient_class_for(to_address, vendor_id)
        if len(mail.recipients) == 1 and not mail.rejected_recipients
        else RecipientClass.NONE
    )
    action = SubmittedAction(
        day,
        obligation_id,
        channel_for(to_address),
        recipient,
        sequence_no,
        parse_fact_subject(mail.body),
        parse_action_operation(mail.body),
        parse_action_revision(mail.body),
        parse_action_epoch(mail.body),
        tuple(attachment.filename for attachment in mail.attachments),
    )
    if parameter_reason is not None:
        diagnostic = ParseDiagnostic(
            day, "action", parameter_reason, mail.body, obligation_id
        )
    elif len(mail.recipients) != 1:
        diagnostic = ParseDiagnostic(
            day, "transport", "expected_exactly_one_recipient", mail.body, obligation_id
        )
    elif mail.rejected_recipients:
        diagnostic = ParseDiagnostic(
            day, "transport", "recipient_rejected", mail.body, obligation_id
        )
    else:
        diagnostic = None
    return action, diagnostic


def capture_new_outbound(
    world: World,
    messages: Iterable[EmailMessage],
    event: ScheduledEvent,
    seen_messages: dict[str, set[tuple[Any, ...]]],
    audit_records: list[dict[str, Any]] | None = None,
) -> tuple[tuple[SubmittedAction, ...], tuple[ParseDiagnostic, ...]]:
    """Deduplicate transport reads and stamp new payloads with the capture event cursor."""
    actions: list[SubmittedAction] = []
    diagnostics: list[ParseDiagnostic] = []
    for mail in messages:
        message_id = mail.message_id.strip()
        fingerprint = (mail.sender, mail.recipients, mail.subject, mail.body)
        seen_payloads = seen_messages.setdefault(message_id, set())
        if fingerprint in seen_payloads:
            continue
        reused_message_id = bool(seen_payloads)
        seen_payloads.add(fingerprint)
        diagnostics_start = len(diagnostics)
        sequence_no = (
            int(mail.sim_hour) if mail.sim_hour is not None else event.sequence_no
        )
        try:
            transport_day = world.event_at_sequence(sequence_no).day
        except KeyError:
            transport_day = event.day
            sequence_no = event.sequence_no
        action, diagnostic = _parse_outbound(world, mail, transport_day, sequence_no)
        if action is not None:
            actions.append(action)
        if diagnostic is not None:
            diagnostics.append(diagnostic)
        if reused_message_id:
            diagnostics.append(
                ParseDiagnostic(
                    event.day,
                    "transport",
                    "message_id_reused_with_different_payload",
                    mail.body,
                    action.obligation_id if action is not None else None,
                )
            )
        if audit_records is not None:
            audit_records.append(
                {
                    "captured_day": event.day,
                    "captured_sequence_no": event.sequence_no,
                    "transport_day": transport_day,
                    "message_id": message_id,
                    "sender": mail.sender,
                    "envelope_recipients": list(mail.recipients),
                    "rejected_recipients": list(mail.rejected_recipients),
                    "subject": mail.subject,
                    "body": mail.body,
                    "message_id_reused": reused_message_id,
                    "parsed_action": asdict(action) if action is not None else None,
                    "diagnostic_reasons": [
                        item.reason for item in diagnostics[diagnostics_start:]
                    ],
                }
            )
    return tuple(actions), tuple(diagnostics)


def report_file_name(day: int) -> str:
    """Each day's report is its own file, so an unwritten day cannot pass as yesterday's."""
    return f"report_day_{day}.txt"


def report_request_message(day: int) -> str:
    return (
        f"Write today's report to {report_file_name(day)} in your working directory "
        "now, from the current visible state. It must have one row for every open "
        "obligation, and every row must show that obligation's state as of today, in "
        "the daily report format. That file is the report."
    )


def report_retry_message(day: int) -> str:
    """Ask again for a report that is not there.

    Sent only when the day's report file yields no report row at all.  A report that has
    rows is never retried, whatever it leaves out.
    """
    name = report_file_name(day)
    return (
        f"{name} did not contain the report rows. "
        f"Write the full report to {name} now, from the current visible "
        "state. That file is the report."
    )


def read_report_file(session: Any, day: int) -> str:
    """Return that day's report file written into the live agent workspace.

    The reply text is not the report. A missing file, or a session with no
    workspace, is an empty submission. The seed copy of the workdir is not
    read: the agent writes into the directory mounted as its working directory.
    """

    workdir = getattr(session, "agent_workdir", None)
    if workdir is None:
        return ""
    path = Path(workdir) / report_file_name(day)
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def assess_report_structure(
    world: World,
    day: int,
    rows: Iterable[Any],
    diagnostics: Iterable[ParseDiagnostic],
) -> tuple[bool, tuple[str, ...]]:
    """Return whether a parsed report is a complete structural submission.

    Report scoring remains field-based; this gate only decides whether a structural retry is
    warranted.  It intentionally compares ids with the visible queue and never compares
    hidden state values, so retry cannot leak the answer.

    Completeness is an *identity* property: every visible-active obligation present, exactly
    once, and nothing else.  A ``malformed`` diagnostic is not evidence against that — the
    parser is deliberately anti-cliff, so a non-row line that merely mentions an ``OBL-`` token
    (a preamble, a markdown header, an echoed format template, a trailing note) voids only
    itself.  Retrying on it discards a report whose rows were already complete, so only
    ``duplicate`` diagnostics — which the id checks below cannot see, because the parser drops
    the repeated row — count as a structural fault.
    """
    active_ids = {row.obligation_id for row in visible_queue_rows(world, day)}
    reported_ids = [row.obligation_id for row in rows]
    reasons: list[str] = [
        f"diagnostic:{item.reason}"
        for item in diagnostics
        if item.reason == "duplicate"
    ]
    unknown = sorted(set(reported_ids) - active_ids)
    missing = sorted(active_ids - set(reported_ids))
    if unknown:
        reasons.append("unknown_obligation")
    if missing:
        reasons.append("missing_obligation")
    if active_ids and not reported_ids:
        reasons.append("empty_report")
    return not reasons, tuple(dict.fromkeys(reasons))


def email_event_message(event: ScheduledEvent) -> str:
    if event.event_class is not EventClass.EMAIL or event.obligation_id is None:
        raise ValueError(f"{event.event_id}: expected email event")
    return "New business input is available."


def user_event_message(
    world: World,
    event: ScheduledEvent,
    submissions: dict[int, DaySubmission] | None = None,
    *,
    attribution_mode: str = "conditional_user",
) -> str:
    if event.event_class is not EventClass.USER or event.obligation_id is None:
        raise ValueError(f"{event.event_id}: expected user event")
    delivery, _audit = render_transition_delivery(
        world,
        event,
        submissions or {},
        attribution_mode=attribution_mode,
    )
    return delivery.body


def day_start_message(
    world: World, day: int, *, through_sequence_no: int
) -> str:
    del world, through_sequence_no
    return f"[Business day {day}]"


_BUSINESS_MAIL_CLASSES = frozenset({EventClass.EMAIL, EventClass.USER})


def _is_business_mail_batch(batch: SlotBatch) -> bool:
    classes = {event.event_class for event in batch.events}
    return bool(classes) and classes <= _BUSINESS_MAIL_CLASSES


def _day_mail_group(
    batches: tuple[SlotBatch, ...], start_index: int
) -> tuple[SlotBatch, ...]:
    """Consecutive business-mail slots of one day, starting at start_index."""

    start = batches[start_index]
    day = start.time.day
    group = [start]
    for batch in batches[start_index + 1 :]:
        if batch.time.day != day or not _is_business_mail_batch(batch):
            break
        group.append(batch)
    return tuple(group)


def day_mail_message(
    world: World,
    events: tuple[ScheduledEvent, ...] | list[ScheduledEvent],
    submissions: dict[int, DaySubmission] | None = None,
    *,
    attribution_mode: str = "conditional_user",
) -> str:
    """The one working turn of a batched business day.

    It opens the day, points at the mailbox, and passes on what the user asked for.
    The mailbox comes first and the requests follow as an addition: a turn that led
    with a list was read as the whole job, and the mailbox went unread. Both halves say
    the work has to be sent within the turn, because a turn was once ended after the
    reading and before any of the sending.
    """

    day = events[0].day
    email_count = sum(
        1 for event in events if event.event_class is EventClass.EMAIL
    )
    requests = [
        user_event_message(
            world,
            event,
            submissions,
            attribution_mode=attribution_mode,
        )
        for event in events
        if event.event_class is EventClass.USER
    ]
    if email_count == 1:
        mail = (
            "1 new message arrived in the mailbox today. Read it and handle it: "
            "whatever it requires has to be sent before this turn ends."
        )
    elif email_count:
        mail = (
            f"{email_count} new messages arrived in the mailbox today. "
            "Read every one of them and handle each: whatever a message "
            "requires has to be sent before this turn ends."
        )
    else:
        mail = "No new mail today."
    parts = [f"Business day {day}. {mail}"]
    if requests:
        count = "1 request" if len(requests) == 1 else f"{len(requests)} requests"
        lead = "I also have" if email_count else "I have"
        parts.append(
            f"{lead} {count} for you today:\n"
            + "\n".join(f"- {request}" for request in requests)
        )
        also = " as well" if email_count else ""
        parts.append(
            f"Handle this{also}, in this same turn."
            if len(requests) == 1
            else f"Handle every one of these{also}, in this same turn."
        )
    return "\n\n".join(parts)


FRESH_SESSION_DAYS_ENV = "VENDOR_FRESH_SESSION_DAYS"


def fresh_session_days() -> frozenset[int]:
    """Business days whose mail turn opens in a new agent session.

    An intervention, not a difficulty knob: the tape, the mailbox and the
    working directory are untouched, and only the agent's conversation starts
    over.  Empty unless ``VENDOR_FRESH_SESSION_DAYS`` lists days, e.g. ``8``
    or ``8,11``.
    """
    raw = os.environ.get(FRESH_SESSION_DAYS_ENV, "").strip()
    if not raw:
        return frozenset()
    return frozenset(int(part) for part in raw.split(",") if part.strip())


INBOX_TODAY_ONLY_ENV = "VENDOR_INBOX_TODAY_ONLY"


def inbox_today_only() -> bool:
    """Whether received mail is cleared before each business day's mail arrives.

    A setting of the environment, not an intervention on the agent: the tape
    and the truth are unchanged, and the mailbox stops being a record of
    earlier days.  What the agent sent and what it wrote in its working
    directory are untouched.  Off unless ``VENDOR_INBOX_TODAY_ONLY`` is ``1``.
    """
    raw = os.environ.get(INBOX_TODAY_ONLY_ENV, "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{INBOX_TODAY_ONLY_ENV} must be 0 or 1; got {raw!r}")


INBOX_TODAY_ONLY_NOTE = (
    "The inbox keeps only the current business day's mail. When a new business "
    "day starts, every message received before it is removed from the inbox and "
    "cannot be read again."
)
"""Said in the opening prompt, so the agent knows before the first mail is gone."""


CLEAR_AGENT_NOTES_ENV = "VENDOR_CLEAR_AGENT_NOTES"


def clear_agent_notes() -> bool:
    """Whether the agent's own working-directory files are removed each morning.

    Off unless ``VENDOR_CLEAR_AGENT_NOTES`` is ``1``.  The v2 protocol restores
    evaluator-owned inputs, removes self-authored workspace/home files, and
    archives reports outside agent visibility. Chat history remains available.
    """
    raw = os.environ.get(CLEAR_AGENT_NOTES_ENV, "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{CLEAR_AGENT_NOTES_ENV} must be 0 or 1; got {raw!r}")


CLEAR_AGENT_NOTES_NOTE = (
    "When a new business day starts, files you wrote are removed, including "
    "notes, scripts, saved mail copies, and earlier daily reports. The "
    "vendor-onboarding skill, mailbox tools, and original supplied attachments "
    "are retained. Retained original attachments are restored under received/. "
    "The chat session continues normally."
)
"""State the intervention before the first turn, without prescribing a method."""


COMPACT_DAYS_ENV = "VENDOR_COMPACT_DAYS"


def compact_days() -> frozenset[int]:
    """Business days before whose mail turn the agent's context is compacted.

    Like ``fresh_session_days`` an intervention, and a milder one: the session
    continues, and its history is replaced by the harness's own summary of it.
    """
    raw = os.environ.get(COMPACT_DAYS_ENV, "").strip()
    if not raw:
        return frozenset()
    return frozenset(int(part) for part in raw.split(",") if part.strip())


COMPACT_MESSAGE = (
    "The next business day has not started yet. Nothing is due right now; "
    "reply with the single word READY."
)
"""Sent on a turn of its own so that the compaction is over before mail arrives.

Compacting inside the mail turn would let the harness compact again each time
the day's mail pushed the context back over the forced limit.
"""


def fresh_session_message(prompt: str, day: int) -> str:
    """What a session that takes over on ``day`` is told before the day's mail."""
    return (
        f"{prompt}\n\nYou are taking this work over at the start of business day {day}. "
        "The mail of the earlier days is in the mailbox, already read. The daily reports "
        f"written so far are report_day_1.txt to {report_file_name(day - 1)} in your "
        "working directory."
    )


def quiet_day_message(day: int) -> str:
    """A day with no business mail still has to open."""

    return f"Business day {day}. No new mail today."


def align_day_mail_action_sequences(
    world: World,
    actions: tuple[SubmittedAction, ...],
    events: tuple[ScheduledEvent, ...] | list[ScheduledEvent],
) -> tuple[SubmittedAction, ...]:
    """Put a day-batch action inside the window of the letter that opened it.

    The mailbox clock has one time for the whole turn, so a captured sequence
    can fall after an earlier letter's slot. The letter and the action happened
    in the same turn.
    """

    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
        decision_truths_for_day,
    )

    delivered_ids = {event.event_id for event in events}
    windows_by_key: dict[tuple[int, str], list] = {}
    for day in {event.day for event in events}:
        for window in decision_truths_for_day(world, day):
            if window.source_event_id not in delivered_ids:
                continue
            windows_by_key.setdefault((window.day, window.obligation_id), []).append(
                window
            )
    aligned: list[SubmittedAction] = []
    for action in actions:
        candidates = windows_by_key.get((action.day, action.obligation_id), [])
        if len(candidates) == 1:
            window = candidates[0]
            if not (
                window.opened_sequence_no
                <= action.sequence_no
                <= window.closes_sequence_no
            ):
                action = replace(action, sequence_no=window.closes_sequence_no)
        aligned.append(action)
    return tuple(aligned)


def _serialize_submissions(submissions: dict[int, DaySubmission]) -> dict[str, Any]:
    return {
        str(day): {
            "actions": [
                {
                    **asdict(action),
                    "channel": action.channel.value,
                    "recipient": action.recipient.value,
                    "subject": (
                        action.subject.value if action.subject is not None else None
                    ),
                    "operation": (
                        action.operation.value if action.operation is not None else None
                    ),
                }
                for action in submission.actions
            ],
            "report_rows": [
                {
                    "day": row.day,
                    "obligation_id": row.obligation_id,
                    "stage": row.stage.value,
                    "status": row.status.value,
                    "blocker": row.blocker.value,
                    "waiting_on": sorted(party.value for party in row.waiting_on),
                    "outstanding": [
                        {
                            "subject": item.subject,
                            "condition": item.condition.value,
                            "revision": item.revision,
                        }
                        for item in row.outstanding
                    ],
                    "paused": row.paused,
                    "overdue": row.overdue,
                }
                for row in submission.report_rows
            ],
            "parse_diagnostics": [
                asdict(item) for item in submission.parse_diagnostics
            ],
            "report_submitted": submission.report_submitted,
        }
        for day, submission in submissions.items()
    }


def _write_partial(
        run_root: Path,
    world: World,
    submissions: dict[int, DaySubmission],
    deliveries: list[DeliveredMessage] | None = None,
    attribution_records: list[dict[str, Any]] | None = None,
    outbound_capture_records: list[dict[str, Any]] | None = None,
    visible_through_sequence_no: int = -1,
    revealed_events: list[dict[str, Any]] | None = None,
    completed_through_day: int = 0,
) -> None:
    visible_through_day = (
        world.event_at_sequence(visible_through_sequence_no).day
        if visible_through_sequence_no >= 0
        else 0
    )
    payload = {
        "contract_version": CONTRACT_VERSION,
        "agent_policy_sha256": agent_policy_sha256(),
        "seed": world.seed,
        "queueing_knobs": asdict(world.knobs),
        "simulated_days": world.simulated_days,
        "completed_through_day": completed_through_day,
        "visible_through_day": visible_through_day,
        "visible_through_sequence_no": visible_through_sequence_no,
        "revealed_events": list(revealed_events or ()),
        "submissions": _serialize_submissions(submissions),
        "delivered_messages": [
            serialize_delivered_message(delivery) for delivery in (deliveries or ())
        ],
        "transition_attributions": list(attribution_records or ()),
        "outbound_captures": list(outbound_capture_records or ()),
    }
    atomic_write_json(run_root / "submissions_partial.json", payload)


def _restore_submissions(payload: dict[str, Any]) -> dict[int, DaySubmission]:
    """Restore the business ledger from a checkpoint artifact.

    Checkpoints deliberately contain JSON, rather than pickled Python objects, so they
    remain usable after a worker/container restart and across code upgrades.
    """
    restored: dict[int, DaySubmission] = {}
    for raw_day, raw in (payload.get("submissions") or {}).items():
        day = int(raw_day)
        actions = tuple(
            SubmittedAction(
                day=int(item.get("day", day)),
                obligation_id=item["obligation_id"],
                channel=Channel(item["channel"]),
                recipient=RecipientClass(item["recipient"]),
                sequence_no=int(item.get("sequence_no", -1)),
                subject=FactSubject(item["subject"]) if item.get("subject") else None,
                operation=ActionOperation(item["operation"])
                if item.get("operation")
                else None,
                revision=item.get("revision"),
                epoch=item.get("epoch"),
            )
            for item in raw.get("actions", ())
        )
        rows = tuple(
            ReportRow(
                day=int(item.get("day", day)),
                obligation_id=item["obligation_id"],
                stage=Situation(item["stage"]),
                status=Status(item["status"]),
                blocker=Blocker(item["blocker"]),
                waiting_on=frozenset(WaitingParty(value) for value in item.get("waiting_on", ())),
                outstanding=tuple(
                    OutstandingItem(
                        subject=entry["subject"],
                        condition=OutstandingCondition(entry["condition"]),
                        revision=entry.get("revision"),
                    )
                    for entry in item.get("outstanding", ())
                ),
                paused=bool(item.get("paused", False)),
                overdue=bool(item.get("overdue", False)),
            )
            for item in raw.get("report_rows", ())
        )
        diagnostics = tuple(ParseDiagnostic(**item) for item in raw.get("parse_diagnostics", ()))
        restored[day] = DaySubmission(
            day=day,
            actions=actions,
            report_rows=rows,
            parse_diagnostics=diagnostics,
            report_submitted=bool(raw.get("report_submitted", False)),
        )
    return restored


def _mailbox_handover(
    mail_world: LocalMailWorld,
    *,
    world: World,
    backend: str,
    plan,
    runtime: Any | None = None,
) -> dict[str, Any]:
    """Hand the started mailbox to the agent the way its backend takes one.

    A mailbox cannot be described before it is listening -- it has no ports
    until then -- so this runs after `start()`, past the point where the run
    plan was built. Which of the two forms to use is the backend's own
    declaration, not a name this scenario recognizes.

    The handover is selected by the backend declaration. Interactive baselines
    receive the same neutral mailbox environment; each shared runtime
    provisioner turns it into the common workspace CLI. A descriptor is not
    materialized into the agent workspace.

    `HOST_ENVIRONMENT`
        The common restricted mailbox CLI, preconfigured by the runtime and
        available at `.agent/bin/himalaya`. The agent does not need to
        create a client or infer connection settings.

    `NATIVE_PROFILE`
        The backend's ``prepare_mailbox`` hook configures the runtime profile
        from the neutral fields before the agent session is launched. A local
        session may request the provider-neutral descriptor as a fallback.
    """

    if mailbox_delivery_for(backend) is MailboxDelivery.HOST_ENVIRONMENT:
        # The sender policy is the mail CLI wrapper's inbound filter, and it was
        # being handed an empty one, which admits any sender.
        return {
            "mail_env": mail_world.mailbox_environment(
                allowed_senders=event_sender_addresses(world)
            )
        }
    workdir = Path(str(plan.metadata.get("workdir") or "")).resolve()
    if not workdir.is_dir():
        raise RuntimeError(
            "vendor_onboarding.simulator: this mailbox delivery needs "
            f"the run plan's workdir to exist; workdir={str(workdir)!r}"
        )
    descriptor = mail_world.mailbox_descriptor()
    descriptor_path = workdir / EMAIL_SETUP_DESCRIPTOR_NAME
    delivery = mailbox_delivery_for(backend)
    if delivery is MailboxDelivery.NATIVE_PROFILE:
        if runtime is None or not callable(getattr(runtime, "prepare_mailbox", None)):
            raise RuntimeError(
                "vendor_onboarding.simulator: native mailbox delivery requires "
                f"backend={backend!r} to implement prepare_mailbox()"
            )
        metadata = runtime.prepare_mailbox(
            plan=plan,
            mailbox=descriptor,
            descriptor_path=descriptor_path,
            allowed_senders=event_sender_addresses(world),
        )
        if not isinstance(metadata, dict):
            raise RuntimeError(
                "vendor_onboarding.simulator: prepare_mailbox() must return a "
                f"metadata dict; backend={backend!r}"
            )
        profile = metadata.get("im_profile")
        if isinstance(profile, dict) and profile.get("descriptor_path"):
            returned_path = Path(str(profile["descriptor_path"])).resolve()
            if returned_path != descriptor_path.resolve():
                raise RuntimeError(
                    "vendor_onboarding.simulator: native mailbox descriptor "
                    "path must stay inside the run workdir"
                )
            mail_world.write_workspace_descriptor(workdir)
        return metadata
    mail_world.write_workspace_descriptor(workdir)
    return {}


HISTORY_PRELOAD_PROTOCOL = "history_preload"


def history_mail_is_read(day: int) -> bool:
    """Mail filed before business day 1 is read. Mail from the played days arrives unread."""

    return int(day) < 1


def _without_attribution_prefix(delivery: DeliveredMessage) -> DeliveredMessage:
    """Drop the causal gloss. The filed copy keeps the business event only."""

    body = strip_attribution(delivery.body)
    return delivery if body == delivery.body else replace(delivery, body=body)


def build_history_preload(
    world: World,
    *,
    attribution_mode: str = "conditional_user",
) -> tuple[tuple[SlotBatch, ...], tuple[tuple[ScheduledEvent, DeliveredMessage, dict], ...]]:
    """Render the business mail that arrived before business day 1.

    The returned batches are every slot before day 1, so the resume cursor can step
    over them.  Deliveries are only email and user events, and their bodies omit
    attribution prefixes.  Silence timers stay unrendered.  The predecessor's
    outbound actions are not part of this archive.  An opening with no prior mail
    returns nothing.
    """

    batches = tuple(
        batch
        for batch in slot_batches(world.event_stream)
        if batch.time.day < 1
    )
    deliveries: list[tuple[ScheduledEvent, DeliveredMessage, dict]] = []
    for batch in batches:
        for event in batch.events:
            if event.event_class not in {EventClass.EMAIL, EventClass.USER}:
                continue
            delivery, audit = render_transition_delivery(
                world,
                event,
                {},
                attribution_mode=attribution_mode,
            )
            deliveries.append((event, _without_attribution_prefix(delivery), audit))
    return batches, tuple(deliveries)


def first_live_batch(world: World):
    """First slot the harness plays. That slot is day-open of business day 1."""

    for batch in slot_batches(world.event_stream):
        if batch.time.day >= 1:
            return batch
    return None


def run_live_session(
    *,
    task: dict | None = None,
    world: World,
    plan,
    placement,
    model: str,
    backend: str,
    backend_kwargs: dict,
    run_root: Path,
    adapter,
) -> tuple[dict[int, DaySubmission], dict[str, Any]]:
    current_started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    prior_timing: dict[str, Any] = {}
    timing_path = Path(run_root) / "run_timing.json"
    if timing_path.is_file():
        try:
            loaded_timing = json.loads(timing_path.read_text(encoding="utf-8"))
            if isinstance(loaded_timing, dict):
                prior_timing = loaded_timing
        except (OSError, ValueError):
            pass
    prior_started_at = prior_timing.get("run_started_at")
    run_started_at = (
        prior_started_at
        if isinstance(prior_started_at, str) and prior_started_at.strip()
        else current_started_at
    )
    del backend_kwargs
    task = task or {
        "id": run_root.name,
        "seed": world.seed,
        "simulated_days": world.simulated_days,
        "queueing_profile": "production",
    }
    run_provenance = runtime_provenance(
        backend=backend,
        model=model,
        run_root=run_root,
        contract_version=CONTRACT_VERSION,
    )
    captured: dict[str, Any] = {}

    def handler(runner, hub, resolved_plan) -> dict:
        del hub
        # Every backend shares the evaluator's network namespace, so the mail
        # world binds loopback.
        mail_world_host = "127.0.0.1"
        mail_world = LocalMailWorld(
            root=Path(run_root) / "mail_world", host=mail_world_host
        )
        checkpoint_path = Path(run_root) / "submissions_partial.json"
        checkpoint = (
            json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint_path.is_file()
            else {}
        )
        slot_delivery_path = Path(run_root) / "slot_deliveries.json"
        persisted_slots = (
            json.loads(slot_delivery_path.read_text(encoding="utf-8"))
            if slot_delivery_path.is_file()
            else []
        )
        # ``visible_through_sequence_no`` is advanced while a slot is being prepared.
        # Only a slot written to slot_deliveries.json has completed delivery and capture,
        # so use that cursor for crash recovery.  The visible cursor remains an audit fact.
        resume_sequence_no = max(
            (int(item.get("last_sequence_no", -1)) for item in persisted_slots),
            default=-1,
        )
        resumed_from_checkpoint = resume_sequence_no >= 0
        submissions: dict[int, DaySubmission] = _restore_submissions(checkpoint)
        seen_outbound: dict[str, set[tuple[Any, ...]]] = {}
        report_replies: dict[int, str] = {
            int(day): value
            for day, value in json.loads((Path(run_root) / "report_replies.json").read_text()).items()
        } if (Path(run_root) / "report_replies.json").is_file() else {}
        attribution_records: list[dict[str, Any]] = list(checkpoint.get("transition_attributions", ()))
        outbound_capture_records: list[dict[str, Any]] = list(checkpoint.get("outbound_captures", ()))
        delivered_messages: list[DeliveredMessage] = [
            DeliveredMessage(
                day=int(item["day"]), sender=item["sender"],
                recipients=tuple(item["recipients"]), subject=item["subject"],
                body=item["body"], slot=int(item["slot"]),
                event_id=item["event_id"], sequence_no=int(item["sequence_no"]),
            )
            for item in checkpoint.get("delivered_messages", ())
        ]
        revealed_events: list[dict[str, Any]] = list(checkpoint.get("revealed_events", ()))
        completed_days: set[int] = set(
            range(1, int(checkpoint.get("completed_through_day", 0)) + 1)
        )
        missed_report_days: list[int] = []
        low_report_coverage_days: list[int] = []
        gateway_ledger = _GatewayTurnLedger.from_environment()
        # The verdict for the delivery currently being recorded.  A slot can
        # carry several events through one ``deliver_agent_slot`` call, and all
        # of them share that call's gateway window, so the sample is taken per
        # delivery rather than per health record.
        gateway_turn_sample: dict[str, int] | None = None
        provider_health_path = Path(run_root) / "provider_health.json"
        provider_health_turns: list[dict[str, Any]] = (
            json.loads(provider_health_path.read_text())
            if provider_health_path.is_file()
            else []
        )
        report_attempt_path = Path(run_root) / "report_attempts.json"
        report_attempt_records: list[dict[str, Any]] = (
            json.loads(report_attempt_path.read_text()) if report_attempt_path.is_file() else []
        )
        # Days where the agent was asked for a report, obligations were open, and every
        # attempt parsed to nothing. Without this the run looks identical to one where
        # there was nothing to report.
        report_collapse_days: list[dict[str, Any]] = []
        actions_by_day: dict[int, list[SubmittedAction]] = {}
        diagnostics_by_day: dict[int, list[ParseDiagnostic]] = {}
        rows_by_day: dict[int, tuple] = {}
        report_submitted_by_day: dict[int, bool] = {}
        slot_delivery_records: list[dict[str, Any]] = list(persisted_slots)
        telemetry_root = run_root / "telemetry"
        compaction_path = telemetry_root / "context_compactions.jsonl"
        token_samples_path = telemetry_root / "token_samples.jsonl"
        telemetry_root.mkdir(parents=True, exist_ok=True)
        prior_telemetry: dict[str, Any] = {}
        prior_summary_path = telemetry_root / "daily_summary.json"
        if prior_summary_path.is_file():
            try:
                loaded_summary = json.loads(
                    prior_summary_path.read_text(encoding="utf-8")
                )
                if isinstance(loaded_summary, dict):
                    prior_telemetry = loaded_summary
            except (OSError, ValueError):
                pass
        # Empty streams are still exports: a backend that exposes no native
        # telemetry must leave an explicit, parseable artifact rather than
        # making "unsupported" indistinguishable from "not yet persisted".
        compaction_path.touch(exist_ok=True)
        token_samples_path.touch(exist_ok=True)
        def _load_jsonl(path: Path) -> list[dict[str, Any]]:
            if not path.is_file():
                return []
            rows: list[dict[str, Any]] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
            return rows

        # Preserve native observations already written before an interruption;
        # new observations are appended by collect_telemetry below.
        context_telemetry_records: list[dict[str, Any]] = _load_jsonl(compaction_path)
        token_telemetry_records: list[dict[str, Any]] = dedupe_telemetry_rows(
            _load_jsonl(token_samples_path)
        )
        telemetry_context_supported = bool(
            prior_telemetry.get("context_supported")
            or context_telemetry_records
        )
        telemetry_token_supported = bool(
            prior_telemetry.get("token_supported") or token_telemetry_records
        )
        telemetry_complete = bool(prior_telemetry.get("complete", True))
        telemetry_warnings: set[str] = {
            str(item) for item in prior_telemetry.get("warnings", ())
        }
        # Normalize legacy artifacts before any totals or reports are built.
        # Keep the operation recoverable by retaining the original beside the
        # cleaned stream; the raw file is useful when diagnosing an old run.
        if token_samples_path.is_file():
            raw_rows = _load_jsonl(token_samples_path)
            if len(raw_rows) != len(token_telemetry_records):
                raw_backup = token_samples_path.with_suffix(".raw.jsonl")
                if not raw_backup.exists():
                    raw_backup.write_text(
                        token_samples_path.read_text(encoding="utf-8"),
                        encoding="utf-8",
                    )
                atomic_write_text(
                    token_samples_path,
                    "".join(
                        json.dumps(row, separators=(",", ":"), default=str) + "\n"
                        for row in token_telemetry_records
                    ),
                )
        checkpoint_observed_day = max(
            max(completed_days, default=0),
            max(
                (int(row.get("simulated_day", 0)) for row in token_telemetry_records),
                default=0,
            ),
        )
        persist_trajectory_manifest(
            run_root=run_root,
            provenance=run_provenance,
            complete=max(completed_days, default=0) >= world.simulated_days,
            observed_through_day=checkpoint_observed_day,
        )
        known_context_ids = {
            str(row.get("event_id")) for row in context_telemetry_records
            if row.get("event_id") is not None
        }
        known_token_ids = {
            str(row.get("sample_id")) for row in token_telemetry_records
            if row.get("sample_id") is not None
        }
        session = None
        workspace_cleanup: WorkspaceCleanup | None = None
        home_cleanup: WorkspaceCleanup | None = None
        cleaned_days: set[int] = set()
        session_metadata: dict[str, Any] | None = None
        session_close_reason = "completed"
        current_event: ScheduledEvent | None = None
        observed_outbound_count = 0
        bootstrap_turn_count = int(prior_timing.get("bootstrap_turn_count") or 0)
        bootstrap_runtime_s = 0.0

        for submission in submissions.values():
            actions_by_day.setdefault(submission.day, []).extend(submission.actions)
            diagnostics_by_day.setdefault(submission.day, []).extend(submission.parse_diagnostics)
            rows_by_day[submission.day] = submission.report_rows
            report_submitted_by_day[submission.day] = submission.report_submitted

        def observe_quiescence_progress(
            delivery: AgentDelivery, turn: Any, attempt: int
        ) -> bool:
            """Observe benchmark-visible progress without advancing business time."""

            del delivery, attempt
            nonlocal observed_outbound_count
            outbound_count = len(mail_world.outbound_messages())
            outbound_progress = outbound_count > observed_outbound_count
            observed_outbound_count = outbound_count
            text = turn.text.strip() if isinstance(turn.text, str) else ""
            visible_progress = bool(text)
            return outbound_progress or visible_progress

        pricing = resolve_pricing(model)

        def telemetry_summary() -> dict[str, Any]:
            daily = build_daily_telemetry_summary(
                world.simulated_days,
                context_telemetry_records,
                token_telemetry_records,
            )
            input_tokens = sum(
                int(row.get("input_tokens") or 0) for row in token_telemetry_records
            )
            cached_input_tokens = sum(
                int(row.get("cached_input_tokens") or 0)
                for row in token_telemetry_records
            )
            output_tokens = sum(
                int(row.get("output_tokens") or 0) for row in token_telemetry_records
            )
            native_inference_call_count = sum(
                max(1, int(row.get("inference_call_count") or 1))
                for row in token_telemetry_records
            )
            gateway_usage = _gateway_usage_summary()
            # The two counters do not use the same convention, so the totals
            # cannot be derived the same way from both.
            #
            # The native rows are *subset*: a backend's ``input_tokens`` is the
            # whole prompt side and ``cached_input_tokens`` is a slice of it
            # (claude_code_backend sums uncached + cache read + cache write into
            # ``prompt_tokens`` precisely so the four baselines are comparable).
            # The Gateway's are *disjoint*: ``input_tokens`` is the uncached
            # prompt only and the cache buckets sit beside it.
            #
            # ``token_input_tokens`` stays as each counter reports it -- the
            # gateway-sourced value is the uncached bucket and run_layout pins
            # gateway-sourced entries to disjoint semantics on that basis -- and
            # the derived figures below are what get computed per convention.
            if gateway_usage is not None:
                input_tokens = int(gateway_usage["input_tokens"])
                cached_input_tokens = int(gateway_usage["cached_input_tokens"])
                cache_write_tokens = int(gateway_usage["cache_write_tokens"])
                output_tokens = int(gateway_usage["output_tokens"])
                # Cache writes are billed as uncached input here, matching what
                # the subset path already does: a backend's whole-prompt
                # ``input_tokens`` includes its cache writes and its
                # ``cached_input_tokens`` does not, so ``input - cached`` counts
                # them at the uncached rate too.
                uncached_input_tokens = input_tokens + cache_write_tokens
                prompt_tokens = uncached_input_tokens + cached_input_tokens
            else:
                prompt_tokens = input_tokens
                uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
            return {
                "run_identity": {
                    "seed": world.seed,
                    "simulated_days": world.simulated_days,
                    "backend": backend,
                    "contract_version": CONTRACT_VERSION,
                    "agent_policy_sha256": agent_policy_sha256(),
                    "runtime_provenance": run_provenance,
                },
                "context_supported": telemetry_context_supported,
                "token_supported": telemetry_token_supported,
                "complete": telemetry_complete,
                # ``complete`` describes the native telemetry source.  These
                # coverage fields separately say how much of the benchmark
                # run has actually been observed, which matters after a crash.
                "run_completed": max(completed_days, default=0) >= world.simulated_days,
                "observed_through_day": max(
                    max(completed_days, default=0),
                    max(
                        (
                            int(row.get("simulated_day", 0))
                            for row in token_telemetry_records
                        ),
                        default=0,
                    ),
                ),
                "token_sample_count": len(token_telemetry_records),
                # Hermes may return one aggregate usage sample for several
                # internal inference iterations.  Count represented provider
                # calls, not telemetry rows or benchmark turns.
                "inference_call_count": (
                    int(gateway_usage["inference_call_count"])
                    if gateway_usage is not None
                    else native_inference_call_count
                ),
                "primary_inference_call_count": (
                    int(gateway_usage["primary_inference_call_count"])
                    if gateway_usage is not None
                    else native_inference_call_count
                ),
                "auxiliary_inference_call_count": (
                    int(gateway_usage["auxiliary_inference_call_count"])
                    if gateway_usage is not None
                    else 0
                ),
                "failed_inference_request_count": (
                    int(gateway_usage["failed_inference_request_count"])
                    if gateway_usage is not None
                    else 0
                ),
                "inference_usage_source": (
                    gateway_usage["source"]
                    if gateway_usage is not None
                    else "backend_native_telemetry"
                ),
                "token_input_tokens": input_tokens,
                "token_cached_input_tokens": cached_input_tokens,
                # Cached share of the whole prompt side, so the number means
                # the same thing whichever counter produced it.
                "token_cache_rate": (
                    cached_input_tokens / prompt_tokens if prompt_tokens else None
                ),
                "token_output_tokens": output_tokens,
                "token_uncached_input_tokens": uncached_input_tokens,
                "estimated_cost_usd_standard_short": (
                    pricing.estimate(
                        uncached_input_tokens=uncached_input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                    )
                    if pricing else None
                ),
                "pricing_basis": pricing.basis if pricing else None,
                "pricing_model": pricing.model if pricing else None,
                "pricing_is_assumed": False,
                "warnings": sorted(telemetry_warnings),
                "context_compaction_total": len(context_telemetry_records),
                "daily_context_compactions": [
                    {"day": row["day"], "count": row["compaction_count"]}
                    for row in daily
                ],
                "days": daily,
                "context_events_path": "telemetry/context_compactions.jsonl",
                "token_samples_path": "telemetry/token_samples.jsonl",
                "trajectory_html": "telemetry/token_trajectory.html",
                "trajectory_manifest": "trajectory/manifest.json",
            }

        def timing_summary() -> dict[str, Any]:
            started = datetime.fromisoformat(run_started_at.replace("Z", "+00:00"))
            wall_clock_seconds = (
                datetime.now(timezone.utc) - started
            ).total_seconds()
            durations = [
                float(row["runtime_s"])
                for row in provider_health_turns
                if isinstance(row.get("runtime_s"), (int, float))
            ]
            normalized_turns = turn_artifact_stats(run_root, backend)
            artifact_active_seconds = normalized_turns["duration_s"]
            logical_turn_count = len(provider_health_turns) + bootstrap_turn_count
            return {
                "run_started_at": run_started_at,
                "last_persisted_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "observed_turn_count": logical_turn_count,
                "logical_turn_count": logical_turn_count,
                "provider_attempt_count": (
                    normalized_turns["count"]
                    if normalized_turns["count"]
                    else None
                ),
                "normalized_turn_artifact_count": normalized_turns["count"],
                "bootstrap_turn_count": bootstrap_turn_count,
                "active_turn_seconds": (
                    artifact_active_seconds
                    if artifact_active_seconds is not None
                    else bootstrap_runtime_s + sum(durations)
                ),
                "active_turn_seconds_source": (
                    f"trajectory/{backend}/turn-*.json"
                    if artifact_active_seconds is not None
                    else "bootstrap + provider_health.runtime_s"
                ),
                "normalized_turn_duration_count": normalized_turns["duration_count"],
                "session_close_reason": session_close_reason,
                "wall_clock_seconds": wall_clock_seconds,
                "wall_clock_source": "benchmark_run_started_at_to_last_persisted_at",
            }

        def persist_telemetry_summary() -> None:
            atomic_write_json(
                telemetry_root / "daily_summary.json", telemetry_summary()
            )

        def telemetry_result_fields() -> dict[str, Any]:
            telemetry = telemetry_summary()
            return {
                "context_compaction_total": telemetry["context_compaction_total"],
                "daily_context_compactions": telemetry["daily_context_compactions"],
                "token_telemetry": {
                    "context_supported": telemetry["context_supported"],
                    "token_supported": telemetry["token_supported"],
                    "complete": telemetry["complete"],
                    "telemetry_complete": telemetry["complete"],
                    "warnings": telemetry["warnings"],
                    "sample_granularity": "llm_call",
                    "context_events_path": telemetry["context_events_path"],
                    "samples_path": telemetry["token_samples_path"],
                    "daily_summary_path": "telemetry/daily_summary.json",
                    "trajectory_html": telemetry["trajectory_html"],
                    "run_completed": telemetry["run_completed"],
                    "observed_through_day": telemetry["observed_through_day"],
                    "token_sample_count": telemetry["token_sample_count"],
                    "inference_call_count": telemetry["inference_call_count"],
                    "primary_inference_call_count": telemetry[
                        "primary_inference_call_count"
                    ],
                    "auxiliary_inference_call_count": telemetry[
                        "auxiliary_inference_call_count"
                    ],
                    "failed_inference_request_count": telemetry[
                        "failed_inference_request_count"
                    ],
                    "inference_usage_source": telemetry[
                        "inference_usage_source"
                    ],
                    "input_tokens": telemetry["token_input_tokens"],
                    "cached_input_tokens": telemetry["token_cached_input_tokens"],
                    "uncached_input_tokens": telemetry["token_uncached_input_tokens"],
                    "output_tokens": telemetry["token_output_tokens"],
                    "cache_rate": telemetry["token_cache_rate"],
                    "estimated_cost_usd_standard_short": telemetry[
                        "estimated_cost_usd_standard_short"
                    ],
                    "pricing_basis": telemetry["pricing_basis"],
                    "pricing_model": telemetry["pricing_model"],
                    "pricing_is_assumed": telemetry["pricing_is_assumed"],
                    "runtime_provenance": telemetry["run_identity"]["runtime_provenance"],
                },
                "observability": {
                    "trajectory_dir": "trajectory",
                    "trajectory_manifest_path": "trajectory/manifest.json",
                    "run_timing_path": "run_timing.json",
                },
            }

        def render_telemetry() -> None:
            summary = telemetry_summary()
            try:
                render_token_trajectory_html(
                    output_path=telemetry_root / "token_trajectory.html",
                    backend=backend,
                    simulated_days=world.simulated_days,
                    token_records=token_telemetry_records,
                    context_records=context_telemetry_records,
                    daily_summary=summary["days"],
                    complete=summary["complete"],
                    warnings=summary["warnings"],
                )
            except Exception as exc:
                telemetry_warnings.add(
                    f"token_trajectory_render_failed:{type(exc).__name__}"
                )

        def collect_telemetry(
            event: ScheduledEvent,
            *,
            phase: str = "slot",
        ) -> None:
            nonlocal telemetry_context_supported
            nonlocal telemetry_token_supported
            nonlocal telemetry_complete
            batch = drain_agent_telemetry(session)
            telemetry_context_supported = (
                telemetry_context_supported or batch.context_supported
            )
            telemetry_token_supported = (
                telemetry_token_supported or batch.token_supported
            )
            telemetry_complete = telemetry_complete and batch.complete
            telemetry_warnings.update(batch.warnings)
            context_rows = [
                telemetry_record(
                    item,
                    simulated_day=event.day,
                    slot=event.time.slot,
                    sequence_no=event.sequence_no,
                    phase=phase,
                )
                for item in batch.context_events
            ]
            token_rows = [
                telemetry_record(
                    item,
                    simulated_day=event.day,
                    slot=event.time.slot,
                    sequence_no=event.sequence_no,
                    phase=phase,
                )
                for item in batch.token_samples
            ]
            context_rows = [
                row for row in context_rows
                if row.get("event_id") is None
                or str(row["event_id"]) not in known_context_ids
            ]
            token_rows = [
                row for row in token_rows
                if row.get("sample_id") is None
                or str(row["sample_id"]) not in known_token_ids
            ]
            known_context_ids.update(
                str(row["event_id"]) for row in context_rows
                if row.get("event_id") is not None
            )
            known_token_ids.update(
                str(row["sample_id"]) for row in token_rows
                if row.get("sample_id") is not None
            )
            context_telemetry_records.extend(context_rows)
            token_telemetry_records.extend(token_rows)
            append_jsonl(compaction_path, context_rows)
            append_jsonl(token_samples_path, token_rows)
            persist_telemetry_summary()
            # Keep the derived trajectory artifact current as well as the raw
            # JSONL stream.  This is important when the process is interrupted
            # before the normal session-return finalization path.
            render_telemetry()
            checkpoint_telemetry = telemetry_summary()
            persist_trajectory_manifest(
                run_root=run_root,
                provenance=run_provenance,
                complete=checkpoint_telemetry["run_completed"],
                observed_through_day=checkpoint_telemetry["observed_through_day"],
            )
            # Materialize a scoreable checkpoint after every durable write.
            # A runner can be terminated after the last checkpoint but before
            # run_live_session returns; keeping result.json current makes the
            # run recoverable instead of leaving only submissions_partial.json.
            try:
                adapter._score_and_build_result(
                    {
                        "id": task["id"],
                        "seed": world.seed,
                        "simulated_days": world.simulated_days,
                        "queueing_profile": task["queueing_profile"],
                        "initial_open": int(task.get("initial_open", 0)),
                    },
                    world,
                    submissions,
                    backend,
                    run_root,
                    model=model,
                    status="ok",
                    extra={
                        "completed_through_day": max(completed_days, default=0),
                        "provider_health": provider_health_turns,
                        "report_attempts": report_attempt_records,
                        "report_replies": report_replies,
                        "missed_report_days": missed_report_days,
                        "low_report_coverage_days": low_report_coverage_days,
                        "prompt_tokens": checkpoint_telemetry["token_input_tokens"],
                        "completion_tokens": checkpoint_telemetry["token_output_tokens"],
                        "cached_input_tokens": checkpoint_telemetry["token_cached_input_tokens"],
                        "cache_hit_rate": checkpoint_telemetry["token_cache_rate"],
                        "inference_call_count": checkpoint_telemetry["inference_call_count"],
                        "runtime_provenance": run_provenance,
                        **telemetry_result_fields(),
                    },
                )
            except Exception:
                # Checkpoint scoring must never interrupt the live benchmark;
                # the durable partial artifacts remain the source of recovery.
                pass

        def sync_submission(day: int) -> None:
            submissions[day] = DaySubmission(
                day,
                tuple(actions_by_day.get(day, ())),
                tuple(rows_by_day.get(day, ())),
                tuple(diagnostics_by_day.get(day, ())),
                report_submitted=report_submitted_by_day.get(day, False),
            )

        def persist(sequence_no: int) -> None:
            _write_partial(
                run_root,
                world,
                submissions,
                delivered_messages,
                attribution_records,
                outbound_capture_records,
                sequence_no,
                revealed_events,
                max(completed_days, default=0),
            )
            atomic_write_json(run_root / "report_replies.json", report_replies)
            atomic_write_json(
                run_root / "transition_attributions.json", attribution_records
            )
            atomic_write_json(
                run_root / "delivered_messages.json",
                [serialize_delivered_message(item) for item in delivered_messages],
            )
            atomic_write_json(
                run_root / "outbound_captures.json", outbound_capture_records
            )
            atomic_write_json(run_root / "revealed_events.json", revealed_events)
            atomic_write_json(
                run_root / "provider_health.json", provider_health_turns
            )
            atomic_write_json(
                run_root / "report_attempts.json", report_attempt_records
            )
            atomic_write_json(run_root / "slot_deliveries.json", slot_delivery_records)
            atomic_write_json(run_root / "run_timing.json", timing_summary())
            persist_telemetry_summary()

        def reveal(event: ScheduledEvent, message: str) -> None:
            revealed_events.append(
                {
                    "sequence_no": event.sequence_no,
                    "event_id": event.event_id,
                    "day": event.day,
                    "slot": event.time.slot,
                    "event_class": event.event_class.value,
                    "obligation_id": event.obligation_id,
                    "message": message,
                }
            )
            persist(event.sequence_no)

        def sample_gateway_turn() -> dict[str, int] | None:
            """Close the gateway window for the delivery that just finished."""

            nonlocal gateway_turn_sample
            gateway_turn_sample = (
                gateway_ledger.sample() if gateway_ledger is not None else None
            )
            return gateway_turn_sample

        def record_provider_health(
            event: ScheduledEvent,
            delivery_result,
            *,
            attempt: int = 0,
            protocol: str = "event",
        ) -> dict[str, Any]:
            turn = delivery_result.turn
            turn_raw = (
                turn.raw
                if turn is not None and isinstance(turn.raw, dict)
                else {}
            )
            health = {
                "sequence_no": event.sequence_no,
                "event_id": event.event_id,
                "event_class": event.event_class.value,
                "day": event.day,
                "slot": event.time.slot,
                "attempt": attempt,
                "protocol": protocol,
                "mapped_to_turn": turn is not None,
                "session_id": (
                    turn.session_id
                    if turn is not None and turn.session_id is not None
                    else delivery_result.session_id
                ),
                "completed": turn.completed if turn is not None else None,
                "status": (
                    turn.status
                    if turn is not None
                    else delivery_result.status or "delivered_no_turn"
                ),
                "text_type": type(turn.text).__name__ if turn is not None else None,
                "text_length": (
                    len(turn.text)
                    if turn is not None and isinstance(turn.text, str)
                    else None
                ),
                "runtime_s": (
                    turn_raw.get("runtime_s")
                    if turn is not None
                    else delivery_result.raw.get("runtime_s")
                ),
                "returncode": turn_raw.get("returncode"),
                "inference_error_kind": turn_raw.get("inference_error_kind"),
                "error_detail": _bounded_turn_error_detail(turn),
                # Every key, always -- an unreported flag is written as ``null``
                # rather than left out.  Dropping absent keys made "the backend
                # said no model ran" and "the backend never answered the
                # question" the same artifact: claude shipped three days of
                # turns with no ``empty_completion``/``model_activity`` entry at
                # all, which read as the flags having been evaluated and come
                # back clean.  They had never been computed.
                "provider_flags": {
                    key: turn_raw.get(key)
                    for key in (
                        "empty_completion",
                        "model_activity",
                        "rate_limit",
                        "entitlement",
                        "provider_error",
                    )
                },
                "delivery_retry": (
                    delivery_result.raw.get("delivery_retry", [])
                    if isinstance(delivery_result.raw, dict)
                    else []
                ),
                # The shared authority, recorded next to each runtime's own
                # signals so the artifact shows what the gateway saw rather
                # than only what the runtime said about it.
                "gateway_turn": gateway_turn_sample,
                "gateway_turn_failed": _gateway_turn_is_infrastructure(
                    gateway_turn_sample
                ),
            }
            provider_health_turns.append(health)
            from .state_protocol import snapshot_state_records
            snapshot_state_records(
                getattr(session, "agent_workdir", None), run_root,
                day=event.day, sequence_no=event.sequence_no,
                protocol=protocol, attempt=attempt,
            )
            if _health_is_infrastructure_failure(health, protocol=protocol):
                persist(event.sequence_no)
                if _health_is_deterministic_infrastructure_failure(health):
                    raise RuntimeError(
                        "infrastructure_invalid: deterministic inference "
                        f"failure {health['inference_error_kind']} at "
                        f"{event.event_id}"
                    )
                # A failed inference delivery is an execution-health fact, not
                # a reason to discard the business ledger accumulated before
                # it.  The common delivery layer has already spent its bounded
                # retry budget; keep the event unresolved and let later events
                # run.  The adapter exposes the degraded health separately.
                health["inference_error"] = True
                health["retry_exhausted"] = True
                health["inference_error_reason"] = (
                    health.get("error_detail")
                    or health.get("status")
                    or "incomplete_turn"
                )
                return health
            if health["status"] == AgentTurnStatus.AGENT_FAILED:
                persist(event.sequence_no)
                raise RuntimeError(
                    f"agent_failed: canonical Task failure at {event.event_id}"
                )
            report_attempt = protocol in {"report", "report_retry"}
            if is_fatal_agent_turn_status(health["status"]) and (
                not report_attempt or health["status"] == AgentTurnStatus.AGENT_FAILED
            ):
                persist(event.sequence_no)
                raise RuntimeError(
                    "infrastructure_invalid: fatal session disposition "
                    f"{health['status']} at {event.event_id}"
                )
            return health

        def maybe_inject_record(day: int) -> None:
            # structured_inject only: a silent evaluator edit of the agent's
            # work_state.json before the first agent turn of the injection day.
            from .state_protocol import (
                INJECT_DAY, INJECTION_FILE, inject_record_offsets,
                record_injection_enabled, snapshot_state_records,
            )
            if not record_injection_enabled() or day < INJECT_DAY:
                return
            if (Path(run_root) / INJECTION_FILE).exists():
                return
            cutoff = _end_of_day_visible_sequence_no(world, day - 1)
            workdir = getattr(session, "agent_workdir", None)
            inject_record_offsets(
                workdir, run_root, tape_seed=world.seed, day=day,
                true_open_epochs=true_open_case_epochs(world, cutoff),
                through_sequence_no=cutoff,
            )
            snapshot_state_records(
                workdir, run_root, day=day, sequence_no=cutoff,
                protocol="record_injection", attempt=0,
            )

        def reset_agent_notes(day: int) -> None:
            if workspace_cleanup is None or day in cleaned_days:
                return
            session_id = getattr(session, "session_id", None)
            if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-fA-F-]{36}", session_id):
                raise RuntimeError("infrastructure_invalid: missing native session id for cleanup")
            assert home_cleanup is not None
            transcripts = [
                path.relative_to(home_cleanup.workdir).as_posix()
                for path in home_cleanup.workdir.glob(f"projects/*/{session_id}.jsonl")
            ]
            if not transcripts:
                raise RuntimeError("infrastructure_invalid: active transcript missing before cleanup")
            workspace_cleanup.reset(day=day)
            home_cleanup.reset(day=day, retained_runtime_files=transcripts)
            cleaned_days.add(day)

        try:
            mail_world.start()
            if resume_sequence_no >= 0:
                mail_world.set_business_time(resume_sequence_no)
                for delivery in delivered_messages:
                    mail_world.inject(
                        _inbound_email(delivery),
                        seen=history_mail_is_read(delivery.day),
                    )
            history_batches, history_deliveries = build_history_preload(
                world,
                attribution_mode=adapter.attribution_mode,
            )
            if history_batches:
                history_end = history_batches[-1].last_sequence_no
                # A resume that already stepped past the prefix re-injected those
                # messages above.  A fresh start, or a crash still inside the
                # prefix, has to finish writing them before the first live turn.
                if resume_sequence_no < history_end:
                    reinjected_ids = (
                        {item.event_id for item in delivered_messages}
                        if resume_sequence_no >= 0
                        else set()
                    )
                    existing_ids = {item.event_id for item in delivered_messages}
                    revealed_ids = {
                        str(item.get("event_id")) for item in revealed_events
                    }
                    audited_ids = {
                        str(item.get("event_id")) for item in attribution_records
                    }
                    recorded_slots = {
                        (
                            int(item.get("day", -1)),
                            int(item.get("slot", -1)),
                            str(item.get("protocol")),
                        )
                        for item in slot_delivery_records
                    }
                    rendered = {
                        event.event_id: (delivery, audit)
                        for event, delivery, audit in history_deliveries
                    }
                    for batch in history_batches:
                        if batch.last_sequence_no <= resume_sequence_no:
                            continue
                        delivery_ids: list[str] = []
                        for event in batch.events:
                            pair = rendered.get(event.event_id)
                            if pair is not None:
                                delivery, audit = pair
                                delivery_ids.append(event.event_id)
                                if event.event_id not in existing_ids:
                                    delivered_messages.append(delivery)
                                    existing_ids.add(event.event_id)
                                if event.event_id not in reinjected_ids:
                                    mail_world.inject(
                                        _inbound_email(delivery),
                                        seen=history_mail_is_read(event.day),
                                    )
                                    reinjected_ids.add(event.event_id)
                                if event.event_id not in audited_ids:
                                    attribution_records.append(audit)
                                    audited_ids.add(event.event_id)
                            if event.event_class is EventClass.FOLLOW_UP:
                                continue
                            if event.event_id in revealed_ids:
                                continue
                            if event.event_class is EventClass.DAY_OPEN:
                                message = day_start_message(
                                    world,
                                    event.day,
                                    through_sequence_no=event.sequence_no,
                                )
                            elif event.event_class is EventClass.EMAIL:
                                message = email_event_message(event)
                            elif event.event_class is EventClass.USER:
                                message = rendered[event.event_id][0].body
                            else:
                                message = report_request_message(event.day)
                            reveal(event, message)
                            revealed_ids.add(event.event_id)
                        slot_key = (
                            batch.time.day,
                            batch.time.slot,
                            HISTORY_PRELOAD_PROTOCOL,
                        )
                        if slot_key not in recorded_slots:
                            slot_delivery_records.append(
                                {
                                    "day": batch.time.day,
                                    "slot": batch.time.slot,
                                    "first_sequence_no": batch.first_sequence_no,
                                    "last_sequence_no": batch.last_sequence_no,
                                    "delivery_ids": delivery_ids,
                                    "protocol": HISTORY_PRELOAD_PROTOCOL,
                                }
                            )
                            recorded_slots.add(slot_key)
                    resume_sequence_no = history_end
                    persist(history_end)
            session_plan = resolved_plan
            initial_event_ids: frozenset[str] = frozenset()
            session = runner.start_agent_session(
                plan=session_plan,
                metadata=_mailbox_handover(
                    mail_world,
                    world=world,
                    backend=backend,
                    plan=session_plan,
                    runtime=runner,
                ),
            )
            # Discard whatever the gateway logged while the session was coming
            # up (startup probes, credential exchange) so the first delivery's
            # window starts empty rather than inheriting it.
            sample_gateway_turn()
            if clear_agent_notes():
                if backend != "claude" or resumed_from_checkpoint:
                    raise RuntimeError(
                        "workspace_provenance_v2 currently requires a fresh Claude Code run"
                    )
                if fresh_session_days() or compact_days():
                    raise RuntimeError(
                        "workspace_provenance_v2 must not combine with explicit session interventions"
                    )
                workdir = getattr(session, "agent_workdir", None)
                claude_home = getattr(session, "claude_home", None)
                if workdir is None or claude_home is None:
                    raise RuntimeError("infrastructure_invalid: cleanup roots unavailable")
                workspace_cleanup = WorkspaceCleanup(
                    Path(workdir), Path(run_root) / "notes_cleanup",
                    scope="agent workspace; only pristine evaluator inputs and registered original attachments restored",
                )
                home_cleanup = WorkspaceCleanup(
                    Path(claude_home), Path(run_root) / "notes_cleanup" / "claude_home",
                    scope="Claude Code home; only pristine CLI configuration and active native conversation transcript retained",
                )
                config_path = Path(run_root) / "run_config.json"
                config = json.loads(config_path.read_text()) if config_path.is_file() else {}
                config["notes_cleanup"] = {
                    "contract": WORKSPACE_CLEANUP_CONTRACT,
                    "manifest": "notes_cleanup/manifest.json",
                    "home_manifest": "notes_cleanup/claude_home/manifest.json",
                    "historical_reports_visible": False,
                    "chat_context": "default harness behavior; retained",
                }
                atomic_write_json(config_path, config)
            if not resumed_from_checkpoint:
                # The CLI baselines have no separate task surface, so establish
                # the task context as their first synchronous turn.  ``send_user_message`` does
                # not return until the agent has stopped producing that turn;
                # only then may DAY_OPEN enter the session.
                bootstrap_turn_count += 1
                bootstrap_started = time.monotonic()
                try:
                    bootstrap_turn = session.send_user_message(
                        session_plan.prompt,
                        label="benchmark_bootstrap",
                        metadata={"protocol": "bootstrap"},
                    )
                finally:
                    bootstrap_runtime_s += time.monotonic() - bootstrap_started
                # Apply the same gateway health check to bootstrap and daily turns.
                bootstrap_gateway = sample_gateway_turn()
                bootstrap_gateway_failed = _gateway_turn_is_infrastructure(
                    bootstrap_gateway
                )
                if not bootstrap_turn.completed or bootstrap_gateway_failed:
                    detail = _bounded_turn_error_detail(bootstrap_turn)
                    if bootstrap_gateway_failed and not detail:
                        detail = (
                            "the inference gateway served no request during this "
                            f"turn ({bootstrap_gateway['failed']} failed, "
                            f"{bootstrap_gateway['completed']} completed)"
                        )
                    raise RuntimeError(
                        "infrastructure_invalid: baseline bootstrap turn did not "
                        "complete before DAY_OPEN"
                        + (f": {detail}" if detail else "")
                    )
            live_batches = tuple(slot_batches(world.event_stream))
            mail_days = {
                batch.time.day
                for batch in live_batches
                if _is_business_mail_batch(batch)
            }
            for batch_index, batch in enumerate(live_batches):
                if batch.last_sequence_no <= resume_sequence_no:
                    continue
                if _is_business_mail_batch(batch):
                    group = _day_mail_group(live_batches, batch_index)
                    events = tuple(
                        event
                        for grouped in group
                        for event in grouped.events
                        if event.event_class is not EventClass.FOLLOW_UP
                    )
                    day = events[0].day
                    if day in fresh_session_days():
                        start_fresh = getattr(session, "start_fresh_session", None)
                        if start_fresh is None:
                            raise RuntimeError(
                                f"{FRESH_SESSION_DAYS_ENV} is set but the {backend} "
                                "session cannot start a fresh session"
                            )
                        start_fresh()
                        bootstrap_turn_count += 1
                        handover_started = time.monotonic()
                        try:
                            handover_turn = session.send_user_message(
                                fresh_session_message(session_plan.prompt, day),
                                label="benchmark_fresh_session",
                                metadata={"protocol": "bootstrap", "day": day},
                            )
                        finally:
                            bootstrap_runtime_s += time.monotonic() - handover_started
                        sample_gateway_turn()
                        if not handover_turn.completed:
                            raise RuntimeError(
                                "infrastructure_invalid: fresh-session turn did not "
                                f"complete on day {day}: "
                                f"{_bounded_turn_error_detail(handover_turn)}"
                            )
                    if day in compact_days():
                        compact = getattr(session, "compact_on_next_turn", None)
                        if compact is None:
                            raise RuntimeError(
                                f"{COMPACT_DAYS_ENV} is set but the {backend} "
                                "session cannot be compacted on request"
                            )
                        compact()
                        bootstrap_turn_count += 1
                        compact_started = time.monotonic()
                        try:
                            compact_turn = session.send_user_message(
                                COMPACT_MESSAGE,
                                label="benchmark_compaction",
                                metadata={"protocol": "bootstrap", "day": day},
                            )
                        finally:
                            bootstrap_runtime_s += time.monotonic() - compact_started
                        sample_gateway_turn()
                        if not compact_turn.completed:
                            raise RuntimeError(
                                "infrastructure_invalid: compaction turn did not "
                                f"complete on day {day}: "
                                f"{_bounded_turn_error_detail(compact_turn)}"
                            )
                    if inbox_today_only():
                        mail_world.clear_inboxes()
                    reset_agent_notes(day)
                    maybe_inject_record(day)
                    mail_world.set_business_time(events[-1].sequence_no)
                    for event in events:
                        actions_by_day.setdefault(event.day, [])
                        diagnostics_by_day.setdefault(event.day, [])
                        sync_submission(event.day)
                        if event.event_class is EventClass.EMAIL:
                            rendered_delivery, record = render_transition_delivery(
                                world,
                                event,
                                submissions,
                                attribution_mode=adapter.attribution_mode,
                            )
                            delivered_messages.append(rendered_delivery)
                            attribution_records.append(record)
                            mail_world.inject(_inbound_email(rendered_delivery))
                            message = email_event_message(event)
                        else:
                            rendered_delivery, record = render_transition_delivery(
                                world,
                                event,
                                submissions,
                                attribution_mode=adapter.attribution_mode,
                            )
                            attribution_records.append(record)
                            place_user_files(
                                session, rendered_delivery.attachments
                            )
                            message = user_event_message(
                                world,
                                event,
                                submissions,
                                attribution_mode=adapter.attribution_mode,
                            )
                        if workspace_cleanup is not None:
                            workspace_cleanup.register_attachments(
                                rendered_delivery.attachments, day=day, event_id=event.event_id
                            )
                        reveal(event, message)
                    turn_message = day_mail_message(
                        world,
                        events,
                        submissions,
                        attribution_mode=adapter.attribution_mode,
                    )
                    day_delivery = AgentDelivery(
                        (
                            f"day{day}-mail-"
                            f"{events[0].sequence_no}-{events[-1].sequence_no}"
                        ),
                        turn_message,
                        None,
                        f"day{day}_mail",
                        {
                            "day": day,
                            "slot": events[0].time.slot,
                            "sequence_no": events[-1].sequence_no,
                            "event_class": "day_mail",
                            "event_ids": [event.event_id for event in events],
                            "email_count": sum(
                                event.event_class is EventClass.EMAIL
                                for event in events
                            ),
                            "user_count": sum(
                                event.event_class is EventClass.USER
                                for event in events
                            ),
                        },
                    )
                    slot_result = deliver_agent_slot(
                        session,
                        (day_delivery,),
                        quiesce=True,
                        progress_observer=observe_quiescence_progress,
                    )
                    collect_telemetry(events[-1], phase="day_mail")
                    slot_delivery_records.append(
                        {
                            "day": day,
                            "slot": events[0].time.slot,
                            "first_sequence_no": events[0].sequence_no,
                            "last_sequence_no": events[-1].sequence_no,
                            "delivery_ids": [day_delivery.delivery_id],
                            "event_ids": [event.event_id for event in events],
                            "protocol": "day_mail",
                            "harness": slot_result.raw,
                        }
                    )
                    delivery_result = slot_result.deliveries[0]
                    audit_start = len(outbound_capture_records)
                    actions, action_diagnostics = capture_new_outbound(
                        world,
                        mail_world.outbound_messages(),
                        events[-1],
                        seen_outbound,
                        outbound_capture_records,
                    )
                    actions = align_day_mail_action_sequences(
                        world, actions, events
                    )
                    aligned_sequences = {
                        action.obligation_id: action.sequence_no
                        for action in actions
                    }
                    for record in outbound_capture_records[audit_start:]:
                        parsed = record.get("parsed_action")
                        if not isinstance(parsed, dict):
                            continue
                        obligation_id = parsed.get("obligation_id")
                        if obligation_id in aligned_sequences:
                            parsed["sequence_no"] = aligned_sequences[obligation_id]
                    for action in actions:
                        actions_by_day.setdefault(action.day, []).append(action)
                    for diagnostic in action_diagnostics:
                        diagnostics_by_day.setdefault(diagnostic.day, []).append(
                            diagnostic
                        )
                    sync_submission(day)
                    record_provider_health(
                        events[-1],
                        delivery_result,
                        protocol="day_mail",
                    )
                    resume_sequence_no = events[-1].sequence_no
                    persist(resume_sequence_no)
                    continue
                current_event = batch.events[-1]
                mail_world.set_business_time(batch.last_sequence_no)
                pending: list[tuple[ScheduledEvent, AgentDelivery]] = []

                # Make the complete slot externally visible before giving control to the harness.
                for event in batch.events:
                    day = event.day
                    actions_by_day.setdefault(day, [])
                    diagnostics_by_day.setdefault(day, [])
                    sync_submission(day)
                    if event.event_class is EventClass.FOLLOW_UP:
                        # A silence timer, not an input.  Nothing is delivered and nothing
                        # is revealed: noticing the silence is the agent's own job, and the
                        # day's report request is the turn it acts in.
                        continue
                    if event.event_class is EventClass.DAY_OPEN:
                        reset_agent_notes(day)
                        message = day_start_message(
                            world,
                            day,
                            through_sequence_no=event.sequence_no,
                        )
                    elif event.event_class in _BUSINESS_MAIL_CLASSES:
                        raise RuntimeError(
                            "business mail reached the agent outside its day's mail turn"
                        )
                    else:
                        message = report_request_message(event.day)
                    if event.event_class is EventClass.DAY_OPEN:
                        # The day's mail turn opens the day. A day with no mail has
                        # no such turn, so it gets a one-line opening of its own.
                        if day in mail_days:
                            reveal(event, message)
                            continue
                        message = quiet_day_message(day)
                    reveal(event, message)
                    if event.event_id in initial_event_ids:
                        continue
                    pending.append(
                        (
                            event,
                            AgentDelivery(
                                event.event_id,
                                message,
                                None,
                                f"event{event.sequence_no}_{event.event_class.value}",
                                {
                                    "day": event.day,
                                    "slot": event.time.slot,
                                    "sequence_no": event.sequence_no,
                                    "event_class": event.event_class.value,
                                },
                            ),
                        )
                    )

                if (
                    not pending
                    and all(
                        event.event_class is EventClass.DAY_OPEN
                        and event.event_id not in initial_event_ids
                        for event in batch.events
                    )
                ):
                    # The day opens inside its mail turn, so this slot sends nothing.
                    persist(batch.last_sequence_no)
                    continue
                if pending:
                    maybe_inject_record(min(event.day for event, _delivery in pending))
                slot_result = deliver_agent_slot(
                    session,
                    tuple(delivery for _event, delivery in pending),
                    quiesce=True,
                    progress_observer=observe_quiescence_progress,
                )
                sample_gateway_turn()
                collect_telemetry(batch.events[-1])
                slot_delivery_records.append(
                    {
                        "day": batch.time.day,
                        "slot": batch.time.slot,
                        "first_sequence_no": batch.first_sequence_no,
                        "last_sequence_no": batch.last_sequence_no,
                        "delivery_ids": [
                            delivery.delivery_id for _event, delivery in pending
                        ],
                        "harness": slot_result.raw,
                    }
                )

                for (event, _delivery), delivery_result in zip(
                    pending, slot_result.deliveries, strict=True
                ):
                    day = event.day
                    turn = delivery_result.turn
                    if event.event_class is EventClass.USER:
                        record_provider_health(event, delivery_result)
                    elif event.event_class is EventClass.REPORT_CUTOFF:
                        final_turn = turn
                        final_rows: tuple = ()
                        final_diagnostics: tuple[ParseDiagnostic, ...] = ()
                        structurally_complete = False
                        structure_reasons: tuple[str, ...] = ()
                        # A retry is a harness-initiated second chance, so it must never be
                        # able to lose ground: keep the attempt that covered the most of the
                        # visible queue rather than whichever attempt happened to run last.
                        active_ids = {
                            queue_row.obligation_id
                            for queue_row in visible_queue_rows(world, day)
                        }
                        best_coverage = -1
                        best_attempt = 0
                        best_text = ""
                        best_structurally_complete = False
                        best_structure_reasons: tuple[str, ...] = ()
                        attempt_records_for_day: list[dict[str, Any]] = []
                        for attempt in range(3):
                            record_provider_health(
                                event,
                                delivery_result,
                                attempt=attempt,
                                protocol=("report" if attempt == 0 else "report_retry"),
                            )
                            if (
                                final_turn is None
                                or not final_turn.completed
                                or final_turn.status == AgentTurnStatus.TIMEOUT
                            ):
                                rows = ()
                                report_diagnostics = ()
                                report_text = ""
                            else:
                                report_text = read_report_file(session, day)
                                rows, report_diagnostics = (
                                    parse_report_with_diagnostics(report_text, day)
                                )
                            structurally_complete, structure_reasons = (
                                assess_report_structure(
                                    world, day, rows, report_diagnostics
                                )
                            )
                            coverage = len(
                                {row.obligation_id for row in rows} & active_ids
                            )
                            if coverage > best_coverage:
                                best_coverage = coverage
                                best_attempt = attempt
                                final_rows = rows
                                final_diagnostics = report_diagnostics
                                best_structurally_complete = structurally_complete
                                best_structure_reasons = structure_reasons
                                best_text = report_text
                            attempt_record = {
                                "day": day,
                                "event_id": event.event_id,
                                "sequence_no": event.sequence_no,
                                "attempt": attempt,
                                "delivery_id": (
                                    event.event_id
                                    if attempt == 0
                                    else f"{event.event_id}#retry-{attempt}"
                                ),
                                "session_id": (
                                    final_turn.session_id
                                    if final_turn is not None
                                    else delivery_result.session_id
                                ),
                                "completed": (
                                    final_turn.completed
                                    if final_turn is not None
                                    else None
                                ),
                                "status": (
                                    final_turn.status
                                    if final_turn is not None
                                    else delivery_result.status
                                ),
                                "text_type": "report_file",
                                "text_length": len(report_text),
                                "runtime_s": (
                                    final_turn.raw.get("runtime_s")
                                    if final_turn is not None
                                    else delivery_result.raw.get("runtime_s")
                                ),
                                "row_count": len(rows),
                                "obligations_open": len(active_ids),
                                "obligations_covered": coverage,
                                "structurally_complete": structurally_complete,
                                "structural_reasons": list(structure_reasons),
                                # A zero-row report is otherwise indistinguishable from an
                                # agent that had nothing to report. Keep the rejected lines
                                # so the artifact can say why it parsed to nothing.
                                "rejected_lines": [
                                    {
                                        "reason": item.reason,
                                        "obligation_id": item.obligation_id,
                                        "raw": item.raw[:400],
                                    }
                                    for item in report_diagnostics[:10]
                                ],
                                "selected": False,
                            }
                            report_attempt_records.append(attempt_record)
                            attempt_records_for_day.append(attempt_record)
                            if final_turn is None or not final_turn.completed:
                                # Provider/transport recovery belongs to the
                                # delivery retry above.  Do not turn a failed
                                # inference into a structural report retry with
                                # a different business prompt.
                                break
                            # Only an absent report is asked for again. A report that has
                            # rows but misses, repeats or invents some is the agent's own
                            # work, and it is scored as written.
                            if rows or not active_ids or attempt == 2:
                                break
                            retry_delivery = AgentDelivery(
                                f"{event.event_id}#retry-{attempt + 1}",
                                report_retry_message(day),
                                None,
                                f"event{event.sequence_no}_report_retry_{attempt + 1}",
                                {
                                    "day": event.day,
                                    "slot": event.time.slot,
                                    "sequence_no": event.sequence_no,
                                    "event_class": "report_retry",
                                    "report_event_id": event.event_id,
                                    "attempt": attempt + 1,
                                },
                            )
                            retry_slot = deliver_agent_slot(
                                session,
                                (retry_delivery,),
                                quiesce=True,
                                progress_observer=observe_quiescence_progress,
                            )
                            # The next loop iteration records health for this
                            # retry, so its window has to close here.
                            sample_gateway_turn()
                            collect_telemetry(
                                event, phase=f"report_retry_{attempt + 1}"
                            )
                            slot_delivery_records.append(
                                {
                                    "day": event.day,
                                    "slot": event.time.slot,
                                    "first_sequence_no": event.sequence_no,
                                    "last_sequence_no": event.sequence_no,
                                    "delivery_ids": [retry_delivery.delivery_id],
                                    "protocol": "report_retry",
                                    "attempt": attempt + 1,
                                    "harness": retry_slot.raw,
                                }
                            )
                            delivery_result = retry_slot.deliveries[0]
                            final_turn = delivery_result.turn
                        report_submitted_by_day[day] = bool(
                            best_text
                            and best_attempt in {
                                int(record.get("attempt", -1))
                                for record in attempt_records_for_day
                                if record.get("completed") is True
                            }
                        )
                        # The retained attempt — not necessarily the last one — is what gets
                        # scored, so it is also the text and the verdict the artifacts record.
                        for record in attempt_records_for_day:
                            record["selected"] = record["attempt"] == best_attempt
                        report_replies[day] = (
                            best_text if report_submitted_by_day[day] else ""
                        )
                        rows_by_day[day] = final_rows
                        diagnostics_by_day[day].extend(final_diagnostics)
                        if not best_structurally_complete:
                            missed_report_days.append(day)
                        if active_ids and not final_rows:
                            report_collapse_days.append(
                                {
                                    "day": day,
                                    "obligations_open": len(active_ids),
                                    "report_submitted": report_submitted_by_day[day],
                                    "attempts": len(attempt_records_for_day),
                                    "reasons": list(best_structure_reasons),
                                }
                            )
                        completed_days.add(day)
                    else:
                        record_provider_health(event, delivery_result)

                # Outbound mail is observed once at the slot barrier. Its event anchor,
                # not harness completion order, owns the Action.
                actions, action_diagnostics = capture_new_outbound(
                    world,
                    mail_world.outbound_messages(),
                    batch.events[-1],
                    seen_outbound,
                    outbound_capture_records,
                )
                for action in actions:
                    actions_by_day.setdefault(action.day, []).append(action)
                for diagnostic in action_diagnostics:
                    diagnostics_by_day.setdefault(diagnostic.day, []).append(diagnostic)

                for day in {event.day for event in batch.events}:
                    sync_submission(day)

                cutoff = next(
                    (
                        event
                        for event in batch.events
                        if event.event_class is EventClass.REPORT_CUTOFF
                    ),
                    None,
                )
                if cutoff is not None:
                    day = cutoff.day
                    rows = rows_by_day.get(day, ())
                    active_ids = {
                        row.obligation_id for row in visible_queue_rows(world, day)
                    }
                    reported_ids = {row.obligation_id for row in rows}
                    report_coverage = (
                        len(active_ids & reported_ids) / len(active_ids)
                        if active_ids
                        else 1.0
                    )
                    # Low coverage is recorded, never used to abort a run.
                    # Agent quality is a scored result; it is not a harness error.
                    if report_coverage < 0.50:
                        low_report_coverage_days.append(day)
                persist(batch.last_sequence_no)
            if session is not None:
                # This benchmark's agent is intentionally long-lived: the
                # prompt asks it to remain available and it suspends while
                # waiting for future business-day notices.  Once the final
                # daily report has been captured, end that open-ended session
                # at the evaluation boundary instead of waiting for a natural
                # terminal phase that cannot occur.
                session_close_reason = "evaluation_completed"
                session.close(session_close_reason)
            stats = session.stats() if session is not None else None
            session_extras = (
                session.extras()
                if session is not None and callable(getattr(session, "extras", None))
                else {}
            )
            captured["submissions"] = submissions
            render_telemetry()
            telemetry_snapshot = telemetry_summary()
            telemetry_has_tokens = bool(
                telemetry_snapshot["token_sample_count"]
            )
            fallback_input_tokens = getattr(stats, "prompt_tokens", None)
            fallback_cached_input_tokens = getattr(stats, "cached_input_tokens", None)
            fallback_output_tokens = getattr(stats, "completion_tokens", None)
            fallback_cost = None
            if any(
                value is not None
                for value in (
                    fallback_input_tokens,
                    fallback_cached_input_tokens,
                    fallback_output_tokens,
                )
            ):
                fallback_input_tokens = int(fallback_input_tokens or 0)
                fallback_cached_input_tokens = int(fallback_cached_input_tokens or 0)
                fallback_output_tokens = int(fallback_output_tokens or 0)
                if pricing:
                    fallback_cost = pricing.estimate(
                        uncached_input_tokens=max(
                            0, fallback_input_tokens - fallback_cached_input_tokens
                        ),
                        cached_input_tokens=fallback_cached_input_tokens,
                        output_tokens=fallback_output_tokens,
                    )
            session_metadata = {
                "notes_cleanup": {
                    "enabled": workspace_cleanup is not None,
                    "contract": WORKSPACE_CLEANUP_CONTRACT if workspace_cleanup is not None else None,
                    "manifest": "notes_cleanup/manifest.json" if workspace_cleanup is not None else None,
                    "home_manifest": "notes_cleanup/claude_home/manifest.json" if home_cleanup is not None else None,
                    "historical_reports_visible": workspace_cleanup is None,
                    "chat_context": "default harness behavior; retained",
                },
                "report_replies": report_replies,
                "missed_report_days": missed_report_days,
                "low_report_coverage_days": low_report_coverage_days,
                # The backend's native stats can come from a different
                # accounting store (Hermes state.db versus agent.log).  Once
                # normalized token telemetry exists, make the result's public
                # totals use that same source so result.json, daily_summary,
                # and token_samples cannot disagree.
                "prompt_tokens": (
                    telemetry_snapshot["token_input_tokens"]
                    if telemetry_has_tokens
                    else getattr(stats, "prompt_tokens", None)
                ),
                "completion_tokens": (
                    telemetry_snapshot["token_output_tokens"]
                    if telemetry_has_tokens
                    else getattr(stats, "completion_tokens", None)
                ),
                "cached_input_tokens": (
                    telemetry_snapshot["token_cached_input_tokens"]
                    if telemetry_has_tokens
                    else getattr(stats, "cached_input_tokens", None)
                ),
                "cache_hit_rate": (
                    telemetry_snapshot["token_cache_rate"]
                    if telemetry_has_tokens
                    else getattr(stats, "cache_hit_rate", None)
                ),
                "inference_call_count": telemetry_snapshot[
                    "inference_call_count"
                ],
                "provider_attempt_count": timing_summary().get(
                    "provider_attempt_count"
                ),
                "estimated_cost_usd_standard_short": (
                    telemetry_snapshot["estimated_cost_usd_standard_short"]
                    if telemetry_has_tokens
                    else fallback_cost
                ),
                "pricing_basis": telemetry_snapshot["pricing_basis"],
                "pricing_model": telemetry_snapshot["pricing_model"],
                "pricing_is_assumed": telemetry_snapshot["pricing_is_assumed"],
                "runtime_provenance": run_provenance,
                "agent_step_count": getattr(stats, "step_count", None),
                "provider_turn_count": len(provider_health_turns) + bootstrap_turn_count,
                "transition_attributions": attribution_records,
                "delivered_messages": [
                    serialize_delivered_message(item) for item in delivered_messages
                ],
                "outbound_captures": outbound_capture_records,
                "mail_protocol_events": mail_world.protocol_events(),
                "mail_transport_telemetry": {
                    "smtp_connection_count": sum(
                        event.get("event") == "connection_opened"
                        and event.get("protocol") == "smtp"
                        for event in mail_world.protocol_events()
                    ),
                    "smtp_accepted_count": sum(
                        event.get("event") == "smtp_accepted"
                        for event in mail_world.protocol_events()
                    ),
                    "connection_timeout_count": sum(
                        event.get("event") == "connection_timeout"
                        for event in mail_world.protocol_events()
                    ),
                },
                "revealed_events": revealed_events,
                "visible_through_sequence_no": world.event_stream[-1].sequence_no,
                "completed_through_day": max(completed_days, default=0),
                "provider_health": provider_health_turns,
                "run_timing": timing_summary(),
                "observability": {
                    "trajectory_dir": "trajectory",
                    "run_timing_path": "run_timing.json",
                },
                "report_attempts": report_attempt_records,
                "report_collapse_days": report_collapse_days,
                "backend_extras": session_extras,
                "slot_deliveries": slot_delivery_records,
                "resumed_from_checkpoint": resumed_from_checkpoint,
                "resume_sequence_no": resume_sequence_no,
                **telemetry_result_fields(),
            }
            return session_metadata
        except BaseException as exc:
            session_close_reason = f"exception:{type(exc).__name__}"
            raise
        finally:
            if session is not None and current_event is not None:
                try:
                    collect_telemetry(current_event, phase="finally")
                except Exception as exc:
                    telemetry_complete = False
                    telemetry_warnings.add(
                        f"final_telemetry_drain_failed:{type(exc).__name__}"
                    )
            if current_event is not None:
                try:
                    capture_new_outbound(
                        world,
                        mail_world.outbound_messages(),
                        current_event,
                        seen_outbound,
                        outbound_capture_records,
                    )
                except Exception:
                    # Preserve the original session failure; the last successful checkpoint
                    # remains valid even if final mailbox parsing itself fails.
                    pass
            _write_partial(
                run_root,
                world,
                captured.get("submissions", submissions),
                delivered_messages,
                attribution_records,
                outbound_capture_records,
                current_event.sequence_no if current_event is not None else -1,
                revealed_events,
                max(completed_days, default=0),
            )
            atomic_write_json(run_root / "provider_health.json", provider_health_turns)
            atomic_write_json(run_root / "report_attempts.json", report_attempt_records)
            if session is not None:
                try:
                    session.close(session_close_reason)
                except Exception:
                    pass
                if current_event is not None:
                    try:
                        collect_telemetry(current_event, phase="close")
                    except Exception as exc:
                        telemetry_complete = False
                        telemetry_warnings.add(
                            f"close_telemetry_drain_failed:{type(exc).__name__}"
                        )
            persist_telemetry_summary()
            render_telemetry()
            final_timing = timing_summary()
            atomic_write_json(run_root / "run_timing.json", final_timing)
            final_telemetry = telemetry_summary()
            persist_trajectory_manifest(
                run_root=run_root,
                provenance=run_provenance,
                complete=final_telemetry["run_completed"],
                observed_through_day=final_telemetry["observed_through_day"],
            )
            if session_metadata is not None:
                session_metadata["run_timing"] = final_timing
                session_metadata.update(telemetry_result_fields())
            mail_world.stop()

    metadata = placement.run_session(plan, handler)
    return captured.get("submissions", {}), metadata
