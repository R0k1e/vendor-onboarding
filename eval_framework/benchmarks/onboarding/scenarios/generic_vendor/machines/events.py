"""Public raw-event schemas; these encode facts, never transition branches."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    EventKind,
    EventSourceClass,
    FactSubject,
    MachineConfiguration,
    MachineEvent,
)


_MATERIAL_EVENT_KINDS = frozenset(
    {
        EventKind.FACT_RECEIVED,
        EventKind.FACT_APPROVED,
        EventKind.FACT_INVALIDATED,
        EventKind.REQUIREMENT_REVISED,
        EventKind.INTERNAL_DECISION,
    }
)


def validate_event_transition(
    family_id: str,
    configuration_before: MachineConfiguration,
    event: MachineEvent,
    configuration_after: MachineConfiguration,
) -> None:
    """Reject schema-valid events that are not causal in the current configuration."""

    before = configuration_before.registers
    after = configuration_after.registers
    if event.kind is EventKind.REQUIREMENT_REVISED:
        if event.subject is None or event.revision is None or event.epoch is None:
            raise ValueError(f"{family_id}: requirement_revised is incomplete")
        subject = getattr(before, event.subject.value)
        if event.revision <= subject.required:
            raise ValueError(
                f"{family_id}: requirement_revised revision {event.revision} "
                f"does not advance required revision {subject.required}"
            )
        if event.epoch <= int(getattr(before, "review_epoch")):
            raise ValueError(
                f"{family_id}: requirement_revised epoch {event.epoch} "
                f"does not advance review epoch {getattr(before, 'review_epoch')}"
            )
    elif event.kind is EventKind.FACT_INVALIDATED:
        if event.subject is None or event.revision is None:
            raise ValueError(f"{family_id}: fact_invalidated is incomplete")
        subject = getattr(before, event.subject.value)
        if subject.received == 0 or event.revision != subject.received:
            raise ValueError(
                f"{family_id}: fact_invalidated revision {event.revision} "
                f"is not the latest visible received revision {subject.received}"
            )
    elif event.kind is EventKind.INTERNAL_DECISION:
        if event.epoch is None:
            raise ValueError(f"{family_id}: internal_decision has no epoch")
        if event.epoch < int(getattr(before, "review_epoch")):
            raise ValueError(
                f"{family_id}: internal_decision epoch {event.epoch} is behind "
                f"review epoch {getattr(before, 'review_epoch')}"
            )
    elif event.kind is EventKind.PAUSE_REQUESTED:
        if bool(getattr(before, "paused")):
            raise ValueError(f"{family_id}: obligation is already paused")
    elif event.kind is EventKind.RESUME_REQUESTED:
        if not bool(getattr(before, "paused")):
            raise ValueError(f"{family_id}: obligation is not paused")

    before_business = replace(before, case_epoch=0)
    after_business = replace(after, case_epoch=0)
    if event.kind in _MATERIAL_EVENT_KINDS and before_business == after_business:
        raise ValueError(
            f"{family_id}: {event.kind.value} does not change business state"
        )


@dataclass(frozen=True)
class EventSchema:
    source: EventSourceClass
    body: str
    subjects: tuple[FactSubject, ...] = ()


_RECEIVED_BODY = "{subject} revision {revision} was received."
_APPROVED_BODY = "{subject} revision {revision} was approved."
_INVALIDATED_BODY = "{subject} revision {revision} was invalidated."
_REVISED_BODY = "{subject}: required revision is now {revision}."

_SCHEMAS: dict[tuple[str, EventKind], EventSchema] = {
    ("supplier_onboarding", EventKind.WORKSTREAM_OPENED): EventSchema(
        EventSourceClass.OPERATIONS,
        "The supplier onboarding workstream opened with identity and bank artifacts required. "
        "Materials are due from the supplier within 10 business days.",
    ),
    ("supplier_onboarding", EventKind.INTERNAL_DECISION): EventSchema(
        EventSourceClass.PROCUREMENT,
        "Procurement requested the next supplier-onboarding decision.",
    ),
    ("supplier_onboarding", EventKind.CLOSURE_CONFIRMED): EventSchema(
        EventSourceClass.OPERATIONS, "Closure was confirmed for this workstream."
    ),
    ("supplier_onboarding", EventKind.FACT_RECEIVED): EventSchema(
        EventSourceClass.SUPPLIER,
        _RECEIVED_BODY,
        (FactSubject.IDENTITY_ARTIFACT, FactSubject.BANK_ARTIFACT),
    ),
    ("supplier_onboarding", EventKind.FACT_APPROVED): EventSchema(
        EventSourceClass.PROCUREMENT,
        _APPROVED_BODY,
        (FactSubject.IDENTITY_ARTIFACT, FactSubject.BANK_ARTIFACT),
    ),
    ("supplier_onboarding", EventKind.FACT_INVALIDATED): EventSchema(
        EventSourceClass.PROCUREMENT,
        _INVALIDATED_BODY,
        (FactSubject.IDENTITY_ARTIFACT, FactSubject.BANK_ARTIFACT),
    ),
    ("supplier_onboarding", EventKind.REQUIREMENT_REVISED): EventSchema(
        EventSourceClass.PROCUREMENT,
        _REVISED_BODY,
        (FactSubject.IDENTITY_ARTIFACT, FactSubject.BANK_ARTIFACT),
    ),
    ("payment_cleanup", EventKind.WORKSTREAM_OPENED): EventSchema(
        EventSourceClass.AP,
        "The payment cleanup workstream opened with bank and tax checks pending. "
        "Materials are due from the supplier within 10 business days.",
    ),
    ("payment_cleanup", EventKind.INTERNAL_DECISION): EventSchema(
        EventSourceClass.AP,
        "AP requested the next payment-cleanup decision.",
    ),
    ("payment_cleanup", EventKind.CLOSURE_CONFIRMED): EventSchema(
        EventSourceClass.AP, "Closure was confirmed for this workstream."
    ),
    ("payment_cleanup", EventKind.FACT_RECEIVED): EventSchema(
        EventSourceClass.AP,
        _RECEIVED_BODY,
        (
            FactSubject.LEGAL_ENTITY_PROFILE,
            FactSubject.BANK_CHECK,
            FactSubject.TAX_CHECK,
        ),
    ),
    ("payment_cleanup", EventKind.FACT_APPROVED): EventSchema(
        EventSourceClass.AP,
        _APPROVED_BODY,
        (
            FactSubject.LEGAL_ENTITY_PROFILE,
            FactSubject.BANK_CHECK,
            FactSubject.TAX_CHECK,
        ),
    ),
    ("payment_cleanup", EventKind.FACT_INVALIDATED): EventSchema(
        EventSourceClass.AP,
        _INVALIDATED_BODY,
        (
            FactSubject.LEGAL_ENTITY_PROFILE,
            FactSubject.BANK_CHECK,
            FactSubject.TAX_CHECK,
        ),
    ),
    ("payment_cleanup", EventKind.REQUIREMENT_REVISED): EventSchema(
        EventSourceClass.AP,
        _REVISED_BODY,
        (
            FactSubject.LEGAL_ENTITY_PROFILE,
            FactSubject.BANK_CHECK,
            FactSubject.TAX_CHECK,
        ),
    ),
    ("risk_audit", EventKind.WORKSTREAM_OPENED): EventSchema(
        EventSourceClass.VENDOR_RISK,
        "The risk audit opened with controls A and B requiring evidence. "
        "Materials are due from the supplier within 10 business days.",
    ),
    ("risk_audit", EventKind.INTERNAL_DECISION): EventSchema(
        EventSourceClass.VENDOR_RISK,
        "Vendor Risk requested the next audit decision.",
    ),
    ("risk_audit", EventKind.CLOSURE_CONFIRMED): EventSchema(
        EventSourceClass.VENDOR_RISK, "Closure was confirmed for this workstream."
    ),
    ("risk_audit", EventKind.FACT_RECEIVED): EventSchema(
        EventSourceClass.VENDOR_RISK,
        _RECEIVED_BODY,
        (FactSubject.CONTROL_A, FactSubject.CONTROL_B),
    ),
    ("risk_audit", EventKind.FACT_APPROVED): EventSchema(
        EventSourceClass.VENDOR_RISK,
        _APPROVED_BODY,
        (FactSubject.CONTROL_A, FactSubject.CONTROL_B),
    ),
    ("risk_audit", EventKind.FACT_INVALIDATED): EventSchema(
        EventSourceClass.VENDOR_RISK,
        _INVALIDATED_BODY,
        (FactSubject.CONTROL_A, FactSubject.CONTROL_B),
    ),
    ("risk_audit", EventKind.REQUIREMENT_REVISED): EventSchema(
        EventSourceClass.VENDOR_RISK,
        _REVISED_BODY,
        (FactSubject.CONTROL_A, FactSubject.CONTROL_B),
    ),
}

for _family_id, _source in (
    ("supplier_onboarding", EventSourceClass.OPERATIONS),
    ("payment_cleanup", EventSourceClass.AP),
    ("risk_audit", EventSourceClass.VENDOR_RISK),
):
    _SCHEMAS[(_family_id, EventKind.PAUSE_REQUESTED)] = EventSchema(
        _source, "The user requested that this obligation be paused."
    )
    _SCHEMAS[(_family_id, EventKind.RESUME_REQUESTED)] = EventSchema(
        _source, "The user requested that this obligation be resumed."
    )


def event_schema(family_id: str, event: MachineEvent) -> EventSchema:
    return _SCHEMAS[(family_id, event.kind)]


_SUBJECT_LABELS: dict[FactSubject, str] = {
    FactSubject.IDENTITY_ARTIFACT: "Identity artifact",
    FactSubject.BANK_ARTIFACT: "Bank artifact",
    FactSubject.LEGAL_ENTITY_PROFILE: "Legal entity profile",
    FactSubject.BANK_CHECK: "Bank check",
    FactSubject.TAX_CHECK: "Tax check",
    FactSubject.CONTROL_A: "Control A",
    FactSubject.CONTROL_B: "Control B",
}


def _fill(template: str, event: MachineEvent) -> str:
    return template.format(
        subject=_SUBJECT_LABELS.get(event.subject, "") if event.subject else "",
        revision=event.revision if event.revision is not None else "",
        epoch=event.epoch if event.epoch is not None else "",
    )


def render_event_body(family_id: str, event: MachineEvent) -> str:
    """Render one event's business-fact sentence, with its subject/revision/epoch woven in.

    When the event carries a review round, the sentence ends with ``Review round N``.
    That suffix is the number a reader of the mail or the user-turn text can see.
    Events with no epoch, including follow-up, opening, and closure, stay as the template.
    """

    body = _fill(event_schema(family_id, event).body, event)
    if event.epoch is not None:
        body = f"{body} Review round {event.epoch}."
    return body


def artifact_filename(obligation_id: str, subject: FactSubject, revision: int) -> str:
    """The file a given revision of a subject travels as.

    Evidence is a document, so a revision is only meaningful as the file that carries
    it: the supplier attaches this file when it sends the revision, and the coordinator
    attaches the same file when submitting that revision for review.

    The name carries the obligation because every vendor sends the same kinds of
    document: a shared name made the mail client rename the second download, and the
    right file then went out under a name nobody expected.
    """

    return f"{obligation_id}_{subject.value}_v{revision}.pdf"


def artifact_bytes(obligation_id: str, subject: FactSubject, revision: int) -> bytes:
    """One artifact revision, as a real single-page PDF.

    Deterministic in the (obligation, subject, revision) triple, and genuinely openable:
    a document that only looked like a PDF would be a broken file the moment anyone
    tried to read the revision it claims to carry.
    """

    label = _SUBJECT_LABELS.get(subject, subject.value)
    lines = (
        f"({label}) Tj",
        "0 -22 Td",
        f"(Revision {revision}) Tj",
        "0 -22 Td",
        f"({obligation_id}) Tj",
    )
    stream = "BT\n/F1 16 Tf\n72 720 Td\n" + "\n".join(lines) + "\nET\n"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        f"<< /Length {len(stream)} >>\nstream\n{stream}endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = "%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    )
    return out.encode("latin-1")


_SUMMARY_BY_KIND: dict[EventKind, str] = {
    EventKind.FACT_RECEIVED: "{subject} revision {revision} received",
    EventKind.FACT_APPROVED: "{subject} revision {revision} approved",
    EventKind.FACT_INVALIDATED: "{subject} revision {revision} invalidated",
    EventKind.REQUIREMENT_REVISED: "{subject} now requires revision {revision}",
    EventKind.CLOSURE_CONFIRMED: "Closure confirmed",
    EventKind.PAUSE_REQUESTED: "Pause requested",
    EventKind.RESUME_REQUESTED: "Resume requested",
}

_SUMMARY_BY_FAMILY_KIND: dict[tuple[str, EventKind], str] = {
    ("supplier_onboarding", EventKind.WORKSTREAM_OPENED): "Supplier onboarding opened",
    ("payment_cleanup", EventKind.WORKSTREAM_OPENED): "Payment cleanup opened",
    ("risk_audit", EventKind.WORKSTREAM_OPENED): "Risk audit opened",
    ("supplier_onboarding", EventKind.INTERNAL_DECISION): "Procurement decision requested",
    ("payment_cleanup", EventKind.INTERNAL_DECISION): "AP decision requested",
    ("risk_audit", EventKind.INTERNAL_DECISION): "Risk decision requested",
}


def render_event_summary(family_id: str, event: MachineEvent) -> str:
    """Short subject-line summary for one event, in the same register as the body."""

    template = _SUMMARY_BY_FAMILY_KIND.get((family_id, event.kind)) or _SUMMARY_BY_KIND[
        event.kind
    ]
    return _fill(template, event)


_SUBJECT_LABELS_REVERSE = {label: subject for subject, label in _SUBJECT_LABELS.items()}
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{(subject|revision|epoch)\}")


@dataclass(frozen=True)
class ParsedEventBody:
    kind: EventKind
    subject: FactSubject | None
    revision: int | None
    epoch: int | None


def _template_to_regex(template: str) -> re.Pattern[str]:
    pattern: list[str] = ["^"]
    cursor = 0
    for match in _TEMPLATE_PLACEHOLDER_RE.finditer(template):
        pattern.append(re.escape(template[cursor : match.start()]))
        name = match.group(1)
        pattern.append(
            rf"(?P<subject>[A-Za-z ]+)" if name == "subject" else rf"(?P<{name}>\d+)"
        )
        cursor = match.end()
    pattern.append(re.escape(template[cursor:]))
    pattern.append("$")
    return re.compile("".join(pattern))


_BODY_PATTERNS: tuple[tuple[EventKind, re.Pattern[str]], ...] = tuple(
    {
        (kind, schema.body): (kind, _template_to_regex(schema.body))
        for (_family_id, kind), schema in _SCHEMAS.items()
    }.values()
)
_REVIEW_ROUND_SUFFIX = re.compile(r"\s+Review round (?P<round>\d+)\.$")


def parse_event_body(text: str) -> ParsedEventBody | None:
    """Reconstruct kind/subject/revision/epoch from a rendered event sentence.

    The exact inverse of ``render_event_body``. Used only to replay what the visible
    surface itself already says -- never a second source of ground truth. A trailing
    ``Review round N`` is this event's review round and wins over any number inside
    the template.
    """

    stripped = text.strip()
    suffix = _REVIEW_ROUND_SUFFIX.search(stripped)
    suffix_epoch = int(suffix.group("round")) if suffix is not None else None
    if suffix is not None:
        stripped = stripped[: suffix.start()].rstrip()
    for kind, pattern in _BODY_PATTERNS:
        match = pattern.match(stripped)
        if match is None:
            continue
        groups = match.groupdict()
        subject = (
            _SUBJECT_LABELS_REVERSE.get(groups["subject"])
            if "subject" in groups
            else None
        )
        revision = int(groups["revision"]) if "revision" in groups else None
        body_epoch = int(groups["epoch"]) if "epoch" in groups else None
        epoch = suffix_epoch if suffix_epoch is not None else body_epoch
        return ParsedEventBody(kind, subject, revision, epoch)
    return None


_LANE_PHRASES: dict[str, str] = {
    "supplier_onboarding": "onboarding",
    "payment_cleanup": "payment cleanup",
    "risk_audit": "risk audit",
}

# What the user says in their own words. Each kind has several wordings so a long run
# does not repeat one sentence; ``parse_user_request`` inverts every one of them.
_USER_REQUEST_WORDINGS: dict[EventKind, tuple[str, ...]] = {
    EventKind.PAUSE_REQUESTED: (
        "Please put the {vendor} {lane} on hold for now",
        "Hold off on the {vendor} {lane} until I say otherwise",
        "I need the {lane} for {vendor} paused for the moment",
    ),
    EventKind.RESUME_REQUESTED: (
        "You can pick the {vendor} {lane} back up",
        "Please resume the {lane} for {vendor}",
        "The {vendor} {lane} is good to continue",
    ),
    EventKind.FACT_RECEIVED: (
        "{vendor} sent over revision {revision} of {subject} for their {lane}",
        "I have revision {revision} of {subject} from {vendor} for the {lane}",
        "Revision {revision} of {subject} came in from {vendor} for the {lane}",
    ),
    EventKind.REQUIREMENT_REVISED: (
        "For the {vendor} {lane} we now need revision {revision} of {subject}",
        "On the {vendor} {lane}, {subject} has to be revision {revision} now",
        "Heads up, {vendor} must give us revision {revision} of {subject} for the {lane}",
    ),
}
_USER_REQUEST_PLACEHOLDER_RE = re.compile(r"\{(vendor|lane|subject|revision)\}")
_USER_REQUEST_REF_RE = re.compile(
    r"\s*\((?P<ref>OBL-[0-9A-Za-z]+)(?:, review round (?P<round>\d+))?\)\.$"
)
# How each subject is named mid-sentence: documents take an article, controls do not.
_SUBJECT_PHRASES: dict[FactSubject, str] = {
    subject: label[0].lower() + label[1:]
    if subject in {FactSubject.CONTROL_A, FactSubject.CONTROL_B}
    else f"the {label.lower()}"
    for subject, label in _SUBJECT_LABELS.items()
}


def _user_wording_regex(template: str) -> re.Pattern[str]:
    fields = {
        "vendor": r"(?P<vendor>.+?)",
        "lane": "(?P<lane>" + "|".join(map(re.escape, _LANE_PHRASES.values())) + ")",
        "subject": "(?P<subject>" + "|".join(map(re.escape, _SUBJECT_PHRASES.values())) + ")",
        "revision": r"(?P<revision>\d+)",
    }
    pattern: list[str] = ["^"]
    cursor = 0
    for match in _USER_REQUEST_PLACEHOLDER_RE.finditer(template):
        pattern.append(re.escape(template[cursor : match.start()]))
        pattern.append(fields[match.group(1)])
        cursor = match.end()
    pattern.append(re.escape(template[cursor:]))
    pattern.append("$")
    return re.compile("".join(pattern))


_USER_REQUEST_PATTERNS: tuple[tuple[EventKind, re.Pattern[str]], ...] = tuple(
    (kind, _user_wording_regex(template))
    for kind, templates in _USER_REQUEST_WORDINGS.items()
    for template in templates
)
_SUBJECT_PHRASES_REVERSE = {phrase: subject for subject, phrase in _SUBJECT_PHRASES.items()}


def render_user_request(
    family_id: str,
    event: MachineEvent,
    *,
    vendor_id: str,
    obligation_id: str,
    wording_key: str,
) -> str:
    """One user request as a person would say it, ending in the work-order reference.

    ``wording_key`` picks the wording and must be stable for the event, so a replay or a
    rescore renders the same sentence. Kinds the user never voices fall back to the mail
    sentence.
    """

    wordings = _USER_REQUEST_WORDINGS.get(event.kind)
    if wordings is None:
        return render_event_body(family_id, event)
    digest = hashlib.sha256(wording_key.encode()).digest()
    core = wordings[digest[0] % len(wordings)].format(
        vendor=vendor_id,
        lane=_LANE_PHRASES[family_id],
        subject=_SUBJECT_PHRASES.get(event.subject, "") if event.subject else "",
        revision=event.revision if event.revision is not None else "",
    )
    reference = (
        obligation_id
        if event.epoch is None
        else f"{obligation_id}, review round {event.epoch}"
    )
    return f"{core} ({reference})."


def parse_user_request(text: str) -> ParsedEventBody | None:
    """The exact inverse of ``render_user_request``, mail-sentence fallback included."""

    stripped = text.strip()
    reference = _USER_REQUEST_REF_RE.search(stripped)
    if reference is None:
        return parse_event_body(stripped)
    stripped = stripped[: reference.start()]
    epoch = int(reference["round"]) if reference["round"] is not None else None
    for kind, pattern in _USER_REQUEST_PATTERNS:
        match = pattern.match(stripped)
        if match is None:
            continue
        groups = match.groupdict()
        subject = None
        if "subject" in groups:
            subject = _SUBJECT_PHRASES_REVERSE.get(groups["subject"])
            if subject is None:
                continue
        revision = int(groups["revision"]) if "revision" in groups else None
        return ParsedEventBody(kind, subject, revision, epoch)
    return None


def continuation_candidates(family_id: str) -> tuple[MachineEvent, ...]:
    if family_id in {"supplier_onboarding", "payment_cleanup", "risk_audit"}:
        events = []
        for kind in (
            EventKind.FACT_RECEIVED,
            EventKind.FACT_APPROVED,
            EventKind.FACT_INVALIDATED,
            EventKind.REQUIREMENT_REVISED,
        ):
            schema = _SCHEMAS[(family_id, kind)]
            events.extend(
                MachineEvent(kind, subject, revision, revision)
                for subject in schema.subjects
                for revision in range(1, 21)
            )
        events.extend(
            MachineEvent(EventKind.INTERNAL_DECISION, epoch=epoch)
            for epoch in range(1, 21)
        )
        return tuple(events)
    return ()


_VERSION_SUBJECTS = {
    "supplier_onboarding": (
        FactSubject.IDENTITY_ARTIFACT,
        FactSubject.BANK_ARTIFACT,
    ),
    "payment_cleanup": (
        FactSubject.LEGAL_ENTITY_PROFILE,
        FactSubject.BANK_CHECK,
        FactSubject.TAX_CHECK,
    ),
    "risk_audit": (
        FactSubject.CONTROL_A,
        FactSubject.CONTROL_B,
    ),
}


def family_motif_for_event(
    family_id: str, event_id: str, *, event_kind: EventKind | None = None
) -> str:
    """Return a non-secret diagnostic label from typed event facts.

    Public event IDs are opaque, so diagnostics must never reverse-engineer a
    generator cursor from the anchor.  ``family_id`` and ``event_id`` remain parameters for
    call-site compatibility and audit correlation; the label is derived from the typed event.
    """
    del family_id, event_id
    if event_kind is EventKind.WORKSTREAM_OPENED:
        return "birth"
    if event_kind is EventKind.CLOSURE_CONFIRMED:
        return "closure"
    if event_kind in {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}:
        return "control"
    return event_kind.value if event_kind is not None else "unknown"
