"""Benchmark-neutral agent session contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
import random
import time
from typing import Any, Protocol



class AgentTurnStatus(StrEnum):
    """Closed disposition vocabulary for one benchmark delivery."""

    VISIBLE_REPLY = "visible_reply"
    SILENT_WAIT = "silent_wait"
    AGENT_FAILED = "agent_failed"
    CANCELLED = "cancelled"
    TRANSPORT_ERROR = "transport_error"
    TIMEOUT = "timeout"
    # The runtime reached us, and the *model provider behind it* refused to
    # answer -- credits exhausted, key rejected, quota wall, provider outage.
    # It is deliberately not TRANSPORT_ERROR: hermes answers HTTP 200 on this
    # path (`hermes_backend.HermesSession.send`), so "the transport failed" is
    # a false statement about a run whose transport worked perfectly.  It is
    # deliberately not AGENT_FAILED either, because that is the one fatal
    # status the benchmark adapter reports as `agent_failed` rather than
    # `infrastructure_invalid` (`vendor_onboarding_adapter.py:515-520`), and
    # a provider outage is not the agent's work.  The value is spelled
    # `provider_error` because that name is already the driver's generic
    # provider-failure status (`simulator._INFRASTRUCTURE_FAILURE_STATUSES`),
    # so promoting it into the closed vocabulary needs no driver change.
    PROVIDER_ERROR = "provider_error"


class NativeLifecycleStatus(StrEnum):
    """Backend-native lifecycle state observed after a turn."""

    IDLE = "idle"
    WAITING = "waiting"
    RUNNING = "running"
    FATAL = "fatal"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NativeLifecycle:
    """Auditable native lifecycle observation for one agent turn."""

    status: NativeLifecycleStatus
    source: str
    session_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class QuiescenceStatus(StrEnum):
    """Backend-neutral result of one continuation observation."""

    PROGRESS = "progress"
    IDLE = "idle"
    FATAL = "fatal"
    TIMEOUT = "timeout"

ProgressObserver = Callable[["AgentDelivery", "AgentTurn", int], bool]


FATAL_AGENT_TURN_STATUSES = frozenset(
    {
        AgentTurnStatus.AGENT_FAILED,
        AgentTurnStatus.CANCELLED,
        AgentTurnStatus.TRANSPORT_ERROR,
        AgentTurnStatus.TIMEOUT,
        AgentTurnStatus.PROVIDER_ERROR,
    }
)


def is_fatal_agent_turn_status(status: str | None) -> bool:
    return status in FATAL_AGENT_TURN_STATUSES


@dataclass
class AgentTurn:
    """One user-visible interaction turn with an agent backend."""

    completed: bool
    text: str = ""
    session_id: str | None = None
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def native_lifecycle_from_turn(
    turn: AgentTurn | None,
    *,
    source: str,
) -> NativeLifecycle:
    """Normalize a backend's native terminal state without inspecting reply text."""

    if turn is None:
        return NativeLifecycle(NativeLifecycleStatus.UNKNOWN, source)

    raw = turn.raw if isinstance(turn.raw, dict) else {}
    native = raw.get("native_lifecycle")
    if isinstance(native, dict):
        state = str(native.get("state") or native.get("status") or "").lower()
        state_map = {
            "idle": NativeLifecycleStatus.IDLE,
            "completed": NativeLifecycleStatus.IDLE,
            "complete": NativeLifecycleStatus.IDLE,
            "end_turn": NativeLifecycleStatus.IDLE,
            "ended": NativeLifecycleStatus.IDLE,
            "running": NativeLifecycleStatus.RUNNING,
            "active": NativeLifecycleStatus.RUNNING,
            "queued": NativeLifecycleStatus.RUNNING,
            "fatal": NativeLifecycleStatus.FATAL,
            "failed": NativeLifecycleStatus.FATAL,
            "cancelled": NativeLifecycleStatus.FATAL,
            "canceled": NativeLifecycleStatus.FATAL,
        }
        normalized = state_map.get(state)
        if normalized is not None:
            return NativeLifecycle(
                normalized,
                str(native.get("source") or source),
                turn.session_id,
                dict(native),
            )

    status = turn.status.value if isinstance(turn.status, StrEnum) else turn.status
    if status in FATAL_AGENT_TURN_STATUSES or not turn.completed:
        lifecycle_status = NativeLifecycleStatus.FATAL
    else:
        # All four production adapters expose a synchronous native terminal event
        # (or process completion) before returning a completed AgentTurn. A visible
        # reply is still a terminal turn; its text is not a lifecycle signal.
        lifecycle_status = NativeLifecycleStatus.IDLE
    return NativeLifecycle(lifecycle_status, source, turn.session_id)


@dataclass(frozen=True)
class AgentDelivery:
    """One independently anchored input inside a logical delivery slot."""

    delivery_id: str
    message: str
    timeout_s: float | None = None
    label: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeliveryRetryPolicy:
    """Bounded exponential retry policy for one logical delivery."""

    max_retries: int = 2
    base_delay_s: float = 1.0
    max_delay_s: float = 16.0
    jitter_ratio: float = 0.1
    sleep_fn: Callable[[float], None] = time.sleep
    random_fn: Callable[[], float] = random.random

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.base_delay_s < 0 or self.max_delay_s < 0:
            raise ValueError("retry delays must be non-negative")
        if self.max_delay_s < self.base_delay_s:
            raise ValueError("max_delay_s must be at least base_delay_s")
        if not 0 <= self.jitter_ratio <= 1:
            raise ValueError("jitter_ratio must be between 0 and 1")

    def delay_s(self, retry_number: int) -> float:
        """Return the delay before retry ``retry_number`` (1-based)."""

        if retry_number < 1:
            raise ValueError("retry_number must be positive")
        exponential = min(
            self.max_delay_s,
            self.base_delay_s * (2 ** (retry_number - 1)),
        )
        if exponential == 0 or self.jitter_ratio == 0:
            return exponential
        jitter = (self.random_fn() * 2.0 - 1.0) * self.jitter_ratio
        return max(0.0, min(self.max_delay_s, exponential * (1.0 + jitter)))


@dataclass
class AgentDeliveryResult:
    """Harness disposition for one input; producing a completed turn is optional."""

    delivery_id: str
    turn: AgentTurn | None = None
    session_id: str | None = None
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentSlotResult:
    """Harness-owned delivery dispositions for one submitted slot."""

    deliveries: tuple[AgentDeliveryResult, ...]
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentStats:
    """Backend-normalized counters without changing backend step semantics."""

    step_count: int | None = None
    step_source: str | None = None
    llm_calls: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    token_source: str | None = None
    cached_input_tokens: int | None = None
    cache_hit_rate: float | None = None
    cache_source: str | None = None
    token_stats_warning: str | None = None
    total_cost: Any = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContextCompactionEvent:
    """One backend-authoritative context compaction boundary."""

    event_id: str
    session_id: str | None = None
    native_order: int = 0
    observed_at: str | None = None
    trigger: str | None = None
    tokens_before: int | None = None
    tokens_after: int | None = None
    duration_ms: int | None = None
    token_measurement: str = "unavailable"
    source: str = "unknown"


@dataclass(frozen=True)
class TokenUsageSample:
    """One backend-reported token observation without benchmark-time attribution."""

    sample_id: str
    session_id: str | None = None
    native_order: int = 0
    observed_at: str | None = None
    granularity: str = "llm_call"
    # Number of provider/model requests represented by this observation.
    # Most backends emit one sample per request; a harness may instead return
    # one aggregate usage object for several internal inference iterations.
    inference_call_count: int = 1
    context_tokens: int | None = None
    context_window: int | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    cumulative_input_tokens: int | None = None
    cumulative_cached_input_tokens: int | None = None
    cumulative_output_tokens: int | None = None
    token_measurement: str = "unavailable"
    source: str = "unknown"


@dataclass(frozen=True)
class AgentTelemetryBatch:
    """New telemetry since the preceding drain call."""

    context_supported: bool = False
    token_supported: bool = False
    complete: bool = True
    context_events: tuple[ContextCompactionEvent, ...] = ()
    token_samples: tuple[TokenUsageSample, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass
class ConversationInputAck:
    """Result of posting one benchmark-visible input into a conversation."""

    accepted: bool
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationOutput:
    """One benchmark-visible output polled from a conversation."""

    completed: bool
    text: str = ""
    status: str | None = None
    cursor: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class AgentSession(Protocol):
    """Common session surface consumed by benchmark drivers."""

    def send_user_message(
        self,
        message: str,
        *,
        timeout_s: float | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentTurn:
        """Deliver a user message and return the agent's visible reply."""

    def wait_user_visible_message(
        self,
        *,
        timeout_s: float | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentTurn:
        """Wait for a backend-originated user-visible reply."""

    def native_lifecycle(self) -> NativeLifecycle:
        """Return the backend-native lifecycle state of the latest turn."""

    def deliver_slot(
        self,
        deliveries: tuple[AgentDelivery, ...],
        *,
        quiesce: bool = False,
        progress_observer: ProgressObserver | None = None,
    ) -> AgentSlotResult:
        """Accept one slot; topology, blocking, and delivery-to-turn mapping are harness-owned."""

    def stats(self) -> AgentStats:
        """Return backend-owned stats for the session."""

    def drain_telemetry(self) -> AgentTelemetryBatch:
        """Return backend-native telemetry not returned by prior drains."""

    def extras(self) -> dict[str, Any]:
        """Return backend-specific artifact paths or identifiers."""

    def close(self, reason: str = "completed") -> None:
        """Release session-owned resources."""


_RETRYABLE_TURN_STATUSES = frozenset(
    {
        AgentTurnStatus.TIMEOUT,
        AgentTurnStatus.TRANSPORT_ERROR,
        AgentTurnStatus.PROVIDER_ERROR,
        "empty_completion",
    }
)
_NON_RETRYABLE_PROVIDER_KINDS = frozenset(
    {"billing_failure", "entitlement_failure"}
)


def turn_retry_reason(turn: AgentTurn) -> str | None:
    """Return a transient inference failure reason, if the turn is retryable."""

    from eval_framework.backends.provider_failure import is_invalid_encrypted_content

    raw = turn.raw if isinstance(turn.raw, dict) else {}
    # This is a recoverable session-state failure, not a generic provider
    # outage. Keep the same logical AgentSession and let the bounded delivery
    # retry rebuild the request from its local history without the rejected
    # encrypted continuation state.
    runtime_error = " ".join(
        str(raw.get(key) or "")
        for key in (
            "error",
            "detail",
            "message",
            "provider_error",
            "native_error",
            "stderr",
        )
    )
    if is_invalid_encrypted_content(runtime_error):
        return "invalid_encrypted_content"
    explicit = raw.get("retryable")
    if explicit is not None:
        return (
            str(raw.get("retry_reason") or "runtime_marked_retryable")
            if explicit
            else None
        )
    if raw.get("provider_error") in _NON_RETRYABLE_PROVIDER_KINDS:
        return None
    status = turn.status.value if isinstance(turn.status, StrEnum) else turn.status
    if status in _RETRYABLE_TURN_STATUSES:
        return str(raw.get("retry_reason") or status)
    if isinstance(status, str) and status.startswith("exit_"):
        return str(raw.get("retry_reason") or "runtime_exit")
    return None


def _retry_trace(
    *,
    delivery: AgentDelivery,
    turn: AgentTurn,
    attempt: int,
    reason: str | None,
    delay_s: float | None,
    exhausted: bool = False,
) -> dict[str, Any]:
    return {
        "delivery_id": delivery.delivery_id,
        "attempt": attempt,
        "status": turn.status.value if isinstance(turn.status, StrEnum) else turn.status,
        "completed": turn.completed,
        "text_length": len(turn.text) if isinstance(turn.text, str) else None,
        "session_id": turn.session_id,
        "retryable": reason is not None,
        "retry_reason": reason,
        "recovery_mode": (
            "same_session_history_rebuild"
            if reason == "invalid_encrypted_content"
            else "same_session_retry"
            if reason is not None
            else None
        ),
        "delay_s": delay_s,
        "exhausted": exhausted,
    }


def send_delivery_with_retry(
    session: AgentSession,
    delivery: AgentDelivery,
    *,
    label: str | None = None,
    metadata: dict[str, Any] | None = None,
    retry_policy: DeliveryRetryPolicy | None = None,
) -> tuple[AgentTurn, list[dict[str, Any]]]:
    """Send one logical delivery with bounded exponential retry.

    Retries reuse the same message, delivery id, and AgentSession.  They do not
    re-inject a business event or advance simulated time.
    """

    policy = retry_policy or DeliveryRetryPolicy()
    base_label = label or delivery.label or "event"
    base_metadata = dict(metadata or delivery.metadata)
    trace: list[dict[str, Any]] = []
    for attempt in range(policy.max_retries + 1):
        turn = session.send_user_message(
            delivery.message,
            timeout_s=delivery.timeout_s,
            label=base_label if attempt == 0 else f"{base_label}_retry_{attempt}",
            metadata={
                **base_metadata,
                "delivery_id": delivery.delivery_id,
                "delivery_retry_attempt": attempt,
            },
        )
        reason = turn_retry_reason(turn)
        if reason is None or turn.completed:
            if trace:
                trace.append(
                    _retry_trace(
                        delivery=delivery,
                        turn=turn,
                        attempt=attempt,
                        reason=None,
                        delay_s=None,
                    )
                )
            return turn, trace
        if attempt >= policy.max_retries:
            trace.append(
                _retry_trace(
                    delivery=delivery,
                    turn=turn,
                    attempt=attempt,
                    reason=reason,
                    delay_s=None,
                    exhausted=True,
                )
            )
            return turn, trace
        delay_s = policy.delay_s(attempt + 1)
        trace.append(
            _retry_trace(
                delivery=delivery,
                turn=turn,
                attempt=attempt,
                reason=reason,
                delay_s=delay_s,
            )
        )
        policy.sleep_fn(delay_s)
    raise AssertionError("delivery retry loop exhausted without returning")


def deliver_agent_slot(
    session: AgentSession,
    deliveries: tuple[AgentDelivery, ...],
    *,
    quiesce: bool = False,
    progress_observer: ProgressObserver | None = None,
) -> AgentSlotResult:
    """Submit one complete logical slot to the harness without choosing topology."""
    method = getattr(session, "deliver_slot", None)
    if not callable(method):
        raise TypeError("agent harness must implement deliver_slot")
    if quiesce:
        # A few protocol-test doubles intentionally implement the pre-V20 one-argument
        # surface. Preserve those tests' legacy behavior while every production session
        # opts into the explicit V20 keyword arguments.
        import inspect

        parameters = inspect.signature(method).parameters
        if "quiesce" in parameters:
            result = method(
                deliveries,
                quiesce=True,
                progress_observer=progress_observer,
            )
        else:
            result = method(deliveries)
    else:
        result = method(deliveries)
    expected_ids = tuple(delivery.delivery_id for delivery in deliveries)
    actual_ids = tuple(outcome.delivery_id for outcome in result.deliveries)
    if actual_ids != expected_ids:
        raise ValueError(
            "harness slot dispositions must align one-for-one with delivery ids"
        )
    return result


def drain_agent_telemetry(session: AgentSession) -> AgentTelemetryBatch:
    """Drain optional telemetry without forcing legacy harnesses to fabricate support."""
    method = getattr(session, "drain_telemetry", None)
    if not callable(method):
        return AgentTelemetryBatch(
            complete=False,
            warnings=("agent_session_does_not_implement_telemetry",),
        )
    result = method()
    if not isinstance(result, AgentTelemetryBatch):
        raise TypeError(
            "agent harness drain_telemetry() must return AgentTelemetryBatch"
        )
    return result


def serial_slot_delivery(
    session: AgentSession,
    deliveries: tuple[AgentDelivery, ...],
    *,
    execution_mode: str,
    quiesce: bool = False,
    progress_observer: ProgressObserver | None = None,
    retry_policy: DeliveryRetryPolicy | None = None,
) -> AgentSlotResult:
    """Harness helper for backends that explicitly choose single-worker serialization.

    The raw payload is the harness's own account of how it executed the slot, and
    it is recorded verbatim per slot in ``slot_deliveries.json`` and in
    ``result.json``'s ``slot_deliveries`` (``simulator.py:1087``/:1586).
    ``session_ids`` is part of it because ``execution_mode`` alone is a claim the
    artifact cannot check: a backend asserting ``single_session_serial`` while
    silently re-anchoring each delivery to a fresh native session is
    indistinguishable from one that did not, unless the ids it actually used are
    written down next to the claim.
    """
    outcomes = tuple(
        (
            run_delivery_until_quiescent(
                session,
                delivery,
                progress_observer=progress_observer,
                retry_policy=retry_policy,
            )
            if quiesce
            else _run_delivery_once_with_retry(
                session, delivery, retry_policy=retry_policy
            )
        )
        for delivery in deliveries
    )
    return AgentSlotResult(
        outcomes,
        {
            "execution_mode": execution_mode,
            "session_ids": slot_session_ids(outcomes),
            "quiescence": [
                {
                    "delivery_id": outcome.delivery_id,
                    "attempts": outcome.raw.get("attempts", []),
                    "stop_reason": outcome.raw.get("stop_reason"),
                }
                for outcome in outcomes
                if "attempts" in outcome.raw
            ],
            "delivery_retries": [
                {
                    "delivery_id": outcome.delivery_id,
                    "attempts": outcome.raw.get("delivery_retry", []),
                }
                for outcome in outcomes
                if outcome.raw.get("delivery_retry")
            ],
        },
    )


def _run_delivery_once_with_retry(
    session: AgentSession,
    delivery: AgentDelivery,
    *,
    retry_policy: DeliveryRetryPolicy | None = None,
) -> AgentDeliveryResult:
    turn, retry_trace = send_delivery_with_retry(
        session, delivery, retry_policy=retry_policy
    )
    raw = {"delivery_retry": retry_trace} if retry_trace else {}
    return AgentDeliveryResult(
        delivery.delivery_id,
        turn,
        session_id=turn.session_id,
        status="mapped_to_turn",
        raw=raw,
    )


def classify_quiescence_turn(turn: AgentTurn) -> QuiescenceStatus:
    """Map a backend-native lifecycle observation to common vocabulary."""

    status = turn.status.value if isinstance(turn.status, StrEnum) else turn.status
    if status == AgentTurnStatus.TIMEOUT.value:
        return QuiescenceStatus.TIMEOUT
    lifecycle = native_lifecycle_from_turn(turn, source="agent_turn")
    if lifecycle.status is NativeLifecycleStatus.FATAL:
        return QuiescenceStatus.FATAL
    if lifecycle.status is NativeLifecycleStatus.IDLE:
        return QuiescenceStatus.IDLE
    if lifecycle.status in {
        NativeLifecycleStatus.UNKNOWN,
        NativeLifecycleStatus.RUNNING,
    }:
        return QuiescenceStatus.TIMEOUT
    return QuiescenceStatus.PROGRESS


def session_native_lifecycle(
    session: AgentSession,
    turn: AgentTurn | None = None,
) -> NativeLifecycle:
    """Read lifecycle from the adapter, with a compatibility fallback."""

    method = getattr(session, "native_lifecycle", None)
    if callable(method):
        lifecycle = method()
        if isinstance(lifecycle, NativeLifecycle):
            return lifecycle
        raise TypeError("agent harness native_lifecycle() must return NativeLifecycle")
    return native_lifecycle_from_turn(turn, source="agent_turn_fallback")


def session_native_lifecycle_probe(
    session: AgentSession,
    *,
    timeout_s: float | None = None,
) -> AgentTurn:
    """Wake a backend-native waiting task without sending benchmark text."""

    method = getattr(session, "native_lifecycle_probe", None)
    if not callable(method):
        raise TypeError("agent harness does not implement native_lifecycle_probe()")
    turn = method(timeout_s=timeout_s)
    if not isinstance(turn, AgentTurn):
        raise TypeError("agent harness native_lifecycle_probe() must return AgentTurn")
    return turn


def _turn_with_quiescence(
    turn: AgentTurn,
    attempts: list[dict[str, Any]],
    *,
    stop_reason: str | None,
) -> AgentTurn:
    raw = dict(turn.raw)
    raw["quiescence"] = {
        "attempts": attempts,
        "idle_streak": attempts[-1]["idle_streak"] if attempts else 0,
        "stop_reason": stop_reason,
    }
    return replace(turn, raw=raw)


def _native_quiescence_trace(
    turn: AgentTurn,
    lifecycle: NativeLifecycle | None = None,
) -> dict[str, Any]:
    """Extract lifecycle fields that make a continuation trace auditable."""

    raw = turn.raw if isinstance(turn.raw, dict) else {}
    event = raw.get("event") if isinstance(raw.get("event"), dict) else {}
    trace: dict[str, Any] = {}
    for key in ("kind", "phase", "reason", "cursor"):
        value = event.get(key) if key in event else raw.get(key)
        if value is not None:
            trace[key] = value
    if lifecycle is not None:
        trace["state"] = lifecycle.status.value
        trace["source"] = lifecycle.source
        if lifecycle.session_id is not None:
            trace["session_id"] = lifecycle.session_id
        if lifecycle.raw:
            trace["raw"] = lifecycle.raw
    return trace


def run_delivery_until_quiescent(
    session: AgentSession,
    delivery: AgentDelivery,
    *,
    progress_observer: ProgressObserver | None = None,
    required_idle_streak: int = 3,
    max_attempts: int = 12,
    retry_policy: DeliveryRetryPolicy | None = None,
) -> AgentDeliveryResult:
    """Run one delivery and trust the backend-native terminal lifecycle.

    ``required_idle_streak`` and ``max_attempts`` remain accepted for artifact
    and caller compatibility, but are intentionally ignored. A completed native
    turn is sufficient evidence that the backend is idle; the coordinator never
    injects a continuation message or parses response text as a sentinel.
    """

    if required_idle_streak < 1:
        raise ValueError("required_idle_streak must be positive")
    if max_attempts < required_idle_streak:
        raise ValueError("max_attempts must cover required_idle_streak")
    check_delivery = replace(
        delivery,
        metadata={
            **delivery.metadata,
            "quiescence_delivery_id": delivery.delivery_id,
            "quiescence_attempt": 0,
        },
    )
    turn, retry_trace = send_delivery_with_retry(
        session,
        check_delivery,
        metadata=check_delivery.metadata,
        retry_policy=retry_policy,
    )
    lifecycle = session_native_lifecycle(session, turn)

    if lifecycle.status is NativeLifecycleStatus.WAITING:
        attempts: list[dict[str, Any]] = []
        idle_streak = 0
        representative = turn
        current = turn
        current_lifecycle = lifecycle
        for attempt_no in range(max_attempts):
            progress_observed = bool(
                progress_observer is not None
                and progress_observer(delivery, current, attempt_no)
            )
            if current_lifecycle.status is NativeLifecycleStatus.FATAL:
                normalized = QuiescenceStatus.FATAL
            elif (
                current.status.value
                if isinstance(current.status, StrEnum)
                else current.status
            ) == AgentTurnStatus.TIMEOUT.value:
                normalized = QuiescenceStatus.TIMEOUT
            elif current_lifecycle.status is NativeLifecycleStatus.WAITING:
                if progress_observed:
                    idle_streak = 0
                    normalized = QuiescenceStatus.PROGRESS
                else:
                    idle_streak += 1
                    normalized = QuiescenceStatus.IDLE
            elif current_lifecycle.status is NativeLifecycleStatus.IDLE:
                idle_streak = 0
                normalized = QuiescenceStatus.PROGRESS
            else:
                normalized = QuiescenceStatus.TIMEOUT

            if isinstance(current.text, str) and current.text:
                representative = current
            stop_reason = (
                "three_native_suspends"
                if idle_streak >= required_idle_streak
                else normalized.value
                if normalized in {
                    QuiescenceStatus.FATAL,
                    QuiescenceStatus.TIMEOUT,
                }
                else None
            )
            attempts.append(
                {
                    "delivery_id": delivery.delivery_id,
                    "attempt": attempt_no,
                    "native_status": current.status,
                    "normalized_status": normalized.value,
                    "progress_observed": progress_observed,
                    "idle_streak": idle_streak,
                    "native_lifecycle": _native_quiescence_trace(
                        current, current_lifecycle
                    ),
                    "delivery_retry": [],
                    "stop_reason": stop_reason,
                }
            )
            if normalized in {
                QuiescenceStatus.FATAL,
                QuiescenceStatus.TIMEOUT,
            }:
                returned = _turn_with_quiescence(
                    current, attempts, stop_reason=stop_reason
                )
                return AgentDeliveryResult(
                    delivery.delivery_id,
                    returned,
                    session_id=returned.session_id,
                    status=normalized.value,
                    raw={
                        "attempts": attempts,
                        "idle_streak": idle_streak,
                        "stop_reason": stop_reason,
                    },
                )
            if idle_streak >= required_idle_streak:
                returned = _turn_with_quiescence(
                    representative,
                    attempts,
                    stop_reason="three_native_suspends",
                )
                return AgentDeliveryResult(
                    delivery.delivery_id,
                    returned,
                    session_id=returned.session_id,
                    status="quiescent",
                    raw={
                        "attempts": attempts,
                        "idle_streak": idle_streak,
                        "stop_reason": "three_native_suspends",
                    },
                )
            try:
                current = session_native_lifecycle_probe(
                    session, timeout_s=delivery.timeout_s
                )
            except Exception as exc:
                current = AgentTurn(
                    completed=False,
                    session_id=turn.session_id,
                    status=AgentTurnStatus.TRANSPORT_ERROR,
                    raw={"error": str(exc), "error_code": "native_probe_failed"},
                )
            current_lifecycle = session_native_lifecycle(session, current)
        returned = _turn_with_quiescence(
            representative,
            attempts,
            stop_reason="quiescence_limit",
        )
        return AgentDeliveryResult(
            delivery.delivery_id,
            returned,
            session_id=returned.session_id,
            status=QuiescenceStatus.TIMEOUT.value,
            raw={
                "attempts": attempts,
                "idle_streak": idle_streak,
                "stop_reason": "quiescence_limit",
            },
        )

    turn_status = turn.status.value if isinstance(turn.status, StrEnum) else turn.status
    native = (
        QuiescenceStatus.TIMEOUT
        if turn_status == AgentTurnStatus.TIMEOUT.value
        else (
            QuiescenceStatus.TIMEOUT
            if lifecycle.status
            in {NativeLifecycleStatus.UNKNOWN, NativeLifecycleStatus.RUNNING}
            else (
                QuiescenceStatus.FATAL
                if lifecycle.status is NativeLifecycleStatus.FATAL
                else (
                    QuiescenceStatus.IDLE
                    if lifecycle.status is NativeLifecycleStatus.IDLE
                    else QuiescenceStatus.PROGRESS
                )
            )
        )
    )
    progress_observed = bool(
        progress_observer is not None and progress_observer(delivery, turn, 0)
    )
    stop_reason = {
        QuiescenceStatus.IDLE: "native_turn_complete",
        QuiescenceStatus.FATAL: "fatal",
        QuiescenceStatus.TIMEOUT: "native_lifecycle_unsettled",
    }.get(native)
    attempt = {
        "delivery_id": delivery.delivery_id,
        "attempt": 0,
        "native_status": turn.status,
        "normalized_status": native.value,
        "progress_observed": progress_observed,
        "idle_streak": 1 if native is QuiescenceStatus.IDLE else 0,
        "native_lifecycle": _native_quiescence_trace(turn, lifecycle),
        "delivery_retry": retry_trace,
        "stop_reason": stop_reason,
    }
    attempts = [attempt]
    returned = _turn_with_quiescence(turn, attempts, stop_reason=stop_reason)
    result_status = "quiescent" if native is QuiescenceStatus.IDLE else native.value
    return AgentDeliveryResult(
        delivery.delivery_id,
        returned,
        session_id=returned.session_id,
        status=result_status,
        raw={
            "attempts": attempts,
            "idle_streak": attempt["idle_streak"],
            "stop_reason": stop_reason,
        },
    )


def slot_session_ids(outcomes: tuple[AgentDeliveryResult, ...]) -> list[str]:
    """Backend-native session ids the slot's turns were actually anchored to.

    Sorted and de-duplicated so the value is a set of anchors rather than a
    per-delivery trace -- the per-delivery mapping is already recoverable from
    the turns.  Deliveries whose harness produced no turn, or a turn the backend
    could not attribute to a session, contribute nothing: an absent id is not a
    session named ``None``.
    """

    return sorted(
        {
            outcome.turn.session_id
            for outcome in outcomes
            if outcome.turn is not None and outcome.turn.session_id is not None
        }
    )


class BenchmarkConversation(Protocol):
    """Benchmark-facing input/output stream contract."""

    def post_input(
        self,
        message: str,
        *,
        timeout_s: float | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationInputAck:
        """Deliver one benchmark-visible input to the backend."""

    def poll_output(
        self,
        *,
        timeout_s: float | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationOutput:
        """Read one benchmark-visible output from the backend."""

    def stats(self) -> AgentStats:
        """Return backend-owned stats for the conversation."""

    def extras(self) -> dict[str, Any]:
        """Return backend-specific artifact paths or identifiers."""

    def close(self, reason: str = "completed") -> None:
        """Release conversation-owned resources."""


def stat_int(value: Any) -> int:
    parsed = stat_int_or_none(value)
    return parsed if parsed is not None else 0


def stat_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None
