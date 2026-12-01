"""One cross-backend account of a model provider refusing to answer a turn.

The four ``HOST_ENVIRONMENT`` backends each parse a different runtime, but they
all sit in front of the same kind of upstream event: the model provider returns
402/401/429/5xx and the turn produces no agent work.  Before this module each
backend named that event differently -- codex called it ``billing_failure``,
claude and openclaw called it ``exit_1``, and hermes called it a successful
reply -- so the same outage read as three different things in
``provider_health.json`` depending on which backend was running.  A
cross-backend comparison in which one backend reports outages as agent output
and another as infrastructure is not a comparison, so the classification lives
here once.

Two rules the callers must honour, because they are what keep this from
degenerating into grepping model output for the word "billing":

1. **A structural signal decides *whether* the turn failed; this module only
   decides *what kind* of failure it was.**  Every caller first consults its
   runtime's own machine-readable verdict -- hermes's ``hermes`` block on the
   completion (``gateway/platforms/api_server.py:4315``), claude's
   ``is_error``, codex's ``turn.failed``, openclaw's ``isError=true`` -- and
   only then asks this module to name the kind.  Nothing here may promote a
   healthy turn into a failed one.

2. **Only runtime-owned channels are searched, never assistant text.**  An
   agent that legitimately writes "the vendor's billing contact is ..." must
   not trip this.  Callers pass stderr, structured error events and the
   runtime's own error summary -- never ``turn.text``.

The status every caller then reports is ``AgentTurnStatus.PROVIDER_ERROR``.
The *kind* returned here is finer-grained diagnostic detail; it is recorded in
the turn's ``raw["provider_error"]`` and reaches the artifact through
``provider_health``'s ``provider_flags`` (``simulator.py:1178-1188``).
"""

from __future__ import annotations

import re

# Diagnostic detail, not a disposition.  ``AgentTurnStatus.PROVIDER_ERROR`` is
# the disposition for all of them.
PROVIDER_LIMIT = "provider_limit"
SESSION_STATE_INVALID = "session_state_invalid"

INVALID_ENCRYPTED_CONTENT_MARKERS = (
    "invalid_encrypted_content",
    "encrypted content could not be verified",
    "could not be decrypted or parsed",
)


def is_invalid_encrypted_content(text: str | None) -> bool:
    """Return whether runtime-owned text rejects encrypted session state."""
    if not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in INVALID_ENCRYPTED_CONTENT_MARKERS)
BILLING_FAILURE = "billing_failure"
ENTITLEMENT_FAILURE = "entitlement_failure"
PROVIDER_UNAVAILABLE = "provider_unavailable"

PROVIDER_FAILURE_KINDS = frozenset(
    {PROVIDER_LIMIT, BILLING_FAILURE, ENTITLEMENT_FAILURE, PROVIDER_UNAVAILABLE}
)


# The runtimes print the upstream status in four shapes.  All four are the
# *runtime's* own formatting of a number the provider sent, which is why this
# is not the same thing as pattern-matching a provider's prose: the prose can be
# reworded upstream at any time, the status code cannot.
#
#   hermes    "HTTP 402: This request requires more credits"     (agent/conversation_loop)
#   codex     "unexpected status 402 Payment Required"           (--experimental-json error event)
#   codex     "exceeded retry limit, last status: 429 Too Many"  (--experimental-json error event)
#   openclaw  "[model-fetch] response ... status=500"            (provider-transport-fetch log)
#   openclaw  "... name=Error status=401 code=401"               (openai-transport log)
#   claude    "API Error: Request rejected (429) - ..."          (result.result)
_STATUS_PATTERNS = (
    re.compile(r"\bhttp[ _/-]?(\d{3})\b", re.IGNORECASE),
    re.compile(r"\bstatus\s*[=:]?\s*(\d{3})\b", re.IGNORECASE),
    re.compile(r"\bcode\s*[=:]\s*(\d{3})\b", re.IGNORECASE),
    re.compile(r"\((\d{3})\)"),
)

# Fallbacks for runtimes that drop the status code on the floor.  Each entry is
# the *runtime's* own vocabulary, not an upstream provider's message.
_KIND_TOKENS = (
    (
        PROVIDER_LIMIT,
        (
            "rate limit",
            "rate_limit",
            "usage limit",
            "too many requests",
            "insufficient_quota",
        ),
    ),
    (BILLING_FAILURE, ("billing", "credit balance", "payment required")),
    (ENTITLEMENT_FAILURE, ("entitlement", "subscription required")),
)


def provider_failure_kind_for_http_status(status: int | None) -> str | None:
    """Name the refusal an upstream HTTP status stands for.

    Only statuses that mean "the provider will not serve this call" map to a
    kind.  A 400 or a 404 is a malformed request or a wrong route -- a bug in
    how the harness or the runtime addressed the provider -- and deliberately
    returns ``None`` so it keeps surfacing as the runtime's own failure rather
    than being laundered into an outage.
    """

    if status is None:
        return None
    if status in (401, 403):
        return ENTITLEMENT_FAILURE
    if status == 402:
        return BILLING_FAILURE
    if status == 429:
        return PROVIDER_LIMIT
    if 500 <= status <= 599:
        return PROVIDER_UNAVAILABLE
    return None


def http_status_in_text(text: str) -> int | None:
    """Recover the upstream status a runtime printed, if it printed one.

    The *last* match wins: a runtime that retries prints one line per attempt,
    and the terminal line is the one that ended the turn.
    """

    if not text:
        return None
    found: int | None = None
    for pattern in _STATUS_PATTERNS:
        for match in pattern.finditer(text):
            candidate = int(match.group(1))
            if provider_failure_kind_for_http_status(candidate) is not None:
                found = candidate
    return found


def provider_failure_kind(text: str) -> str | None:
    """Classify a refusal from a runtime-owned error channel.

    ``text`` must come from stderr, a structured error event, or the runtime's
    own error summary -- never from the assistant's reply.
    """

    if not text:
        return None
    kind = provider_failure_kind_for_http_status(http_status_in_text(text))
    if kind is not None:
        return kind
    if is_invalid_encrypted_content(text):
        return SESSION_STATE_INVALID
    lowered = text.lower()
    for candidate, tokens in _KIND_TOKENS:
        if any(token in lowered for token in tokens):
            return candidate
    return None


def provider_failure_flags(kind: str | None) -> dict[str, object]:
    """The ``raw`` fields ``provider_health.provider_flags`` collects.

    Every backend writes the same three keys so one outage produces one shape
    in the artifact no matter which runtime hit it.
    """

    return {
        "provider_error": kind,
        "rate_limit": kind == PROVIDER_LIMIT,
        "entitlement": kind == ENTITLEMENT_FAILURE,
    }


# ---------------------------------------------------------------------------
# The other way a provider declines to answer: successfully, in silence.
# ---------------------------------------------------------------------------
#
# The refusals above announce themselves.  The failure mode this section exists
# for does not: something between the harness and the model swallows the
# refusal and hands the runtime a well-formed, successful, *empty* turn.  A
# three-day run of those exits ``status=ok`` having done nothing at all, which
# is worse than a crash because it is delivered as a result.
#
# **Why this cannot simply be "empty means broken".**  The benchmark contains a
# legitimate ``silent_wait``: a slot on which the correct behaviour is to say
# nothing.  A rule that aborts on empty output would abort correct runs.  So
# emptiness is never the evidence -- it is only the trigger for asking a
# second, independent question:
#
#     Did any inference happen on this turn at all?
#
# That question is answered from *input-side* evidence, and that is the whole
# reason the rule is safe.  Declining to speak is an output-side decision.  An
# agent can choose to emit no text, no tool call and no reply; it cannot choose
# to have not been charged for the prompt it was given.  A quiet agent still
# read a day of mail, so its runtime still reports a non-zero prompt/input
# token count.  The only way a clean-exit turn reports zero consumption on both
# sides is that no model call succeeded -- which is not a decision the agent
# made.  Emptiness therefore never fires alone, and the discriminator is one
# the agent has no way to reach.
#
# **Ignorance is not evidence.**  ``model_activity`` remains tri-state when the
# runtime gives us no accounting and the turn is empty.  A non-empty assistant
# reply is, however, affirmative evidence that inference happened even when a
# CLI omitted its usage/trace ledger.  This distinction keeps quiet, correctly
# silent turns non-fatal while preventing successful text-producing turns from
# being recorded as telemetry ``null`` merely because a CLI has no usage API.

#: Keys naming a *capability* rather than something consumed.  ``modelUsage``
#: carries ``maxOutputTokens: 32000`` and ``contextWindow: 200000`` on turns
#: that consumed nothing at all, so a bare "does any key containing 'token'
#: hold a positive number" test would read every dead turn as healthy.
_CAPABILITY_KEY_MARKERS = (
    "max",
    "window",
    "limit",
    "budget",
    "remaining",
    "capacity",
    "available",
)


def _usage_counters(value: object, *, depth: int = 0):
    """Yield ``(key, number)`` for every numeric leaf in a nested usage report."""

    if depth > 6:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                yield from _usage_counters(item, depth=depth + 1)
            elif isinstance(key, str):
                yield key, item
    elif isinstance(value, list):
        for item in value:
            yield from _usage_counters(item, depth=depth + 1)


def token_usage_observed(usage: object) -> bool | None:
    """Did a runtime's own usage report show tokens were actually consumed?

    Returns ``True`` when at least one consumption counter is positive,
    ``False`` when a usage report exists and every consumption counter in it is
    zero, and ``None`` when there is no usage report to read.  The ``None`` case
    is the important one: a runtime that reports no usage is unknown, not idle.
    """

    counters = [
        (key, number)
        for key, number in _usage_counters(usage)
        if "token" in key.lower()
        and not isinstance(number, bool)
        and isinstance(number, (int, float))
        and not any(marker in key.lower() for marker in _CAPABILITY_KEY_MARKERS)
    ]
    if not counters:
        return None
    return any(number > 0 for _key, number in counters)


def empty_completion_flags(
    *,
    text: str | None,
    model_activity: bool | None,
    healthy: bool,
) -> dict[str, object]:
    """The remaining two keys of ``provider_health``'s ``provider_flags``.

    ``healthy`` is the caller's structural verdict *before* this rule runs: the
    process exited cleanly, did not time out, and named no provider refusal of
    its own.  This rule may only convert such a turn into a failure; it never
    re-labels a turn that already failed for a reason the runtime stated, and
    it never promotes an unhealthy turn back to healthy.
    """

    # Text is a positive, runtime-independent signal: a successful non-empty
    # assistant reply cannot exist without a model (or equivalent inference
    # engine) producing it.  Use it only to fill an unknown ledger; an explicit
    # ``False`` from usage remains authoritative for empty-completion detection.
    if model_activity is None and (text or "").strip():
        model_activity = True

    empty_completion = bool(
        healthy and not (text or "").strip() and model_activity is False
    )
    return {
        "empty_completion": empty_completion,
        "model_activity": model_activity,
    }
