"""One inference gateway between the agent CLIs and one API-key upstream.

Every agent under test -- Claude Code, Codex, Hermes and OpenClaw -- reaches its
model through this process.  Each CLI keeps speaking the protocol it was built
for; the gateway owns the translation to whichever protocol the upstream speaks,
and it is the single place that paces requests, retries transient failures
before anything reaches the client, and records usage and provenance.

  downstream (what each CLI speaks)        upstream (one API key)
  ---------------------------------        ------------------------------------
  claude    -> Anthropic Messages   \\      /-> anthropic   (Anthropic Messages
  openclaw  -> OpenAI Responses      \\    /                 API)
  hermes    -> OpenAI Responses       >--<---> openai      (OpenAI Responses API)
  codex     -> OpenAI Responses      /    \\-> configured  (any base URL + key:
                                    /      \\                Messages, Chat
                                                            Completions or
                                                            Responses wire)

Because both ends are pluggable, which provider serves a run is a flag rather
than an architectural fact, and the same run definition can be pointed at any of
them.  Translation lives here once instead of N x M times.  Credentials are
official API keys only, passed with ``--upstream-api-key`` or
``VENDOR_GATEWAY_UPSTREAM_API_KEY``; clients authenticate to the gateway with
its own per-process token, never with the upstream key.

The ordering rule this module is built around
=============================================

An earlier proxy wrote ``message_start`` (committing HTTP 200) *before* calling
upstream.  When upstream answered 429 its ``except`` branch could only invent an
ending, so it emitted ``stop_reason: "end_turn"`` + ``output_tokens: 0`` +
``message_stop``: a syntactically perfect *successful empty completion*.  A
three-day run laundered 126 consecutive HTTP 429s that way and reported
``status=ok``.

So, without exception:

1. **Get the upstream status before deciding the response.**  Nothing is written
   downstream until ``Gateway.open_upstream`` has returned a status code.
2. **Never fabricate a terminal event.**  ``message_stop`` / ``response.completed``
   are emitted only when upstream actually completed.  A failure after the status
   line is committed is reported as a failure event (Anthropic ``error``,
   Responses ``response.failed``) and the connection is closed *without* a
   success terminator.

The cache-identity half is covered by
``eval_framework/test_inference_gateway_cache.py``.

Where it runs
=============

The gateway is a plain HTTP server.  How a container reaches it depends on the
container's network and the host's OS -- Docker Desktop's
``host.docker.internal``, the docker0 gateway on Linux, plain loopback under
``--net=host`` -- so the descriptor this module writes names only its own bind
and the launcher publishes the reachable URL.  A launcher may run one process
per backend (``VENDOR_GATEWAY_SCOPE=per-backend``): each gets its own state
directory, descriptor, port and health check.  That is a process-isolation
choice, not a claim of independent provider quota.

Every setting is a flag with a ``VENDOR_GATEWAY_*`` environment fallback.  See
``scripts/inference_gateway.sh`` and ``docs/inference_gateway.md``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import random
import re
import secrets
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import getproxies as _env_proxies, proxy_bypass as _env_proxy_bypass

import httpx


# --------------------------------------------------------------------------- #
# Signal recording
# --------------------------------------------------------------------------- #

try:  # pragma: no cover - optional run-level signal audit
    from eval_framework.run_signal_audit import record_signal as _record_signal
except Exception:  # noqa: BLE001

    def _record_signal(component: str, signal: str, *, observed: bool) -> None:
        """No-op stand-in when no run-level signal audit is installed.

        This file is deliberately runnable on its own (``python3
        inference_gateway.py``), with no package around it.  A hard import of
        an optional audit module would turn a telemetry hook into a startup
        crash, so it degrades to silence instead: the gateway's own usage and
        provenance records are unaffected.
        """

        return None


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #


def _gateway_env(name: str, default: str = "") -> str:
    """Read one gateway setting from ``VENDOR_GATEWAY_<name>``."""

    return os.environ.get(f"VENDOR_GATEWAY_{name}") or default


#: The POST routes that actually reach the upstream -- the same literals
#: ``do_POST`` dispatches on, collected here so ``Gateway.begin_inference``
#: can decide what counts as an inference "in flight".  ``count_tokens`` is
#: deliberately absent: it is answered locally from the request body and never
#: reaches upstream, so counting it would report an in-flight inference where
#: there is none.  A route added to ``do_POST`` and not to this set is invisible
#: to the in-flight view; nothing else about it changes.
INFERENCE_PATHS = frozenset({
    "/v1/messages", "/messages",
    "/v1/responses", "/responses",
    "/v1/responses/compact", "/responses/compact",
    "/v1/chat/completions", "/chat/completions",
})

ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"

#: Last-resort output budget, used only when the upstream is obliged to
#: receive one and could not tell us the model's real ceiling.
DEFAULT_MAX_TOKENS = 32000

# A streaming HTTP 200 only means that the response headers arrived. Keep a
# shorter liveness budget for the period before the model has produced any
# meaningful output, because retrying is safe while nothing has been exposed to
# the agent. Once the first text/thinking/tool event is seen, the ordinary
# request timeout owns the rest of the stream and no gateway retry is possible.
DEFAULT_FIRST_TOKEN_TIMEOUT = 60.0
DEFAULT_FIRST_TOKEN_RETRIES = 1
DEFAULT_TRANSIENT_RETRIES = 5
DEFAULT_STREAM_STALL_TIMEOUT = 120.0
# Upper bound on a gateway-wide pause after a 429/529/5xx.  The pause holds
# back every client, and their task deadlines (5-20 min) keep running while it
# does; a 900 s cap outlived them.  Quota refusals, which really do last, are
# not paced at all (see ``Pacer.note_status``).
DEFAULT_MAX_BACKOFF = 60.0

#: Anthropic's server-side web-search tool, both shipped versions.  Claude Code
#: is the only client that sends one: its WebSearch tool does not search, it
#: issues a second Messages request carrying this tool and lets the *server*
#: run the search (pinned cli.js 2.1.90 builds that sub-query with ``tools:[]``
#: plus a single ``extraToolSchemas`` entry).  Nothing serves it unless the
#: gateway translates it, and the failure is silent: ``canonical_to_responses``
#: used to emit it as an ordinary function tool with an empty schema, so the
#: model called ``web_search`` and got no answer back.
WEB_SEARCH_TOOL_TYPES = frozenset({"web_search_20250305", "web_search_20260209"})

#: The version emitted when translating a Responses server tool back to
#: Anthropic.  Only the tool *type* is versioned; the wire shape of the
#: ``server_tool_use`` / ``web_search_tool_result`` blocks is the same.
ANTHROPIC_WEB_SEARCH_TOOL_TYPE = "web_search_20250305"

#: The Responses-native hosted search tool, in the spellings that reach this
#: gateway from a Responses client.
RESPONSES_WEB_SEARCH_TOOL_TYPES = frozenset({
    "web_search",
    "web_search_preview",
    "web_search_preview_2025_03_11",
    "web_search_2025_08_26",
})

#: Asking for the sources is what makes the results readable.  Without it the
#: ``web_search_call`` item comes back with a query and a status and no rows,
#: which would translate into an Anthropic result block containing nothing --
#: indistinguishable, to the model, from a search of an empty web.
RESPONSES_WEB_SEARCH_INCLUDE = "web_search_call.action.sources"


def _anthropic_web_search_tool(tool: Any) -> bool:
    return isinstance(tool, dict) and tool.get("type") in WEB_SEARCH_TOOL_TYPES

#: Cache identity used only when the client sends none of its own.  A stable
#: fallback is better than no key at all: a Responses upstream given no
#: ``prompt_cache_key`` falls back to an accidental provider default that
#: changes between requests.  Overridable per deployment with
#: ``VENDOR_GATEWAY_CACHE_KEY``.
CACHE_KEY_DEFAULT = "vendor-onboarding-eval-inference-gateway"

#: Out-of-band per-task correlation identity, carried purely at the transport
#: level (a request header, or this same name inside ``metadata`` -- never in
#: message/prompt content).  Distinct from ``cache_key``/``metadata.user_id``
#: on purpose: ``cache_key`` may deliberately be *shared* across different
#: tasks to maximize provider prompt-cache hits, so reusing it here would
#: silently merge different tasks' request counts.  This identity exists for
#: exactly one purpose -- letting the gateway bucket ``note_usage`` per task
#: instead of guessing task boundaries from wall-clock window overlap, which
#: is unattributable the moment two tasks run concurrently on one gateway
#: (a usage window read off the global counter).  Read
#: on both the inference POST routes (to bucket usage) and the
#: ``/v1/gateway/provenance`` GET (so a caller can read back just its own
#: task's counters instead of the whole process's).
TASK_ID_HEADER = "X-Gateway-Task-Id"
#: Same identity, spelled as a ``metadata`` field, for a client whose SDK
#: exposes a request ``metadata`` passthrough but not arbitrary custom
#: headers.  Never place task identity under ``metadata.user_id`` -- see
#: above; that field is ``cache_key``'s and is deliberately shared.
TASK_ID_METADATA_FIELD = "gateway_task_id"

#: Client headers that say which *session* a request belongs to, forwarded to the
#: OpenAI Responses upstream.  A real Codex client stamps its requests with
#: ``session_id`` / ``conversation_id`` (and ``originator``), and a Responses
#: backend can use them to tell one conversation's turns from another's; the gateway used to
#: rebuild the upstream headers from scratch, so a client's session identity
#: stopped here and every request reached the upstream as an anonymous one.
#: Named headers plus the ``x-codex-*`` / ``x-openai-*`` / ``openai-*`` families,
#: rather than every client header: the client's own ``Authorization`` must
#: never displace the gateway's credential, and its
#: SDK fingerprint headers (``x-stainless-*``) say nothing about the session.
_SESSION_HEADER_NAMES = frozenset(
    {"session_id", "session-id", "conversation_id", "conversation-id", "originator"}
)
_SESSION_HEADER_PREFIXES = ("x-codex-", "x-openai-", "openai-")


def _client_session_headers(headers: Any) -> dict[str, str]:
    """The client's session-identity headers, as they should reach the upstream."""

    if headers is None:
        return {}
    return {
        name: value
        for name, value in headers.items()
        if name.lower() in _SESSION_HEADER_NAMES
        or name.lower().startswith(_SESSION_HEADER_PREFIXES)
    }


#: Spellings of the one header a Codex-style Responses backend keys its
#: prompt-cache affinity on.
_SESSION_ID_HEADER_NAMES = frozenset({"session_id", "session-id"})


def _client_anthropic_beta_headers(headers: Any) -> dict[str, str]:
    """The client's ``anthropic-beta`` header, as it should reach the Anthropic API."""

    if headers is None:
        return {}
    value = headers.get("anthropic-beta") if hasattr(headers, "get") else None
    if isinstance(value, str) and value.strip():
        return {"anthropic-beta": value.strip()}
    return {}


def _upstream_session_headers(
    headers: Any,
    *,
    cache_key: Any = None,
    explicit_cache_key: bool = False,
    task_id: str = "",
) -> tuple[dict[str, str], bool]:
    """Session headers for the Responses upstream, and whether one was supplied here.

    A Codex-style Responses backend may route a request to a warm prompt cache
    by its ``session_id`` header; ``prompt_cache_key`` alone does not.  Measured
    against one such backend:
    one fixed 9K-token prefix sent eight times under one ``prompt_cache_key``
    read back 0 cached tokens without the header and 7936 of 9040 from the
    second request on with it.  A real Codex client stamps the header itself,
    as does any CLI running its native Codex mode; a CLI pointed at this
    gateway as a generic Responses or Anthropic endpoint stamps none, and so
    paid full price for every turn of a conversation the upstream could have
    cached.  That difference is the gateway's -- it is what turned those CLIs
    into generic clients -- so the gateway closes it: a request that carries no
    session id is given one, at the transport level only, never in the body.

    The identity is the caller's own cache key when it sent one (one per
    conversation for every CLI measured).  Otherwise the per-task correlation
    id: the gateway-wide fallback cache key is deliberately shared between
    tasks, and one session id for every concurrent conversation would say
    something false about them.  A client's own header always wins.
    """

    forwarded = _client_session_headers(headers)
    if any(name.lower() in _SESSION_ID_HEADER_NAMES for name in forwarded):
        return forwarded, False
    identity = cache_key if explicit_cache_key else (task_id or cache_key)
    if not isinstance(identity, str) or not identity.strip():
        return forwarded, False
    forwarded["session_id"] = _bounded_prompt_cache_key(identity.strip())
    return forwarded, True


def _optional_int(value: Any) -> int | None:
    """``int(value)`` when the caller supplied one, else ``None``."""

    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _cache_key_from_request(request: dict[str, Any]) -> str:
    """Return the caller's cache key without losing it in protocol translation.

    ``prompt_cache_key`` is native to Responses.  Anthropic clients may carry
    the equivalent identity in metadata, so accept both spellings.  The
    gateway-wide fallback preserves the historical behavior for clients that
    do not send an explicit key.
    """

    candidates: list[Any] = [request.get("prompt_cache_key"), request.get("cache_key")]
    metadata = request.get("metadata")
    if isinstance(metadata, dict):
        candidates.extend([metadata.get("cache_key"), metadata.get("user_id")])
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return _gateway_env("CACHE_KEY", CACHE_KEY_DEFAULT)


def _has_explicit_cache_key(request: dict[str, Any]) -> bool:
    """Whether the caller supplied a cache identity (rather than our fallback)."""

    if any(isinstance(request.get(key), str) and request[key].strip()
           for key in ("prompt_cache_key", "cache_key")):
        return True
    metadata = request.get("metadata")
    return isinstance(metadata, dict) and any(
        isinstance(metadata.get(key), str) and metadata[key].strip()
        for key in ("cache_key", "user_id")
    )


def _task_id_from_request(
    request: dict[str, Any], headers: Any = None, *, default_task_id: str = ""
) -> str:
    """The caller's per-task correlation id.

    Header first: it is the cheapest channel for a client whose SDK exposes
    arbitrary custom headers (Claude Code's ``ANTHROPIC_CUSTOM_HEADERS``,
    Codex's per-provider ``http_headers``), and it never touches the request
    body at all.  ``request.metadata`` is the fallback for a client that only
    exposes a ``metadata``/``extra_headers`` passthrough.  A launcher may
    provide ``default_task_id`` for an isolated per-task Gateway.  That
    fallback is deliberately last: a client-supplied id still wins when a
    CLI supports the header, while a CLI that silently drops custom headers
    cannot make this Gateway's usage bucket unattributed.  Deliberately
    never reuses ``cache_key``/``metadata.user_id`` -- see ``TASK_ID_HEADER``.
    """

    if headers is not None:
        value = headers.get(TASK_ID_HEADER)
        if isinstance(value, str) and value.strip():
            return value.strip()
    metadata = request.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get(TASK_ID_METADATA_FIELD)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default_task_id.strip() if isinstance(default_task_id, str) else ""


def _bounded_prompt_cache_key(value: str) -> str:
    """Fit a cache key into the 64 characters Codex Responses accepts.

    Longer keys are refused outright, which loses the cache for the whole
    conversation rather than just the overflowing part.  Hashing the overflow
    keeps one stable key per distinct caller identity.  The
    Claude-Code-over-Codex path hit this first, in the host proxy that has
    since been folded into this module.
    """

    if len(value) <= 64:
        return value
    return "claude-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:57]


def _cache_breakpoints(value: Any) -> list[dict[str, int | str]]:
    """Describe cache-control blocks without copying prompt content.

    The canonical request keeps the original Anthropic messages intact for a
    native Anthropic upstream.  For translated requests this metadata makes
    the loss (or future mapping) observable without logging user prompts.
    """

    result: list[dict[str, int | str]] = []
    if not isinstance(value, dict):
        return result
    system = value.get("system")
    if isinstance(system, list):
        for block_index, block in enumerate(system):
            if isinstance(block, dict) and block.get("cache_control"):
                result.append({"scope": "system", "block_index": block_index})
    messages = value.get("messages")
    if isinstance(messages, list):
        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block_index, block in enumerate(content):
                if isinstance(block, dict) and block.get("cache_control"):
                    result.append({
                        "scope": "message",
                        "message_index": message_index,
                        "block_index": block_index,
                    })
    return result


def _usage_field(mapping: Any, *names: str) -> int | None:
    """Read the first present integer usage field without losing explicit zero."""

    if not isinstance(mapping, dict):
        return None
    for name in names:
        if name not in mapping or mapping[name] is None:
            continue
        try:
            return max(0, int(mapping[name]))
        except (TypeError, ValueError):
            return 0
    return None


def _merged_usage_details(usage: dict[str, Any], *names: str) -> dict[str, Any]:
    """Merge equivalent provider detail objects, with later names preferred.

    OpenAI Responses calls the object ``input_tokens_details``. A number of
    OpenAI-compatible relays reuse the Chat Completions spelling
    ``prompt_tokens_details`` even while returning a Responses envelope. Keep
    the native spelling authoritative when both are present, but do not turn a
    usable legacy object into an apparent all-zero record merely because the
    native object is absent or partial.
    """

    merged: dict[str, Any] = {}
    for name in names:
        details = usage.get(name)
        if isinstance(details, dict):
            merged.update(details)
    return merged


def _responses_usage_components(
    usage: dict[str, Any],
) -> tuple[int, int, int, int]:
    """Return disjoint ``input, cached, written, output`` Responses buckets."""

    details = _merged_usage_details(
        usage, "prompt_tokens_details", "input_tokens_details"
    )
    total_input = _usage_field(usage, "input_tokens", "prompt_tokens") or 0
    cached = _usage_field(
        details, "cached_tokens", "cache_read_input_tokens", "cached_input_tokens"
    )
    if cached is None:
        cached = _usage_field(
            usage, "cached_tokens", "cache_read_input_tokens", "cached_input_tokens"
        ) or 0
    cache_write = _usage_field(
        details,
        "cache_write_tokens",
        "cache_creation_input_tokens",
        "cache_creation_tokens",
    )
    if cache_write is None:
        cache_write = _usage_field(
            usage,
            "cache_write_tokens",
            "cache_creation_input_tokens",
            "cache_creation_tokens",
        ) or 0
    cached = min(cached, total_input)
    cache_write = min(cache_write, total_input - cached)
    output = _usage_field(usage, "output_tokens", "completion_tokens") or 0
    return total_input - cached - cache_write, cached, cache_write, output


def _normalized_usage(usage: dict[str, Any], *, wire: str) -> dict[str, int]:
    """Return one comparable provider-usage record for either supported wire.

    **Disjoint by construction**: the four buckets never overlap, so a total is
    always their sum and no reader has to know which convention produced the
    number.  input_tokens is uncached prompt only; cache reads and cache
    writes are their own buckets.

    This used to normalise both wires the other way -- whole prompt in
    input_tokens with cache reads a subset of it -- while the Gateway's own
    note_usage accumulator was disjoint.  One Gateway with two conventions
    meant every consumer had to carry a label saying which outlet it had read,
    and a wrong label was silent: one run record labelled subset off the
    disjoint counter reported 61,706 tokens where the truth was 416,650,
    dropping the entire 354,944-token cache-read bucket because subset
    says it was already counted inside an input_tokens of 59,963.  A cache
    read larger than the input it is supposedly part of is arithmetically
    impossible, which is how the mislabelling was eventually noticed.

    The two wires disagree about what they report, so the conversion differs:
    Responses' input_tokens already contains the cached prefix and the
    cached count is under input_tokens_details; Anthropic reports uncached
    input, cache reads and cache writes as three separate figures already.
    """

    if wire == "openai-responses":
        input_tokens, cached, cache_write, output_tokens = _responses_usage_components(usage)
    elif wire == "openai-chat-completions":
        details = _merged_usage_details(
            usage, "input_tokens_details", "prompt_tokens_details"
        )
        total_input = _usage_field(usage, "prompt_tokens", "input_tokens") or 0
        cached = _usage_field(
            details, "cached_tokens", "cache_read_input_tokens", "cached_input_tokens"
        )
        if cached is None:
            cached = _usage_field(
                usage, "cached_tokens", "cache_read_input_tokens", "cached_input_tokens"
            ) or 0
        cache_write = _usage_field(
            details,
            "cache_write_tokens",
            "cache_creation_input_tokens",
            "cache_creation_tokens",
        )
        if cache_write is None:
            cache_write = _usage_field(
                usage,
                "cache_write_tokens",
                "cache_creation_input_tokens",
                "cache_creation_tokens",
            ) or 0
        cached = min(cached, total_input)
        cache_write = min(cache_write, total_input - cached)
        input_tokens = total_input - cached - cache_write
        output_tokens = _usage_field(usage, "completion_tokens", "output_tokens") or 0
    else:
        input_tokens = max(0, int(usage.get("input_tokens") or 0))
        cached = max(0, int(usage.get("cache_read_input_tokens") or 0))
        cache_write = max(0, int(usage.get("cache_creation_input_tokens") or 0))
        output_tokens = max(0, int(usage.get("output_tokens") or 0))
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "cache_write_tokens": cache_write,
        "output_tokens": output_tokens,
    }


# --------------------------------------------------------------------------- #
# Encrypted reasoning carry-over
# --------------------------------------------------------------------------- #
#
# A Responses upstream can return the model's chain of thought as an opaque
# encrypted blob.  Echoing it on the next turn lets the model continue that
# reasoning instead of re-deriving it; not echoing it costs output tokens and
# breaks nothing, which is why this is an optimisation and is written to fail
# closed.
#
# It matters for exactly one normal benchmark client: Claude speaks Anthropic
# Messages, whose wire has nowhere to keep a Responses reasoning item. Codex,
# Hermes and OpenClaw speak Responses, take the same-wire relay, and manage
# their own reasoning state. So nothing below is on their relay path.
#
# The anchor is the tool-use id.  Within one response, reasoning items and the
# ``function_call`` items they justify arrive in order, and this module already
# mints the Anthropic id the client will echo back next turn
# (``_anthropic_tool_id``).  That id is uuid-derived, so no session concept is
# needed and concurrent conversations cannot collide on it.

#: Bound on the stash, sized by *concurrent conversations x tool calls per
#: conversation*, not by total volume: an entry is only ever read back by the
#: conversation that created it.  Measured on 116 real hermes sessions, a
#: session makes ~21 tool calls (55 at the maximum) and an encrypted blob is
#: ~1.4 KB (5.2 KB at the maximum), so this holds roughly eighteen
#: maximum-depth conversations at once against a gateway whose default
#: concurrency gate is 5.  Entries share the item dicts rather than copying
#: them, so the repeated blobs within one response cost pointers.
_REASONING_STASH_MAX_ENTRIES = 1024

_reasoning_stash: "OrderedDict[str, tuple[dict[str, Any], ...]]" = OrderedDict()
_reasoning_lock = threading.Lock()


def _reasoning_item_for_wire(item: Any) -> dict[str, Any] | None:
    """One ``reasoning`` output item in the shape Responses accepts back.

    ``encrypted_content`` is mandatory -- an item without it carries nothing to
    continue from and the upstream refuses it.  The ``id`` is deliberately not
    sent: with ``store: false`` the upstream has no record of it; it is kept
    only as a de-duplication key.
    """

    if not isinstance(item, dict):
        return None
    encrypted = item.get("encrypted_content")
    if not isinstance(encrypted, str) or not encrypted.strip():
        return None
    summary = item.get("summary")
    return {
        "type": "reasoning",
        "encrypted_content": encrypted,
        "summary": summary if isinstance(summary, list) else [],
        # Not sent upstream; ``_reasoning_for_history`` pops it.
        "_id": str(item.get("id") or ""),
    }


def stash_reasoning_items(
    tool_use_id: str, items: "Sequence[dict[str, Any]]"
) -> None:
    """Remember the reasoning that preceded ``tool_use_id`` in its response.

    An empty tuple is stored too, and that is load-bearing: "this gateway minted
    this id and there was no reasoning with it" has to be distinguishable from
    "this gateway has never heard of this id", because only the second one means
    the history can no longer be reconstructed.
    """

    if not tool_use_id:
        return
    with _reasoning_lock:
        _reasoning_stash[tool_use_id] = tuple(items)
        _reasoning_stash.move_to_end(tool_use_id)
        while len(_reasoning_stash) > _REASONING_STASH_MAX_ENTRIES:
            _reasoning_stash.popitem(last=False)


def _stashed_reasoning(tool_use_id: str) -> tuple[dict[str, Any], ...] | None:
    """Read without removing: the whole history is replayed on every turn."""

    with _reasoning_lock:
        items = _reasoning_stash.get(tool_use_id)
        if items is not None:
            _reasoning_stash.move_to_end(tool_use_id)
        return items


def discard_stashed_reasoning(messages: Any) -> int:
    """Drop opaque reasoning anchored in a request rejected as invalid.

    The next harness retry keeps the same logical session and visible history,
    but must rebuild the provider request without the rejected encrypted
    continuation state. This only clears the gateway optimisation cache; it
    does not retry the upstream request or alter benchmark history.
    """
    anchors: set[str] = set()
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_use_id = str(block.get("id") or "")
                    if tool_use_id:
                        anchors.add(tool_use_id)
    if not anchors:
        return 0
    removed = 0
    with _reasoning_lock:
        for anchor in anchors:
            if _reasoning_stash.pop(anchor, None) is not None:
                removed += 1
    return removed


def _reasoning_for_history(messages: Any) -> dict[str, tuple[dict[str, Any], ...]]:
    """All-or-nothing: every tool_use in the history, or none of them.

    Responses requires a reasoning item to be immediately followed by the item
    it belongs to, and it validates the whole input.  A history in which some
    tool calls carry their reasoning and others do not is not a degraded
    request, it is a rejected one ("reasoning item without its required
    following item"), which is a hard error rather than a lost optimisation.

    So a single gap -- a gateway restarted mid-conversation, an entry evicted,
    a history that predates this feature -- turns the whole turn back into the
    plain form that has always worked.
    """

    if not isinstance(messages, list):
        return {}
    found: dict[str, tuple[dict[str, Any], ...]] = {}
    saw_tool_use = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            saw_tool_use = True
            tool_use_id = str(block.get("id") or "")
            items = _stashed_reasoning(tool_use_id) if tool_use_id else None
            if items is None:
                return {}
            found[tool_use_id] = items
    if not saw_tool_use:
        return {}
    return found


#: Prefix of a reasoning envelope this gateway minted.  A Chat Completions
#: upstream returns its reasoning as plaintext ``reasoning_content``; a
#: Responses client can only carry reasoning forward as a ``reasoning`` item.
#: The plaintext is sealed into that item's ``encrypted_content`` because it is
#: the one field every Responses client measured echoes back under
#: ``store: false``: Hermes replays a reasoning item only when
#: ``encrypted_content`` is non-empty and strips ``id`` and ``content``;
#: OpenClaw strips ``id``; Codex echoes the item verbatim.  The envelope is
#: self-contained, so a gateway restart or an evicted stash cannot break replay.
REASONING_ENVELOPE_PREFIX = "vogw1."

#: HMAC key for envelopes.  Replaced from the batch's auth token at start-up so
#: a gateway restart within one batch still opens the envelopes it minted; an
#: unauthenticated gateway keeps this per-process key and simply stops
#: recognising envelopes from before a restart, which drops the replay rather
#: than failing the request.
_reasoning_envelope_key = secrets.token_bytes(32)


def set_reasoning_envelope_secret(secret: str) -> None:
    global _reasoning_envelope_key
    _reasoning_envelope_key = hashlib.sha256(
        b"inference-gateway-reasoning-envelope\0" + secret.encode("utf-8")
    ).digest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def seal_reasoning(text: str, *, issuer: str) -> str:
    """Seal upstream plaintext reasoning into an opaque ``encrypted_content``.

    ``issuer`` names the upstream endpoint and model that produced it.  Only an
    envelope minted for the same issuer is ever opened again, so reasoning from
    one provider is never replayed into another.
    """

    body = json.dumps(
        {"v": 1, "iss": issuer, "text": text},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    payload = _b64(body)
    tag = hmac.new(_reasoning_envelope_key, payload.encode("ascii"), hashlib.sha256).digest()[:16]
    return f"{REASONING_ENVELOPE_PREFIX}{payload}.{_b64(tag)}"


def open_reasoning(blob: Any, *, issuer: str) -> str | None:
    """The plaintext inside one of this gateway's envelopes, or None.

    None covers everything that is not ours to open: a real provider blob, an
    envelope whose HMAC does not verify, and one minted for another issuer.
    """

    if not isinstance(blob, str) or not blob.startswith(REASONING_ENVELOPE_PREFIX):
        return None
    payload, sep, tag = blob[len(REASONING_ENVELOPE_PREFIX):].rpartition(".")
    if not sep or not payload:
        return None
    expected = hmac.new(_reasoning_envelope_key, payload.encode("ascii"), hashlib.sha256).digest()[:16]
    try:
        if not hmac.compare_digest(expected, _unb64(tag)):
            return None
        body = json.loads(_unb64(payload))
    except (ValueError, TypeError):
        return None
    if not isinstance(body, dict) or body.get("v") != 1 or body.get("iss") != issuer:
        return None
    text = body.get("text")
    return text if isinstance(text, str) else None


GATEWAY_DESCRIPTOR = Path(
    _gateway_env("DESCRIPTOR")
    or (Path.home() / ".vendor-onboarding-eval" / "gateway.json")
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class UpstreamError(RuntimeError):
    """An upstream refusal, carrying the status the gateway must pass through.

    The status matters more than the message: the harness classifies a failed
    turn from it (429 -> provider_limit, 402 -> billing, 401/403 -> entitlement).
    Collapsing a 429 into a 500 -- or worse into a 200 -- discards the only field
    downstream can act on.
    """

    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class GatewayPoolTimeout(UpstreamError):
    """No upstream connection was acquired after one alternate-pool replay."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status=503)
        self.code = "gateway_pool_timeout"


class FirstTokenTimeout(UpstreamError):
    """The upstream stream never produced a model event before its retry budget."""


class StreamStallError(UpstreamError):
    """The upstream stream produced output and then stopped making progress."""

    def __init__(self, message: str, *, idle_s: float) -> None:
        super().__init__(message, status=504)
        self.idle_s = idle_s


# --------------------------------------------------------------------------- #
# Model identity
# --------------------------------------------------------------------------- #

# Normalize the paper's model IDs for the upstreams that serve them.
MODEL_ALIASES: dict[str, dict[str, str]] = {
    "glm-5.3-flash": {"configured-openai-chat-completions": "glm-5.3-flash"},
    "claude-sonnet-5": {"anthropic": "claude-sonnet-5"},
    "claude-opus-5": {"anthropic": "claude-opus-5"},
    "gpt-5.6-terra": {"openai": "gpt-5.6-terra"},
}


@dataclass
class ModelResolution:
    requested: str
    resolved: str
    substituted: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "resolved": self.resolved,
            "substituted": self.substituted,
        }


def _alias_key(model: str) -> str:
    """Fold the separator spellings a CLI might use into one lookup key.

    Backends do not agree on how to write a model id: hermes rewrote
    ``gpt-5.4`` to ``gpt-5-4`` before sending it, which missed the alias table
    and was passed through untouched, and the upstream refused the unknown
    ``gpt-5-4``.  The benchmark names one model; which punctuation a CLI
    happens to use for it should not decide whether a run starts.
    """

    return re.sub(r"[.\-_]+", "-", (model or "").strip().lower())


def _upstream_targets(upstream_kind: str) -> dict[str, str]:
    """The ids ``upstream_kind`` is already known to serve, keyed by alias key.

    Read off the alias table's *values*, not its keys: a value is an id the
    gateway itself sends upstream, so a job naming one directly is naming
    something this upstream accepts -- even though it is not an alias key and
    so never appears in the key-driven lookup below.
    """

    targets: dict[str, str] = {}
    for table in MODEL_ALIASES.values():
        value = table.get(upstream_kind)
        if value:
            targets.setdefault(_alias_key(value), value)
    return targets


def resolve_model(requested: str, upstream_kind: str, *, default: str | None = None) -> ModelResolution:
    requested = (requested or "").strip()
    # ``provider/model`` is the public model-reference form used by the
    # clients.  The gateway owns the provider-specific translation, so a
    # qualified OpenAI reference must be accepted just like its bare model
    # identifier.  Keep the original request in the provenance record while
    # resolving the model family from the final path component.
    candidates = [requested]
    if "/" in requested:
        candidates.append(requested.rsplit("/", 1)[-1])
    table = None
    for candidate in candidates:
        table = MODEL_ALIASES.get(candidate)
        if table is not None:
            break
        key = _alias_key(candidate)
        table = next(
            (
                alias_table
                for alias, alias_table in MODEL_ALIASES.items()
                if _alias_key(alias) == key
            ),
            None,
        )
        if table is not None:
            break
    if table and upstream_kind in table:
        resolved = table[upstream_kind]
        return ModelResolution(requested, resolved, substituted=resolved != requested)
    # A benchmark names its model the way its own agent addresses it, and for
    # several agents that spelling carries a provider namespace: OpenClaw's
    # registry only knows the provider we inject under the name ``proxy``
    # (naming it ``openai`` instead collides with OpenClaw's built-in provider
    # and silently halves the context window).
    # The loop above strips such a prefix only when the bare name is an alias
    # *key*.  An id that appears solely as a *value* would otherwise go
    # upstream with the prefix intact -- and the upstream answers 400 for
    # ``proxy/<model>``.  The prefix is the client's namespace, not the
    # upstream's, so an id this upstream already serves is accepted carrying
    # one.
    if "/" in requested:
        native = _upstream_targets(upstream_kind).get(
            _alias_key(requested.rsplit("/", 1)[-1])
        )
        if native:
            return ModelResolution(requested, native, substituted=native != requested)
    if default:
        return ModelResolution(requested or default, default, substituted=bool(requested) and requested != default)
    # Unknown id: pass it through untouched rather than guessing.  An upstream
    # that does not know it will say so, which is more useful than a silent swap.
    return ModelResolution(requested, requested, substituted=False)


# --------------------------------------------------------------------------- #
# Upstreams
# --------------------------------------------------------------------------- #


class Upstream:
    """One credential + endpoint + wire protocol the gateway can call."""

    kind = "none"
    wire = "anthropic"  # "anthropic" | "openai-responses"

    def base_url(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def endpoint(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def compact_endpoint(self) -> str:
        """Responses compaction endpoint adjacent to the create endpoint."""

        if self.wire != "openai-responses":
            raise UpstreamError(
                f"{self.kind} does not expose the OpenAI Responses compact wire",
                status=501,
            )
        return f"{self.endpoint().rstrip('/')}/compact"

    def headers(self) -> dict[str, str]:  # pragma: no cover - interface
        raise NotImplementedError

    def resolve_model(self, requested: str) -> ModelResolution:
        return resolve_model(requested, self.kind)

    def on_auth_failure(self) -> None:
        """Called after an upstream 401/403.  A no-op for API-key upstreams."""

    def model_max_output_tokens(self, model: str) -> int | None:
        """The model's real output ceiling, if the upstream will say.

        Only consulted when the client sent no budget of its own.  An
        upstream that cannot answer returns ``None`` and the caller falls
        back -- but it should not invent a number here.
        """

        return None

    def prepare_native(self, request: dict[str, Any], *, model: str) -> dict[str, Any]:
        """Prepare a request when downstream and upstream speak the same wire.

        Same-wire requests must not pass through the canonical Anthropic-shaped
        representation. The OpenAI Responses protocol has provider-native item
        types (notably ``compaction_trigger`` and ``compaction``) that the
        canonical adapter cannot represent without losing information.
        """

        payload = dict(request)
        payload["model"] = model
        return payload

    def prepare_native_response(
        self, request: dict[str, Any], *, model: str
    ) -> dict[str, Any]:
        """Prepare a same-wire Responses create request.

        Kept separate from ``prepare_native`` because the latter is also used
        by ``/responses/compact``. Provider-specific fields that belong only
        on a create request must not leak onto the compact endpoint.
        """

        return self.prepare_native(request, model=model)

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "wire": self.wire, "base_url": self.base_url()}


class AnthropicAPIUpstream(Upstream):
    """The official Anthropic Messages API, authenticated with an API key."""

    kind = "anthropic"
    wire = "anthropic"

    def __init__(self, api_key: str, *, base_url: str = ANTHROPIC_DEFAULT_BASE_URL) -> None:
        self.api_key = api_key
        self._base_url = (base_url or ANTHROPIC_DEFAULT_BASE_URL).rstrip("/")
        self._model_ceilings: dict[str, int | None] = {}

    def base_url(self) -> str:
        return self._base_url

    def endpoint(self) -> str:
        return f"{self._base_url}/v1/messages"

    def model_max_output_tokens(self, model: str) -> int | None:
        """Ask Anthropic what this model's output ceiling actually is.

        ``GET /v1/models/{id}`` reports ``max_tokens`` per model, so the
        ceiling is a fact this upstream can state rather than a constant the
        gateway has to guess.  That matters because Anthropic Messages
        *requires* ``max_tokens``: when a downstream CLI sends none -- codex
        does exactly this on the Responses wire -- somebody has to fill it in,
        and filling it with a fixed 32000 quietly handed codex a fraction of
        the budget its peers were asking for on the same model.

        Cached per model, including the negative answer, so a lookup failure
        costs one request rather than one per turn.
        """

        if model in self._model_ceilings:
            return self._model_ceilings[model]
        ceiling: int | None = None
        try:
            reply = httpx.get(
                f"{self._base_url}/v1/models/{quote(model, safe='')}",
                headers=self.headers() | {"Accept": "application/json"},
                timeout=20.0,
            )
            reply.raise_for_status()
            ceiling = _optional_int(reply.json().get("max_tokens"))
        except Exception:
            # Never fatal: an unreachable capability lookup must degrade to the
            # fallback, not fail the turn behind it.
            ceiling = None
        self._model_ceilings[model] = ceiling
        return ceiling

    def headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

    # Newer Claude models reject ``temperature`` outright (400 "temperature is
    # deprecated for this model").  ``context_management`` is Claude Code's
    # server-side context editing (clearing old tool results).  The published
    # runs never had it, so it is stripped even though Claude Code's own
    # ``anthropic-beta`` header is forwarded: every harness keeps the context
    # it manages itself.  Strip both on the translated and the same-wire path.
    UNSUPPORTED_PARAMS = ("temperature", "context_management")

    def prepare(self, canonical: dict[str, Any]) -> dict[str, Any]:
        payload = canonical_to_anthropic(canonical)
        for key in self.UNSUPPORTED_PARAMS:
            payload.pop(key, None)
        return payload

    def prepare_native(self, request: dict[str, Any], *, model: str) -> dict[str, Any]:
        payload = super().prepare_native(request, model=model)
        for key in self.UNSUPPORTED_PARAMS:
            payload.pop(key, None)
        return payload


#: Codex-private fields the CLI stamps on every Responses input item.  Its own
#: ChatGPT backend accepts them; they are not part of the public Responses
#: input-item schema, and an OpenAI-compatible endpoint has been seen to reject
#: the whole request with ``Unknown parameter:
#: 'input[0].internal_chat_message_metadata_passthrough'``.  They carry client
#: bookkeeping, not model input, so dropping them changes nothing the model sees.
CODEX_PRIVATE_ITEM_FIELDS = ("internal_chat_message_metadata_passthrough",)


def _drop_codex_private_item_fields(items: Any) -> Any:
    """``items`` with ``CODEX_PRIVATE_ITEM_FIELDS`` removed from each input item."""

    if not isinstance(items, list):
        return items
    cleaned: list[Any] = []
    for item in items:
        if isinstance(item, dict) and any(
            field in item for field in CODEX_PRIVATE_ITEM_FIELDS
        ):
            item = {
                key: value
                for key, value in item.items()
                if key not in CODEX_PRIVATE_ITEM_FIELDS
            }
        cleaned.append(item)
    return cleaned


class OpenAIResponsesUpstream(Upstream):
    """The official OpenAI Responses API, authenticated with an API key."""

    kind = "openai"
    wire = "openai-responses"

    def __init__(self, api_key: str, *, base_url: str = OPENAI_DEFAULT_BASE_URL) -> None:
        self.api_key = api_key
        self._base_url = (base_url or OPENAI_DEFAULT_BASE_URL).rstrip("/")

    def base_url(self) -> str:
        return self._base_url

    def endpoint(self) -> str:
        return f"{self._base_url}/responses"

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": "InferenceGateway",
        }

    # Keep the request shape consistent across Responses endpoints by omitting
    # parameters that compatible servers can reject.
    UNSUPPORTED_PARAMS = (
        "max_output_tokens",
        "temperature",
        "top_p",
        "prompt_cache_options",
        "instant_inference",
    )

    # ``prompt_cache_options`` above is only half of an explicit cache mode.
    # The other half rides *inside* content blocks as ``prompt_cache_breakpoint``,
    # where a top-level pop cannot reach it, so walk the payload instead.
    # Dropping it costs explicit cache breakpoints -- the upstream still caches
    # implicitly, and ``prompt_cache_key`` still goes through.
    NESTED_UNSUPPORTED_FIELDS = ("prompt_cache_breakpoint",)

    @classmethod
    def _strip_nested_unsupported(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: cls._strip_nested_unsupported(item)
                for key, item in value.items()
                if key not in cls.NESTED_UNSUPPORTED_FIELDS
            }
        if isinstance(value, list):
            return [cls._strip_nested_unsupported(item) for item in value]
        return value

    @staticmethod
    def _normalize_native_input(raw_input: list[Any]) -> tuple[list[Any], list[str]]:
        """Normalize chat-shaped items accepted by Responses clients.

        Hermes' ``codex_responses`` transport keeps its conversation in OpenAI
        Chat Completions form.  Most turns happen to contain only ordinary
        roles, but an auxiliary/tool turn includes ``assistant.tool_calls`` and
        ``role=tool``, which is not a Responses input item.  Represent the same
        pair with native ``function_call`` and ``function_call_output`` items
        instead, and return ``role=system`` text separately so the caller can
        move it into ``instructions``.
        """

        normalized: list[Any] = []
        system_parts: list[str] = []
        for item in raw_input:
            if not isinstance(item, dict):
                normalized.append(item)
                continue
            role = str(item.get("role") or "").lower()
            if role == "system":
                text = _as_text(item.get("content"))
                if text:
                    system_parts.append(text)
                continue
            if role == "assistant" and isinstance(item.get("tool_calls"), list):
                text = _as_text(item.get("content"))
                if text:
                    message = {
                        key: value
                        for key, value in item.items()
                        if key != "tool_calls"
                    }
                    normalized.append(message)
                for call in item["tool_calls"]:
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function")
                    function = function if isinstance(function, dict) else {}
                    arguments = function.get("arguments", "")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, separators=(",", ":"))
                    normalized.append(
                        {
                            "type": "function_call",
                            "call_id": str(call.get("id") or call.get("call_id") or ""),
                            "name": str(function.get("name") or call.get("name") or ""),
                            "arguments": arguments,
                        }
                    )
                continue
            if role in {"tool", "function"}:
                normalized.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(
                            item.get("tool_call_id") or item.get("call_id") or ""
                        ),
                        "output": _as_text(item.get("content")),
                    }
                )
                continue
            normalized.append(item)
        return normalized, system_parts

    def prepare_native(self, request: dict[str, Any], *, model: str) -> dict[str, Any]:
        """Strip the same parameters on the same-wire path.

        A client that already speaks OpenAI Responses skips the canonical form
        entirely, so the normalization ``prepare`` applies has to be repeated
        here.  Codex's own CLI sends no ``max_output_tokens``; OpenClaw does,
        and without this every OpenClaw turn would reach the model with a
        different budget field than codex's turns.
        """

        payload = super().prepare_native(request, model=model)
        for key in self.UNSUPPORTED_PARAMS:
            payload.pop(key, None)
        # OpenClaw's Responses client represents the system prompt as an
        # ``input`` item with role=system; Codex puts the same content in the
        # top-level ``instructions`` field.  Normalize to the latter so every
        # client's system prompt reaches the model in one place; preserve every
        # non-system item and the caller's cache key.
        raw_input = payload.get("input")
        if isinstance(raw_input, list):
            remaining, system_parts = self._normalize_native_input(raw_input)
            if system_parts:
                existing = _as_text(payload.get("instructions"))
                payload["instructions"] = "\n\n".join(
                    part for part in [existing, *system_parts] if part
                )
            payload["input"] = _drop_codex_private_item_fields(remaining)
        # Native Responses callers (OpenClaw, Codex itself) bypass
        # canonical_to_responses.  Keep the same cache-key guarantee on that
        # path as on translated requests.
        payload["prompt_cache_key"] = _bounded_prompt_cache_key(
            _cache_key_from_request(request)
        )
        return self._strip_nested_unsupported(payload)

    def prepare(self, canonical: dict[str, Any]) -> dict[str, Any]:
        payload = canonical_to_responses(
            canonical, encrypted_reasoning=_encrypted_reasoning_enabled(default=True)
        )
        for key in self.UNSUPPORTED_PARAMS:
            payload.pop(key, None)
        payload.setdefault(
            "prompt_cache_key", _bounded_prompt_cache_key(CACHE_KEY_DEFAULT)
        )
        return self._strip_nested_unsupported(payload)

    def prepare_native_response(
        self, request: dict[str, Any], *, model: str
    ) -> dict[str, Any]:
        """Request the replay blob on every native Responses create call."""

        payload = self.prepare_native(request, model=model)
        # The gateway is stateless towards the upstream: conversation state
        # lives in the client and is replayed on every turn, so nothing is
        # stored server-side.  Codex, Hermes and OpenClaw send store=false
        # themselves; a client that sends no field at all would otherwise get
        # the API default (true).  Override this one field and leave the rest
        # of the native request as the client sent it.
        payload["store"] = False
        include = list(payload.get("include") or [])
        enabled = _encrypted_reasoning_enabled(default=True)
        if enabled and RESPONSES_ENCRYPTED_REASONING_INCLUDE not in include:
            include.append(RESPONSES_ENCRYPTED_REASONING_INCLUDE)
        if not enabled:
            include = [
                value
                for value in include
                if value != RESPONSES_ENCRYPTED_REASONING_INCLUDE
            ]
        if include:
            payload["include"] = include
        else:
            payload.pop("include", None)
        return payload


def _encrypted_reasoning_enabled(*, default: bool) -> bool:
    """Whether to ask this upstream for the encrypted reasoning blob.

    On by default for the ``openai`` upstream: the OpenAI Responses API returns
    the blob under ``store: false``, and the reasoning carry-over was measured
    against a Responses endpoint that does.  Off by default for an arbitrary
    configured endpoint, because ``include`` is a validated enum on the
    Responses API and an endpoint that does not implement this value answers
    400 rather than ignoring it -- the same failure mode ``UNSUPPORTED_PARAMS``
    above exists for.  Set ``VENDOR_GATEWAY_ENCRYPTED_REASONING`` to 1/0 to
    override either way.
    """

    value = _gateway_env("ENCRYPTED_REASONING").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


class ConfiguredUpstream(Upstream):
    """An API-key upstream with a configurable base URL and protocol.

    ``wire`` decides which protocol is spoken upstream, so the same class covers
    Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses endpoints.
    """

    def __init__(self, base_url: str, api_key: str, *, wire: str = "openai-responses") -> None:
        if wire not in {"anthropic", "openai-chat-completions", "openai-responses"}:
            raise ValueError(f"unsupported upstream wire: {wire}")
        self.wire = wire
        self._base_url = base_url.rstrip("/")
        self.kind = f"configured-{wire}"
        self.api_key = api_key

    #: Codex-private request fields (see ``CODEX_PRIVATE_ITEM_FIELDS``).
    #: Same-wire passthrough is otherwise byte-for-byte, so this is the one
    #: place that difference can be reconciled.
    NATIVE_ITEM_FIELDS_TO_DROP = CODEX_PRIVATE_ITEM_FIELDS

    # GLM-5.3-Flash always reasons and its Responses endpoint accepts only
    # low/high/max.  OpenClaw sends its configured thinking level as a native
    # Responses ``reasoning.effort`` field, so it bypasses the canonical
    # translation where provider-specific normalization would otherwise live.
    # Keep this correction narrowly scoped: other configured models must see
    # the reasoning level that their client requested.
    GLM_MODEL = "glm-5.3-flash"
    GLM_UNSUPPORTED_REASONING_EFFORTS = frozenset({"medium", "none", "off"})

    @classmethod
    def _normalize_glm_reasoning(
        cls, payload: dict[str, Any], *, model: str
    ) -> None:
        model_id = str(model or "").rsplit("/", 1)[-1].strip().lower()
        if model_id != cls.GLM_MODEL:
            return
        reasoning = payload.get("reasoning")
        if not isinstance(reasoning, dict):
            return
        effort = reasoning.get("effort")
        if not isinstance(effort, str):
            return
        if effort.strip().lower() not in cls.GLM_UNSUPPORTED_REASONING_EFFORTS:
            return
        payload["reasoning"] = {**reasoning, "effort": "low"}

    def prepare_native(self, request: dict[str, Any], *, model: str) -> dict[str, Any]:
        payload = super().prepare_native(request, model=model)
        if isinstance(payload.get("input"), list):
            payload["input"] = _drop_codex_private_item_fields(payload["input"])
        if self.wire == "openai-responses":
            self._normalize_glm_reasoning(payload, model=model)
        return payload

    def prepare_native_response(
        self, request: dict[str, Any], *, model: str
    ) -> dict[str, Any]:
        """Add the shared cache identity to native Responses create calls.

        OpenClaw speaks Responses natively, so it bypasses
        ``canonical_to_responses``.  Keep the cache-key behavior identical to
        the translated path, while keeping the field off ``/responses/compact``
        (which calls ``prepare_native`` directly).
        """

        payload = self.prepare_native(request, model=model)
        if self.wire == "openai-responses":
            payload["prompt_cache_key"] = _bounded_prompt_cache_key(
                _cache_key_from_request(request)
            )
        return payload

    def resolve_model(self, requested: str) -> ModelResolution:
        """Normalize qualified model references before sending them upstream."""

        requested = (requested or "").strip()
        if "/" in requested:
            return ModelResolution(
                requested=requested,
                resolved=requested.rsplit("/", 1)[-1],
                substituted=True,
            )
        return super().resolve_model(requested)

    def base_url(self) -> str:
        return self._base_url

    def endpoint(self) -> str:
        if self.wire == "anthropic":
            base = self._base_url
            if base.endswith("/v1"):
                return f"{base}/messages"
            return f"{base}/v1/messages"
        if self.wire == "openai-chat-completions":
            base = self._base_url
            if base.endswith("/chat/completions"):
                return base
            # A base URL that already ends in an API version segment (``/v1``,
            # or e.g. ``/api/paas/v4`` for GLM's official endpoint) is used as
            # is; a bare host gets the conventional ``/v1``.
            if re.search(r"/v\d+$", base):
                return f"{base}/chat/completions"
            return f"{base}/v1/chat/completions"
        base = self._base_url
        if base.endswith("/v1"):
            return f"{base}/responses"
        return f"{base}/responses"

    def headers(self) -> dict[str, str]:
        common = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.wire == "anthropic":
            return {
                **common,
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
        return {**common, "Authorization": f"Bearer {self.api_key}"}

    def prepare(self, canonical: dict[str, Any]) -> dict[str, Any]:
        if self.wire == "anthropic":
            return canonical_to_anthropic(canonical)
        if self.wire == "openai-chat-completions":
            return canonical_to_chat_completions(canonical)
        # Off unless asked for: an arbitrary Responses-compatible endpoint may
        # not implement this ``include`` value, and the API validates the enum.
        payload = canonical_to_responses(
            canonical, encrypted_reasoning=_encrypted_reasoning_enabled(default=False)
        )
        self._normalize_glm_reasoning(payload, model=str(payload.get("model") or ""))
        return payload



# --------------------------------------------------------------------------- #
# Pacing
# --------------------------------------------------------------------------- #


class Pacer:
    """One place that sees every request, so backoff can be coherent.

    Every baseline's requests share one upstream account and pass through
    here; a smaller gate would let the matrix queue behind another baseline's
    request while its own deadline runs down.
    Because every request now passes through here, a 429 or transient 5xx
    observed by one backend slows all of them down.

    It never converts a failure into a success: a 429 is still returned to the
    caller that received it.  All the pacer does is make the *next* request wait.
    """

    def __init__(self, *, max_concurrency: int = 5, min_interval_s: float = 0.0,
                 max_backoff_s: float = DEFAULT_MAX_BACKOFF, log: Callable[..., None] | None = None) -> None:
        self._semaphore = threading.Semaphore(max(1, max_concurrency))
        self._min_interval_s = max(0.0, min_interval_s)
        self._max_backoff_s = max_backoff_s
        self._lock = threading.Lock()
        self._last_start = 0.0
        self._paused_until = 0.0
        self._consecutive_limits = 0
        self._consecutive_transient_failures = 0
        #: Wall-clock epoch at which an upstream quota/usage limit is said to
        #: reset.  Observable state only: nothing here rejects or delays a
        #: request because of it (that policy is undecided).
        self._log = log or (lambda *a, **k: None)
        # Whether *this thread* currently holds a concurrency slot, so a
        # backoff sleep can hand the slot back (``sleep_released``).
        self._held = threading.local()
        self.counters: dict[str, int] = {
            "requests": 0, "completed": 0, "failed": 0, "rate_limited": 0,
            "quota_limited": 0, "retries": 0,
        }

    def _wait_for_gate(self, counter: str = "requests") -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                wait = max(self._paused_until - now, self._last_start + self._min_interval_s - now)
                if wait <= 0:
                    self._last_start = now
                    self.counters[counter] += 1
                    return
            time.sleep(min(wait, 5.0))

    def wait_for_retry(self) -> None:
        """Gate a replayed upstream POST like a fresh one.

        A pause set by any concurrent request (or by this request's own
        previous response) must also hold back a retry issued from inside
        ``Gateway.open_upstream``; counted as ``retries``, not ``requests``.
        """

        self._wait_for_gate("retries")

    def sleep_released(self, seconds: float) -> None:
        """Back off *without* occupying a concurrency slot.

        The slot bounds upstream requests in flight; a request sleeping out a
        retry delay is not one, and holding the slot idle for up to 16 s per
        retry starves other requests that could be served.  It is handed back
        for the sleep and re-acquired afterwards (Condition waiters are woken
        in FIFO order, so the retrying request queues rather than starving).
        Outside a ``with pacer`` block this is a plain sleep.
        """

        held = bool(getattr(self._held, "depth", 0))
        if held:
            self._semaphore.release()
        try:
            time.sleep(seconds)
        finally:
            if held:
                self._semaphore.acquire()

    def __enter__(self) -> "Pacer":
        self._semaphore.acquire()
        try:
            self._wait_for_gate()
        except BaseException:
            self._semaphore.release()
            raise
        self._held.depth = getattr(self._held, "depth", 0) + 1
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._held.depth = max(0, getattr(self._held, "depth", 0) - 1)
        self._semaphore.release()

    def note_status(
        self, status: int, *, retry_after: str | None = None, body: str | None = None
    ) -> None:
        quota = _quota_refusal(status, body) if status == 429 and body else None
        with self._lock:
            if quota is not None:
                # Quota refusals are terminal and do not stall unrelated requests.
                self.counters["failed"] += 1
                self.counters["quota_limited"] += 1
                self._log("pace.quota_limited", signal=quota["signal"])
            elif status == 429 or status == 529:
                self.counters["rate_limited"] += 1
                # A burst of concurrent refusals counts as one backoff signal.
                if time.monotonic() >= self._paused_until:
                    self._consecutive_limits += 1
                delay = _parse_retry_after(retry_after)
                if delay is None:
                    delay = min(2.0 ** self._consecutive_limits, self._max_backoff_s)
                delay = min(delay, self._max_backoff_s)
                self._paused_until = max(self._paused_until, time.monotonic() + delay)
                self._log("pace.backoff", status=status, seconds=round(delay, 1))
            elif status in {502, 503, 504}:
                self.counters["failed"] += 1
                if time.monotonic() >= self._paused_until:
                    self._consecutive_transient_failures += 1
                delay = _parse_retry_after(retry_after)
                if delay is None:
                    delay = min(
                        2.0 ** self._consecutive_transient_failures,
                        self._max_backoff_s,
                    )
                delay = min(delay, self._max_backoff_s)
                self._paused_until = max(self._paused_until, time.monotonic() + delay)
                self._log("pace.backoff", status=status, seconds=round(delay, 1))
            elif status >= 400:
                self.counters["failed"] += 1
            else:
                self.counters["completed"] += 1
                self._consecutive_limits = 0
                self._consecutive_transient_failures = 0

    def note_failure(self) -> None:
        with self._lock:
            self.counters["failed"] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            remaining = max(0.0, self._paused_until - time.monotonic())
            return {
                **self.counters,
                "paused_for_s": round(remaining, 1),
            }


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Canonical request  <->  wire translations
# --------------------------------------------------------------------------- #
#
# The canonical form is Anthropic-Messages-shaped: three of the four downstream
# clients speak it natively, and its content-block model is the richer of the
# two for tool use.  Decoders bring each downstream protocol to it; encoders
# take it to each upstream wire.  That is 2 + 2 adapters rather than a pair for
# every (downstream, upstream) combination.
#
# When downstream and upstream speak the *same* wire the gateway relays instead
# of round-tripping through the canonical form -- see ``_relay``.  That
# keeps the three backends that work today on a byte-for-byte identical path.


def _anthropic_reasoning_effort(request: dict[str, Any]) -> str | None:
    """Return Anthropic's requested effort for a translated Responses call.

    Claude Code expresses ``--effort`` as Anthropic's
    ``output_config.effort``.  That field is not part of the canonical message
    contents, but it must survive an Anthropic -> Responses translation or the
    Responses upstream silently falls back to its model default.  Keep this
    extraction deliberately narrow: manual ``thinking.budget_tokens`` is not
    an effort level and cannot be converted without changing the client's
    request semantics.
    """

    output_config = request.get("output_config")
    if not isinstance(output_config, dict):
        return None
    effort = output_config.get("effort")
    if not isinstance(effort, str):
        return None
    effort = effort.strip()
    return effort or None


def anthropic_request_to_canonical(request: dict[str, Any]) -> dict[str, Any]:
    canonical = {
        "model": str(request.get("model") or ""),
        "system": request.get("system"),
        "messages": request.get("messages") or [],
        "tools": request.get("tools") or [],
        "tool_choice": request.get("tool_choice"),
        "parallel_tool_calls": request.get("parallel_tool_calls"),
        # Claude Code's --effort arrives here as output_config.effort.  Keep it
        # out of messages, but carry it to canonical_to_responses below.
        "reasoning_effort": _anthropic_reasoning_effort(request),
        # ``None`` when the client sent no budget.  It is deliberately not
        # defaulted here: the gateway must be able to tell "asked for N"
        # apart from "asked for nothing", because only one upstream is
        # obliged to fill the gap.
        "max_tokens": _optional_int(request.get("max_tokens")),
        "temperature": request.get("temperature"),
        "stream": bool(request.get("stream")),
        "metadata": request.get("metadata") or {},
        # Keep the cache identity and the original Anthropic breakpoint map
        # beside the messages.  The latter is intentionally metadata only:
        # native Anthropic requests still use the untouched message blocks.
        "cache_key": _cache_key_from_request(request),
        "cache_key_explicit": _has_explicit_cache_key(request),
    }
    canonical["cache_breakpoints"] = _cache_breakpoints(canonical)
    return canonical


def responses_request_to_canonical(
    request: dict[str, Any], *, reasoning_issuer: str | None = None
) -> dict[str, Any]:
    """OpenAI Responses -> canonical.

    This direction is what makes codex able to run on an Anthropic credential:
    every open-source Anthropic proxy translates the other way (Anthropic ->
    OpenAI, so Claude Code can use OpenAI models), so this half did not exist.

    Consecutive assistant-side items -- reasoning, assistant messages and
    function calls between two user/tool turns -- become one assistant
    message, the shape every upstream wire expects for one model turn.  A
    ``reasoning`` item is restored as a ``thinking`` block on that message only
    when it carries an envelope this gateway minted for ``reasoning_issuer``;
    any other reasoning item cannot be used by a non-Responses upstream and is
    dropped.  It used to fall through to the generic branch and become an
    empty *user* message.
    """
    messages: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []
    pending_thinking: list[dict[str, Any]] = []
    open_assistant: dict[str, Any] | None = None

    def flush_results() -> None:
        if pending_tool_results:
            messages.append({"role": "user", "content": list(pending_tool_results)})
            pending_tool_results.clear()

    def close_assistant() -> None:
        nonlocal open_assistant
        if open_assistant is not None and not open_assistant["content"]:
            open_assistant["content"] = ""
        open_assistant = None

    def assistant_content() -> list[dict[str, Any]]:
        nonlocal open_assistant
        if open_assistant is None:
            flush_results()
            open_assistant = {"role": "assistant", "content": []}
            messages.append(open_assistant)
        # Reasoning belongs in front of the first block that follows it.
        open_assistant["content"].extend(pending_thinking)
        pending_thinking.clear()
        return open_assistant["content"]

    raw_input = request.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
        raw_input = []
    for item in raw_input or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "reasoning":
            text = (
                open_reasoning(item.get("encrypted_content"), issuer=reasoning_issuer)
                if reasoning_issuer
                else None
            )
            if text:
                pending_thinking.append({"type": "thinking", "thinking": text})
        elif item_type == "function_call":
            assistant_content().append({
                "type": "tool_use",
                "id": _anthropic_tool_id(str(item.get("call_id") or item.get("id") or "")),
                "name": str(item.get("name") or "tool"),
                "input": _json_object(item.get("arguments")),
            })
        elif item_type == "function_call_output":
            close_assistant()
            pending_tool_results.append({
                "type": "tool_result",
                "tool_use_id": _anthropic_tool_id(str(item.get("call_id") or "")),
                # A Responses function output may carry input_text and
                # input_image parts.  Do not let _as_text() turn the image's
                # base64 into prompt text while crossing to Anthropic.
                "content": _responses_tool_output_to_anthropic(item.get("output")),
            })
        elif str(item.get("role") or "") == "assistant":
            content = _responses_content_to_anthropic(item.get("content"))
            blocks = assistant_content()
            if isinstance(content, list):
                blocks.extend(content)
            elif content:
                blocks.append({"type": "text", "text": content})
        else:
            close_assistant()
            flush_results()
            messages.append({
                "role": "user",
                "content": _responses_content_to_anthropic(item.get("content")),
            })
    close_assistant()
    flush_results()

    tools: list[dict[str, Any]] = []
    for tool in request.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") in RESPONSES_WEB_SEARCH_TOOL_TYPES:
            # A hosted tool carries no ``name``, so the name check below used
            # to drop it silently: a Responses client asking for web search
            # reached an Anthropic upstream, or came back out of
            # ``canonical_to_responses``, with the tool gone.
            tools.append({
                "type": ANTHROPIC_WEB_SEARCH_TOOL_TYPE,
                "name": "web_search",
            })
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        tools.append({
            "name": name,
            "description": str(tool.get("description") or ""),
            "input_schema": tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {"type": "object"},
        })

    canonical = {
        "model": str(request.get("model") or ""),
        "system": request.get("instructions"),
        "messages": messages,
        "tools": tools,
        "tool_choice": _responses_tool_choice_to_anthropic(request.get("tool_choice")),
        "parallel_tool_calls": request.get("parallel_tool_calls"),
        "max_tokens": _optional_int(request.get("max_output_tokens")),
        "temperature": request.get("temperature"),
        "stream": bool(request.get("stream")),
        "metadata": {"user_id": request.get("prompt_cache_key")} if request.get("prompt_cache_key") else {},
        "cache_key": _cache_key_from_request(request),
        "cache_key_explicit": _has_explicit_cache_key(request),
    }
    canonical["cache_breakpoints"] = _cache_breakpoints(canonical)
    return canonical


def _responses_content_to_anthropic(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return _as_text(content)
    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
        elif isinstance(part, dict):
            part_type = part.get("type")
            if part_type in {"input_text", "output_text", "text"}:
                blocks.append({"type": "text", "text": str(part.get("text") or "")})
            elif part_type in {"input_image", "image", "image_url"}:
                image = _wire_image_to_anthropic(part)
                if image is not None:
                    blocks.append(image)
            else:
                blocks.append({"type": "text", "text": json.dumps(part, ensure_ascii=False, default=str)})
    return blocks or ""


def _data_url_to_anthropic_image(value: Any) -> dict[str, Any] | None:
    """Decode an OpenAI-style base64 data URL into an Anthropic image block."""

    if not isinstance(value, str) or not value.startswith("data:"):
        return None
    header, separator, data = value[5:].partition(",")
    if not separator or not data:
        return None
    header_parts = [part.strip() for part in header.split(";") if part.strip()]
    if not any(part.lower() == "base64" for part in header_parts[1:]):
        return None
    media_type = header_parts[0] if header_parts else "image/png"
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def _wire_image_to_anthropic(part: Any) -> dict[str, Any] | None:
    """Normalize Responses, Completions, and OpenClaw image spellings."""

    if not isinstance(part, dict):
        return None
    source = part.get("source")
    if isinstance(source, dict) and source.get("type") == "base64":
        data = source.get("data")
        if isinstance(data, str) and data:
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": (
                        source.get("media_type")
                        or source.get("mediaType")
                        or "image/png"
                    ),
                    "data": data,
                },
            }

    if part.get("type") == "image":
        data = part.get("data")
        if isinstance(data, str) and data:
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": part.get("mimeType") or part.get("media_type") or "image/png",
                    "data": data,
                },
            }

    image_url = part.get("image_url")
    if isinstance(image_url, dict):
        image_url = image_url.get("url")
    return _data_url_to_anthropic_image(image_url)


def _responses_tool_output_to_anthropic(value: Any) -> Any:
    """Convert Responses function output without stringifying images."""

    if not isinstance(value, list):
        return _as_text(value)
    converted = _responses_content_to_anthropic(value)
    if not isinstance(converted, list):
        return converted
    if any(
        isinstance(block, dict) and block.get("type") == "image"
        for block in converted
    ):
        return converted
    return _as_text(converted)


def _anthropic_image_to_responses(part: Any) -> dict[str, Any] | None:
    """Encode one canonical/Anthropic image as a Responses input_image."""

    image = _wire_image_to_anthropic(part)
    if image is None:
        return None
    source = image["source"]
    return {
        "type": "input_image",
        "image_url": (
            f"data:{source['media_type']};base64,{source['data']}"
        ),
    }


def _anthropic_image_to_completions(part: Any) -> dict[str, Any] | None:
    """Encode one canonical/Anthropic image as a Chat Completions part."""

    image = _wire_image_to_anthropic(part)
    if image is None:
        return None
    source = image["source"]
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:{source['media_type']};base64,{source['data']}"
        },
    }


def _anthropic_blocks_to_completions_content(value: Any) -> Any:
    """Encode text/image blocks without putting image data in a text part."""

    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return _as_text(value)
    text_parts: list[str] = []
    image_parts: list[dict[str, Any]] = []
    for block in value:
        if not isinstance(block, dict):
            if isinstance(block, str):
                text_parts.append(block)
            continue
        if block.get("type") == "text":
            text_parts.append(str(block.get("text") or ""))
            continue
        if block.get("type") == "image":
            image = _anthropic_image_to_completions(block)
            if image is not None:
                image_parts.append(image)
            continue
        text_parts.append(_as_tool_result_text([block]))
    if image_parts:
        parts: list[dict[str, Any]] = []
        if text_parts:
            parts.append({"type": "text", "text": "".join(text_parts)})
        parts.extend(image_parts)
        return parts
    return "".join(text_parts)


def _anthropic_image_parts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    images: list[dict[str, Any]] = []
    for block in value:
        image = _anthropic_image_to_completions(block)
        if image is not None:
            images.append(image)
    return images


def _responses_tool_choice_to_anthropic(value: Any) -> Any:
    if value in {None, "auto"}:
        return None
    if value == "required":
        return {"type": "any"}
    if value == "none":
        return None
    if isinstance(value, dict) and value.get("type") == "function" and value.get("name"):
        return {"type": "tool", "name": value["name"]}
    return None


def completions_request_to_canonical(request: dict[str, Any]) -> dict[str, Any]:
    """OpenAI Chat Completions -> canonical.

    Lets a client that speaks only classic Completions
    (``POST /v1/chat/completions``) run on any upstream this gateway fronts,
    alongside the two other wires it accepts (Anthropic Messages, OpenAI
    Responses).
    """
    messages: list[dict[str, Any]] = []
    system: str | None = None
    for msg in request.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        if role in {"system", "developer"}:
            text = _as_text(msg.get("content"))
            system = f"{system}\n\n{text}" if system else text
            continue
        if role == "tool":
            tool_content = msg.get("content")
            messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": _anthropic_tool_id(str(msg.get("tool_call_id") or "")),
                    "content": (
                        _completions_content_to_anthropic(tool_content)
                        if isinstance(tool_content, list)
                        else _as_tool_result_text(tool_content)
                    ),
                }],
            })
            continue
        content = _completions_content_to_anthropic(msg.get("content"))
        blocks: list[dict[str, Any]] = (
            content if isinstance(content, list)
            else ([{"type": "text", "text": content}] if content else [])
        )
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            blocks.append({
                "type": "tool_use",
                "id": _anthropic_tool_id(str(call.get("id") or "")),
                "name": str(fn.get("name") or "tool"),
                "input": _json_object(fn.get("arguments")),
            })
        messages.append({
            "role": "assistant" if role == "assistant" else "user",
            "content": blocks or "",
        })

    tools: list[dict[str, Any]] = []
    for tool in request.get("tools") or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        tools.append({
            "name": name,
            "description": str(fn.get("description") or ""),
            "input_schema": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object"},
        })

    max_tokens = _optional_int(request.get("max_completion_tokens"))
    if max_tokens is None:
        max_tokens = _optional_int(request.get("max_tokens"))

    canonical = {
        "model": str(request.get("model") or ""),
        "system": system,
        "messages": messages,
        "tools": tools,
        "tool_choice": _completions_tool_choice_to_anthropic(request.get("tool_choice")),
        "parallel_tool_calls": request.get("parallel_tool_calls"),
        "max_tokens": max_tokens,
        "temperature": request.get("temperature"),
        "stream": bool(request.get("stream")),
        "metadata": {},
        # Same rule as the other two wires: whatever identity the client sent
        # survives to the upstream, and a client that sent none still gets a
        # stable key rather than an accidental provider default.
        "cache_key": _cache_key_from_request(request),
        "cache_key_explicit": _has_explicit_cache_key(request),
    }
    canonical["cache_breakpoints"] = _cache_breakpoints(canonical)
    return canonical


def _completions_content_to_anthropic(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return _as_text(content)
    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
        elif isinstance(part, dict):
            part_type = part.get("type")
            if part_type == "text":
                blocks.append({"type": "text", "text": str(part.get("text") or "")})
            elif part_type in {"image_url", "input_image", "image"}:
                image = _wire_image_to_anthropic(part)
                if image is not None:
                    blocks.append(image)
            else:
                blocks.append({"type": "text", "text": json.dumps(part, ensure_ascii=False, default=str)})
    return blocks or ""


def _completions_tool_choice_to_anthropic(value: Any) -> Any:
    if value in {None, "auto"}:
        return None
    if value == "required":
        return {"type": "any"}
    if value == "none":
        return None
    if isinstance(value, dict) and value.get("type") == "function" and (value.get("function") or {}).get("name"):
        return {"type": "tool", "name": value["function"]["name"]}
    return None


def canonical_to_chat_completions(canonical: dict[str, Any]) -> dict[str, Any]:
    """Turn the gateway's canonical messages into OpenAI Chat Completions."""

    messages: list[dict[str, Any]] = []
    system = canonical.get("system")
    if system:
        messages.append({"role": "system", "content": _as_text(system)})
    for message in canonical.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        content = message.get("content")
        if role == "tool_result":
            messages.append({
                "role": "tool",
                "tool_call_id": str(message.get("tool_use_id") or ""),
                "content": _as_tool_result_text(content),
            })
            continue
        if role == "tool":
            messages.append({
                "role": "tool",
                "tool_call_id": str(message.get("tool_call_id") or ""),
                "content": _as_tool_result_text(content),
            })
            continue
        if role not in {"user", "assistant", "system", "developer"}:
            role = "user"
        if role == "user" and isinstance(content, list):
            tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            if tool_results:
                text_blocks = [b for b in content if not (isinstance(b, dict) and b.get("type") == "tool_result")]
                if text_blocks:
                    messages.append({
                        "role": "user",
                        "content": _anthropic_blocks_to_completions_content(text_blocks),
                    })
                tool_result_images: list[dict[str, Any]] = []
                for result in tool_results:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(result.get("tool_use_id") or ""),
                        "content": _as_tool_result_text(result.get("content")),
                    })
                    tool_result_images.extend(_anthropic_image_parts(result.get("content")))
                if tool_result_images:
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Attached image(s) from tool result:"},
                            *tool_result_images,
                        ],
                    })
                continue
        payload: dict[str, Any] = {"role": role, "content": None}
        text_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        blocks = content if isinstance(content, list) else []
        if isinstance(content, str):
            text_parts.append(content)
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text_parts.append(str(block.get("text") or ""))
            elif block_type in {"thinking", "reasoning"}:
                reasoning_parts.append(str(block.get("thinking") or block.get("text") or ""))
            elif block_type == "tool_use":
                tool_calls.append({
                    "id": str(block.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or "tool"),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                })
            elif block_type == "image":
                image = _anthropic_image_to_completions(block)
                if image is not None:
                    image_parts.append(image)
        if image_parts:
            payload["content"] = [
                *([{"type": "text", "text": "".join(text_parts)}] if text_parts else []),
                *image_parts,
            ]
        elif text_parts:
            payload["content"] = "".join(text_parts)
        if reasoning_parts:
            payload["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls:
            payload["tool_calls"] = tool_calls
            payload["content"] = payload.get("content")
        messages.append(payload)
    payload = {
        "model": canonical["model"],
        "messages": messages,
        "stream": bool(canonical.get("stream")),
    }
    max_tokens = _optional_int(canonical.get("max_tokens"))
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if canonical.get("temperature") is not None:
        payload["temperature"] = canonical["temperature"]
    if canonical.get("tools"):
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.get("name"),
                    "description": tool.get("description") or "",
                    "parameters": tool.get("input_schema") or {"type": "object"},
                },
            }
            for tool in canonical["tools"]
            if isinstance(tool, dict) and tool.get("name")
        ]
    choice = canonical.get("tool_choice")
    if choice:
        if isinstance(choice, dict) and choice.get("type") == "tool":
            payload["tool_choice"] = {
                "type": "function",
                "function": {"name": choice.get("name")},
            }
        elif choice == {"type": "any"}:
            payload["tool_choice"] = "required"
        else:
            payload["tool_choice"] = choice
    return payload


def _without_unsigned_thinking(messages: Any) -> Any:
    """Drop thinking blocks Anthropic cannot verify.

    A thinking block restored from another provider's plaintext reasoning has no
    Anthropic signature, and Messages rejects an unsigned one outright.
    """

    if not isinstance(messages, list):
        return messages
    cleaned: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "thinking" and not b.get("signature")
            for b in content
        ):
            message = {
                **message,
                "content": [
                    b for b in content
                    if not (isinstance(b, dict) and b.get("type") == "thinking" and not b.get("signature"))
                ],
            }
        cleaned.append(message)
    return cleaned


_ANTHROPIC_UNCACHEABLE_BLOCKS = frozenset({"thinking", "redacted_thinking"})


def _with_cache_mark(blocks: list[Any]) -> list[Any]:
    """Return ``blocks`` with a cache breakpoint on its last cacheable block."""

    for index in range(len(blocks) - 1, -1, -1):
        block = blocks[index]
        if not isinstance(block, dict) or block.get("type") in _ANTHROPIC_UNCACHEABLE_BLOCKS:
            continue
        if block.get("type") == "text" and not block.get("text"):
            continue
        marked = list(blocks)
        marked[index] = {**block, "cache_control": {"type": "ephemeral"}}
        return marked
    return blocks


def _mark_translated_request_for_caching(payload: dict[str, Any]) -> None:
    """Give a request that arrived without cache breakpoints two of its own.

    Anthropic caches only up to a breakpoint the request names.  A client that
    speaks Messages sets its own and they pass through untouched.  A request
    translated from Responses or Chat Completions has none, so every turn of a
    long session would be billed as fresh input.  One breakpoint after the
    system prompt and one after the last message make each turn read the
    previous turn's prefix from the cache.
    """

    if _cache_breakpoints(payload):
        return
    system = payload.get("system")
    if isinstance(system, str) and system:
        payload["system"] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
    elif isinstance(system, list):
        payload["system"] = _with_cache_mark(system)
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str) and content:
        content = [{"type": "text", "text": content}]
    if isinstance(content, list):
        payload["messages"] = [*messages[:-1], {**last, "content": _with_cache_mark(content)}]


def canonical_to_anthropic(canonical: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": canonical["model"],
        "messages": _without_unsigned_thinking(canonical.get("messages") or []),
        "max_tokens": int(canonical.get("max_tokens") or DEFAULT_MAX_TOKENS),
        "stream": bool(canonical.get("stream")),
    }
    system = canonical.get("system")
    if system:
        payload["system"] = system
    if canonical.get("tools"):
        payload["tools"] = canonical["tools"]
    if canonical.get("tool_choice"):
        payload["tool_choice"] = canonical["tool_choice"]
    if canonical.get("temperature") is not None:
        payload["temperature"] = canonical["temperature"]
    metadata = dict(canonical.get("metadata") or {})
    cache_key = canonical.get("cache_key")
    if cache_key and canonical.get("cache_key_explicit") and not metadata.get("user_id"):
        # Anthropic has no prompt_cache_key field.  Preserve the identity in
        # its supported metadata envelope when crossing from Responses.
        metadata["user_id"] = str(cache_key)
    if metadata:
        payload["metadata"] = metadata
    _mark_translated_request_for_caching(payload)
    return payload


RESPONSES_ENCRYPTED_REASONING_INCLUDE = "reasoning.encrypted_content"


def canonical_to_responses(
    canonical: dict[str, Any], *, encrypted_reasoning: bool = False
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": canonical["model"],
        "input": _anthropic_messages_to_responses_input(
            canonical.get("messages"), encrypted_reasoning=encrypted_reasoning
        ),
        # The gateway keeps no server-side conversation state: some Responses
        # backends refuse both halves of it (store=true answers 400 "Store
        # must be set to false", previous_response_id answers 400
        # "Unsupported parameter"), and the clients replay their history
        # anyway. So a turn does not reference the one before it, and the
        # whole history is resent every time.
        #
        # That is also why the encrypted-reasoning stash below exists rather
        # than being redundant with previous_response_id: with no server-side
        # chain, the client is the only thing that can carry a reasoning item
        # forward. The upstream does emit them -- a probe returned
        # ["reasoning", "function_call"] in that order -- which is what makes
        # anchoring a stash to the following call_id possible at all.
        "store": False,
        "stream": bool(canonical.get("stream")),
    }
    # Omitted when the client omitted it.  The Responses API applies the
    # model's own default, which is the whole point: a gateway that invents
    # a budget silently caps a CLI that never asked to be capped.
    max_tokens = _optional_int(canonical.get("max_tokens"))
    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens
    # A translated Anthropic request has its own per-request effort setting.
    # Prefer that over the process-level default so Claude Code's --effort is
    # not lost at the protocol boundary.  The environment remains the
    # fallback for clients that do not expose an effort field.
    reasoning_effort = canonical.get("reasoning_effort")
    if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
        reasoning_effort = _gateway_env("REASONING_EFFORT")
    reasoning_effort = reasoning_effort.strip()
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    system = _as_text(canonical.get("system"))
    if system:
        payload["instructions"] = system
    tools = []
    has_function_tool = False
    wants_web_search = False
    for tool in canonical.get("tools") or []:
        if _anthropic_web_search_tool(tool):
            # Anthropic's server-side search becomes the upstream's own hosted
            # search.  Emitting it as a function tool (which is what happened
            # before, because it carries a ``name``) hands the model a tool
            # nobody implements: it calls ``web_search``, the gateway forwards
            # the call downstream as an ordinary tool_use, and Claude Code --
            # which has no client-side implementation of it, precisely because
            # the tool is meant to run server-side -- has nothing to answer
            # with.  ``allowed_domains`` / ``blocked_domains`` / ``max_uses``
            # have no Responses equivalent and are dropped rather than
            # approximated; the model is never told the search was narrowed.
            if not wants_web_search:
                wants_web_search = True
                tools.append({"type": "web_search"})
            continue
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        has_function_tool = True
        tools.append({
            "type": "function",
            "name": tool["name"],
            "description": str(tool.get("description") or ""),
            "parameters": tool.get("input_schema") if isinstance(tool.get("input_schema"), dict) else {"type": "object"},
        })
    if tools:
        payload["tools"] = tools
    if has_function_tool:
        # Preserve an explicit caller choice. The old unconditional True
        # overrode a client's native-tool policy (one that deliberately
        # disables parallel calls) and made the translated request differ from
        # the request received by the gateway.
        parallel_tool_calls = canonical.get("parallel_tool_calls")
        payload["parallel_tool_calls"] = (
            bool(parallel_tool_calls)
            if parallel_tool_calls is not None
            else True
        )
    if wants_web_search:
        include = list(payload.get("include") or [])
        if RESPONSES_WEB_SEARCH_INCLUDE not in include:
            include.append(RESPONSES_WEB_SEARCH_INCLUDE)
        payload["include"] = include
    if encrypted_reasoning and has_function_tool:
        # The current Anthropic translation carries replay state indirectly by
        # associating it with a ``tool_use`` id that the client echoes next
        # turn. This is an implementation constraint, not a Responses protocol
        # constraint: ordinary reasoning items are replayable too, but this
        # translator does not yet expose a client-carried Anthropic block or a
        # conversation key for them. A tool-less request would therefore ask
        # for a blob this implementation cannot currently recover.
        include = list(payload.get("include") or [])
        if RESPONSES_ENCRYPTED_REASONING_INCLUDE not in include:
            include.append(RESPONSES_ENCRYPTED_REASONING_INCLUDE)
        payload["include"] = include
    choice = canonical.get("tool_choice")
    if isinstance(choice, str) and choice in {"auto", "none", "required"}:
        # Some Responses clients send the OpenAI string form. Dropping
        # it silently changed required native tool calls into the provider
        # default (auto), which returned plain text instead of a tool call.
        payload["tool_choice"] = choice
    elif isinstance(choice, dict):
        if choice.get("type") == "any":
            payload["tool_choice"] = "required"
        elif choice.get("type") == "tool" and choice.get("name") == "web_search" and wants_web_search:
            # Claude Code pins the sub-query to its search tool by name.  A
            # hosted tool is not addressable as ``{"type":"function"}``, and
            # naming a function that does not exist fails the whole request,
            # so express the same intent the way the Responses API takes it.
            payload["tool_choice"] = "required"
        elif choice.get("type") == "tool" and choice.get("name"):
            payload["tool_choice"] = {"type": "function", "name": choice["name"]}
    # Responses cache identity is a request-level field, not an Anthropic
    # content-block field.  Carry it through the canonical adapter explicitly;
    # otherwise a request that arrived on the Anthropic or Completions wire
    # reaches a Responses upstream with no key at all and silently falls back
    # to an accidental provider default.  That loss was measurable: prompt-cache
    # hit rates of 74% (claude-code) and 62-74% (openclaw) against 92-95% for
    # codex, which relays natively and keeps its own key.
    # Bounded because Responses endpoints refuse keys longer than 64 characters
    # and refusing the request loses the cache for the whole conversation.
    cache_key = canonical.get("cache_key")
    if isinstance(cache_key, str) and cache_key.strip():
        payload["prompt_cache_key"] = _bounded_prompt_cache_key(cache_key.strip())
    return payload


def _anthropic_messages_to_responses_input(
    messages: Any, *, encrypted_reasoning: bool = False
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return output
    # Gated on the same flag as the request side, so the kill switch really does
    # kill it: an upstream that was never asked for a blob must not be sent one
    # left over from before the switch was thrown.
    #
    # Empty unless every tool_use in the history has a stashed entry; see
    # _reasoning_for_history for why partial is worse than none.  It is also
    # empty whenever the upstream was never asked for encrypted reasoning,
    # because then nothing was ever stashed -- so this costs one dict lookup
    # per tool_use on the paths that do not use the feature.
    reasoning_by_tool_use = (
        _reasoning_for_history(messages) if encrypted_reasoning else {}
    )
    emitted_reasoning_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = "assistant" if str(message.get("role")) == "assistant" else "user"
        content = message.get("content")
        text_parts: list[str] = []
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif block_type == "image":
                    image = _anthropic_image_to_responses(block)
                    if image is None:
                        # Never fall through to json.dumps() for a media
                        # block: that is how a failed image conversion turns
                        # raw base64 into ordinary prompt text.
                        text_parts.append(TOOL_RESULT_IMAGE_PLACEHOLDER)
                    else:
                        if text_parts:
                            output.append({"role": role, "content": "\n".join(text_parts)})
                            text_parts = []
                        output.append({"role": role, "content": [image]})
                elif block_type == "tool_use":
                    if text_parts:
                        output.append({"role": role, "content": "\n".join(text_parts)})
                        text_parts = []
                    # Immediately before the function_call it belongs to:
                    # Responses requires a reasoning item to be adjacent to the
                    # item that follows it.  De-duplicated by the id the
                    # upstream gave it, because one reasoning item can precede
                    # several tool calls and is stashed under each of them.
                    for item in reasoning_by_tool_use.get(str(block.get("id") or ""), ()):
                        item_id = str(item.get("_id") or "")
                        if item_id and item_id in emitted_reasoning_ids:
                            continue
                        if item_id:
                            emitted_reasoning_ids.add(item_id)
                        output.append(
                            {k: v for k, v in item.items() if k != "_id"}
                        )
                    output.append({
                        "type": "function_call",
                        "call_id": _responses_call_id(str(block.get("id") or "")),
                        "name": str(block.get("name") or "tool"),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    })
                elif block_type == "tool_result":
                    if text_parts:
                        output.append({"role": role, "content": "\n".join(text_parts)})
                        text_parts = []
                    # A tool_result's content can itself be a list of blocks
                    # (e.g. Claude Code's Read tool returning an image it
                    # just captured) -- _as_text() only extracts "text" keys
                    # and silently drops everything else, so an image block
                    # in here was being lost entirely (confirmed live: a
                    # screenshot read back through a tool_result never
                    # reached the model). The Responses API's
                    # function_call_output.output is text-only regardless of
                    # wire, so split out any image blocks and follow the
                    # tool output with a real input_image item the model can
                    # actually see, instead of stuffing base64 into a string
                    # field that was never going to render as an image.
                    result_content = block.get("content")
                    result_images: list[dict[str, Any]] = []
                    if isinstance(result_content, list):
                        for part in result_content:
                            image = _anthropic_image_to_responses(part)
                            if image is not None:
                                result_images.append(image)
                    output.append({
                        "type": "function_call_output",
                        "call_id": _responses_call_id(str(block.get("tool_use_id") or "")),
                        "output": _as_tool_result_text(result_content),
                    })
                    if result_images:
                        output.append({"role": "user", "content": result_images})
                elif block_type in {"thinking", "redacted_thinking"}:
                    # Reasoning reaches a Responses upstream only as its own
                    # replayable item (see the stash above).  Dumping the block
                    # as JSON text would show the model its reasoning as
                    # something it said.
                    continue
                else:
                    text_parts.append(json.dumps(block, ensure_ascii=False, default=str))
        if text_parts:
            output.append({"role": role, "content": "\n".join(text_parts)})
    return output


#: Left where a nested image was, on the Anthropic->Anthropic path only.
TOOL_RESULT_IMAGE_PLACEHOLDER = "[Image content moved to message-level visual content]"


def _replace_nested_images(value: Any, lifted: list[dict[str, Any]]) -> Any:
    if isinstance(value, list):
        return [_replace_nested_images(item, lifted) for item in value]
    if isinstance(value, dict):
        if value.get("type") == "image":
            lifted.append(value)
            return {"type": "text", "text": TOOL_RESULT_IMAGE_PLACEHOLDER}
        return {key: _replace_nested_images(item, lifted) for key, item in value.items()}
    return value


def lift_tool_result_images(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Move images nested inside ``tool_result`` blocks up to message level.

    Anthropic -> Anthropic only.  Claude Code's Read tool returns a screenshot
    as an ``image`` block *inside* a ``tool_result``; Anthropic-compatible
    endpoints that only honour an image at message level drop the nested one
    and say nothing, so the task sees a blank screenshot.

    The Anthropic -> Responses direction must not use this.  It already has a
    better answer: ``_anthropic_messages_to_responses_input`` emits a real
    ``input_image`` item for the same block, which the model can actually see,
    whereas this leaves a placeholder plus a copy.

    Returns a new payload; the caller's request is never mutated.
    """

    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload, 0

    lifted_total = 0
    rewritten_messages: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(message, dict) or message.get("role") != "user" or not isinstance(content, list):
            rewritten_messages.append(message)
            continue
        lifted: list[dict[str, Any]] = []
        rewritten_content: list[Any] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                block = {**block, "content": _replace_nested_images(block.get("content"), lifted)}
            rewritten_content.append(block)
        if not lifted:
            rewritten_messages.append(message)
            continue
        lifted_total += len(lifted)
        rewritten_messages.append({**message, "content": rewritten_content + lifted})

    if not lifted_total:
        return payload, 0
    return {**payload, "messages": rewritten_messages}, lifted_total


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
            else:
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
        return "\n".join(parts)
    return json.dumps(value, ensure_ascii=False, default=str)


def _as_tool_result_text(value: Any) -> str:
    """Extract tool text while replacing media with a short marker.

    ``function_call_output.output`` and Chat Completions ``role=tool`` content
    are text fields.  Their corresponding image is emitted separately as a
    real image content part, so serializing the original block here would
    double the prompt and make base64 part of the model-visible text.
    """

    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, dict):
                if block.get("type") in {"image", "input_image", "image_url"}:
                    parts.append(TOOL_RESULT_IMAGE_PLACEHOLDER)
                elif isinstance(block.get("text"), str):
                    parts.append(block["text"])
                else:
                    parts.append(json.dumps(_redact_media_blocks(block), ensure_ascii=False, default=str))
            elif isinstance(block, str):
                parts.append(block)
            else:
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
        return "\n".join(parts)
    if isinstance(value, dict) and value.get("type") in {"image", "input_image", "image_url"}:
        return TOOL_RESULT_IMAGE_PLACEHOLDER
    return _as_text(value)


def _redact_media_blocks(value: Any) -> Any:
    """Remove nested image objects before an unknown tool value is serialized."""

    if isinstance(value, list):
        return [_redact_media_blocks(item) for item in value]
    if isinstance(value, dict):
        if value.get("type") in {"image", "input_image", "image_url"}:
            return TOOL_RESULT_IMAGE_PLACEHOLDER
        return {key: _redact_media_blocks(item) for key, item in value.items()}
    return value


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    return {}


def _anthropic_tool_id(call_id: str) -> str:
    if not call_id:
        return f"toolu_{uuid.uuid4().hex[:16]}"
    return call_id if call_id.startswith("toolu_") else f"toolu_{call_id}"


def _responses_call_id(tool_use_id: str) -> str:
    if not tool_use_id:
        return f"call_{uuid.uuid4().hex[:16]}"
    return tool_use_id.removeprefix("toolu_") or tool_use_id


# --------------------------------------------------------------------------- #
# SSE helpers
# --------------------------------------------------------------------------- #


def parse_sse_lines(
    lines: Iterator[str], *, include_done: bool = False
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(event_name, data)`` pairs from an SSE line stream."""
    event_name = ""
    for line in lines:
        if not line:
            continue
        if line.startswith(":"):
            # SSE comment / Anthropic ``: ping``.  Surface as a ping event so
            # the Responses translator can forward a real downstream frame.
            yield ("ping", {"type": "ping"})
            event_name = ""
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        if raw == "[DONE]":
            if include_done:
                yield ("__done__", {})
            event_name = ""
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        yield (event_name or str(data.get("type") or ""), data)
        event_name = ""


_SSE_TERMINAL_EVENTS = frozenset({
    "__done__",
    "message_stop",
    "response.completed",
    "response.failed",
    "response.incomplete",
})


def _sse_line_probe(
    line: str, *, wire: str, current_event: str = ""
) -> tuple[bool, str]:
    """Return ``(has_model_output, event_name)`` for one SSE data line.

    ``response.created`` and Anthropic's ``message_start`` are response
    bookkeeping, not first-token evidence.  A text/thinking delta or the
    beginning of a tool call is evidence: after one of those has been queued
    for the client, replaying the request would be unsafe because the agent may
    already act on it.  Anthropic ``ping`` frames are liveness, not output;
    ``_sse_is_keepalive`` owns those.

    The helper intentionally only inspects the event envelope.  It does not
    alter, translate, or otherwise specialise the benchmark request.
    """

    if not line.startswith("data:"):
        return False, current_event
    raw = line[5:].strip()
    if not raw:
        return False, ""
    if raw == "[DONE]":
        return False, "__done__"
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return False, ""
    if not isinstance(data, dict):
        return False, ""

    event_name = str(data.get("type") or current_event or "")

    def nonempty(value: Any) -> bool:
        if isinstance(value, str):
            return bool(value)
        return bool(value)

    if wire == "openai-responses":
        if event_name in {
            "response.output_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_content.delta",
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
        }:
            return nonempty(data.get("delta")), event_name
        if event_name in {"response.output_item.added", "response.output_item.done"}:
            # An output item may be a function/tool call whose arguments are
            # still empty. Its appearance is already a model action boundary.
            return isinstance(data.get("item"), dict) and bool(data["item"]), event_name
        if event_name == "response.content_part.added":
            part = data.get("part") or data.get("content")
            return isinstance(part, dict) and bool(
                part.get("text") or part.get("type") not in {None, "text"}
            ), event_name
        return False, event_name

    if wire == "anthropic":
        if event_name == "content_block_start":
            block = data.get("content_block") or {}
            if not isinstance(block, dict):
                return False, event_name
            if block.get("type") == "text":
                return nonempty(block.get("text")), event_name
            # tool_use, server_tool_use and thinking blocks all represent an
            # output item even when their first delta is still empty.
            return bool(block), event_name
        if event_name == "content_block_delta":
            delta = data.get("delta") or {}
            if not isinstance(delta, dict):
                return False, event_name
            return any(
                nonempty(delta.get(key))
                for key in ("text", "thinking", "partial_json", "signature")
            ), event_name
        return False, event_name

    # OpenAI Chat Completions (and compatible relays) put output in choices.
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta, dict) and any(
                nonempty(delta.get(key))
                for key in (
                    "content",
                    "reasoning_content",
                    "tool_calls",
                    "function_call",
                )
            ):
                return True, event_name
            if nonempty(choice.get("text")):
                return True, event_name
            message = choice.get("message")
            if isinstance(message, dict) and any(
                nonempty(message.get(key))
                for key in ("content", "tool_calls", "function_call", "reasoning_content")
            ):
                return True, event_name
    return False, event_name


def _sse_is_keepalive(line: str, *, current_event: str = "") -> bool:
    """Whether one SSE line is a provider heartbeat rather than model output.

    Anthropic keeps a long generation alive with ``event: ping``,
    ``data: {"type": "ping"}``, and SSE comments (``: ping``).  Those must
    reset the stall clock without counting as a first token: retrying after a
    ping would still be safe, and treating ping as output would block replay.
    """

    if not line:
        return False
    if line.startswith(":"):
        return True
    if line.startswith("event:") and line.split(":", 1)[1].strip() == "ping":
        return True
    if current_event == "ping":
        return True
    if not line.startswith("data:"):
        return False
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return False
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return False
    return isinstance(data, dict) and str(data.get("type") or "") == "ping"


def _looks_like_sse_line(line: str) -> bool:
    """Whether a line is SSE framing (field line) rather than a foreign body."""

    field_name = line.split(":", 1)[0]
    return field_name in {"data", "event", "id", "retry"}


#: Content types that are clearly not an event stream.  Anything else --
#: including a missing header -- is treated as SSE by the first-token gate.
_NON_SSE_CONTENT_TYPES = frozenset({"application/json", "text/html", "text/plain"})


def _content_type_is_non_sse(content_type: str) -> bool:
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    return mime in _NON_SSE_CONTENT_TYPES or mime.endswith("+json")


class _FirstTokenBufferedResponse:
    """Stream wrapper that makes the first-output probe replayable.

    ``httpx`` exposes a blocking ``iter_lines`` iterator. Reading it in a
    daemon worker lets the gateway wait for a first output deadline without
    changing the socket timeout for the rest of a long, healthy generation.
    Lines are queued in their original order; the caller only receives them
    after ``wait_for_first_token`` has accepted the attempt.
    """

    def __init__(self, response: Any, *, wire: str) -> None:
        self._response = response
        self.wire = wire
        self._started_at = time.monotonic()
        self._queue: Queue[tuple[str, Any]] = Queue()
        self._start_lock = threading.Lock()
        self._started = False
        self._stop = threading.Event()
        self._first_token = threading.Event()
        self._first_sse_at: float | None = None
        self._first_sse_event = ""
        self._first_model_at: float | None = None
        self._first_model_event = ""
        self._transient_failure_signal = ""
        self._ready_without_token = threading.Event()
        self._finished = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        #: False once the first real line turned out not to be SSE framing.
        self.looks_like_sse = True
        self._framing_checked = False

    @property
    def status_code(self) -> int:
        return self._response.status_code

    @property
    def headers(self) -> Any:
        return self._response.headers

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    @property
    def explicit_end_without_token(self) -> bool:
        return self._ready_without_token.is_set()

    @property
    def first_sse_event(self) -> str:
        return self._first_sse_event

    @property
    def first_sse_elapsed_s(self) -> float | None:
        if self._first_sse_at is None:
            return None
        return max(0.0, self._first_sse_at - self._started_at)

    @property
    def first_model_event(self) -> str:
        return self._first_model_event

    @property
    def first_model_elapsed_s(self) -> float | None:
        if self._first_model_at is None:
            return None
        return max(0.0, self._first_model_at - self._started_at)

    @property
    def transient_failure_signal(self) -> str | None:
        return self._transient_failure_signal or None

    def _start(self) -> None:
        with self._start_lock:
            if self._started:
                return
            self._started = True
            self._thread = threading.Thread(
                target=self._produce,
                name="gateway-first-token-probe",
                daemon=True,
            )
            self._thread.start()

    def _produce(self) -> None:
        current_event = ""
        try:
            for line in self._response.iter_lines():
                if self._stop.is_set():
                    break
                if not self._framing_checked and line.strip() and not line.startswith(":"):
                    self._framing_checked = True
                    if not _looks_like_sse_line(line):
                        # The gate lets an unknown/missing content-type
                        # through as SSE.  If the body is not SSE after all,
                        # never gate on "first token": hand it over intact,
                        # replaying only a JSON body that is itself a
                        # transient in-band error.
                        self.looks_like_sse = False
                        self._queue.put(("line", line))
                        try:
                            signal = _transient_upstream_signal(json.loads(line))
                        except (TypeError, ValueError):
                            signal = None
                        if signal:
                            self._transient_failure_signal = signal
                            self._ready_without_token.set()
                        else:
                            self._first_token.set()
                        continue
                meaningful, event_name = _sse_line_probe(
                    line, wire=self.wire, current_event=current_event
                )
                if not self._transient_failure_signal:
                    self._transient_failure_signal = (
                        _sse_line_transient_signal(line, current_event=current_event)
                        or ""
                    )
                line_event = event_name
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    line_event = current_event
                elif line.startswith("data:"):
                    current_event = ""
                elif not line:
                    current_event = ""
                now = time.monotonic()
                if (
                    self._first_sse_at is None
                    and line
                    and not line.startswith(":")
                ):
                    self._first_sse_at = now
                    self._first_sse_event = line_event
                self._queue.put(("line", line))
                if meaningful:
                    if self._first_model_at is None:
                        self._first_model_at = now
                        self._first_model_event = line_event
                    self._first_token.set()
                elif event_name == "error" or event_name in _SSE_TERMINAL_EVENTS:
                    # An explicit upstream ending is not a transport stall. Let
                    # the existing relay report it instead of replaying a
                    # request that the provider already decided to finish.
                    self._ready_without_token.set()
        except Exception as exc:  # noqa: BLE001 - carried to the relay
            if not self._stop.is_set():
                self._error = exc
        finally:
            self._finished.set()
            self._queue.put(("end", self._error))

    def wait_for_first_token(self, timeout_s: float) -> tuple[bool, bool]:
        """Return ``(has_first_token, explicit_end)`` before the deadline."""

        self._start()
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            if self._first_token.is_set():
                return True, False
            if self._ready_without_token.is_set() or self._finished.is_set():
                return False, self._ready_without_token.is_set()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._first_token.is_set(), self._ready_without_token.is_set()
            self._first_token.wait(min(remaining, 0.1))

    def iter_lines(self) -> Iterator[str]:
        self._start()
        while True:
            kind, value = self._queue.get()
            if kind == "line":
                yield value
                continue
            if value is not None:
                raise value
            return

    def close(self) -> None:
        self._stop.set()
        try:
            self._response.close()
        finally:
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=0.2)


class _StreamStallResponse:
    """Read an SSE response in a worker and enforce model-output liveness.

    A provider may send heartbeat or bookkeeping lines indefinitely.  The
    caller therefore needs a queue rather than httpx's blocking iterator so it
    can distinguish a healthy long generation from a stream that emitted one
    token and then stopped forever.  Heartbeats (``event: ping``, SSE
    comments) reset the idle clock because the upstream is still writing;
    bookkeeping such as ``message_start`` does not.  A stream with neither
    heartbeat nor model output for ``idle_timeout`` is stalled.
    """

    def __init__(self, response: Any, *, wire: str, idle_timeout: float) -> None:
        self._response = response
        self.wire = wire
        self.idle_timeout = max(0.0, float(idle_timeout))
        self._queue: Queue[tuple[str, Any]] = Queue()
        self._start_lock = threading.Lock()
        self._started = False
        self._stop = threading.Event()
        self._saw_output = threading.Event()
        self._last_output_at: float | None = None
        self._started_at = time.monotonic()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    @property
    def stream_elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    def _start(self) -> None:
        with self._start_lock:
            if self._started:
                return
            self._started = True
            self._thread = threading.Thread(
                target=self._produce,
                name="gateway-sse-stream-watchdog",
                daemon=True,
            )
            self._thread.start()

    def _produce(self) -> None:
        current_event = ""
        try:
            for line in self._response.iter_lines():
                if self._stop.is_set():
                    break
                meaningful, event_name = _sse_line_probe(
                    line, wire=self.wire, current_event=current_event
                )
                keepalive = _sse_is_keepalive(line, current_event=current_event)
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:") or not line:
                    current_event = ""
                if meaningful:
                    self._last_output_at = time.monotonic()
                    self._saw_output.set()
                elif keepalive and self._saw_output.is_set():
                    self._last_output_at = time.monotonic()
                self._queue.put(("line", line))
        except Exception as exc:  # noqa: BLE001 - delivered to the relay
            if not self._stop.is_set():
                self._error = exc
        finally:
            self._queue.put(("end", self._error))

    def iter_lines(self) -> Iterator[str]:
        self._start()
        while True:
            timeout = None
            if self._saw_output.is_set() and self.idle_timeout > 0:
                last_output = self._last_output_at or time.monotonic()
                timeout = self.idle_timeout - (time.monotonic() - last_output)
                if timeout <= 0:
                    idle_s = max(0.0, time.monotonic() - last_output)
                    self.close()
                    raise StreamStallError(
                        f"upstream_stream_stall: no model output for {idle_s:.1f}s",
                        idle_s=idle_s,
                    )
            try:
                kind, value = self._queue.get(timeout=timeout)
            except Empty:
                last_output = self._last_output_at or time.monotonic()
                idle_s = max(0.0, time.monotonic() - last_output)
                self.close()
                raise StreamStallError(
                    f"upstream_stream_stall: no model output for {idle_s:.1f}s",
                    idle_s=idle_s,
                )
            if kind == "line":
                yield value
                continue
            if value is not None:
                raise value
            return

    def close(self) -> None:
        self._stop.set()
        try:
            self._response.close()
        finally:
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=0.2)


# --------------------------------------------------------------------------- #
# Anthropic upstream stream  ->  OpenAI Responses downstream
# --------------------------------------------------------------------------- #


class ChatCompletionsToAnthropicTranslator:
    """Turn OpenAI Chat Completions SSE into Anthropic Messages events."""

    sends_done_marker = False

    def __init__(self, model: str) -> None:
        self.model = model
        self.message_id = f"msg_{uuid.uuid4().hex}"
        self.started = False
        self.active: set[int] = set()
        self.tool_blocks: dict[int, int] = {}
        self.next_index = 0
        self.usage: dict[str, int] = {}
        self.stop_reason = "end_turn"
        self.completed = False

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        return []

    def _ensure_started(self, usage: dict[str, Any] | None = None) -> list[tuple[str, dict[str, Any]]]:
        if self.started:
            return []
        usage = usage or {}
        self.usage = {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        }
        self.started = True
        return [("message_start", {"type": "message_start", "message": {
            "id": self.message_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "usage": self.usage,
        }})]

    def _start_block(self, index: int, block: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        self.active.add(index)
        return ("content_block_start", {
            "type": "content_block_start",
            "index": index,
            "content_block": block,
        })

    def _stop_block(self, index: int) -> tuple[str, dict[str, Any]]:
        self.active.discard(index)
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        if event == "__done__":
            out: list[tuple[str, dict[str, Any]]] = []
            if not self.started:
                out.extend(self._ensure_started())
            for index in sorted(self.active):
                out.append(self._stop_block(index))
            out.append(("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason},
                # The whole accumulated record, not just output_tokens.  Chat
                # Completions streaming reports prompt usage only on the last
                # chunk (unlike Anthropic, which gives the full input count
                # up front on message_start), so this __done__ handler is the
                # first point the real input/cache counts are known here at
                # all.  Forwarding output_tokens alone pinned every
                # downstream reader of this synthetic stream (in particular
                # AnthropicToResponsesTranslator, on the Chat Completions ->
                # Responses bridge codex/openclaw use for GLM/Qwen) at
                # input_tokens=0, even though this translator itself already
                # had the real number.
                "usage": _anthropic_usage(self.usage),
            }))
            out.append(("message_stop", {"type": "message_stop"}))
            self.completed = True
            return out
        choices = data.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        delta = choice.get("delta") or {}
        out = self._ensure_started(data.get("usage") or {})
        reasoning = str(delta.get("reasoning_content") or "")
        if reasoning:
            if 0 not in self.active:
                out.append(self._start_block(0, {"type": "thinking", "thinking": ""}))
            out.append(("content_block_delta", {
                "type": "content_block_delta", "index": 0,
                "delta": {"type": "thinking_delta", "thinking": reasoning},
            }))
        text = str(delta.get("content") or "")
        if text:
            if 0 in self.active:
                out.append(self._stop_block(0))
            if 1 not in self.active:
                out.append(self._start_block(1, {"type": "text", "text": ""}))
            out.append(("content_block_delta", {
                "type": "content_block_delta", "index": 1,
                "delta": {"type": "text_delta", "text": text},
            }))
        for call in delta.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            source_index = int(call.get("index") or 0)
            block_index = self.tool_blocks.get(source_index)
            fn = call.get("function") or {}
            if block_index is None:
                if 0 in self.active:
                    # Close the reasoning before the call it led to, so the
                    # downstream item order is reasoning -> call.
                    out.append(self._stop_block(0))
                block_index = 2 + len(self.tool_blocks)
                self.tool_blocks[source_index] = block_index
                out.append(self._start_block(block_index, {
                    "type": "tool_use",
                    "id": str(call.get("id") or f"tool_{uuid.uuid4().hex}"),
                    "name": str(fn.get("name") or "tool"),
                    "input": {},
                }))
            arguments = str(fn.get("arguments") or "")
            if arguments:
                out.append(("content_block_delta", {
                    "type": "content_block_delta", "index": block_index,
                    "delta": {"type": "input_json_delta", "partial_json": arguments},
                }))
        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self.stop_reason = {
                "stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"
            }.get(str(finish_reason), "end_turn")
        usage = data.get("usage") or {}
        if usage:
            details = usage.get("prompt_tokens_details") or {}
            self.usage = {
                "input_tokens": max(0, int(usage.get("prompt_tokens") or self.usage.get("input_tokens") or 0) - int(details.get("cached_tokens") or 0)),
                "cache_read_input_tokens": int(details.get("cached_tokens") or 0),
                "cache_creation_input_tokens": int(details.get("cache_write_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or self.usage.get("output_tokens") or 0),
            }
        return out

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        return ("error", {"type": "error", "error": {
            "type": "upstream_error", "message": message, "code": str(status or 500),
        }})


class ChatCompletionsToResponsesTranslator:
    """Compose Chat Completions -> Anthropic -> Responses translation."""

    sends_done_marker = False

    def __init__(self, model: str, *, reasoning_issuer: str | None = None) -> None:
        self._to_anthropic = ChatCompletionsToAnthropicTranslator(model)
        self._to_responses = AnthropicToResponsesTranslator(
            model, reasoning_issuer=reasoning_issuer
        )

    @property
    def completed(self) -> bool:
        return self._to_anthropic.completed

    @property
    def usage(self) -> dict[str, Any]:
        return self._to_anthropic.usage

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        return self._to_responses.start()

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        for anth_event, anth_data in self._to_anthropic.handle(event, data):
            out.extend(self._to_responses.handle(anth_event, anth_data))
        return out

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        return self._to_responses.failure(message, status=status)


class ChatCompletionsToCompletionsTranslator:
    """Compose Chat Completions -> Anthropic -> Chat Completions translation."""

    sends_done_marker = True

    def __init__(self, model: str) -> None:
        self._to_anthropic = ChatCompletionsToAnthropicTranslator(model)
        self._to_completions = AnthropicToCompletionsTranslator(model)

    @property
    def completed(self) -> bool:
        return self._to_anthropic.completed

    @property
    def usage(self) -> dict[str, Any]:
        return self._to_anthropic.usage

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        return self._to_completions.start()

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        for anth_event, anth_data in self._to_anthropic.handle(event, data):
            out.extend(self._to_completions.handle(anth_event, anth_data))
        return out

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        return self._to_completions.failure(message, status=status)


class AnthropicToResponsesTranslator:
    """Turn an Anthropic Messages SSE stream into an OpenAI Responses one.

    This is the piece that did not exist anywhere: every open-source Anthropic
    proxy goes the other direction.  It is what lets codex -- which since 0.147
    supports only ``wire_api = "responses"`` -- run on an Anthropic upstream.

    It emits ``response.completed`` only on a real upstream ``message_stop``.
    If the upstream stream ends any other way the caller emits
    ``response.failed`` instead; there is deliberately no code path here that
    can synthesise a successful ending.
    """

    def __init__(
        self,
        model: str,
        *,
        response_id: str | None = None,
        reasoning_issuer: str | None = None,
    ) -> None:
        self.model = model
        self.response_id = response_id or f"resp_{uuid.uuid4().hex}"
        # Set only when the thinking blocks are plaintext this gateway may
        # seal (a Chat Completions upstream).  Otherwise thinking is skipped.
        self.reasoning_issuer = reasoning_issuer
        self.output_index = -1
        # Anthropic-flat usage as it has been learned so far, independent of
        # the Responses-shaped self.usage derived from it below.  A real
        # Anthropic upstream reports the full input count on message_start and
        # message_delta.usage only ever carries output_tokens, so merging just
        # that key was harmless there.  It is not harmless for the synthetic
        # bridge from a Chat Completions upstream
        # (ChatCompletionsToResponsesTranslator): that upstream's usage is
        # known only on its last chunk (OpenAI-style streaming), so its
        # synthetic message_start always has zero input, and the real
        # input/cache counts first appear in its message_delta. Merging only
        # output_tokens there pinned every GLM/Qwen turn's reported
        # input_tokens at 0 downstream, even though the gateway's own
        # accounting (read separately, from the Chat Completions side's own
        # usage) had the real number the whole time.
        self._raw_usage: dict[str, Any] = {}
        self.blocks: dict[int, dict[str, Any]] = {}
        self.output_items: list[dict[str, Any]] = []
        self.usage: dict[str, Any] = {}
        self.stop_reason: str | None = None
        self.completed = False

    def _response_object(self, status: str, *, error: dict[str, Any] | None = None) -> dict[str, Any]:
        obj: dict[str, Any] = {
            "id": self.response_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": status,
            "model": self.model,
            "output": list(self.output_items),
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        if self.usage:
            obj["usage"] = self.usage
        if error is not None:
            obj["error"] = error
        return obj

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            ("response.created", {"type": "response.created", "response": self._response_object("in_progress")}),
            ("response.in_progress", {"type": "response.in_progress", "response": self._response_object("in_progress")}),
        ]

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        if event == "message_start":
            message = data.get("message") or {}
            self._raw_usage.update(message.get("usage") or {})
            self.usage = _responses_usage(self._raw_usage)
            return []

        if event == "content_block_start":
            index = int(data.get("index") or 0)
            block = data.get("content_block") or {}
            self.output_index += 1
            if block.get("type") == "tool_use":
                item = {
                    "type": "function_call",
                    "id": f"fc_{uuid.uuid4().hex[:16]}",
                    "call_id": _responses_call_id(str(block.get("id") or "")),
                    "name": str(block.get("name") or "tool"),
                    "arguments": "",
                    "status": "in_progress",
                }
                self.blocks[index] = {"kind": "tool", "output_index": self.output_index, "item": item, "args": []}
                return [("response.output_item.added", {
                    "type": "response.output_item.added",
                    "output_index": self.output_index,
                    "item": item,
                })]
            if block.get("type") == "text":
                item = {
                    "type": "message",
                    "id": f"msg_{uuid.uuid4().hex[:16]}",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                }
                self.blocks[index] = {"kind": "text", "output_index": self.output_index, "item": item, "text": []}
                return [
                    ("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": self.output_index,
                        "item": item,
                    }),
                    ("response.content_part.added", {
                        "type": "response.content_part.added",
                        "item_id": item["id"],
                        "output_index": self.output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    }),
                ]
            if block.get("type") == "thinking" and self.reasoning_issuer:
                item = {
                    "type": "reasoning",
                    "id": f"rs_{uuid.uuid4().hex[:24]}",
                    "summary": [],
                }
                self.blocks[index] = {
                    "kind": "reasoning", "output_index": self.output_index, "item": item, "text": [],
                }
                return [
                    ("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": self.output_index,
                        "item": item,
                    }),
                    ("response.reasoning_summary_part.added", {
                        "type": "response.reasoning_summary_part.added",
                        "item_id": item["id"],
                        "output_index": self.output_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": ""},
                    }),
                ]
            # thinking / redacted_thinking and anything else: consume the index
            # so later blocks line up, but emit nothing downstream.
            self.blocks[index] = {"kind": "skip", "output_index": self.output_index}
            self.output_index -= 1
            return []

        if event == "content_block_delta":
            index = int(data.get("index") or 0)
            state = self.blocks.get(index)
            if not state:
                return []
            delta = data.get("delta") or {}
            if state["kind"] == "text" and delta.get("type") == "text_delta":
                text = str(delta.get("text") or "")
                state["text"].append(text)
                return [("response.output_text.delta", {
                    "type": "response.output_text.delta",
                    "item_id": state["item"]["id"],
                    "output_index": state["output_index"],
                    "content_index": 0,
                    "delta": text,
                })]
            if state["kind"] == "tool" and delta.get("type") == "input_json_delta":
                chunk = str(delta.get("partial_json") or "")
                state["args"].append(chunk)
                return [("response.function_call_arguments.delta", {
                    "type": "response.function_call_arguments.delta",
                    "item_id": state["item"]["id"],
                    "output_index": state["output_index"],
                    "delta": chunk,
                })]
            if state["kind"] == "reasoning" and delta.get("type") == "thinking_delta":
                chunk = str(delta.get("thinking") or "")
                if not chunk:
                    return []
                state["text"].append(chunk)
                return [("response.reasoning_summary_text.delta", {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": state["item"]["id"],
                    "output_index": state["output_index"],
                    "summary_index": 0,
                    "delta": chunk,
                })]
            return []

        if event == "content_block_stop":
            index = int(data.get("index") or 0)
            state = self.blocks.get(index)
            if not state or state["kind"] == "skip":
                return []
            if state["kind"] == "reasoning":
                return self._finish_reasoning(state)
            if state["kind"] == "text":
                text = "".join(state["text"])
                item = dict(state["item"])
                item["status"] = "completed"
                item["content"] = [{"type": "output_text", "text": text, "annotations": []}]
                self.output_items.append(item)
                return [
                    ("response.output_text.done", {
                        "type": "response.output_text.done",
                        "item_id": item["id"],
                        "output_index": state["output_index"],
                        "content_index": 0,
                        "text": text,
                    }),
                    ("response.content_part.done", {
                        "type": "response.content_part.done",
                        "item_id": item["id"],
                        "output_index": state["output_index"],
                        "content_index": 0,
                        "part": {"type": "output_text", "text": text, "annotations": []},
                    }),
                    ("response.output_item.done", {
                        "type": "response.output_item.done",
                        "output_index": state["output_index"],
                        "item": item,
                    }),
                ]
            arguments = "".join(state["args"]) or "{}"
            item = dict(state["item"])
            item["arguments"] = arguments
            item["status"] = "completed"
            self.output_items.append(item)
            return [
                ("response.function_call_arguments.done", {
                    "type": "response.function_call_arguments.done",
                    "item_id": item["id"],
                    "output_index": state["output_index"],
                    "arguments": arguments,
                }),
                ("response.output_item.done", {
                    "type": "response.output_item.done",
                    "output_index": state["output_index"],
                    "item": item,
                }),
            ]

        if event == "message_delta":
            delta = data.get("delta") or {}
            if delta.get("stop_reason"):
                self.stop_reason = str(delta["stop_reason"])
            usage = data.get("usage") or {}
            if usage:
                self._raw_usage.update(usage)
                self.usage = _responses_usage(self._raw_usage)
            return []

        if event == "message_stop":
            # The one place a successful terminator is produced, and only
            # because upstream actually said the message stopped.
            self.completed = True
            return [("response.completed", {
                "type": "response.completed",
                "response": self._response_object("completed"),
            })]

        return []

    def _finish_reasoning(self, state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Close one reasoning item, sealing its text for the client to echo.

        The text also goes out as ``summary_text`` because that is the field
        every client surfaces to its logs and UI; the envelope, not the
        summary, is what the next request is rebuilt from.
        """

        text = "".join(state["text"])
        item = dict(state["item"])
        part = {"type": "summary_text", "text": text}
        item["summary"] = [part] if text else []
        if text and self.reasoning_issuer:
            item["encrypted_content"] = seal_reasoning(text, issuer=self.reasoning_issuer)
        self.output_items.append(item)
        return [
            ("response.reasoning_summary_text.done", {
                "type": "response.reasoning_summary_text.done",
                "item_id": item["id"],
                "output_index": state["output_index"],
                "summary_index": 0,
                "text": text,
            }),
            ("response.reasoning_summary_part.done", {
                "type": "response.reasoning_summary_part.done",
                "item_id": item["id"],
                "output_index": state["output_index"],
                "summary_index": 0,
                "part": part,
            }),
            ("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": item,
            }),
        ]

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        """The terminator for a stream that did NOT complete."""
        return ("response.failed", {
            "type": "response.failed",
            "response": self._response_object("failed", error={
                "code": f"upstream_error_{status}" if status else "upstream_error",
                "message": message,
            }),
        })


def _responses_usage(anthropic_usage: dict[str, Any]) -> dict[str, Any]:
    uncached_input = int(anthropic_usage.get("input_tokens") or 0)
    output_tokens = int(anthropic_usage.get("output_tokens") or 0)
    cached = int(anthropic_usage.get("cache_read_input_tokens") or 0)
    cache_write = int(anthropic_usage.get("cache_creation_input_tokens") or 0)
    input_tokens = uncached_input + cached + cache_write
    details: dict[str, int] = {"cached_tokens": cached}
    if cache_write:
        details["cache_write_tokens"] = cache_write
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": details,
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens + output_tokens,
    }


# --------------------------------------------------------------------------- #
# OpenAI Responses upstream stream  ->  Anthropic downstream
# --------------------------------------------------------------------------- #


class ResponsesToAnthropicTranslator:
    """Turn an OpenAI Responses SSE stream into an Anthropic Messages one.

    Used when an Anthropic-speaking backend (claude / openclaw / hermes) runs on
    a Responses upstream (the OpenAI API or a compatible endpoint).
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self.message_id = f"msg_{uuid.uuid4().hex}"
        self.index = -1
        self.open_block: int | None = None
        self.usage: dict[str, int] = {}
        self.stop_reason = "end_turn"
        self.completed = False
        self._text_open = False
        self._search_items_seen: set[str] = set()
        self._function_call_items_seen: set[str] = set()
        # Reasoning items seen so far in *this* response.  Never cleared within
        # a response: one reasoning item can justify several tool calls, and
        # each of them has to be able to replay it (the re-injection de-dupes).
        # A translator is built per request, so this cannot leak across turns.
        self._pending_reasoning: list[dict[str, Any]] = []

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        return [("message_start", {
            "type": "message_start",
            "message": {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": _anthropic_usage(self.usage),
            },
        })]

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        if event == "response.output_text.delta":
            out: list[tuple[str, dict[str, Any]]] = []
            if not self._text_open:
                self.index += 1
                self.open_block = self.index
                self._text_open = True
                out.append(("content_block_start", {
                    "type": "content_block_start",
                    "index": self.index,
                    "content_block": {"type": "text", "text": ""},
                }))
            out.append(("content_block_delta", {
                "type": "content_block_delta",
                "index": self.open_block,
                "delta": {"type": "text_delta", "text": str(data.get("delta") or "")},
            }))
            return out

        if event == "response.output_text.done" and self._text_open:
            self._text_open = False
            block = self.open_block
            self.open_block = None
            return [("content_block_stop", {"type": "content_block_stop", "index": block})]

        if event == "response.output_item.done":
            item = data.get("item")
            if isinstance(item, dict) and item.get("type") == "web_search_call":
                return self._web_search_blocks(item)
            if isinstance(item, dict) and item.get("type") == "reasoning":
                # Only read here, not from the terminal event's
                # ``response.output``: the ordering against the function_call
                # that follows is what makes the item replayable, and only the
                # per-item stream carries it.  An upstream that reports its
                # output solely on the terminal event therefore contributes no
                # reasoning -- which costs the optimisation, not correctness.
                normalized = _reasoning_item_for_wire(item)
                if normalized is not None:
                    self._pending_reasoning.append(normalized)
                return []
            if not isinstance(item, dict) or item.get("type") not in {"function_call", "custom_tool_call"}:
                return []
            return self._function_call_blocks(item)

        if event in {"response.completed", "response.incomplete"}:
            response = data.get("response")
            if isinstance(response, dict) and isinstance(response.get("usage"), dict):
                self.usage = _anthropic_usage_from_responses(response["usage"])
            out = []
            # A ``web_search_call`` or ``function_call``/``custom_tool_call`` can
            # arrive on ``response.output_item.done`` and again in the terminal
            # event's ``response.output``; some upstreams send only the latter
            # (observed with single-tool-call flows, e.g. ``tool_choice:
            # "required"`` with ``parallel_tool_calls: false``).  Read both,
            # de-duplicated by item id, so neither a missing item nor a doubled
            # one can happen.
            if isinstance(response, dict) and isinstance(response.get("output"), list):
                for item in response["output"]:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "web_search_call":
                        out.extend(self._web_search_blocks(item))
                    elif item.get("type") in {"function_call", "custom_tool_call"}:
                        out.extend(self._function_call_blocks(item))
            if self._text_open:
                self._text_open = False
                out.append(("content_block_stop", {"type": "content_block_stop", "index": self.open_block}))
                self.open_block = None
            self.completed = True
            out.extend([
                # Responses reports usage at completion, so include the full usage here.
                ("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                    "usage": _anthropic_usage(self.usage),
                }),
                ("message_stop", {"type": "message_stop"}),
            ])
            return out

        return []

    def _function_call_blocks(self, item: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """One Responses ``function_call``/``custom_tool_call`` as Anthropic content blocks.

        Mirrors ``_web_search_blocks``: de-duplicated by call/item id so this
        can be fed from both ``response.output_item.done`` and the terminal
        event's ``response.output`` without dropping or doubling a tool call.
        """

        item_id = str(item.get("call_id") or item.get("id") or "")
        if item_id and item_id in self._function_call_items_seen:
            return []
        if item_id:
            self._function_call_items_seen.add(item_id)

        out: list[tuple[str, dict[str, Any]]] = []
        if self._text_open:
            self._text_open = False
            out.append(("content_block_stop", {"type": "content_block_stop", "index": self.open_block}))
            self.open_block = None
        self.index += 1
        self.stop_reason = "tool_use"
        tool_use_id = _anthropic_tool_id(item_id)
        # Stashed even when empty: see stash_reasoning_items.
        stash_reasoning_items(tool_use_id, self._pending_reasoning)
        block = {
            "type": "tool_use",
            "id": tool_use_id,
            "name": str(item.get("name") or "tool"),
            "input": {},
        }
        out.extend([
            ("content_block_start", {
                "type": "content_block_start", "index": self.index, "content_block": block,
            }),
            ("content_block_delta", {
                "type": "content_block_delta",
                "index": self.index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(_json_object(item.get("arguments")), ensure_ascii=False),
                },
            }),
            ("content_block_stop", {"type": "content_block_stop", "index": self.index}),
        ])
        return out

    def _web_search_blocks(self, item: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """One Responses ``web_search_call`` as Anthropic content blocks.

        Claude Code reads a completed search out of the assistant message
        content: it skips ``server_tool_use`` and takes ``title``/``url`` from
        each entry of a ``web_search_tool_result`` block (the ``K4Y`` reducer in
        cli.js).  Both blocks are emitted whole -- start, one input delta,
        stop -- because the search already ran upstream; there is nothing to
        stream incrementally.

        ``stop_reason`` is deliberately not set to ``tool_use``: a server-side
        tool runs inside the turn and the turn still ends normally, so claiming
        otherwise would make the client wait for a tool result it must not
        provide.
        """

        item_id = str(item.get("id") or "")
        if item_id and item_id in self._search_items_seen:
            return []
        if item_id:
            self._search_items_seen.add(item_id)

        action = item.get("action") if isinstance(item.get("action"), dict) else {}
        query = str(action.get("query") or "")
        rows: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for source in list(action.get("sources") or []) + list(item.get("results") or []):
            if not isinstance(source, dict):
                continue
            url = str(source.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            rows.append({
                "type": "web_search_result",
                "title": str(source.get("title") or ""),
                "url": url,
                # Anthropic returns an opaque blob it can decrypt on the next
                # turn.  The upstream has no equivalent, and inventing one
                # would be a value the client cannot use.  Empty is honest and
                # is what the result reader ignores.
                "encrypted_content": "",
                "page_age": source.get("page_age") or None,
            })

        tool_use_id = f"srvtoolu_{(item_id or uuid.uuid4().hex).replace('ws_', '')}"
        out: list[tuple[str, dict[str, Any]]] = []
        if self._text_open:
            self._text_open = False
            out.append(("content_block_stop", {"type": "content_block_stop", "index": self.open_block}))
            self.open_block = None

        self.index += 1
        search_index = self.index
        out.extend([
            ("content_block_start", {
                "type": "content_block_start",
                "index": search_index,
                "content_block": {
                    "type": "server_tool_use",
                    "id": tool_use_id,
                    "name": "web_search",
                    "input": {},
                },
            }),
            ("content_block_delta", {
                "type": "content_block_delta",
                "index": search_index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps({"query": query}, ensure_ascii=False),
                },
            }),
            ("content_block_stop", {"type": "content_block_stop", "index": search_index}),
        ])

        self.index += 1
        result_index = self.index
        # A search the upstream ran but could not answer is reported as an
        # error, not as an empty result list: an empty list reads to the model
        # as "the web has nothing", and it moves on without retrying.
        content: Any = rows
        if not rows:
            content = {
                "type": "web_search_tool_result_error",
                "error_code": "unavailable",
            }
        out.extend([
            ("content_block_start", {
                "type": "content_block_start",
                "index": result_index,
                "content_block": {
                    "type": "web_search_tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                },
            }),
            ("content_block_stop", {"type": "content_block_stop", "index": result_index}),
        ])
        return out

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        return ("error", {
            "type": "error",
            "error": {"type": _anthropic_error_type(status or 500), "message": message},
        })


def _anthropic_usage(usage: dict[str, Any]) -> dict[str, int]:
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
        "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
    }


def _anthropic_usage_from_responses(usage: dict[str, Any]) -> dict[str, int]:
    input_tokens, cached_input, cache_write, output_tokens = _responses_usage_components(usage)
    # Responses reports input_tokens as the total prompt, including cached
    # input. Anthropic reports uncached input and cache reads as disjoint
    # components. Keeping the Responses total here makes Anthropic consumers
    # add the cached bucket twice and cuts the apparent cache rate roughly in
    # half.
    return {
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_write,
        "cache_read_input_tokens": cached_input,
        "output_tokens": output_tokens,
    }


def _anthropic_usage_from_chat_completions(usage: dict[str, Any]) -> dict[str, int]:
    details = usage.get("prompt_tokens_details") or {}
    total_input = max(0, int(usage.get("prompt_tokens") or 0))
    cached = max(0, int(details.get("cached_tokens") or 0)) if isinstance(details, dict) else 0
    cache_write = max(0, int(
        (details.get("cache_write_tokens") if isinstance(details, dict) else 0)
        or usage.get("cache_creation_input_tokens") or 0
    ))
    if cached + cache_write > total_input:
        cached = min(cached, total_input)
        cache_write = min(cache_write, total_input - cached)
    return {
        "input_tokens": total_input - cached - cache_write,
        "cache_creation_input_tokens": cache_write,
        "cache_read_input_tokens": cached,
        "output_tokens": max(0, int(usage.get("completion_tokens") or 0)),
    }


def _anthropic_error_type(status: int) -> str:
    return {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        529: "overloaded_error",
    }.get(status, "api_error")


# --------------------------------------------------------------------------- #
# Anthropic (or, by composition, Responses) upstream stream -> OpenAI
# Chat Completions downstream
# --------------------------------------------------------------------------- #

_COMPLETIONS_FINISH_REASON = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def _completions_finish_reason(anthropic_stop_reason: str) -> str:
    return _COMPLETIONS_FINISH_REASON.get(anthropic_stop_reason, "stop")


def _completions_usage(anthropic_usage: dict[str, Any]) -> dict[str, int]:
    input_tokens = int(anthropic_usage.get("input_tokens") or 0)
    cached = int(anthropic_usage.get("cache_read_input_tokens") or 0)
    cache_write = int(anthropic_usage.get("cache_creation_input_tokens") or 0)
    output_tokens = int(anthropic_usage.get("output_tokens") or 0)
    details: dict[str, int] = {"cached_tokens": cached}
    if cache_write:
        details["cache_write_tokens"] = cache_write
    return {
        "prompt_tokens": input_tokens + cached + cache_write,
        "prompt_tokens_details": details,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + cached + cache_write + output_tokens,
    }


class AnthropicToCompletionsTranslator:
    """Turn an Anthropic Messages SSE stream into an OpenAI Chat Completions one.

    Completions streaming has no named SSE ``event:`` field -- only
    ``data: <chunk>`` lines, terminated by a literal ``data: [DONE]``.  Every
    ``(event, payload)`` pair this translator emits uses ``event=""``, which
    ``_sse`` treats as "omit the event line"; ``sends_done_marker`` tells
    ``_translate`` to write the ``[DONE]`` sentinel once the stream finishes
    cleanly. Same non-fabrication invariant as ``AnthropicToResponsesTranslator``:
    a ``finish_reason`` is emitted only on a real upstream ``message_stop``.
    """

    sends_done_marker = True

    def __init__(self, model: str, *, response_id: str | None = None) -> None:
        self.model = model
        self.response_id = response_id or f"chatcmpl-{uuid.uuid4().hex}"
        self.created = int(time.time())
        self.blocks: dict[int, dict[str, Any]] = {}
        self.next_tool_slot = 0
        self.usage: dict[str, int] = {}
        self.finish_reason: str | None = None
        self.completed = False

    def _chunk(self, delta: dict[str, Any], *, finish_reason: str | None = None) -> dict[str, Any]:
        choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        obj: dict[str, Any] = {
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [choice],
        }
        if finish_reason is not None and self.usage:
            obj["usage"] = self.usage
        return obj

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        return [("", self._chunk({"role": "assistant", "content": ""}))]

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        if event == "message_start":
            usage = (data.get("message") or {}).get("usage") or {}
            self.usage = _completions_usage(usage)
            return []

        if event == "content_block_start":
            index = int(data.get("index") or 0)
            block = data.get("content_block") or {}
            if block.get("type") == "tool_use":
                slot = self.next_tool_slot
                self.next_tool_slot += 1
                call_id = _responses_call_id(str(block.get("id") or ""))
                name = str(block.get("name") or "tool")
                self.blocks[index] = {"kind": "tool", "slot": slot}
                return [("", self._chunk({"tool_calls": [{
                    "index": slot, "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": ""},
                }]}))]
            if block.get("type") == "text":
                self.blocks[index] = {"kind": "text"}
                return []
            if block.get("type") in {"thinking", "reasoning"}:
                self.blocks[index] = {"kind": "thinking"}
                return []
            self.blocks[index] = {"kind": "skip"}
            return []

        if event == "content_block_delta":
            index = int(data.get("index") or 0)
            state = self.blocks.get(index)
            if not state:
                return []
            delta = data.get("delta") or {}
            if state["kind"] == "text" and delta.get("type") == "text_delta":
                text = str(delta.get("text") or "")
                if not text:
                    return []
                return [("", self._chunk({"content": text}))]
            if state["kind"] == "thinking" and delta.get("type") == "thinking_delta":
                thinking = str(delta.get("thinking") or "")
                if not thinking:
                    return []
                return [("", self._chunk({"reasoning_content": thinking}))]
            if state["kind"] == "tool" and delta.get("type") == "input_json_delta":
                chunk = str(delta.get("partial_json") or "")
                return [("", self._chunk({"tool_calls": [{
                    "index": state["slot"], "function": {"arguments": chunk},
                }]}))]
            return []

        if event == "content_block_stop":
            return []  # Completions has no explicit block-boundary signal.

        if event == "message_delta":
            delta = data.get("delta") or {}
            if delta.get("stop_reason"):
                self.finish_reason = _completions_finish_reason(str(delta["stop_reason"]))
            usage = data.get("usage") or {}
            if usage:
                # Responses and translated Chat Completions streams only
                # learn the prompt usage at the terminal message_delta.  The
                # initial message_start therefore legitimately carries zero
                # input tokens.  Preserve that late prompt snapshot instead
                # of updating only completion_tokens; otherwise a
                # Completions client (OpenClaw in particular) persists
                # input=0 even though the Gateway observed the full prompt.
                merged = dict(usage)
                prompt_fields = (
                    "input_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                )
                if not any(field in merged for field in prompt_fields):
                    prompt_tokens = int(self.usage.get("prompt_tokens") or 0)
                    cached_tokens = int(
                        (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                    )
                    merged["input_tokens"] = max(0, prompt_tokens - cached_tokens)
                    merged["cache_read_input_tokens"] = cached_tokens
                    merged["cache_creation_input_tokens"] = 0
                if "output_tokens" not in merged:
                    merged["output_tokens"] = int(self.usage.get("completion_tokens") or 0)
                self.usage = _completions_usage(merged)
            return []

        if event == "message_stop":
            self.completed = True
            return [("", self._chunk({}, finish_reason=self.finish_reason or "stop"))]

        return []

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        # No ``[DONE]`` follows this (``_translate`` only writes it on the
        # success path), which is itself the failure signal a Completions
        # client is expected to notice -- same "truncated reads as failure,
        # never as success" rule as the other two wires.
        return ("", {
            "error": {
                "message": message,
                "type": "upstream_error",
                "code": str(status) if status else "500",
            },
        })


class ResponsesToCompletionsTranslator:
    """OpenAI Responses upstream -> OpenAI Completions downstream.

    Composition, not reimplementation: pipes upstream events through the
    already-correct ``ResponsesToAnthropicTranslator`` and re-emits whatever
    it produces through ``AnthropicToCompletionsTranslator``. Exercised when
    the gateway runs a Responses upstream (``--upstream openai``) with a
    Completions-only client.
    """

    sends_done_marker = True

    def __init__(self, model: str) -> None:
        self._to_anthropic = ResponsesToAnthropicTranslator(model)
        self._to_completions = AnthropicToCompletionsTranslator(model)

    @property
    def completed(self) -> bool:
        return self._to_anthropic.completed

    @property
    def usage(self) -> dict[str, Any]:
        """Expose the authoritative Responses usage through the wrapper."""
        return self._to_anthropic.usage

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        for event, data in self._to_anthropic.start():
            out.extend(self._to_completions.handle(event, data))
        return out

    def handle(self, event: str, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        for anth_event, anth_data in self._to_anthropic.handle(event, data):
            out.extend(self._to_completions.handle(anth_event, anth_data))
        return out

    def failure(self, message: str, *, status: int | None = None) -> tuple[str, dict[str, Any]]:
        return self._to_completions.failure(message, status=status)


# --------------------------------------------------------------------------- #
# Gateway configuration + server
# --------------------------------------------------------------------------- #


@dataclass
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 0
    # One of ``UPSTREAM_KINDS``; there is deliberately no default.
    upstream: str = ""
    upstream_base_url: str = ""
    upstream_api_key: str = ""
    upstream_wire: str = ""
    default_model: str = "gpt-5.6-terra"
    # A launcher may start one Gateway per trial.  Some third-party CLIs accept a
    # custom-header setting but do not actually forward it on every request;
    # the launcher therefore gives the isolated Gateway a task identity to
    # use only when the request carries neither the header nor metadata form.
    default_task_id: str = ""
    auth_token: str = ""
    # Bound an upstream stall so the harness has time to handle the failure.
    timeout: float = 300.0
    max_concurrency: int = 5
    min_interval_s: float = 0.0
    max_backoff_s: float = DEFAULT_MAX_BACKOFF
    # Optional forward proxy for the upstream leg only, for hosts that cannot
    # reach the provider directly.  Never defaulted: most upstreams are
    # directly reachable and a proxy would be pure overhead, so this stays
    # opt-in per gateway invocation.
    upstream_proxy: str = ""
    # Clamp the requested output budget to a provider-compatible limit.
    # A value of zero leaves the client's requested budget unchanged.
    max_output_tokens: int = 0
    # Streaming liveness guard. The gateway probes for the first meaningful
    # model event before committing HTTP 200 downstream; a quiet stream can be
    # retried without replaying a tool call because the client has seen nothing
    # yet. Zero disables the guard, and retries are bounded per request.
    first_token_timeout: float = DEFAULT_FIRST_TOKEN_TIMEOUT
    first_token_retries: int = DEFAULT_FIRST_TOKEN_RETRIES
    # Failures that arrive before the first model event are also safe to
    # replay. This covers in-band Responses ``response.failed`` events,
    # HTTP 429/5xx/1214 refusals, and transport failures such as a dropped TLS
    # handshake. The latter are retried before the client sees a synthetic
    # HTTP 500. The task-level timeout remains the outer bound.
    transient_retries: int = DEFAULT_TRANSIENT_RETRIES
    # Once an SSE response has produced model output, abort it if no further
    # model event arrives within this many seconds. This is idle time, not a
    # total response limit; zero disables the watchdog.
    stream_stall_timeout: float = DEFAULT_STREAM_STALL_TIMEOUT
    # Force every request onto ``default_model``, whatever the client asked
    # for.  Off by default: an unrecognised id normally passes through so the
    # upstream can refuse it by name, which is more informative than a silent
    # swap.  A benchmark run wants the opposite -- one model served every
    # request, including the CLI's own side queries (ClaudeCode's compaction,
    # topic detection and small-fast-model calls, Hermes' auxiliary calls) --
    # because a side query answered by a different model is an uncontrolled
    # difference between baselines.
    pin_model: bool = False
    trace: bool = False
    descriptor: Path | None = None


#: The ``--upstream`` choices.  Every one of them authenticates with an API key.
UPSTREAM_KINDS = ("anthropic", "openai", "configured")


def build_upstream(config: GatewayConfig, *, log: Callable[..., None]) -> Upstream:
    """Construct the selected upstream."""
    kind = (config.upstream or "").strip()
    if not kind:
        raise ValueError(
            "no upstream selected: pass --upstream "
            f"({' | '.join(UPSTREAM_KINDS)}) or set VENDOR_GATEWAY_UPSTREAM"
        )
    if kind not in UPSTREAM_KINDS:
        raise ValueError(
            f"unknown upstream: {kind!r} (expected one of {', '.join(UPSTREAM_KINDS)})"
        )
    api_key = (config.upstream_api_key or "").strip()
    if not api_key:
        raise ValueError(
            f"--upstream {kind} requires an API key: pass --upstream-api-key "
            "or set VENDOR_GATEWAY_UPSTREAM_API_KEY"
        )
    if kind == "anthropic":
        return AnthropicAPIUpstream(
            api_key, base_url=config.upstream_base_url or ANTHROPIC_DEFAULT_BASE_URL
        )
    if kind == "openai":
        return OpenAIResponsesUpstream(
            api_key, base_url=config.upstream_base_url or OPENAI_DEFAULT_BASE_URL
        )
    if kind == "configured":
        if not config.upstream_base_url:
            raise ValueError("--upstream configured requires --upstream-base-url")
        wire = config.upstream_wire or "openai-responses"
        return ConfiguredUpstream(
            config.upstream_base_url,
            api_key,
            wire=wire,
        )
    raise ValueError(f"unknown upstream: {kind!r}")


# The provider rejects an opaque reasoning item it cannot decode.
INVALID_ENCRYPTED_CONTENT = "invalid_encrypted_content"


# A temporary upstream failure remains provisional until a later request completes.
TRANSIENT_UPSTREAM_FAILURE = "upstream_transient_failure"

#: Match structured error fields because stream errors may omit an HTTP status.
TRANSIENT_UPSTREAM_CODES = frozenset({
    "service_unavailable_error",
    "service_unavailable",
    "server_is_overloaded",
    "overloaded_error",
    # Some Responses-compatible upstreams use these codes for failures that do
    # not carry an HTTP 429/5xx.  They are safe to replay only before the
    # first model output has reached the client.
    "rate_limit_exceeded",
    "rate_limit_error",
    "rate_limit",
    "overloaded",
    "overload",
})

#: Statuses that say the same thing before a byte has been committed.
#: This is the *anomaly* classifier's list (``_transient_upstream_status``),
#: not the replay list: 429 is deliberately absent here because a 429 is a
#: pacing/quota condition rather than an upstream fault, but
#: ``_retryable_upstream_signal`` DOES replay a plain 429 before commit (only a
#: quota-class 429, see ``_quota_refusal``, is terminal).  500 is excluded
#: because some upstreams also return it for a request the agent itself
#: malformed.
TRANSIENT_UPSTREAM_STATUSES = frozenset({502, 503, 504, 529})

#: API-key quota errors are terminal.
QUOTA_UPSTREAM_CODES = frozenset({
    "insufficient_quota",
    "quota_exceeded",
    "billing_hard_limit_reached",
})

#: The same condition as GLM's official API spells it: HTTP 429 with a numeric
#: ``error.code`` -- 1113 (insufficient balance or no resource package), 1308
#: (usage limit reached, resets at a stated time), 1309 (plan expired), 1310
#: (weekly/monthly limit exhausted).  Its rate-limit and overload 429s (1302,
#: 1305) are not in this set and stay retryable.  Matched on the code field
#: only: as a substring of a message these numbers could match anything.
GLM_QUOTA_ERROR_CODES = frozenset({"1113", "1308", "1309", "1310"})


def _quota_refusal(status: int, body: str | None) -> dict[str, Any] | None:
    """Identify terminal API-key quota refusals from a 429 body."""

    if status != 429 or not body:
        return None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    err = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed
    signal = ""
    for key in ("type", "code"):
        value = err.get(key)
        if isinstance(value, str) and value.strip().lower() in QUOTA_UPSTREAM_CODES:
            signal = value.strip().lower()
            break
    if not signal and str(err.get("code") or "").strip() in GLM_QUOTA_ERROR_CODES:
        signal = f"glm_{str(err.get('code')).strip()}"
    if not signal:
        message = str(err.get("message") or "").lower()
        for code in QUOTA_UPSTREAM_CODES:
            if code in message:
                signal = code
                break
    return {"signal": signal} if signal else None


def _transient_upstream_signal(payload: Any) -> str | None:
    """The transient ``type``/``code`` inside an upstream error payload, or None.

    Accepts either the error object or the envelope around it, because the two
    wires disagree about which one an SSE ``error`` event carries.
    """
    if not isinstance(payload, dict):
        return None
    for key in ("error", "response", "last_error", "original_error"):
        inner = payload.get(key)
        if isinstance(inner, dict):
            found = _transient_upstream_signal(inner)
            if found:
                return found
    for key in ("type", "code"):
        value = payload.get(key)
        if isinstance(value, str) and value in TRANSIENT_UPSTREAM_CODES:
            return value
    # The codex backend's "Unable to verify model access right now" refusal is
    # an in-band service_unavailable_error; tolerate it arriving with a code
    # this table does not know.
    message = payload.get("message")
    if isinstance(message, str) and "unable to verify model access" in message.lower():
        return "service_unavailable_error"
    return None


def _transient_upstream_status(status: int, body: str) -> str | None:
    """The same question for a refusal that arrived as an HTTP status + body."""
    if status in TRANSIENT_UPSTREAM_STATUSES:
        return f"status {status}"
    try:
        return _transient_upstream_signal(json.loads(body))
    except (TypeError, ValueError):
        return None


def _contains_upstream_code(payload: Any, wanted: str) -> bool:
    """Whether an error envelope contains a particular structured code."""

    if not isinstance(payload, dict):
        return False
    for key in ("code", "error_code"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip().lower() == wanted:
            return True
    for key in ("error", "response", "last_error", "original_error"):
        if _contains_upstream_code(payload.get(key), wanted):
            return True
    return False


def _input_value_is_nonempty(value: Any) -> bool:
    """Conservatively tell whether a Responses ``input`` has real content.

    This is intentionally a shape check, never a prompt log.  In particular,
    a list containing ``{"role": "user", "content": ""}`` is still treated
    as empty, so the special 1214 retry below cannot hide a genuinely malformed
    empty request.
    """

    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (bytes, bytearray)):
        return bool(value)
    if isinstance(value, list):
        return any(_input_value_is_nonempty(item) for item in value)
    if isinstance(value, dict):
        for key in (
            "content",
            "text",
            "input",
            "output",
            "arguments",
            "image_url",
            "file_id",
            "file_data",
        ):
            if key in value and _input_value_is_nonempty(value[key]):
                return True
        # Native items such as compaction/function-call records carry their
        # meaning in their type and need no text leaf.
        return str(value.get("type") or "").strip() in {
            "compaction",
            "compaction_trigger",
            "function_call",
            "function_call_output",
        }
    return bool(value)


def _payload_input_is_nonempty(payload: dict[str, Any]) -> bool:
    return _input_value_is_nonempty(payload.get("input"))


def _retryable_upstream_signal(
    status: int, body: str, *, payload: dict[str, Any]
) -> str | None:
    """Return a pre-commit retry signal for an upstream refusal.

    ``_transient_upstream_status`` intentionally remains the anomaly
    classifier.  This helper answers the narrower question asked by
    ``open_upstream`` -- can this request be replayed before any downstream
    bytes have been committed?  A 429 is judged by its body: a quota/usage-cap
    429 (``_quota_refusal``) is terminal, any other 429 is replayed.
    """

    if status == 429 and _quota_refusal(status, body) is not None:
        return None
    if status in {429, 502, 503, 504, 529}:
        return f"status {status}"
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        parsed = None
    signal = _transient_upstream_signal(parsed)
    if signal:
        return signal
    # Retry the edge refusal. Typed permission and authentication errors remain terminal.
    if status == 403 and isinstance(parsed, dict):
        error = parsed.get("error")
        if (
            isinstance(error, dict)
            and error.get("type") == "forbidden"
            and error.get("message") == "Request not allowed"
        ):
            return "forbidden_request_not_allowed"
    # Retry GLM code 1214 only when the outgoing payload contains input.
    if (
        status == 400
        and _payload_input_is_nonempty(payload)
        and _contains_upstream_code(parsed, "1214")
    ):
        return "input_empty_1214_with_nonempty_input"
    return None


#: Replays of Anthropic's edge ``Request not allowed`` 403.  Kept off the
#: shared transport budget: a burst of TLS EOF retries was spending all five
#: transient attempts, so the 403 itself was replayed once and then handed to
#: OpenClaw, which treats any HTTP 403 as an authentication failure and
#: disables its API key.
FORBIDDEN_REQUEST_REPLAYS = 5


def _precommit_refusal_action(
    *,
    signal: str | None,
    transient_attempt: int,
    transient_retries: int,
    forbidden_attempt: int,
    forbidden_retries: int = FORBIDDEN_REQUEST_REPLAYS,
) -> str:
    """How to treat one upstream refusal before any byte is committed.

    ``forbidden`` and ``transient`` mean replay.  ``rewrite`` means the
    edge-forbidden budget is spent and the 403 must not be forwarded as a
    403.  ``return`` means hand the response through unchanged.
    """

    if signal == "forbidden_request_not_allowed":
        if forbidden_attempt < forbidden_retries:
            return "forbidden"
        return "rewrite"
    if signal and transient_attempt < transient_retries:
        return "transient"
    return "return"


def _edge_forbidden_client_body() -> str:
    """Body for a spent edge-forbidden budget.

    The type is ``api_error``, not ``forbidden``.  OpenClaw disables its
    inline key when it sees an authentication-shaped 403, including this
    edge refusal.
    """

    return json.dumps(
        {
            "error": {
                "type": "api_error",
                "message": "Upstream edge refused the request temporarily.",
            }
        }
    )


def _rewrite_edge_forbidden_response(response: Any) -> Any:
    """Return a 503 that replaces an exhausted edge-forbidden 403."""

    headers = {"content-type": "application/json"}
    retry_after = None
    header_get = getattr(getattr(response, "headers", None), "get", None)
    if callable(header_get):
        retry_after = header_get("retry-after")
    if retry_after:
        headers["retry-after"] = str(retry_after)
    rewritten = httpx.Response(
        503,
        content=_edge_forbidden_client_body().encode(),
        headers=headers,
    )
    close = getattr(response, "close", None)
    if callable(close):
        close()
    return rewritten


#: Relative jitter applied to gateway replay delays so concurrent requests that
#: failed together do not retry in lock-step.  Tests set it to 0.
RETRY_JITTER = 0.25


def _transient_retry_delay(attempt: int, retry_after: str | None = None) -> float:
    """Bounded, jittered exponential delay for a pre-commit upstream replay.

    Exponential delays get +/-``RETRY_JITTER``.  An explicit ``Retry-After`` is
    a floor the upstream asked for, so it is only ever jittered upward.
    """

    retry_after_s = _parse_retry_after(retry_after)
    if retry_after_s is not None:
        base = min(retry_after_s, 30.0)
        return base * (1.0 + random.uniform(0.0, RETRY_JITTER))
    base = min(2.0 ** max(0, attempt), 30.0)
    return base * (1.0 + random.uniform(-RETRY_JITTER, RETRY_JITTER))


def _inband_status(signal: str) -> int:
    """The HTTP status an in-band transient failure stands in for."""

    return 429 if signal.startswith("rate_limit") else 503


def _sse_line_transient_signal(line: str, *, current_event: str = "") -> str | None:
    """Extract a retryable error code from one buffered SSE data line."""

    if not line.startswith("data:"):
        return None
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    event_name = str(data.get("type") or current_event or "")
    if event_name not in {"error", "response.failed"}:
        return None
    return _transient_upstream_signal(data)


def _is_upstream_stall(exc: BaseException, elapsed_s: float, timeout_s: float) -> bool:
    """Whether a failed upstream request stalled rather than failing outright.

    A timeout class is the primary signal; ``elapsed_s`` is the fallback for
    upstreams that surface a stall as a transport error only after sitting on
    the connection (a reset arriving at the 300s mark is a stall, the same one
    arriving immediately is not). The elapsed gate deliberately trips slightly
    below the configured timeout so a stall that ends just shy of it still
    counts.
    """
    if isinstance(exc, (httpx.PoolTimeout, GatewayPoolTimeout)):
        return False
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    if "timeout" in text or "timed out" in text:
        return True
    return timeout_s > 0 and elapsed_s >= timeout_s * 0.9


def _is_local_address_error(exc: BaseException) -> bool:
    """Whether connect failed because this host could not allocate a source address."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "errno", None) == 99:
            return True
        if "cannot assign requested address" in str(current).lower():
            return True
        current = current.__cause__ or current.__context__
    return False


def _retryable_upstream_transport_signal(exc: BaseException) -> str | None:
    """Return a signal for a replayable pre-response transport failure.

    ``httpx.Client.send(..., stream=True)`` raises here when it cannot obtain
    the upstream response headers.  No downstream status or model event has
    been committed at that point, so replaying the request is the same safe
    pre-commit boundary used for HTTP 429/5xx responses.  In particular,
    ``UNEXPECTED_EOF_WHILE_READING`` is wrapped as ``httpx.ConnectError`` by
    httpcore and therefore never reaches the existing HTTP retry branch.

    Keep the class list deliberately narrower than all ``httpx.TransportError``
    values: request timeouts are handled by the gateway's stall accounting,
    while connect/read/write/protocol failures are ordinary transient network
    failures.  A local source-address exhaustion error keeps its existing
    short retry path and must not consume this budget as well.
    """

    if _is_local_address_error(exc):
        return None
    retryable_types = (
        httpx.ConnectError,
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.WriteError,
    )
    if not isinstance(exc, retryable_types):
        return None
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "unexpected_eof",
        "ssl: record layer failure",
        "ssl record layer failure",
        "connection reset",
        "server disconnected",
        "illegal status line",
        "peer closed",
        "broken pipe",
        "remote protocol error",
    )
    for marker in markers:
        if marker in text:
            return marker
    # A typed ConnectError/ReadError without a detailed nested message is
    # still a pre-response network failure; retain the type for diagnostics.
    return type(exc).__name__.lower()


class _ClosingProxyTunnel:
    """Close a proxy tunnel if CONNECT/TLS fails before a response exists.

    httpcore 1.0.9 closes the socket on a TLS handshake exception, but leaves
    its CONNECT connection ACTIVE in the pool. Closing the connection object
    lets the ordinary pool exception cleanup remove that stale slot. This
    guard is installed per client, never on the process-global httpcore class.
    Established tunnels keep the ordinary HTTP protocol cleanup unchanged.
    """

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def handle_request(self, request: Any) -> Any:
        try:
            return self._connection.handle_request(request)
        except BaseException:
            if not self._connection._connected:
                self._connection.close()
            raise


def _client_pools(client: Any) -> list[Any]:
    transports = [getattr(client, "_transport", None),
                  *getattr(client, "_mounts", {}).values()]
    pools = []
    for transport in transports:
        pool = getattr(transport, "_pool", None)
        if pool is not None and all(pool is not existing for existing in pools):
            pools.append(pool)
    return pools


def _install_proxy_tunnel_cleanup(client: Any) -> None:
    from httpcore._sync.http_proxy import TunnelHTTPConnection

    for pool in _client_pools(client):
        if getattr(pool, "_gateway_tunnel_cleanup", False):
            continue
        original = pool.create_connection

        def create(origin: Any, original: Any = original) -> Any:
            connection = original(origin)
            return (_ClosingProxyTunnel(connection)
                    if isinstance(connection, TunnelHTTPConnection) else connection)

        pool.create_connection = create
        pool._gateway_tunnel_cleanup = True


def _client_pool_snapshot(client: Any) -> list[dict[str, Any]]:
    snapshots = []
    for pool in _client_pools(client):
        with pool._optional_thread_lock:
            connections = list(pool._connections)
            requests = list(pool._requests)
            snapshots.append({
                "max_connections": pool._max_connections,
                "max_keepalive_connections": pool._max_keepalive_connections,
                "connections": len(connections),
                "active": sum(not c.is_idle() and not c.is_closed() for c in connections),
                "idle": sum(c.is_idle() for c in connections),
                "closed": sum(c.is_closed() for c in connections),
                "requests": len(requests),
                "queued": sum(r.is_queued() for r in requests),
            })
    return snapshots


class Gateway:
    """Holds the upstream, the pacer and the provenance record."""

    #: Guards ``_anomalies``, which is now flipped in place -- a provisional
    #: anomaly is cleared by a *different* request than the one that recorded
    #: it -- and not only appended to.  Declared on the class as well as bound
    #: per instance in ``__init__`` because several contract tests build a
    #: Gateway with ``object.__new__`` to exercise ``note_usage`` and
    #: ``provenance`` without a socket, and a newly required instance
    #: attribute would break them for no reason of their own.
    _anomaly_lock: threading.Lock = threading.Lock()

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config
        self.log = _make_logger(config.trace)
        self.upstream = build_upstream(config, log=self.log)
        self.pacer = Pacer(
            max_concurrency=config.max_concurrency,
            min_interval_s=config.min_interval_s,
            max_backoff_s=config.max_backoff_s,
            log=self.log,
        )
        self.started_at = time.time()
        self._model_seen: dict[str, ModelResolution] = {}
        # Guards both the global totals below and ``_usage_by_task``: the
        # server is threaded (``ThreadingHTTPServer``), so two tasks'
        # completions can call ``note_usage`` concurrently.  The global
        # counters predate this fix and were unguarded; folded under the same
        # lock now because the whole point of per-task counting is to be
        # correct under exactly this concurrency.
        self._usage_lock = threading.Lock()
        self._usage_totals: dict[str, int] = {}
        self._usage_requests = 0
        # Per-task-correlation-id counters, keyed by whatever the caller sent
        # as ``TASK_ID_HEADER``/``TASK_ID_METADATA_FIELD``.  This is the fix
        # for concurrent runs: two tasks' windows overlapping in wall
        # clock time used to force ``attribution: overlapped`` on the shared
        # global counter above.  A task that stamps its own requests gets its
        # own bucket instead, so its count needs no overlap reasoning at all.
        self._usage_by_task: dict[str, dict[str, int]] = {}
        self._anomalies: list[dict[str, Any]] = []
        # Per-instance, shadowing the class-level fallback above.
        self._anomaly_lock = threading.Lock()
        # When the last request was actually served, and which requests are
        # still open.  Counts alone cannot answer the question a wall-clock
        # -budgeted harness has to ask when its deadline fires -- "was the
        # budget spent by the agent, or by one upstream request that never
        # came back?" -- and only this process can see the difference.  See
        # ``request_state``.
        self._last_completed_at: float | None = None
        self._inflight: dict[str, float] = {}
        # Which correlation id each open request carried (only those that
        # carried one), and per id how many requests ended because the client
        # went away.  Together they answer "did this task's session end with
        # its own requests still open?" -- a question the process-wide
        # ``in_flight`` cannot answer under concurrency.  See
        # ``task_request_state``.
        self._inflight_task: dict[str, str] = {}
        self._client_gone_by_task: dict[str, dict[str, int]] = {}
        self._inflight_lock = threading.Lock()
        # Connect/write/pool are short and explicit; ``read`` is the gap between
        # bytes (or the wait for headers of a non-stream request) and stays
        # above the stall watchdog, which is what actually judges a silent
        # stream.  ``trust_env`` stays default: some upstreams depend on
        # NO_PROXY, and an explicit ``proxy=`` already overrides env proxies.
        read_timeout = max(
            float(config.timeout), float(config.stream_stall_timeout) + 60.0
        )
        timeout = httpx.Timeout(connect=10.0, read=read_timeout, write=30.0, pool=30.0)
        proxy = config.upstream_proxy or None
        self._client = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=max(32, 4 * int(config.max_concurrency)),
                max_keepalive_connections=max(8, 2 * int(config.max_concurrency)),
                keepalive_expiry=5.0,
            ),
            proxy=proxy,
        )
        # Never reuses a connection: used for the immediate post-failure replay.
        self._fresh_client = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=max(32, 4 * int(config.max_concurrency)),
                max_keepalive_connections=0,
            ),
            proxy=proxy,
        )

        _install_proxy_tunnel_cleanup(self._client)
        _install_proxy_tunnel_cleanup(self._fresh_client)

    # -- provenance -------------------------------------------------------- #

    def resolve_model(self, requested: str) -> ModelResolution:
        """One request's model, honouring the pin.

        Every route resolves through here rather than through the upstream
        directly, so the pin cannot be true on one path and false on another.
        The resolution keeps what the client asked for, so provenance still
        shows which ids a run substituted away from.
        """

        if not self.config.pin_model:
            return self.upstream.resolve_model(requested)
        resolved = self.upstream.resolve_model(self.config.default_model).resolved
        asked = (requested or "").strip() or self.config.default_model
        return ModelResolution(asked, resolved, substituted=resolved != asked)

    def reasoning_issuer(self, model: str) -> str | None:
        """Identity sealed into, and required of, a reasoning envelope.

        Only a Chat Completions upstream returns reasoning as plaintext the
        gateway has to carry for the client; Responses and Anthropic upstreams
        carry their own replay state.  ``VENDOR_GATEWAY_REASONING_REPLAY=0``
        turns the carry off in both directions.
        """

        if self.upstream.wire != "openai-chat-completions":
            return None
        if _gateway_env("REASONING_REPLAY", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        return f"{self.upstream.wire}|{self.upstream.base_url()}|{model}"

    def note_model(self, resolution: ModelResolution) -> None:
        self._model_seen[resolution.requested] = resolution

    def provenance(self, task_id: str | None = None) -> dict[str, Any]:
        """What served this run.

        Recorded so comparability is a stated property rather than something
        inferred from which flag a script happened to pass.  Two runs are
        comparable when this block matches.

        ``task_id``, when given, scopes ``usage`` to just the requests that
        carried that correlation id (see ``TASK_ID_HEADER``) instead of the
        whole process's totals, and stamps ``usage_scope: "task"`` so a caller
        can tell "this gateway understood task-scoping and the count below is
        genuinely this task's" from "this gateway predates it and the count
        below is the whole process's" -- the latter must never be silently
        read as the former, which would misattribute a shared counter's
        movement to one task exactly the way the overlap-based accounting
        this replaces used to.
        """
        if task_id:
            with self._usage_lock:
                bucket = dict(self._usage_by_task.get(task_id) or {})
            usage = {key: int(bucket.get(key) or 0) for key in
                     ("input_tokens", "output_tokens", "cache_read_input_tokens",
                      "cache_creation_input_tokens")}
            usage["request_count"] = int(bucket.get("request_count") or 0)
            usage_scope = "task"
        else:
            with self._usage_lock:
                usage = {**self._usage_totals, "request_count": self._usage_requests}
            usage_scope = "global"
        return {
            "upstream": self.upstream.describe(),
            "models": {k: v.as_dict() for k, v in sorted(self._model_seen.items())},
            "substituted": any(v.substituted for v in self._model_seen.values()),
            "pacing": self.pacer.snapshot(),
            "started_at": self.started_at,
            "gateway_version": 1,
            "usage": usage,
            "usage_scope": usage_scope,
            # Timing and anomalies ride along with the counts because the one
            # consumer that needs them -- a harness adjudicating its own
            # wall-clock timeout -- already reads this endpoint for the counts,
            # and a second endpoint would be a second thing to keep in sync.
            "requests": self.request_state(),
            **(
                {"task_requests": self.task_request_state(task_id)}
                if task_id
                else {}
            ),
            "anomalies": {
                # The *standing* set: a provisional refusal the upstream took
                # back by serving the next request is not an anomaly any more,
                # and the one caller that decides on this count
                # (``retry_policy.timeout_was_inference_anomaly``) would
                # otherwise re-run a task over a blip the client absorbed.
                "count": len(self.standing_anomalies()),
                # Bounded: a long-lived singleton gateway accumulates these
                # across a whole batch and the endpoint is polled per task.
                # The count is the part a caller decides on; the tail is for
                # reading the reason afterwards.
                "recent": self.standing_anomalies()[-20:],
                # Everything ever recorded, recovered blips included, so a
                # reader can still see that the upstream wobbled on a run that
                # was correctly not retried.
                "total": len(self._anomalies),
            },
        }

    def note_usage(self, usage: dict[str, Any] | None, *, task_id: str = "") -> None:
        # All four completion paths -- the byte relay, the translating stream,
        # and both buffered branches (via ``_write_buffered_body``) -- reach
        # here and nothing else does, so this is the single place that can say
        # "the upstream just served a request" without a fifth call site being
        # forgotten later. Before the early return below, because a completion
        # that carried no usage record is still a completion.
        self.note_upstream_recovered()
        keys = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        values: dict[str, int] = {}
        if isinstance(usage, dict):
            values = {key: int(usage.get(key) or 0) for key in keys if usage.get(key) is not None}
        # The gateway's accounting entry point.  Recorded here rather than at
        # the call sites because this is the line whose *absence* was the bug:
        # ``_relay`` parsed a usage record out of the lines it was already
        # scanning and never handed it here, so 80 of 100 codex trials and 29 of
        # 43 hermes trials reported zero tokens and were scored anyway.  A run
        # in which this never fires while ``upstream_usage_record`` did is that
        # failure exactly.
        _record_signal("gateway", "usage_accounted", observed=bool(values))
        if not values:
            return
        with self._usage_lock:
            for key, value in values.items():
                self._usage_totals[key] = self._usage_totals.get(key, 0) + value
            self._usage_requests += 1
            usage_totals_snapshot = dict(self._usage_totals)
            usage_requests_snapshot = self._usage_requests
            if task_id:
                # The per-task correlation id a client stamped on its own
                # request (see ``TASK_ID_HEADER``).  Bucketed separately from
                # the global totals above so a caller that asks for its own
                # task's usage (``provenance(task_id=...)``) gets a count that
                # is exclusively its own regardless of how many other tasks'
                # requests this same gateway served concurrently -- no
                # overlap reasoning needed, because nothing else can land in
                # this bucket.
                bucket = self._usage_by_task.setdefault(task_id, {})
                for key, value in values.items():
                    bucket[key] = bucket.get(key, 0) + value
                bucket["request_count"] = bucket.get("request_count", 0) + 1
        # Stamped on the same line that moves the counter, so "the counter
        # says N" and "the last one landed at T" can never disagree.
        self._last_completed_at = time.time()
        try:
            path = Path(_gateway_env("USAGE_FILE", "/terrarium/inference_gateway/usage.json"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "schema_version": 1,
                "status": "observed",
                **usage_totals_snapshot,
                "request_count": usage_requests_snapshot,
                "source": "inference_gateway_upstream",
            }, sort_keys=True) + "\n", encoding="utf-8")
        except OSError:
            pass

    # -- in-flight inference ----------------------------------------------- #

    def begin_inference(self, path: str, task_id: str = "") -> str | None:
        """Register one downstream inference request as open.  Returns a token.

        Track the handler until it returns. The upstream status line can
        arrive long before streaming finishes, so pacing counters cannot
        determine whether a request is still open.

        Returns ``None`` for a route that never reaches upstream, so
        ``end_inference`` on it is a no-op.
        """

        if path not in INFERENCE_PATHS:
            return None
        token = uuid.uuid4().hex
        with self._inflight_lock:
            self._inflight[token] = time.time()
            if task_id:
                self._inflight_task[token] = task_id
        return token

    def end_inference(self, token: str | None) -> None:
        if token is None:
            return
        with self._inflight_lock:
            self._inflight.pop(token, None)
            self._inflight_task.pop(token, None)

    #: ``request.finished`` outcomes that mean the *client* went away while
    #: the request was open -- its harness process was killed or closed the
    #: connection -- rather than the upstream failing.
    CLIENT_GONE_OUTCOMES = frozenset({"downstream_disconnect", "queued_dropped"})

    def note_request_outcome(self, task_id: str, outcome: str) -> None:
        """Count a client-gone ending against the request's correlation id."""

        if not task_id or outcome not in self.CLIENT_GONE_OUTCOMES:
            return
        with self._inflight_lock:
            bucket = self._client_gone_by_task.setdefault(task_id, {})
            bucket[outcome] = bucket.get(outcome, 0) + 1

    def task_request_state(self, task_id: str) -> dict[str, Any]:
        """``request_state`` scoped to one correlation id.

        ``in_flight`` counts this id's requests whose handler has not returned;
        ``client_gone`` counts, cumulatively, this id's requests that ended
        with the client gone (``CLIENT_GONE_OUTCOMES``).  A harness that reads
        this just before and just after closing a session can tell whether
        the close cut its own requests off -- BEAM's Hermes/OpenClaw ingests
        that "completed" while background subagents were still calling the
        model, and whose subagent requests then ended as
        downstream_disconnect/queued_dropped.  Header-carried ids only: a
        request that names its task solely in body metadata is not counted.
        """

        with self._inflight_lock:
            started = sorted(
                self._inflight[token]
                for token, owner in self._inflight_task.items()
                if owner == task_id and token in self._inflight
            )
            gone = dict(self._client_gone_by_task.get(task_id) or {})
        return {
            "now": round(time.time(), 3),
            "in_flight": len(started),
            "oldest_in_flight_started_at": round(started[0], 3) if started else None,
            "client_gone": sum(gone.values()),
            "client_gone_by_outcome": gone,
        }

    def request_state(self) -> dict[str, Any]:
        """Timing a counter cannot carry, for a caller adjudicating a timeout.

        A wall-clock-budgeted harness that times out has to decide whether the
        agent was working or the upstream was stalled, and the two look
        identical from outside this process.  Three facts separate them, and
        all three are read here in one snapshot:

        ``last_completed_at``
            when this gateway last finished serving anything.
        ``in_flight`` / ``oldest_in_flight_started_at``
            whether a request was open when the deadline fired, and since
            when. An idle gateway can mean the agent is running tools.
            An open request provides evidence about the upstream wait.
        ``now``
            this gateway's own clock, so a reader on another host (or in
            another container) can compute ages without assuming the two
            clocks agree.
        """

        with self._inflight_lock:
            started = sorted(self._inflight.values())
        return {
            "now": round(time.time(), 3),
            "in_flight": len(started),
            "oldest_in_flight_started_at": round(started[0], 3) if started else None,
            "last_completed_at": (
                round(self._last_completed_at, 3)
                if self._last_completed_at is not None
                else None
            ),
        }

    # -- upstream anomalies ------------------------------------------------ #

    def note_anomaly(
        self,
        kind: str,
        *,
        elapsed_s: float,
        detail: str,
        status: int | None = None,
        recoverable: bool = False,
        task_retryable: bool = True,
    ) -> None:
        """Record an upstream event for audit and optional Task retry.

        A stalled request is terminal by construction: a Task-level
        inference anomaly. ``invalid_encrypted_content`` is different: the
        gateway returns it exactly once, clears only its own opaque reasoning
        cache (``discard_stashed_reasoning``), and lets the harness replay the
        same delivery through the same logical session from local history --
        recovering it no longer requires a fresh container, so callers pass
        ``recoverable=True`` for it like the transient-upstream case below,
        not ``task_retryable=False``. It is recoverable only if that bounded
        same-session retry actually completes; otherwise it remains a
        standing anomaly for the caller (and its escalation) to
        act on, same as any other unresolved anomaly.

        The third, ``TRANSIENT_UPSTREAM_FAILURE``, is passed
        ``recoverable=True`` and is *provisional*. The upstream said "not now",
        which invalidates the case only if it never took it back; the next
        completed request clears it (``note_upstream_recovered``). It is still
        written the instant it happens, because the process may be SIGKILLed
        before it can be revisited -- see the durability note below -- and only
        anomalies still standing at the end are what any consumer reads.

        Durability, and the file's shape, are ``_write_anomalies``'s job.
        """
        record = {
            "kind": kind,
            "elapsed_s": round(elapsed_s, 3),
            "detail": detail[:500],
            "ts": round(time.time(), 3),
        }
        if status is not None:
            record["status"] = status
        if not task_retryable:
            record["task_retryable"] = False
        if recoverable:
            # Written explicitly, both of them, so a reader can tell "this one
            # is still standing" from "this file predates the distinction".
            record["recoverable"] = True
            record["recovered"] = False
        with self._anomaly_lock:
            self._anomalies.append(record)
        self.log("upstream.anomaly", **record)
        self._write_anomalies()

    def note_upstream_recovered(self) -> None:
        """A request completed, so every provisional anomaly so far is spent.

        Requests can overlap. A completion shows that the upstream is
        serving the session again and clears earlier recoverable anomalies.
        """
        with self._anomaly_lock:
            pending = [
                record for record in self._anomalies
                if record.get("recoverable") and not record.get("recovered")
            ]
            for record in pending:
                record["recovered"] = True
        if not pending:
            return
        self.log(
            "upstream.anomaly_recovered",
            count=len(pending),
            kinds=sorted({str(record.get("kind")) for record in pending}),
        )
        self._write_anomalies()

    def standing_anomalies(self) -> list[dict[str, Any]]:
        """The anomalies that still invalidate the running case.

        What "anomaly" means to both consumers: the ``/status`` count a
        wall-clock adjudication reads (``retry_policy``) and the anomalies
        file a harness escalates on. A
        recovered blip stays in the file's history for forensics but is not one
        of these, so neither consumer needed changing to learn the difference.
        """
        with self._anomaly_lock:
            return [
                record for record in self._anomalies
                if not record.get("recovered")
                and record.get("task_retryable", True)
            ]

    def _write_anomalies(self) -> None:
        """Persist the record.

        Written to disk on every occurrence rather than at shutdown: the CLI
        process this gateway serves is routinely SIGKILLed by the harness's own
        deadline handling, so anything held only in memory would be lost
        exactly when it matters most. Same durable-file contract as
        ``note_usage`` -- an env-overridable path, best-effort write, never
        raising into the request path.
        """
        with self._anomaly_lock:
            history = [dict(record) for record in self._anomalies]
        standing = [
            record for record in history
            if not record.get("recovered")
            and record.get("task_retryable", True)
        ]
        try:
            path = Path(_gateway_env(
                "ANOMALY_FILE", "/terrarium/inference_gateway/anomalies.json"
            ))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "schema_version": 1,
                "anomaly_count": len(standing),
                # The escalating key stays the *standing* set:
                # ``fetch_gateway_anomalies`` escalates on a truthy list, so a
                # recovered blip left here would re-run a healthy case. The
                # full record rides alongside under its own name instead.
                "anomalies": standing,
                "anomaly_history": history,
                "source": "inference_gateway_upstream",
            }, sort_keys=True) + "\n", encoding="utf-8")
        except OSError:
            pass

    # -- upstream ---------------------------------------------------------- #

    def open_upstream(
        self,
        payload: dict[str, Any],
        *,
        compact: bool = False,
        native_headers: dict[str, str] | None = None,
        request_id: str = "",
    ):
        """Start the upstream request and return a live streaming response.

        The caller gets the response *with its status already known* and must
        check it before writing a single byte downstream.  That ordering is the
        whole point of this module -- see the header.

        A connection-level failure is timed and classified here rather than at
        the call site so that every caller -- and every baseline, since all
        five traverse this one process -- gets identical retry and anomaly
        accounting.  Transport failures before response headers are retried
        within the same pre-commit budget as HTTP transient refusals, so a
        dropped TLS connection does not escape as a synthetic downstream 500.

        For an SSE request, the first meaningful output is probed before the
        response is returned.  A provider can send HTTP 200 and then sit on an
        empty stream for minutes; retrying that shape is safe because no event
        has reached the agent.  Once a text, thinking, or tool event is seen,
        the buffered response is returned and the ordinary streaming path owns
        it without any gateway replay.
        """
        started = time.monotonic()
        connection_attempt = 0
        first_token_attempt = 0
        first_token_retries = max(0, int(self.config.first_token_retries))
        transient_attempt = 0
        transient_retries = max(0, int(self.config.transient_retries))
        forbidden_attempt = 0
        # One immediate replay on a brand-new connection before any backoff:
        # an SSL EOF at 0.12 s or a proxy CONNECT reply parsed as the response
        # means the pooled/handshake state was bad, not that the upstream needs
        # time.  Not counted against ``transient_retries``.
        fresh_retry_used = False
        pool_retry_used = False
        use_fresh = False
        sent_once = False
        while True:
            if sent_once:
                # A retry is an upstream POST like any other: a pause set by a
                # concurrent request (or by the previous response) applies.
                self._wait_for_retry_gate()
            sent_once = True
            send_started = time.monotonic()
            try:
                response = self._send_upstream(
                    payload,
                    compact=compact,
                    native_headers=native_headers,
                    **({"fresh": True} if use_fresh else {}),
                )
            except Exception as exc:
                failed_fresh = use_fresh
                use_fresh = False
                elapsed = time.monotonic() - started
                if isinstance(exc, httpx.PoolTimeout):
                    pools = {
                        "pooled": _client_pool_snapshot(getattr(self, "_client", None)),
                        "fresh": _client_pool_snapshot(getattr(self, "_fresh_client", None)),
                    }
                    self.log("upstream.pool_timeout", request_id=request_id,
                             client="fresh" if failed_fresh else "pooled",
                             elapsed_s=round(elapsed, 3), pools=pools)
                    if not pool_retry_used:
                        # PoolTimeout occurs before dispatch: one replay on
                        # the other pool cannot duplicate an upstream POST.
                        # Do not close a shared pool and abort other streams.
                        pool_retry_used = True
                        use_fresh = not failed_fresh
                        self.log("upstream.pool.retry", request_id=request_id,
                                 retry_attempt=1, fresh_connection=use_fresh)
                        continue
                    message = (
                        "gateway_pool_timeout: no upstream connection acquired "
                        "after one alternate-pool replay"
                    )
                    self.note_anomaly("gateway_pool_timeout", elapsed_s=elapsed,
                                      detail=message, status=503, recoverable=True)
                    raise GatewayPoolTimeout(message) from exc
                if _is_local_address_error(exc) and connection_attempt < 2:
                    delay = 0.5 * (2 ** connection_attempt)
                    connection_attempt += 1
                    self.log(
                        "upstream.connect.retry",
                        attempt=connection_attempt,
                        delay_s=delay,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._backoff_sleep(delay)
                    continue
                transport_signal = _retryable_upstream_transport_signal(exc)
                if transport_signal and not fresh_retry_used:
                    fresh_retry_used = True
                    use_fresh = True
                    self.log(
                        "upstream.transport.retry",
                        request_id=request_id,
                        signal=transport_signal,
                        retry_attempt=transient_attempt,
                        max_retries=transient_retries,
                        delay_s=0.0,
                        fresh_connection=True,
                        elapsed_s=round(elapsed, 3),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    continue
                if transport_signal and transient_attempt < transient_retries:
                    transient_attempt += 1
                    delay = _transient_retry_delay(transient_attempt - 1)
                    # A transport failure can leave the proxy-facing pooled
                    # socket half-open (TLS EOF/reset is the common shape on
                    # the shared forward proxy).  Reusing ``_client`` after
                    # the immediate fresh replay defeats that replay: the
                    # next backoff attempt can select the same stale socket.
                    # Every transport retry must therefore establish a new
                    # proxy CONNECT/TLS session.  HTTP status retries keep
                    # using the pooled client below; their response was
                    # complete and the pool is not implicated.
                    use_fresh = True
                    self.log(
                        "upstream.transport.retry",
                        request_id=request_id,
                        signal=transport_signal,
                        retry_attempt=transient_attempt,
                        max_retries=transient_retries,
                        delay_s=round(delay, 3),
                        fresh_connection=True,
                        elapsed_s=round(elapsed, 3),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._backoff_sleep(delay)
                    continue
                if _is_upstream_stall(exc, elapsed, self.config.timeout):
                    self.note_anomaly(
                        "upstream_stall",
                        elapsed_s=elapsed,
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                raise
            use_fresh = False
            headers_elapsed_s = time.monotonic() - send_started

            # Error responses and non-streaming requests must remain available
            # to the status/body handling below.  Only a real SSE response is
            # safe to pre-read and replay.
            content_type = str(response.headers.get("content-type") or "").lower()
            if response.status_code >= 400:
                # Read once so the structured code can be classified. httpx
                # caches the body, so the ordinary caller can still read the
                # final response after retries are exhausted.
                body = response.read().decode("utf-8", errors="replace")
                # Every upstream response reaches the pacer exactly once,
                # including the ones replayed below.
                self._note_upstream_status(
                    response.status_code, response.headers, body=body
                )
                signal = _retryable_upstream_signal(
                    response.status_code, body, payload=payload
                )
                action = _precommit_refusal_action(
                    signal=signal,
                    transient_attempt=transient_attempt,
                    transient_retries=transient_retries,
                    forbidden_attempt=forbidden_attempt,
                )
                if action in {"forbidden", "transient"}:
                    retry_after = response.headers.get("retry-after")
                    response.close()
                    if action == "forbidden":
                        forbidden_attempt += 1
                        retry_attempt = forbidden_attempt
                        max_retries = FORBIDDEN_REQUEST_REPLAYS
                    else:
                        transient_attempt += 1
                        retry_attempt = transient_attempt
                        max_retries = transient_retries
                    delay = _transient_retry_delay(retry_attempt - 1, retry_after)
                    self.log(
                        "upstream.transient.retry",
                        request_id=request_id,
                        signal=signal,
                        retry_attempt=retry_attempt,
                        max_retries=max_retries,
                        status=response.status_code,
                        delay_s=round(delay, 3),
                        input_nonempty=_payload_input_is_nonempty(payload),
                    )
                    self._backoff_sleep(delay)
                    continue
                if action == "rewrite":
                    self.log(
                        "upstream.forbidden.rewritten",
                        request_id=request_id,
                        retry_attempt=forbidden_attempt,
                        max_retries=FORBIDDEN_REQUEST_REPLAYS,
                        status=response.status_code,
                    )
                    return _rewrite_edge_forbidden_response(response)
                return response
            # The probe engages for every 200 the client asked to stream unless
            # the content-type is clearly not SSE.  A missing/unknown type is
            # treated as SSE (the probe itself falls back to pass-through if
            # the body is not SSE framing); requiring "event-stream" here meant
            # the probe never engaged against the codex backend.
            skip_reason = None
            if compact:
                skip_reason = "compact"
            elif not bool(payload.get("stream")):
                skip_reason = "not_stream_request"
            elif self.config.first_token_timeout <= 0:
                skip_reason = "disabled"
            elif response.status_code != 200:
                skip_reason = "status_not_200"
            elif _content_type_is_non_sse(content_type):
                skip_reason = "non_sse_content_type"
            if skip_reason:
                self.log(
                    "upstream.first_token.skipped",
                    request_id=request_id,
                    reason=skip_reason,
                    content_type=content_type or None,
                    status=response.status_code,
                    stream=bool(payload.get("stream")),
                )
                self._note_upstream_status(response.status_code, response.headers)
                return response

            probe = _FirstTokenBufferedResponse(response, wire=self.upstream.wire)
            attempt_started = time.monotonic()
            has_token, explicit_end = probe.wait_for_first_token(
                self.config.first_token_timeout
            )
            probe_fields = {
                "content_type": content_type or None,
                "looks_like_sse": probe.looks_like_sse,
                "headers_elapsed_s": round(headers_elapsed_s, 3),
                "first_sse_event": probe.first_sse_event or None,
                "first_sse_elapsed_s": (
                    round(probe.first_sse_elapsed_s, 3)
                    if probe.first_sse_elapsed_s is not None
                    else None
                ),
                "first_model_event": probe.first_model_event or None,
                "first_model_elapsed_s": (
                    round(probe.first_model_elapsed_s, 3)
                    if probe.first_model_elapsed_s is not None
                    else None
                ),
            }
            if has_token:
                self._note_upstream_status(response.status_code, response.headers)
                self.log(
                    "upstream.first_token.accepted",
                    request_id=request_id,
                    retry_attempt=first_token_attempt,
                    **probe_fields,
                )
                if first_token_attempt:
                    self.log(
                        "upstream.first_token.recovered",
                        request_id=request_id,
                        retry_attempt=first_token_attempt,
                        elapsed_s=round(time.monotonic() - attempt_started, 3),
                        **probe_fields,
                    )
                return probe
            if explicit_end:
                signal = probe.transient_failure_signal
                # The in-band failure is the upstream's answer to this POST:
                # feed the pacer what an HTTP refusal of that kind would have.
                self._note_upstream_status(
                    _inband_status(signal) if signal else response.status_code,
                    response.headers,
                )
                if signal and transient_attempt < transient_retries:
                    probe.close()
                    transient_attempt += 1
                    delay = _transient_retry_delay(transient_attempt - 1)
                    self.log(
                        "upstream.transient.retry",
                        request_id=request_id,
                        signal=signal,
                        retry_attempt=transient_attempt,
                        max_retries=transient_retries,
                        status=probe.status_code,
                        delay_s=round(delay, 3),
                        input_nonempty=_payload_input_is_nonempty(payload),
                        **probe_fields,
                    )
                    self._backoff_sleep(delay)
                    continue
                self.log(
                    "upstream.first_token.empty_end",
                    request_id=request_id,
                    retry_attempt=first_token_attempt,
                    transient_signal=signal,
                    **probe_fields,
                )
                return probe

            attempt_elapsed = time.monotonic() - attempt_started
            reason = (
                "stream_ended_before_first_token"
                if probe.finished
                else "first_token_timeout"
            )
            probe.close()
            if first_token_attempt < first_token_retries:
                first_token_attempt += 1
                self.log(
                    "upstream.first_token.retry",
                    request_id=request_id,
                    retry_attempt=first_token_attempt,
                    max_retries=first_token_retries,
                    timeout_s=round(self.config.first_token_timeout, 3),
                    attempt_elapsed_s=round(attempt_elapsed, 3),
                    total_elapsed_s=round(time.monotonic() - started, 3),
                    reason=reason,
                    headers_elapsed_s=round(headers_elapsed_s, 3),
                    first_sse_event=probe.first_sse_event or None,
                    first_sse_elapsed_s=(
                        round(probe.first_sse_elapsed_s, 3)
                        if probe.first_sse_elapsed_s is not None
                        else None
                    ),
                )
                continue

            elapsed = time.monotonic() - started
            detail = (
                f"upstream {self.upstream.kind} stream produced no first model "
                f"output after {elapsed:.1f}s ({first_token_attempt} retries)"
            )
            self.log(
                "upstream.first_token.failed",
                request_id=request_id,
                retry_attempt=first_token_attempt,
                attempt_elapsed_s=round(attempt_elapsed, 3),
                total_elapsed_s=round(elapsed, 3),
                reason=reason,
                headers_elapsed_s=round(headers_elapsed_s, 3),
                first_sse_event=probe.first_sse_event or None,
                first_sse_elapsed_s=(
                    round(probe.first_sse_elapsed_s, 3)
                    if probe.first_sse_elapsed_s is not None
                    else None
                ),
            )
            self.note_anomaly(
                "upstream_first_token_stall",
                elapsed_s=elapsed,
                detail=detail,
                status=504,
            )
            raise FirstTokenTimeout(detail, status=504)

    # -- pacer plumbing for ``open_upstream`` (absent in bare test gateways) -- #

    def _wait_for_retry_gate(self) -> None:
        pacer = getattr(self, "pacer", None)
        if pacer is not None:
            pacer.wait_for_retry()

    def _backoff_sleep(self, seconds: float) -> None:
        pacer = getattr(self, "pacer", None)
        if pacer is not None:
            pacer.sleep_released(seconds)
        else:
            time.sleep(seconds)

    def _note_upstream_status(
        self, status: int, headers: Any, *, body: str | None = None
    ) -> None:
        pacer = getattr(self, "pacer", None)
        if pacer is not None:
            pacer.note_status(
                status, retry_after=headers.get("retry-after"), body=body
            )

    def _send_upstream(
        self,
        payload: dict[str, Any],
        *,
        compact: bool = False,
        native_headers: dict[str, str] | None = None,
        fresh: bool = False,
    ):
        headers = self.upstream.headers()
        if native_headers:
            headers.update(native_headers)
        url = (
            self.upstream.compact_endpoint()
            if compact
            else self.upstream.endpoint()
        )
        # ``fresh`` uses the client whose pool never keeps a connection alive,
        # so the request gets a new socket, TLS session and proxy CONNECT.
        client = self._fresh_client if fresh else self._client
        request = client.build_request("POST", url, headers=headers, json=payload)
        return client.send(request, stream=True)


def _is_same_wire(downstream: str, upstream_wire: str) -> bool:
    """Whether a request can be relayed instead of translated.

    Chat Completions is spelled ``openai-completions`` on the client side and
    ``openai-chat-completions`` on the upstream side.  Comparing the strings
    sent every Chat Completions client of a Chat Completions upstream through
    the Anthropic-shaped canonical form, which rewrote its messages and lost
    fields such as ``reasoning_content`` on the way.
    """

    return downstream == upstream_wire or (
        downstream == "openai-completions" and upstream_wire == "openai-chat-completions"
    )


def _anthropic_usage_for_wire(usage: dict[str, Any], wire: str) -> dict[str, int]:
    """One upstream usage record in the key shape ``note_usage`` counts."""

    if wire == "openai-responses":
        return _anthropic_usage_from_responses(usage)
    if wire == "openai-chat-completions":
        return _anthropic_usage_from_chat_completions(usage)
    return _anthropic_usage(usage)


#: Serializes every log record this process writes.  ``print(record)`` issues
#: the text and the newline as two separate writes, so two handler threads
#: logging at once could produce ``{A}{B}\n\n`` -- two records on one line,
#: which is exactly what was found in Hermes gateway logs.
_LOG_WRITE_LOCK = threading.Lock()


def _write_log_line(line: str) -> None:
    """Write one complete record, newline included, as one unit.

    Under the lock, the whole line goes out in a single ``os.write`` on the
    stream's file descriptor when there is one: several Gateway processes can
    append to one shared log file, and a single ``write(2)`` of the complete
    line on an ``O_APPEND`` descriptor is what keeps their records from
    interleaving too.  Streams without a descriptor (test capture) get one
    ``write`` of the complete line.
    """

    data = line + "\n"
    with _LOG_WRITE_LOCK:
        stream = sys.stdout
        try:
            stream.flush()
            fd = stream.fileno()
        except (AttributeError, OSError, ValueError):
            stream.write(data)
            stream.flush()
            return
        payload = data.encode("utf-8", errors="replace")
        while payload:
            written = os.write(fd, payload)
            payload = payload[written:]


def _make_logger(trace: bool) -> Callable[..., None]:
    def log(event: str, **fields: Any) -> None:
        if not trace and event.endswith(".trace"):
            return
        _write_log_line(
            json.dumps(
                {"event": f"inference_gateway.{event}", "ts": round(time.time(), 3), **fields},
                ensure_ascii=False, default=str, sort_keys=True,
            )
        )
    return log


# --------------------------------------------------------------------------- #
# Failure path of a committed stream
# --------------------------------------------------------------------------- #


class DownstreamWriteError(Exception):
    """The gateway could not write to its own client (the client went away).

    Raised by the handler's write helpers so a failed ``wfile`` write is never
    mistaken for an upstream read failure: both surface as an ``OSError``-ish
    exception inside the relay loop, and only one of them is the upstream's
    fault.
    """

    def __init__(self, original: BaseException) -> None:
        super().__init__(f"{type(original).__name__}: {original}")
        self.original = original


#: Raw socket errors that can only come from *our* socket: httpx wraps every
#: upstream read failure in its own ``httpx.HTTPError`` family, so a bare
#: BrokenPipe/ConnectionReset escaping the relay loop is the client hanging up.
_DOWNSTREAM_GONE = (
    DownstreamWriteError,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
)

#: A request that waited at least this long in the Pacer gate gets a check that
#: its client is still connected before an upstream call is spent on it.
_QUEUE_DROP_MIN_WAIT_S = 0.25

#: Largest request body the gateway will read just to throw it away when it answers
#: without using it (401, unknown route); a bigger one closes the connection instead.
_MAX_DRAINED_REQUEST_BODY_BYTES = 1 << 20

STREAM_TRUNCATED = "upstream_stream_truncated"
STREAM_STALLED = "upstream_stream_stalled"
STREAM_NO_TERMINATOR = "upstream_stream_no_terminator"

# Human-readable failure text per tag.  Each contains a marker
# ``retry_policy.UPSTREAM_FAILURE_PATTERNS`` already recognises ("stream ended
# early" / "upstream_stream_stall"), so a client that only surfaces the
# message still classifies as an upstream failure.  Neutral by construction:
# no exception text, no prompt content.
_STREAM_FAILURE_MESSAGES = {
    STREAM_TRUNCATED: f"{STREAM_TRUNCATED}: upstream stream ended early",
    STREAM_STALLED: f"{STREAM_STALLED}: upstream_stream_stall, no model output",
    STREAM_NO_TERMINATOR: (
        f"{STREAM_NO_TERMINATOR}: upstream stream ended early without a terminal event"
    ),
}


def classify_stream_failure(exc: BaseException) -> str:
    """Who broke a stream that was already committed: the client or upstream.

    Returns ``"downstream"`` (the client hung up: not a failure of this
    gateway or its upstream), ``"stalled"``, ``"upstream"`` (transport-level
    read failure) or ``"unclassified"`` (anything else, i.e. a gateway bug;
    still reported like an upstream truncation so it is never silent).
    """

    import http.client
    import ssl

    if isinstance(exc, _DOWNSTREAM_GONE):
        return "downstream"
    if isinstance(exc, StreamStallError):
        return "stalled"
    if isinstance(
        exc,
        (httpx.HTTPError, UpstreamError, ssl.SSLError, http.client.HTTPException,
         EOFError, TimeoutError, OSError),
    ):
        return "upstream"
    return "unclassified"


def _wire_failure_frame(
    wire: str,
    tag: str,
    message: str,
    *,
    response_id: str = "",
    model: str = "",
    sequence_number: int = -1,
) -> tuple[str, dict[str, Any]]:
    """The failure event *this wire itself* uses for a stream that did not finish.

    Never a success terminal.  ``code`` on the Responses / Chat Completions
    frames is ``server_error``, the code those APIs use for a transient
    provider fault, because that is what the clients key their retry on
    (some clients map unknown codes to a non-retryable error; the
    specific reason travels in ``message`` and ``error.reason``).
    """

    if wire == "openai-responses":
        return ("response.failed", {
            "type": "response.failed",
            "sequence_number": max(0, sequence_number + 1),
            "response": {
                "id": response_id or f"resp_{uuid.uuid4().hex[:24]}",
                "object": "response",
                "created_at": int(time.time()),
                "status": "failed",
                "model": model,
                "output": [],
                "error": {"code": "server_error", "message": message, "reason": tag},
            },
        })
    if wire == "anthropic":
        return ("error", {
            "type": "error",
            "error": {"type": "api_error", "message": message},
        })
    # Chat Completions has no named events: an in-band ``error`` chunk, which
    # is what ``AnthropicToCompletionsTranslator.failure`` also emits.
    return ("", {
        "error": {"message": message, "type": "server_error",
                  "code": "server_error", "reason": tag},
    })


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # OpenAI Completions streaming has no named ``event:`` field, only
    # ``data:`` lines (see AnthropicToCompletionsTranslator) -- an
    # empty event name omits that line instead of sending a blank one.
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {data}\n\n"


def _failure_outcome(exc: BaseException) -> str:
    """``request.finished`` outcome for a request that failed before any byte."""

    if isinstance(exc, FirstTokenTimeout):
        return "upstream_error"
    if isinstance(exc, UpstreamError):
        return "refused" if (exc.body or str(exc).startswith("upstream returned")) else "upstream_error"
    if isinstance(exc, (httpx.HTTPError, OSError)):
        return "upstream_error"
    return "error"


@dataclass
class _RequestTrace:
    """Per-request context: identity, timing, and what the stream has carried.

    One per ``do_POST``.  Threaded through the handler as ``self._trace`` so
    every ``stream.*`` event carries the same ``request_id`` and the same
    progress counters, and so the handler can prove whether a response head
    has already been written (``head_sent``) before it writes another one.
    """

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    path: str = ""
    task_id: str = ""
    started: float = field(default_factory=time.monotonic)
    payload_sha: str = ""
    logical_id: str = ""
    attempt: int = 1
    model: str = ""
    # response head
    head_sent: bool = False
    sse_committed: bool = False
    status: int | None = None
    outcome: str = ""
    # stream progress
    stream_path: str = ""
    events_out: int = 0
    bytes_out: int = 0
    last_event: str = ""
    mid_frame: bool = False
    inband_failure: bool = False
    failure_frame_written: bool = False
    disconnect_logged: bool = False
    response_id: str = ""
    sequence_number: int = -1

    def elapsed(self) -> float:
        return round(time.monotonic() - self.started, 3)

    def observe(self, event_name: str, data: Any) -> None:
        """Note one upstream event as it is relayed (never affects the bytes)."""

        if event_name:
            self.last_event = event_name
        if event_name in {"error", "response.failed"}:
            self.inband_failure = True
        if not isinstance(data, dict):
            return
        seq = data.get("sequence_number")
        if isinstance(seq, int) and not isinstance(seq, bool):
            self.sequence_number = seq
        response = data.get("response")
        if isinstance(response, dict):
            if isinstance(response.get("id"), str) and response["id"]:
                self.response_id = response["id"]
            if isinstance(response.get("model"), str) and response["model"]:
                self.model = response["model"]

    def progress(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "elapsed_s": self.elapsed(),
            "events_forwarded": self.events_out,
            "bytes_forwarded": self.bytes_out,
            "last_event_type": self.last_event,
            "path": self.stream_path,
        }


def _handler_class(gateway: Gateway):
    config = gateway.config
    log = gateway.log
    # How many times this gateway has seen each logical request id, so a
    # client's replay of the same request shows up as ``attempt`` > 1.  Bounded:
    # an eval run sees O(10^4) requests.
    attempts_seen: OrderedDict[str, int] = OrderedDict()
    attempts_lock = threading.Lock()

    class GatewayHandler(BaseHTTPRequestHandler):
        server_version = "InferenceGateway/1.0"
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            # ``do_POST`` replaces this per request; GET routes only need it to exist.
            self._trace = _RequestTrace()

        def log_message(self, fmt: str, *args: Any) -> None:
            if config.trace:
                super().log_message(fmt, *args)

        # -- plumbing ------------------------------------------------------ #

        @staticmethod
        def _route(raw: str) -> str:
            return urlparse(raw).path.rstrip("/") or "/"

        def _authorized(self) -> bool:
            if not config.auth_token:
                return True
            supplied = (
                (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
                or (self.headers.get("x-api-key") or "").strip()
            )
            return secrets.compare_digest(supplied, config.auth_token)

        def _discard_request_body(self) -> None:
            """Consume a request body the gateway is about to ignore.

            The 401 and the 404 answer before ``_read_json`` ever runs.  On a
            keep-alive connection the unread body would then be parsed as the
            *next* request line -- a valid follow-up got ``501 Unsupported
            method`` and undici occasionally saw a length mismatch.  Read the
            body when that is cheap; when it is not (chunked, unparsable or
            large), refuse to reuse the connection instead.
            """

            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = -1
            chunked = "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
            if chunked or length < 0 or length > _MAX_DRAINED_REQUEST_BODY_BYTES:
                self.close_connection = True
                return
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    self.close_connection = True
                    return
                remaining -= len(chunk)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            self._trace.payload_sha = hashlib.sha256(body).hexdigest()
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def _write_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._trace.head_sent = True
            self._trace.status = status
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _begin_sse(self) -> None:
            # Recorded before ``end_headers`` flushes: from here on a status
            # line may already be on the wire, so no second response may ever
            # be written on this connection (see ``_fail_before_commit``).
            self._trace.head_sent = self._trace.sse_committed = True
            self._trace.status = 200
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _sse(self, event: str, payload: dict[str, Any]) -> None:
            self._client_write(_format_sse(event, payload), flush=True)

        # -- writes to the client of a committed stream --------------------- #

        def _client_write(self, text: str, *, flush: bool = False) -> None:
            """Write to the client; a failure is tagged as *the client's*.

            Also keeps the stream's progress counters, so a ``stream.*`` event
            can say how much the client had received when something broke.
            """

            data = text.encode("utf-8")
            try:
                self.wfile.write(data)
                if flush:
                    self.wfile.flush()
            except OSError as exc:
                raise DownstreamWriteError(exc) from exc
            trace = self._trace
            trace.bytes_out += len(data)
            if text == "\n" or text.endswith("\n\n"):
                trace.events_out += 1
                trace.mid_frame = False
            else:
                trace.mid_frame = True

        def _client_flush(self) -> None:
            try:
                self.wfile.flush()
            except OSError as exc:
                raise DownstreamWriteError(exc) from exc

        def _client_closed(self) -> bool:
            """Whether the client has already closed its end (EOF / reset).

            Peeks without consuming: the request was read in full before the
            request waited for the Pacer, so any byte still readable is a
            pipelined request, never part of this one.
            """

            import select
            import socket

            try:
                sock = self.connection
                readable, _, _ = select.select([sock], [], [], 0)
                if not readable:
                    return False
                return sock.recv(1, socket.MSG_PEEK) == b""
            except (BlockingIOError, InterruptedError):
                return False
            except (OSError, ValueError):
                return True

        def _note_downstream_gone(self, exc: BaseException, *, after_terminator: bool = False) -> None:
            """The client hung up.  Not a failure: no pacing penalty, no anomaly."""

            trace = self._trace
            self.close_connection = True
            trace.outcome = trace.outcome or "downstream_disconnect"
            if trace.disconnect_logged:
                return
            trace.disconnect_logged = True
            log(
                "stream.downstream_disconnect" if trace.sse_committed else "request.downstream_disconnect",
                **trace.progress(),
                error_class=type(getattr(exc, "original", exc)).__name__,
                error=str(exc),
                after_terminator=after_terminator,
            )

        def _write_wire_failure(self, wire: str, tag: str, message: str) -> None:
            """Write *this wire's* failure event, once, then let the caller close.

            Never a success terminal.  A relay cut mid-frame first gets a bare
            blank line so the failure cannot fuse with the half-written frame
            into one corrupt event.  A client that is already gone is logged
            once and otherwise ignored.
            """

            trace = self._trace
            if trace.failure_frame_written or trace.disconnect_logged:
                return
            trace.failure_frame_written = True
            event, payload = _wire_failure_frame(
                wire, tag, message,
                response_id=trace.response_id or f"resp_{trace.request_id[:24]}",
                model=trace.model,
                sequence_number=trace.sequence_number,
            )
            try:
                self._client_write(("\n" if trace.mid_frame else "") + _format_sse(event, payload), flush=True)
            except DownstreamWriteError as gone:
                self._note_downstream_gone(gone)

        def _upstream_failed(
            self,
            kind: str,
            exc: BaseException | None,
            *,
            translator: Any = None,
            wire: str = "",
            usage: dict[str, Any] | None = None,
            after_terminator: bool = False,
        ) -> None:
            """The upstream broke a committed stream: record it, tell the client.

            ``kind`` is ``stalled`` / ``truncated`` / ``no_terminator``.  The
            client gets its wire's own failure frame (never a success
            terminal); ``translator`` selects the translated path's frame,
            otherwise ``wire`` names the same-wire one.  ``usage`` is whatever
            the wire reported before it broke; it is logged, not counted:
            ``note_usage`` also clears the standing anomaly recorded here.
            """

            trace = self._trace
            tag, event_name, anomaly_kind = {
                "stalled": (STREAM_STALLED, "stream.stalled", "upstream_stream_stall"),
                "truncated": (STREAM_TRUNCATED, "stream.upstream_truncated", STREAM_TRUNCATED),
                "no_terminator": (STREAM_NO_TERMINATOR, "stream.no_terminator", "upstream_stream_stall"),
            }[kind]
            if exc is not None:
                detail = str(exc)
            elif translator is not None:
                detail = "upstream_stream_stall: upstream stream ended without completing"
            else:
                detail = "upstream stream ended without a terminal event"
            fields: dict[str, Any] = {
                **trace.progress(),
                "after_terminator": after_terminator,
                "error_class": type(exc).__name__ if exc is not None else "",
                "error": f"{type(exc).__name__}: {exc}" if exc is not None else detail,
                "detail": detail,
            }
            if kind == "stalled":
                fields["idle_s"] = round(getattr(exc, "idle_s", 0.0), 3)
            if usage:
                fields["partial_usage"] = usage
            if kind == "truncated":
                fields["cause"] = classify_stream_failure(exc) if exc is not None else ""
            log(event_name, **fields)
            gateway.pacer.note_failure()
            if after_terminator:
                # The client already holds a terminal event (success or an
                # explicit failure), so nothing more may be said: a second
                # terminal would contradict the first, and the request itself
                # is not lost.  Only close the frame the cut left open.
                trace.outcome = "upstream_truncated"
                self.close_connection = True
                if trace.mid_frame:
                    try:
                        self._client_write("\n", flush=True)
                    except DownstreamWriteError as gone:
                        self._note_downstream_gone(gone)
                return
            gateway.note_anomaly(
                anomaly_kind,
                elapsed_s=getattr(exc, "idle_s", 0.0) if kind == "stalled" else 0.0,
                detail=(
                    f"{tag}: {type(exc).__name__}: {detail}"
                    if kind == "truncated" and exc is not None
                    else detail
                ),
                status=getattr(exc, "status", None) or 502,
                recoverable=True,
            )
            trace.outcome = "upstream_truncated"
            self.close_connection = True
            if translator is not None:
                if kind == "truncated":
                    self._translated_failure(translator, f"upstream stream ended early: {exc}")
                else:
                    self._translated_failure(
                        translator, detail,
                        status=getattr(exc, "status", None) or 502,
                    )
            elif not trace.inband_failure:
                self._write_wire_failure(wire, tag, _STREAM_FAILURE_MESSAGES[tag])

        def _translated_failure(self, translator: Any, message: str, *, status: int | None = None) -> None:
            """The translator's own failure frame, written robustly."""

            trace = self._trace
            if trace.failure_frame_written or trace.disconnect_logged:
                return
            trace.failure_frame_written = True
            try:
                self._sse(*translator.failure(message, status=status))
            except DownstreamWriteError as gone:
                self._note_downstream_gone(gone)

        def _fail_after_commit(self, exc: BaseException, *, downstream: str) -> None:
            """An exception after a response head was written.

            A second status line on the same connection is a corrupt second
            response (an HTTP client sees it as a parse error), so nothing but
            the wire's own failure frame may follow.
            """

            trace = self._trace
            self.close_connection = True
            if isinstance(exc, _DOWNSTREAM_GONE):
                self._note_downstream_gone(exc)
                return
            trace.outcome = trace.outcome or "error"
            log(
                "stream.gateway_error" if trace.sse_committed else "request.gateway_error",
                **trace.progress(),
                error_class=type(exc).__name__,
                error=str(exc)[:400],
            )
            if trace.sse_committed and not trace.inband_failure:
                wire = downstream if downstream != "openai-completions" else "openai-chat-completions"
                self._write_wire_failure(
                    wire, "gateway_stream_error",
                    f"gateway_stream_error: {type(exc).__name__} while relaying the stream",
                )

        def _finish_trace(self, trace: _RequestTrace, failed: BaseException | None) -> None:
            outcome = trace.outcome
            if not outcome:
                if failed is not None:
                    outcome = "error"
                elif trace.status is None:
                    outcome = "error"
                elif trace.status >= 400:
                    outcome = "refused"
                else:
                    outcome = "completed"
            gateway.note_request_outcome(trace.task_id, outcome)
            log(
                "request.finished",
                request_id=trace.request_id,
                path=trace.path,
                logical_id=trace.logical_id or trace.request_id,
                outcome=outcome,
                elapsed_s=trace.elapsed(),
                status=trace.status,
            )

        # -- routes -------------------------------------------------------- #

        def do_GET(self) -> None:
            path = self._route(self.path)
            log("request.get", path=path)
            if path in {"/", "/health", "/healthz"}:
                self._write_json({
                    "status": "ok",
                    "upstream": gateway.upstream.describe(),
                    "pacing": gateway.pacer.snapshot(),
                })
                return
            if path in {"/models", "/v1/models"} or path.startswith("/v1/models/"):
                # Claude Code 2.1.90 probes the model catalog before its first
                # Messages request.  A missing catalog was surfaced by the
                # CLI as a misleading model_not_found error, so expose the
                # Gateway's resolved upstream model here.
                model_id = gateway.provenance().get("models") or [config.default_model]
                if isinstance(model_id, list):
                    models = [str(item) for item in model_id if item]
                else:
                    models = [str(model_id)]
                requested = path.rsplit("/", 1)[-1] if path.startswith("/v1/models/") else None
                if requested:
                    models = [requested]
                self._write_json({
                    "object": "list",
                    "data": [{"id": model, "object": "model", "owned_by": "inference-gateway"} for model in models],
                })
                return
            if path == "/v1/gateway/provenance":
                if not self._authorized():
                    self._write_json({"error": "unauthorized"}, status=401)
                    return
                task_id = (self.headers.get(TASK_ID_HEADER) or "").strip()
                if not task_id:
                    query = parse_qs(urlparse(self.path).query)
                    task_id = (query.get("task_id") or [""])[0].strip()
                self._write_json(gateway.provenance(task_id=task_id or None))
                return
            self.send_error(404)

        def do_POST(self) -> None:
            trace = self._trace = _RequestTrace(
                path=self._route(self.path),
                # Header (or the launcher's default) only: the body is not
                # read yet, and in-flight tracking must start before it is.
                task_id=(
                    (self.headers.get(TASK_ID_HEADER) or "").strip()
                    or str(config.default_task_id or "").strip()
                ),
            )
            trace.logical_id = (
                (self.headers.get("x-request-id") or self.headers.get("x-client-request-id") or "")
                .strip()[:128]
            )
            failed: BaseException | None = None
            try:
                self._do_post()
            except _DOWNSTREAM_GONE as exc:
                # The client went away while the gateway was writing (possibly
                # its refusal).  Its socket is gone: nothing more to write.
                failed = exc
                self._note_downstream_gone(exc)
            except BaseException as exc:
                failed = exc
                raise
            finally:
                # Every request ends with exactly one terminal event.
                self._finish_trace(trace, failed)

        def _do_post(self) -> None:
            path = self._route(self.path)
            log("request.post", path=path, request_id=self._trace.request_id)
            if not self._authorized():
                self._discard_request_body()
                self._write_json(
                    {"type": "error", "error": {"type": "authentication_error",
                                                "message": "gateway token missing or invalid"}},
                    status=401,
                )
                return
            # Open here and closed in the ``finally`` below, so the window
            # covers the whole time this thread spends on the request --
            # including a stream that stops producing bytes after its status
            # line, and including a request whose downstream client has already
            # been SIGKILLed by its harness's deadline (this thread stays
            # blocked on upstream and is exactly the evidence that harness
            # needs).
            inference = gateway.begin_inference(path, self._trace.task_id)
            try:
                if path in {"/v1/messages/count_tokens", "/messages/count_tokens"}:
                    payload = self._read_json()
                    self._write_json({"input_tokens": max(1, len(json.dumps(payload)) // 4)})
                    return
                if path in {"/v1/messages", "/messages"}:
                    self._handle(self._read_json(), downstream="anthropic")
                    return
                if path in {"/v1/responses/compact", "/responses/compact"}:
                    self._handle_compact(self._read_json())
                    return
                if path in {"/v1/responses", "/responses"}:
                    self._handle(self._read_json(), downstream="openai-responses")
                    return
                if path in {"/v1/chat/completions", "/chat/completions"}:
                    self._handle(self._read_json(), downstream="openai-completions")
                    return
            except Exception as exc:  # noqa: BLE001 - reported to the client
                if "chat/completions" in path:
                    downstream_guess = "openai-completions"
                elif "messages" in path:
                    downstream_guess = "anthropic"
                else:
                    downstream_guess = "openai-responses"
                self._fail_before_commit(exc, downstream=downstream_guess)
                return
            finally:
                gateway.end_inference(inference)
            self._discard_request_body()
            self._trace.head_sent = True
            self._trace.status = 404
            self.send_error(404)

        def _handle_compact(self, request: dict[str, Any]) -> None:
            """Relay the native Responses compaction protocol without translation."""

            if gateway.upstream.wire != "openai-responses":
                self._fail_before_commit(
                    UpstreamError(
                        "Responses compaction requires an OpenAI Responses upstream",
                        status=501,
                    ),
                    downstream="openai-responses",
                )
                return
            request_id = self._trace.request_id
            _record_signal("gateway", "client_request", observed=True)
            cache_key = _cache_key_from_request(request)
            # Same per-task correlation id `_handle` extracts -- see
            # `TASK_ID_HEADER` -- so a compaction request threads through to
            # `note_usage` and gets bucketed under the same task as every
            # other request this client sent.
            task_id = _task_id_from_request(
                request, self.headers, default_task_id=config.default_task_id
            )
            requested_model = str(request.get("model") or config.default_model)
            resolution = gateway.resolve_model(requested_model)
            gateway.note_model(resolution)
            payload = gateway.upstream.prepare_native(
                request, model=resolution.resolved
            )
            log(
                "compact.request.received",
                request_id=request_id,
                cache_key=cache_key,
                upstream=gateway.upstream.kind,
                requested_model=resolution.requested,
                resolved_model=resolution.resolved,
            )
            with gateway.pacer:
                try:
                    native_headers = {
                        name: value
                        for name, value in self.headers.items()
                        if name.lower() == "user-agent"
                    }
                    if gateway.upstream.kind == "openai":
                        compact_session_headers, _ = _upstream_session_headers(
                            self.headers,
                            cache_key=payload.get("prompt_cache_key") or cache_key,
                            explicit_cache_key=_has_explicit_cache_key(request),
                            task_id=task_id,
                        )
                        native_headers.update(compact_session_headers)
                    else:
                        native_headers.update(_client_session_headers(self.headers))
                    response = gateway.open_upstream(
                        payload,
                        compact=True,
                        native_headers=native_headers,
                        request_id=request_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    gateway.pacer.note_failure()
                    log(
                        "compact.upstream.error",
                        request_id=request_id,
                        cache_key=cache_key,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._fail_before_commit(exc, downstream="openai-responses")
                    return
                try:
                    status = response.status_code  # noted by open_upstream
                    body = response.read()
                    if status >= 400:
                        if status in {401, 403}:
                            gateway.upstream.on_auth_failure()
                        detail = body.decode("utf-8", errors="replace")[:2000]
                        self._fail_before_commit(
                            UpstreamError(
                                f"upstream returned {status}: {detail}",
                                status=status,
                                body=detail,
                            ),
                            downstream="openai-responses",
                        )
                        return
                    try:
                        compacted = json.loads(body)
                    except (TypeError, ValueError) as exc:
                        self._fail_before_commit(
                            UpstreamError(
                                f"compact upstream returned invalid JSON: {exc}",
                                status=502,
                            ),
                            downstream="openai-responses",
                        )
                        return
                    usage = compacted.get("usage") or {}
                    # Unlike `_handle`'s downstream branches, compaction never
                    # translates the reply to a different wire -- `compact`
                    # requires an ``openai-responses`` upstream (checked at
                    # the top of this method) and relays its response as-is,
                    # so ``usage`` is already Responses-shaped. Feed it
                    # through the same wire-aware translation every other
                    # completion branch uses to reach `note_usage`'s
                    # Anthropic-shaped counting keys (`_anthropic_usage_for_
                    # wire`, not the differently-keyed `_normalized_usage`
                    # below, which exists only for this log line's disjoint
                    # display buckets and drops straight into `note_usage`
                    # would silently lose the cache_read/cache_write counts).
                    # This was the missing call: every other completion path
                    # calls `note_usage` on every branch; this one logged
                    # `usage` but never accounted it, so a codex context
                    # compaction's tokens were invisible to the Gateway's
                    # usage/request_count tracking and to harness readers of
                    # `provenance()`/`usage.json`.
                    gateway.note_usage(
                        _anthropic_usage_for_wire(usage, "openai-responses"),
                        task_id=task_id,
                    )
                    self._write_json(compacted)
                    log(
                        "compact.request.completed",
                        request_id=request_id,
                        cache_key=cache_key,
                        task_id=task_id,
                        usage=_normalized_usage(
                            usage, wire="openai-responses"
                        ),
                    )
                finally:
                    response.close()

        # -- the ordering rule --------------------------------------------- #

        def _handle(self, request: dict[str, Any], *, downstream: str) -> None:
            request_id = self._trace.request_id
            # The anchor channel: it fires on every request the gateway is
            # asked to serve, which is what makes the two usage channels below
            # detectable when *they* never fire.  Its own zero says no client
            # ever reached this gateway -- every baseline silently answered
            # from somewhere else, which is how the claude-over-Codex path went
            # unaccounted for a year.
            _record_signal("gateway", "client_request", observed=True)
            cache_key = _cache_key_from_request(request)
            # The per-task correlation id, extracted once here (mirroring
            # ``cache_key`` above) and threaded down to whichever completion
            # path ends up calling ``note_usage`` -- see ``TASK_ID_HEADER``.
            # Never forwarded upstream: it is gateway-local bookkeeping, not
            # part of the translated request, so it needs no wire-specific
            # handling in ``canonical_to_responses``/``canonical_to_anthropic``
            # /``canonical_to_chat_completions`` even though it must be read
            # from whichever downstream shape (Anthropic, Responses, Chat
            # Completions) sent it.
            task_id = _task_id_from_request(
                request, self.headers, default_task_id=config.default_task_id
            )
            # Opt-in capture of exactly what a client sent, for the questions
            # the structured log cannot answer ("which field does this CLI put
            # its cache key in?").  Off unless the path is set, because it
            # writes whole prompts to disk.
            _debug_dump_path = _gateway_env("DEBUG_DUMP")
            if _debug_dump_path:
                try:
                    with open(_debug_dump_path, "a", encoding="utf-8") as _f:
                        _f.write(json.dumps({
                            "ts": time.time(),
                            "downstream": downstream,
                            "user_agent": self.headers.get("User-Agent"),
                            "request_keys": sorted(request.keys()),
                            "request": request,
                        }, default=str) + "\n")
                except Exception:
                    pass
            same_wire = _is_same_wire(downstream, gateway.upstream.wire)
            if same_wire:
                # Preserve native requests exactly. Codex remote-v2 compaction
                # uses Responses-only items such as ``compaction_trigger`` and
                # ``compaction``; converting them through the canonical
                # Anthropic-shaped form turns them into ordinary user messages.
                requested_model = str(request.get("model") or config.default_model)
                resolution = gateway.resolve_model(requested_model)
                gateway.note_model(resolution)
                client_max_tokens = _optional_int(
                    request.get("max_output_tokens")
                    if downstream == "openai-responses"
                    else request.get("max_tokens")
                )
                wants_stream = bool(request.get("stream"))
                payload = gateway.upstream.prepare_native_response(
                    request, model=resolution.resolved
                )
                # Do not re-add max_output_tokens after prepare_native().
                # Restricted native Responses upstreams reject it, and
                # OpenAIResponsesUpstream already strips it along
                # with the other unsupported parameters. The translated path
                # below applies the configured ceiling before encoding.
                if downstream == "anthropic":
                    payload, lifted_images = lift_tool_result_images(payload)
                    if lifted_images:
                        log(
                            "request.images_lifted",
                            request_id=request_id,
                            cache_key=cache_key,
                            count=lifted_images,
                        )
                if downstream == "anthropic" and client_max_tokens is None:
                    # Anthropic Messages requires a budget. Responses does not,
                    # so never invent a Responses output budget here.
                    payload["max_tokens"] = (
                        gateway.upstream.model_max_output_tokens(resolution.resolved)
                        or DEFAULT_MAX_TOKENS
                    )
                effective_max_tokens = payload.get(
                    "max_output_tokens"
                    if downstream == "openai-responses"
                    else "max_tokens"
                )
                gateway.log(
                    "cache.translation",
                    downstream=downstream,
                    upstream=gateway.upstream.kind,
                    cache_key=cache_key,
                    downstream_breakpoints=len(_cache_breakpoints(request)),
                    canonical_breakpoints=None,
                    upstream_cache_key=payload.get("prompt_cache_key"),
                    upstream_cache_mode=(
                        "native-content-blocks"
                        if downstream == "anthropic"
                        else "chat-completions-native"
                        if downstream == "openai-completions"
                        else "responses-prompt-cache-key"
                    ),
                    native_passthrough=True,
                )
            else:
                if downstream == "anthropic":
                    canonical = anthropic_request_to_canonical(request)
                elif downstream == "openai-completions":
                    canonical = completions_request_to_canonical(request)
                else:
                    # Resolved first: an envelope is only opened for the
                    # upstream model that minted it.
                    canonical = responses_request_to_canonical(
                        request,
                        reasoning_issuer=gateway.reasoning_issuer(
                            gateway.resolve_model(
                                str(request.get("model") or "") or config.default_model
                            ).resolved
                        ),
                    )

                resolution = gateway.resolve_model(
                    canonical["model"] or config.default_model
                )
                gateway.note_model(resolution)
                canonical["model"] = resolution.resolved
                client_max_tokens = _optional_int(canonical.get("max_tokens"))
                if client_max_tokens is None and config.max_output_tokens > 0:
                    # Keep translated baselines on one explicit output budget.
                    # Native Responses passthrough deliberately does not invent
                    # max_output_tokens, but translated clients otherwise get
                    # different library/model defaults.
                    canonical["max_tokens"] = config.max_output_tokens
                elif client_max_tokens is None and gateway.upstream.wire == "anthropic":
                    # Anthropic Messages requires a budget, so one has to be chosen
                    # here. Choose the model's own ceiling, not a constant.
                    canonical["max_tokens"] = (
                        gateway.upstream.model_max_output_tokens(resolution.resolved)
                        or DEFAULT_MAX_TOKENS
                    )
                if config.max_output_tokens > 0 and canonical.get("max_tokens"):
                    canonical["max_tokens"] = min(
                        int(canonical["max_tokens"]), config.max_output_tokens
                    )
                wants_stream = bool(canonical.get("stream"))
                canonical["stream"] = True  # always stream upstream; buffer if asked
                payload = gateway.upstream.prepare(canonical)
                effective_max_tokens = canonical.get("max_tokens")
                gateway.log(
                    "cache.translation",
                    downstream=downstream,
                    upstream=gateway.upstream.kind,
                    cache_key=canonical.get("cache_key"),
                    downstream_breakpoints=len(_cache_breakpoints(request)),
                    canonical_breakpoints=len(canonical.get("cache_breakpoints") or []),
                    upstream_cache_key=payload.get("prompt_cache_key"),
                    upstream_cache_mode=(
                        "native-content-blocks"
                        if gateway.upstream.wire == "anthropic"
                        else "responses-prompt-cache-key"
                    ),
                    native_passthrough=False,
                )
            trace = self._trace
            trace.model = resolution.resolved
            trace.logical_id = trace.logical_id or trace.payload_sha[:16] or request_id
            with attempts_lock:
                attempt = attempts_seen[trace.logical_id] = attempts_seen.get(trace.logical_id, 0) + 1
                attempts_seen.move_to_end(trace.logical_id)
                while len(attempts_seen) > 4096:
                    attempts_seen.popitem(last=False)
            trace.attempt = attempt
            # Session identity a Codex client stamped on its request.  Only the
            # OpenAI Responses upstream takes it; every other upstream keeps the
            # headers it has always built for itself.
            session_headers, synthesized_session_id = (
                _upstream_session_headers(
                    self.headers,
                    cache_key=payload.get("prompt_cache_key") or cache_key,
                    explicit_cache_key=_has_explicit_cache_key(request),
                    task_id=task_id,
                )
                if gateway.upstream.kind == "openai"
                else ({}, False)
            )
            # Claude Code talking to the Anthropic API through this gateway
            # sends what it would send to the API directly, including its
            # ``anthropic-beta`` header; a body field gated by one of those
            # betas is refused without it.
            if gateway.upstream.kind == "anthropic" and same_wire:
                session_headers = dict(session_headers)
                session_headers.update(_client_anthropic_beta_headers(self.headers))
            log(
                "request.received",
                request_id=request_id,
                payload_sha=trace.payload_sha,
                logical_id=trace.logical_id,
                attempt=attempt,
                # Names only: which session headers reached the upstream, never
                # their values.
                forwarded_client_headers=sorted(session_headers),
                # True when the client stamped no session id and the gateway
                # supplied the header itself -- see ``_upstream_session_headers``.
                synthesized_session_id=synthesized_session_id,
                # Names only, every header the client sent.  Answers "does this
                # CLI stamp a session identity under a name the forwarding
                # filter does not know?" without a packet capture.
                client_header_names=sorted({name.lower() for name in self.headers.keys()}),
                cache_key=cache_key,
                downstream=downstream,
                upstream=gateway.upstream.kind,
                requested_model=resolution.requested,
                resolved_model=resolution.resolved,
                substituted=resolution.substituted,
                stream=wants_stream,
                # What the CLI asked for, before anything the gateway does --
                # ``null`` means it sent none.  Recorded because "does every
                # CLI set an output budget?" was not answerable from anything
                # the gateway kept, and the answer turned out to be no.
                client_max_tokens=client_max_tokens,
                effective_max_tokens=effective_max_tokens,
                native_passthrough=same_wire,
                # Shape only, never prompt contents. This makes a future
                # ``code=1214`` diagnosable without enabling DEBUG_DUMP.
                input_nonempty=_payload_input_is_nonempty(payload),
                input_items=(
                    len(payload.get("input"))
                    if isinstance(payload.get("input"), list)
                    else None
                ),
            )

            gate_started = time.monotonic()
            with gateway.pacer:
                waited_s = time.monotonic() - gate_started
                if waited_s >= _QUEUE_DROP_MIN_WAIT_S and self._client_closed():
                    # The client gave up while this request sat in the gate.
                    # Spending an upstream call (and a quota request)
                    # on a reply nobody can read only adds load.
                    self._trace.outcome = "queued_dropped"
                    self.close_connection = True
                    log(
                        "request.queued_dropped",
                        request_id=request_id,
                        waited_s=round(waited_s, 3),
                        elapsed_s=self._trace.elapsed(),
                    )
                    return
                try:
                    response = gateway.open_upstream(
                        payload,
                        native_headers=session_headers or None,
                        request_id=request_id,
                    )
                except Exception as exc:  # connection-level: nothing written yet
                    gateway.pacer.note_failure()
                    log(
                        "upstream.error",
                        request_id=request_id,
                        cache_key=cache_key,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._fail_before_commit(exc, downstream=downstream)
                    return

                # --- the status is known here, and NOTHING has been written --- #
                status = response.status_code  # already noted by open_upstream
                if status >= 400:
                    raw_body = response.read()
                    body = raw_body.decode("utf-8", errors="replace")[:2000]
                    response.close()
                    if status in {401, 403}:
                        gateway.upstream.on_auth_failure()
                    log(
                        "upstream.refused",
                        request_id=request_id,
                        cache_key=cache_key,
                        status=status,
                        body=body[:400],
                    )
                    if INVALID_ENCRYPTED_CONTENT in body:
                        # The gateway returns this failure exactly once. Clear
                        # only its opaque reasoning cache so the harness can
                        # retry the same logical session from visible history.
                        # The gateway itself never issues the retry.
                        discarded = discard_stashed_reasoning(
                            canonical.get("messages")
                        )
                        log(
                            "upstream.invalid_encrypted_content",
                            request_id=request_id,
                            discarded_reasoning_anchors=discarded,
                        )
                        # The harness owns the bounded recovery: replay this
                        # same delivery in this same logical session after the
                        # opaque cache has been discarded. The gateway itself
                        # never issues the retry.
                        gateway.note_anomaly(
                            "invalid_encrypted_content",
                            elapsed_s=0.0,
                            detail=body[:500],
                            status=status,
                            recoverable=True,
                        )
                    transient = _transient_upstream_status(status, body)
                    if transient:
                        # The upstream declining to serve, before a byte was
                        # committed. Provisional: the client is about to retry
                        # and usually succeeds, and only a refusal that was
                        # never taken back invalidates the case.
                        gateway.note_anomaly(
                            TRANSIENT_UPSTREAM_FAILURE,
                            elapsed_s=0.0,
                            detail=f"{transient}: {body[:400]}",
                            status=status,
                            recoverable=True,
                        )
                    quota = _quota_refusal(status, raw_body.decode("utf-8", errors="replace"))
                    if quota is not None:
                        self._forward_quota_refusal(
                            raw_body,
                            quota,
                            downstream=downstream,
                            upstream_retry_after=response.headers.get("retry-after"),
                        )
                        return
                    # An upstream failure surfaces as a failure, with the status
                    # preserved so the harness can classify it.
                    self._fail_before_commit(
                        UpstreamError(f"upstream returned {status}: {body}", status=status, body=body),
                        downstream=downstream,
                    )
                    return

                try:
                    if wants_stream:
                        self._stream(
                            response,
                            downstream=downstream,
                            model=resolution.resolved,
                            request_id=request_id,
                            cache_key=cache_key,
                            task_id=task_id,
                        )
                    elif same_wire and "json" in str(
                        response.headers.get("content-type") or ""
                    ).lower():
                        # A native request keeps the client's stream=false,
                        # so the upstream answers with a JSON body rather than
                        # the SSE stream _buffered parses.
                        self._relay_json(
                            response,
                            wire=gateway.upstream.wire,
                            request_id=request_id,
                            cache_key=cache_key,
                            task_id=task_id,
                        )
                    else:
                        self._buffered(
                            response,
                            downstream=downstream,
                            model=resolution.resolved,
                            request_id=request_id,
                            cache_key=cache_key,
                            task_id=task_id,
                        )
                finally:
                    response.close()

        def _forward_quota_refusal(
            self,
            raw_body: bytes,
            quota: dict[str, Any],
            *,
            downstream: str,
            upstream_retry_after: str | None,
        ) -> None:
            """Forward the quota refusal in the client protocol."""

            data = raw_body
            if downstream == "anthropic":
                try:
                    parsed = json.loads(raw_body)
                except (TypeError, ValueError):
                    parsed = None
                if isinstance(parsed, dict):
                    err = parsed.get("error")
                    if not isinstance(err, dict):
                        err = {"message": str(err) if err is not None else quota["signal"]}
                        parsed["error"] = err
                    err.setdefault("type", _anthropic_error_type(429))
                    parsed.setdefault("type", "error")
                    data = json.dumps(
                        parsed, ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8")
            retry_after = (
                str(upstream_retry_after).strip()
                if _parse_retry_after(upstream_retry_after) is not None
                else None
            )
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if retry_after is not None:
                self.send_header("Retry-After", retry_after)
            self.end_headers()
            self.wfile.write(data)

        def _fail_before_commit(self, exc: BaseException, *, downstream: str) -> None:
            if self._trace.head_sent:
                # Despite the name: a head is already on the wire, so writing
                # an error response would put a second status line on the
                # same connection.  Only the wire's own failure frame may follow.
                self._fail_after_commit(exc, downstream=downstream)
                return
            self._trace.outcome = self._trace.outcome or _failure_outcome(exc)
            status = getattr(exc, "status", None)
            if not (isinstance(status, int) and 400 <= status <= 599):
                status = 500
            message = f"{type(exc).__name__}: {exc}"
            if downstream == "anthropic":
                self._write_json(
                    {"type": "error", "error": {"type": _anthropic_error_type(status), "message": message}},
                    status=status,
                )
            else:
                self._write_json(
                    {"error": {"type": "upstream_error", "code": getattr(exc, "code", str(status)), "message": message}},
                    status=status,
                )

        # -- streaming ----------------------------------------------------- #

        def _stream(
            self,
            response,
            *,
            downstream: str,
            model: str,
            request_id: str,
            cache_key: str,
            task_id: str = "",
        ) -> None:
            stream_response = response
            watchdog: _StreamStallResponse | None = None
            if gateway.config.stream_stall_timeout > 0:
                watchdog = _StreamStallResponse(
                    response,
                    wire=gateway.upstream.wire,
                    idle_timeout=gateway.config.stream_stall_timeout,
                )
                stream_response = watchdog
            try:
                same_wire = _is_same_wire(downstream, gateway.upstream.wire)
                if same_wire:
                    self._relay(
                        stream_response,
                        wire=gateway.upstream.wire,
                        request_id=request_id,
                        cache_key=cache_key,
                        task_id=task_id,
                    )
                    return
                if downstream == "openai-responses":
                    if gateway.upstream.wire == "openai-chat-completions":
                        translator = ChatCompletionsToResponsesTranslator(
                            model, reasoning_issuer=gateway.reasoning_issuer(model)
                        )
                    else:
                        translator = AnthropicToResponsesTranslator(model)
                elif downstream == "openai-completions":
                    if gateway.upstream.wire == "anthropic":
                        translator = AnthropicToCompletionsTranslator(model)
                    elif gateway.upstream.wire == "openai-chat-completions":
                        translator = ChatCompletionsToCompletionsTranslator(model)
                    else:
                        translator = ResponsesToCompletionsTranslator(model)
                elif gateway.upstream.wire == "openai-chat-completions":
                    translator = ChatCompletionsToAnthropicTranslator(model)
                else:
                    translator = ResponsesToAnthropicTranslator(model)
                self._translate(
                    stream_response,
                    translator,
                    downstream=downstream,
                    request_id=request_id,
                    cache_key=cache_key,
                    task_id=task_id,
                )
            finally:
                if watchdog is not None:
                    watchdog.close()

        def _relay(
            self, response, *, wire: str, request_id: str, cache_key: str, task_id: str = ""
        ) -> None:
            """Byte-level relay for a matching wire.

            Keeps the three backends that already work on an identical path:
            the gateway adds auth and model mapping and otherwise gets out of
            the way.  Still status-checked before the first byte.
            """
            self._begin_sse()
            self._trace.stream_path = "same_wire"
            saw_terminator = False
            completed = False
            usage: dict[str, Any] = {}
            current_event = ""
            terminal_frame = False
            chat = wire == "openai-chat-completions"
            try:
                for line in response.iter_lines():
                    terminal_event = False
                    if chat:
                        # Chat Completions has no terminal event, only the
                        # ``[DONE]`` sentinel, and its chunks carry no type.
                        if line.strip() == "data: [DONE]":
                            saw_terminator = completed = True
                            terminal_event = True
                    # The relay must stay byte-exact, so this only observes the
                    # lines it is already scanning for terminators.  A parse
                    # failure is swallowed: a missed usage record is a
                    # reporting gap, an exception here would break an
                    # otherwise healthy turn.
                    if line.startswith("event:"):
                        current_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        try:
                            data = json.loads(line.split(":", 1)[1].strip())
                        except (ValueError, TypeError):
                            data = {}
                        event_name = str(data.get("type") or current_event)
                        if chat and not event_name:
                            if isinstance(data.get("error"), dict):
                                event_name = "error"
                            elif isinstance(data.get("usage"), dict) and data["usage"]:
                                usage = data["usage"]
                        if event_name in {"error", "response.failed"}:
                            # Observed, not intercepted: this relay is
                            # byte-exact by contract and the client owns its own
                            # retry. But the same in-band refusal that killed an
                            # openclaw trial reaches codex and hermes down this
                            # path, where it was previously not even logged, so
                            # it is recorded on the same terms for all of them.
                            response_data = data.get("response") or {}
                            failure = json.dumps(
                                data.get("error")
                                or (
                                    response_data.get("error")
                                    if isinstance(response_data, dict)
                                    else None
                                )
                                or data,
                                ensure_ascii=False,
                            )
                            log(
                                "stream.upstream_error",
                                request_id=request_id,
                                detail=failure[:400],
                            )
                            transient = _transient_upstream_signal(data)
                            if transient:
                                gateway.note_anomaly(
                                    TRANSIENT_UPSTREAM_FAILURE,
                                    elapsed_s=0.0,
                                    detail=f"{transient}: {failure[:400]}",
                                    recoverable=True,
                                )
                        self._trace.observe(event_name, data)
                        if event_name == "response.completed":
                            completed = True
                            saw_terminator = terminal_event = True
                            response_data = data.get("response") or {}
                            if isinstance(response_data.get("usage"), dict):
                                usage = response_data["usage"]
                        elif event_name == "message_start":
                            candidate = (data.get("message") or {}).get("usage") or {}
                            if isinstance(candidate, dict):
                                usage.update(candidate)
                        elif event_name == "message_delta":
                            candidate = data.get("usage") or {}
                            if isinstance(candidate, dict):
                                usage.update(candidate)
                        elif event_name in {
                            "message_stop", "response.failed", "response.incomplete",
                            # An in-band ``error`` event ends the stream on every
                            # wire; left out, the relay went on to record a second
                            # anomaly (``no_terminator``) and write a second
                            # failure frame after the upstream's own.
                            "error",
                        }:
                            saw_terminator = terminal_event = True
                            if event_name == "message_stop":
                                completed = True
                    self._client_write(line + "\n")
                    if not line:
                        self._client_flush()
                        if terminal_frame:
                            break
                    if terminal_event:
                        # The blank line which follows this data line closes
                        # the SSE frame. Stop at that frame rather than
                        # waiting for a provider/proxy that keeps its HTTP
                        # connection open after an explicit terminal event.
                        terminal_frame = True
            except StreamStallError as exc:
                self._upstream_failed(
                    "stalled", exc, wire=wire, after_terminator=saw_terminator,
                    usage=_normalized_usage(usage, wire=wire) if usage else None,
                )
                return
            except _DOWNSTREAM_GONE as exc:
                # The client hung up (a write to it failed).  Not the
                # upstream's fault and not a failure of this request: no pacer
                # penalty, no anomaly.  ``_handle`` closes the upstream
                # response in its ``finally``.
                self._note_downstream_gone(exc, after_terminator=saw_terminator)
                return
            except Exception as exc:  # noqa: BLE001
                # Mid-stream upstream break AFTER the 200 was committed.  There
                # is no honest success terminator to send, so the client gets
                # this wire's own failure frame instead: a bare close read as a
                # finished turn to hermes, which accepts partial output.
                self._upstream_failed(
                    "truncated", exc, wire=wire, after_terminator=saw_terminator,
                    usage=_normalized_usage(usage, wire=wire) if usage else None,
                )
                return
            _record_signal(
                "gateway", "upstream_stream_terminator", observed=saw_terminator
            )
            if not saw_terminator:
                self._upstream_failed("no_terminator", None, wire=wire)
                # ``_upstream_failed`` may have written the failure frame; the
                # close below is what ends the stream.
                return
            elif not completed:
                log(
                    "stream.incomplete",
                    request_id=request_id,
                    note="upstream sent a failure terminal event",
                )
                gateway.pacer.note_failure()
                self._trace.outcome = "upstream_error"
            elif completed:
                # What the wire carried, recorded before it is handed on. The
                # same-wire relay is the *only* usage channel codex, hermes and
                # openclaw have -- they never touch a translator -- so this is
                # where a usage record goes missing for three of five baselines
                # at once.
                _record_signal(
                    "gateway", "upstream_usage_record", observed=bool(usage)
                )
                # Normalize usage before accounting so cached input is counted once.
                gateway.note_usage(_anthropic_usage_for_wire(usage, wire), task_id=task_id)
                log(
                    "request.completed",
                    request_id=request_id,
                    cache_key=cache_key,
                    task_id=task_id,
                    usage=_normalized_usage(usage, wire=wire),
                )
            self._trace.outcome = self._trace.outcome or "completed"
            self._client_flush()

        def _relay_json(
            self, response, *, wire: str, request_id: str, cache_key: str, task_id: str = ""
        ) -> None:
            """Relay a same-wire non-streaming reply byte for byte."""

            raw = response.read()
            try:
                body = json.loads(raw)
            except ValueError:
                body = {}
            usage = body.get("usage") if isinstance(body, dict) else None
            usage = usage if isinstance(usage, dict) else {}
            # A complete body is the terminator, as on the buffered paths.
            _record_signal("gateway", "upstream_stream_terminator", observed=True)
            _record_signal("gateway", "upstream_usage_record", observed=bool(usage))
            gateway.note_usage(_anthropic_usage_for_wire(usage, wire), task_id=task_id)
            self._trace.head_sent = True
            self._trace.status = 200
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            log(
                "request.completed",
                request_id=request_id,
                cache_key=cache_key,
                task_id=task_id,
                usage=_normalized_usage(usage, wire=wire),
            )

        def _translate(
            self, response, translator, *, downstream: str, request_id: str, cache_key: str,
            task_id: str = "",
        ) -> None:
            self._begin_sse()
            self._trace.stream_path = "translated"
            for event, payload in translator.start():
                self._sse(event, payload)
            try:
                for event, data in parse_sse_lines(response.iter_lines(), include_done=True):
                    self._trace.last_event = event or self._trace.last_event
                    if event == "ping" or (
                        isinstance(data, dict) and str(data.get("type") or "") == "ping"
                    ):
                        # Forward Anthropic keepalives as a real SSE frame so
                        # Responses clients (Hermes 60s "no SSE events") see
                        # activity.  Do not invent text/tool deltas.
                        self._sse("ping", {"type": "ping"})
                        continue
                    if event in {"error", "response.failed"}:
                        # Upstream reported an in-band error mid-stream.  Pass
                        # the failure through; do not complete the response.
                        response_data = data.get("response") or {}
                        detail = json.dumps(
                            data.get("error")
                            or (
                                response_data.get("error")
                                if isinstance(response_data, dict)
                                else None
                            )
                            or data,
                            ensure_ascii=False,
                        )
                        log("stream.upstream_error", request_id=request_id, detail=detail[:400])
                        gateway.pacer.note_failure()
                        self._trace.outcome = "upstream_error"
                        transient = _transient_upstream_signal(data)
                        if transient:
                            # Record in-stream failures even after HTTP 200 has been sent.
                            gateway.note_anomaly(
                                TRANSIENT_UPSTREAM_FAILURE,
                                elapsed_s=0.0,
                                detail=f"{transient}: {detail[:400]}",
                                recoverable=True,
                            )
                        self._translated_failure(translator, f"upstream error: {detail}")
                        self.close_connection = True
                        return
                    for out_event, out_payload in translator.handle(event, data):
                        self._sse(out_event, out_payload)
                    if translator.completed:
                        # The translator has emitted the real terminal frame.
                        # Do not wait for an upstream/proxy that leaves the
                        # HTTP connection open after that frame.
                        self.wfile.flush()
                        break
            except StreamStallError as exc:
                self._upstream_failed(
                    "stalled", exc, translator=translator,
                    usage=getattr(translator, "usage", None) or None,
                )
                return
            except _DOWNSTREAM_GONE as exc:
                # The client hung up: not a failure of the upstream or of this
                # request (no pacer penalty, no anomaly).
                self._note_downstream_gone(exc, after_terminator=translator.completed)
                return
            except Exception as exc:  # noqa: BLE001
                self._upstream_failed(
                    "truncated", exc, translator=translator,
                    usage=getattr(translator, "usage", None) or None,
                )
                return
            _record_signal(
                "gateway", "upstream_stream_terminator", observed=translator.completed
            )
            if not translator.completed:
                # Upstream stopped without a terminal event.  Say so; do not
                # invent one.
                self._upstream_failed("no_terminator", None, translator=translator)
                return
            _record_signal(
                "gateway",
                "upstream_usage_record",
                observed=bool(getattr(translator, "usage", None)),
            )
            gateway.note_usage(getattr(translator, "usage", None), task_id=task_id)
            log(
                "request.completed",
                request_id=request_id,
                cache_key=cache_key,
                task_id=task_id,
                usage=_normalized_usage(
                    getattr(translator, "usage", None) or {}, wire=downstream
                ),
            )
            if getattr(translator, "sends_done_marker", False):
                self._client_write("data: [DONE]\n\n")
            self._trace.outcome = self._trace.outcome or "completed"
            self._client_flush()

        def _buffered(
            self,
            response,
            *,
            downstream: str,
            model: str,
            request_id: str,
            cache_key: str,
            task_id: str = "",
        ) -> None:
            """Non-streaming: collect upstream, then answer in one JSON body."""
            if gateway.upstream.wire == "anthropic":
                collector = ResponsesToAnthropicTranslator(model)  # unused for shape
                text_parts: list[str] = []
                tool_uses: list[dict[str, Any]] = []
                usage: dict[str, int] = {}
                stop_reason = "end_turn"
                completed = False
                current_tool: dict[str, Any] | None = None
                json_parts: list[str] = []
                for event, data in parse_sse_lines(response.iter_lines(), include_done=True):
                    if event == "message_start":
                        usage = _anthropic_usage((data.get("message") or {}).get("usage") or {})
                    elif event == "content_block_start":
                        block = data.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            current_tool = {
                                "id": block.get("id"),
                                "name": str(block.get("name") or ""),
                            }
                            json_parts = []
                    elif event == "content_block_delta":
                        delta = data.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text_parts.append(str(delta.get("text") or ""))
                        elif delta.get("type") == "input_json_delta":
                            json_parts.append(str(delta.get("partial_json") or ""))
                    elif event == "content_block_stop" and current_tool is not None:
                        tool_uses.append({**current_tool, "input": _json_object("".join(json_parts))})
                        current_tool = None
                    elif event == "message_delta":
                        d = data.get("delta") or {}
                        if d.get("stop_reason"):
                            stop_reason = str(d["stop_reason"])
                        usage["output_tokens"] = int((data.get("usage") or {}).get("output_tokens") or 0)
                    elif event == "message_stop":
                        completed = True
                del collector
                if not completed:
                    self._fail_before_commit(
                        UpstreamError("upstream stream ended without completing", status=502),
                        downstream=downstream,
                    )
                    return
                content: list[dict[str, Any]] = []
                if text_parts:
                    content.append({"type": "text", "text": "".join(text_parts)})
                for tool in tool_uses:
                    content.append({
                        "type": "tool_use",
                        "id": _anthropic_tool_id(str(tool.get("id") or "")),
                        "name": str(tool.get("name") or "tool"),
                        "input": tool.get("input") or {},
                    })
                body = {
                    "id": f"msg_{uuid.uuid4().hex}", "type": "message", "role": "assistant",
                    "model": model, "content": content, "stop_reason": stop_reason,
                    "stop_sequence": None, "usage": usage,
                }
                self._write_buffered_body(
                    body, content=content, usage=usage,
                    downstream=downstream, model=model, task_id=task_id,
                )
                log(
                    "request.completed",
                    request_id=request_id,
                    cache_key=cache_key,
                    task_id=task_id,
                    usage=_normalized_usage(usage, wire="anthropic"),
                )
                return
            # Responses or Chat Completions upstream, buffered: collect then convert.
            translator = (
                ChatCompletionsToAnthropicTranslator(model)
                if gateway.upstream.wire == "openai-chat-completions"
                else ResponsesToAnthropicTranslator(model)
            )
            events: list[tuple[str, dict[str, Any]]] = []
            for event, data in parse_sse_lines(response.iter_lines(), include_done=True):
                events.extend(translator.handle(event, data))
            if not translator.completed:
                self._fail_before_commit(
                    UpstreamError("upstream stream ended without completing", status=502),
                    downstream=downstream,
                )
                return
            # Replay translated text and tool_use content blocks, not just
            # text: this used to read only text_delta events, so any tool call
            # the model made was silently dropped from a non-streaming
            # response.  Limited to the block shapes _write_buffered_body's
            # downstream serializers below already understand (they assume
            # any non-text block has "id"/"name"/"input"); a server-side block
            # like server_tool_use/web_search_tool_result would not fit that
            # shape, so -- as before this fix -- it is left out here rather
            # than fed into a serializer that cannot represent it.
            content: list[dict[str, Any]] = []
            open_blocks: dict[int, dict[str, Any]] = {}
            text_parts: dict[int, list[str]] = {}
            json_parts: dict[int, list[str]] = {}
            thinking_parts: dict[int, list[str]] = {}
            # Thinking here is a Chat Completions upstream's plaintext
            # reasoning; each writer below carries it the way its wire can.
            kept = {"text", "tool_use", "thinking"}
            for name, data in events:
                if name == "content_block_start":
                    idx = data.get("index")
                    block = dict(data.get("content_block") or {})
                    if block.get("type") not in kept:
                        continue
                    open_blocks[idx] = block
                    if block.get("type") == "text":
                        text_parts[idx] = []
                    elif block.get("type") == "thinking":
                        thinking_parts[idx] = []
                    else:
                        json_parts[idx] = []
                elif name == "content_block_delta":
                    idx = data.get("index")
                    delta = data.get("delta") or {}
                    if idx in text_parts and delta.get("type") == "text_delta":
                        text_parts[idx].append(str(delta.get("text") or ""))
                    elif idx in thinking_parts and delta.get("type") == "thinking_delta":
                        thinking_parts[idx].append(str(delta.get("thinking") or ""))
                    elif idx in json_parts and delta.get("type") == "input_json_delta":
                        json_parts[idx].append(str(delta.get("partial_json") or ""))
                elif name == "content_block_stop":
                    idx = data.get("index")
                    block = open_blocks.pop(idx, None)
                    if block is None:
                        continue
                    if idx in text_parts:
                        block["text"] = "".join(text_parts.pop(idx))
                    elif idx in thinking_parts:
                        block["thinking"] = "".join(thinking_parts.pop(idx))
                        block.setdefault("signature", "")
                        if not block["thinking"]:
                            continue
                    elif idx in json_parts:
                        block["input"] = _json_object("".join(json_parts.pop(idx)))
                    content.append(block)
            # Both buffered branches answer in the *downstream's* shape.  This
            # one used to write an Anthropic body unconditionally, so a
            # Responses client talking to a Responses upstream got a body it
            # cannot parse.  Real codex streams, which takes the same-wire relay
            # path, so nothing hit it -- but it was a live trap for any
            # non-streaming Responses caller.
            self._write_buffered_body(
                {
                    "id": translator.message_id, "type": "message", "role": "assistant",
                    "model": model, "content": content,
                    "stop_reason": translator.stop_reason,
                    "stop_sequence": None,
                    "usage": _anthropic_usage(translator.usage),
                },
                content=content,
                usage=_anthropic_usage(translator.usage),
                downstream=downstream,
                model=model,
                task_id=task_id,
            )
            log(
                "request.completed",
                request_id=request_id,
                cache_key=cache_key,
                task_id=task_id,
                usage=_normalized_usage(
                    _anthropic_usage(translator.usage), wire="anthropic"
                ),
            )

        def _write_buffered_body(
            self,
            body: dict[str, Any],
            *,
            content: list[dict[str, Any]],
            usage: dict[str, int],
            downstream: str,
            model: str,
            task_id: str = "",
        ) -> None:
            """Write one buffered answer in whichever shape the client speaks."""
            # Non-streaming responses never went through _translate()'s
            # gateway.note_usage() call (that only fires on the streaming
            # path -- see _translate above) even though every buffered
            # response upstream is *itself* SSE and fully parsed into this
            # same input_tokens/output_tokens/cache_* shape before reaching
            # here. Confirmed live: a real non-streaming request (Hermes cron
            # firing with "stream": false) was correctly routed and served
            # but never counted in usage.json's request_count, silently
            # undercounting any trial where a client sends stream=false.
            #
            # A buffered answer only exists because the upstream SSE stream ran
            # to completion -- both callers bail out before here otherwise -- so
            # the terminator is a fact at this point, not a guess.
            _record_signal("gateway", "upstream_stream_terminator", observed=True)
            _record_signal("gateway", "upstream_usage_record", observed=bool(usage))
            gateway.note_usage(usage, task_id=task_id)

            if downstream == "anthropic":
                self._write_json(body)
                return
            if downstream == "openai-completions":
                message: dict[str, Any] = {"role": "assistant", "content": None}
                tool_calls: list[dict[str, Any]] = []
                text_parts: list[str] = []
                reasoning_parts: list[str] = []
                for block in content:
                    if block["type"] == "text":
                        text_parts.append(block["text"])
                    elif block["type"] == "thinking":
                        reasoning_parts.append(block["thinking"])
                    else:
                        tool_calls.append({
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                            },
                        })
                if text_parts:
                    message["content"] = "".join(text_parts)
                if reasoning_parts:
                    message["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls:
                    message["tool_calls"] = tool_calls
                finish_reason = (
                    "tool_calls" if tool_calls
                    else _completions_finish_reason(str(body.get("stop_reason") or "end_turn"))
                )
                self._write_json({
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": _completions_usage(usage),
                })
                return
            issuer = gateway.reasoning_issuer(model)
            translator = AnthropicToResponsesTranslator(model, reasoning_issuer=issuer)
            translator.usage = _responses_usage(usage)
            for block in content:
                if block["type"] == "thinking":
                    if issuer:
                        translator._finish_reasoning({
                            "item": {"type": "reasoning", "id": f"rs_{uuid.uuid4().hex[:24]}", "summary": []},
                            "output_index": len(translator.output_items),
                            "text": [block["thinking"]],
                        })
                elif block["type"] == "text":
                    translator.output_items.append({
                        "type": "message", "id": f"msg_{uuid.uuid4().hex[:16]}",
                        "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": block["text"], "annotations": []}],
                    })
                else:
                    translator.output_items.append({
                        "type": "function_call", "id": f"fc_{uuid.uuid4().hex[:16]}",
                        "call_id": _responses_call_id(block["id"]),
                        "name": str(block.get("name") or "tool"),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        "status": "completed",
                    })
            self._write_json(translator._response_object("completed"))

    return GatewayHandler


# --------------------------------------------------------------------------- #
# Descriptor  (how callers find a running gateway)
# --------------------------------------------------------------------------- #


def write_descriptor(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def read_descriptor(path: Path | None = None) -> dict[str, Any] | None:
    target = Path(path or GATEWAY_DESCRIPTOR)
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def serve(config: GatewayConfig) -> None:
    if config.auth_token:
        set_reasoning_envelope_secret(config.auth_token)
    gateway = Gateway(config)
    server = ThreadingHTTPServer((config.host, config.port), _handler_class(gateway))
    server.daemon_threads = True
    bound_host = str(server.server_address[0])
    port = int(server.server_address[1])
    descriptor_path = config.descriptor or GATEWAY_DESCRIPTOR
    # What this process bound, and nothing more.
    #
    # There used to be a "container_url" here, guessed as
    # host.docker.internal (Docker Desktop's host bridge) unless /.dockerenv
    # existed.  That is a Docker Desktop convention: on a Linux host the
    # address a bridged container actually reaches is the docker0 gateway,
    # 172.17.0.1, so the field was simply wrong there.  Nothing had broken
    # only because every main path computes the address itself and ignored it.
    #
    # Making the guess platform-aware would not have fixed the root cause,
    # which is that the Gateway does not know who will connect to it.  Whether
    # the client is a bridged container, a --net=host container, a sibling
    # process on this machine or something on another host -- and by which
    # route -- is the launcher's knowledge, not the server's.  So this records
    # the bind, and the launcher publishes a container-reachable URL: the
    # vendor-onboarding run scripts resolve it from inside the container that
    # has to reach it.
    descriptor = {
        # The bind that was *requested*; launchers match a descriptor against
        # the bind they asked for, so this stays as configured.
        "host": config.host,
        # The bind the socket actually got, which is what "where am I" means.
        "bound_host": bound_host,
        "port": port,
        "host_url": f"http://127.0.0.1:{port}",
        "pid": os.getpid(),
        "token": config.auth_token,
        "upstream": gateway.upstream.describe(),
        "default_model": config.default_model,
        "first_token_timeout": config.first_token_timeout,
        "first_token_retries": config.first_token_retries,
        "transient_retries": config.transient_retries,
        "stream_stall_timeout": config.stream_stall_timeout,
        "started_at": gateway.started_at,
    }
    write_descriptor(descriptor_path, descriptor)
    gateway.log(
        "started",
        host=config.host,
        port=port,
        upstream=gateway.upstream.kind,
        wire=gateway.upstream.wire,
        first_token_timeout=config.first_token_timeout,
        first_token_retries=config.first_token_retries,
        transient_retries=config.transient_retries,
        stream_stall_timeout=config.stream_stall_timeout,
        **_effective_upstream_proxy(config, gateway.upstream),
        descriptor=str(descriptor_path),
        authenticated=bool(config.auth_token),
    )
    try:
        server.serve_forever()
    finally:
        try:
            Path(descriptor_path).unlink(missing_ok=True)
        except OSError:
            pass


def _proxy_host_port(url: str) -> str | None:
    """``host:port`` of a proxy URL; never the credentials."""

    try:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        if not parsed.hostname:
            return None
        return f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
    except ValueError:
        return None


def _effective_upstream_proxy(config: GatewayConfig, upstream: Any) -> dict[str, Any]:
    """Which proxy this gateway's upstream requests will actually use.

    An explicit ``upstream_proxy`` wins (httpx ignores env proxies then);
    otherwise httpx honours ``HTTP(S)_PROXY``/``ALL_PROXY`` minus ``NO_PROXY``.
    Only ``host:port`` is reported so proxy misrouting is visible in logs
    without leaking credentials.
    """

    if config.upstream_proxy:
        return {
            "upstream_proxy": _proxy_host_port(config.upstream_proxy),
            "upstream_proxy_source": "config",
        }
    try:
        target = urlparse(upstream.base_url())
        scheme, host = target.scheme or "https", target.hostname or ""
        if host and _env_proxy_bypass(host):
            return {"upstream_proxy": None, "upstream_proxy_source": "env_no_proxy"}
        proxies = _env_proxies()
        chosen = proxies.get(scheme) or proxies.get("all")
        if chosen:
            return {
                "upstream_proxy": _proxy_host_port(chosen),
                "upstream_proxy_source": "env",
            }
    except Exception:  # noqa: BLE001 - diagnostic only
        return {"upstream_proxy": None, "upstream_proxy_source": "unknown"}
    return {"upstream_proxy": None, "upstream_proxy_source": "none"}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One inference gateway for every agent backend")
    parser.add_argument("--host", default=_gateway_env("HOST") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(_gateway_env("PORT") or "0"))
    parser.add_argument(
        "--model-config",
        default=_gateway_env("MODEL_CONFIG") or "",
        help=(
            "provider config file (config/provider.yml); with --model, the "
            "upstream, base URL, wire, API key variable and provider model id "
            "are taken from that model's entry"
        ),
    )
    parser.add_argument(
        "--model",
        default=_gateway_env("CONFIG_MODEL") or "",
        help="model entry to serve from --model-config (implies --pin-model)",
    )
    parser.add_argument(
        "--upstream",
        default=_gateway_env("UPSTREAM") or None,
        choices=list(UPSTREAM_KINDS),
        help=(
            "which API serves inference: anthropic (Anthropic Messages API), "
            "openai (OpenAI Responses API), configured (any base URL + key, "
            "see --upstream-wire) (env: VENDOR_GATEWAY_UPSTREAM)"
        ),
    )
    parser.add_argument(
        "--upstream-base-url",
        default=_gateway_env("UPSTREAM_BASE_URL") or "",
        help=(
            f"upstream base URL; defaults to {ANTHROPIC_DEFAULT_BASE_URL} for "
            f"anthropic and {OPENAI_DEFAULT_BASE_URL} for openai, required for "
            "configured"
        ),
    )
    parser.add_argument(
        "--upstream-api-key",
        default=_gateway_env("UPSTREAM_API_KEY") or "",
        help="the upstream provider's API key (env: VENDOR_GATEWAY_UPSTREAM_API_KEY)",
    )
    parser.add_argument(
        "--upstream-wire", default=_gateway_env("UPSTREAM_WIRE") or "",
        choices=["", "anthropic", "openai-chat-completions", "openai-responses"],
        help="protocol spoken upstream (configured upstream only)",
    )
    parser.add_argument("--default-model", default=_gateway_env("MODEL") or "gpt-5.6-terra")
    parser.add_argument(
        "--default-task-id",
        default=_gateway_env("TASK_ID") or "",
        help=(
            "fallback task-correlation id for requests that carry neither "
            f"{TASK_ID_HEADER} nor metadata.{TASK_ID_METADATA_FIELD}"
        ),
    )
    parser.add_argument("--auth-token", default=_gateway_env("TOKEN") or "")
    parser.add_argument(
        "--upstream-proxy",
        default=_gateway_env("UPSTREAM_PROXY") or "",
        help=(
            "Optional forward proxy URL (e.g. http://host:port) for the "
            "upstream request only, for hosts that cannot reach the provider "
            "directly. Unset by default; most upstreams need no proxy."
        ),
    )
    parser.add_argument("--timeout", type=float, default=float(_gateway_env("TIMEOUT") or "300"))
    parser.add_argument(
        "--first-token-timeout",
        type=float,
        default=float(
            _gateway_env("FIRST_TOKEN_TIMEOUT") or str(DEFAULT_FIRST_TOKEN_TIMEOUT)
        ),
        help=(
            "seconds to wait for the first meaningful SSE output before a "
            "retry (0 = disabled)"
        ),
    )
    parser.add_argument(
        "--first-token-retries",
        type=int,
        default=int(
            _gateway_env("FIRST_TOKEN_RETRIES") or str(DEFAULT_FIRST_TOKEN_RETRIES)
        ),
        help="retries after a streaming request has no first output",
    )
    parser.add_argument(
        "--transient-retries",
        type=int,
        default=int(
            _gateway_env("TRANSIENT_RETRIES") or str(DEFAULT_TRANSIENT_RETRIES)
        ),
        help=(
            "retries for pre-output rate-limit/overload refusals, including "
            "in-band Responses response.failed events"
        ),
    )
    parser.add_argument(
        "--stream-stall-timeout",
        type=float,
        default=float(
            _gateway_env("STREAM_STALL_TIMEOUT")
            or str(DEFAULT_STREAM_STALL_TIMEOUT)
        ),
        help=(
            "abort a stream after this many seconds without model output "
            "after its first output (0 = disabled)"
        ),
    )
    # 5, one slot per baseline in a matrix run, keeps each baseline from queuing
    # behind another baseline's request while retaining one slot per baseline.
    # A smaller gate made clients queue behind the semaphore while their own
    # deadlines ran down (Hermes surfaced that as APITimeoutError).
    # The pacer still backs every backend off together when a 429 does arrive --
    # that is what it is for -- and across 2202 requests none has.
    parser.add_argument("--max-concurrency", type=int, default=int(_gateway_env("CONCURRENCY") or "5"))
    parser.add_argument(
        "--max-output-tokens", type=int,
        default=int(_gateway_env("MAX_OUTPUT_TOKENS") or "0"),
        help="clamp the output-token budget clients may request (0 = no clamp)",
    )
    parser.add_argument(
        "--pin-model", action="store_true",
        default=_gateway_env("PIN_MODEL") in {"1", "true", "yes", "on"},
        help="serve --default-model for every request, whatever a client asks for",
    )
    parser.add_argument("--min-interval", type=float, default=float(_gateway_env("MIN_INTERVAL") or "0"))
    parser.add_argument(
        "--max-backoff",
        type=float,
        default=float(_gateway_env("MAX_BACKOFF") or str(DEFAULT_MAX_BACKOFF)),
        help="cap, in seconds, on the gateway-wide pause after a 429/5xx",
    )
    parser.add_argument("--descriptor", default=_gateway_env("DESCRIPTOR") or "")
    parser.add_argument("--trace", action="store_true")
    return parser.parse_args(argv)


def _generate_auth_token(nbytes: int = 24) -> str:
    """A URL-safe token that no argument parser will mistake for a flag.

    token_urlsafe's alphabet contains "-", so about one token in 64 starts with
    one. Callers that pass the token as its own argv word -- the vendor matrix
    builds `--claude-api-key <token>` -- then hit
    `error: argument --claude-api-key: expected one argument`, because argparse
    reads a leading "-" as the start of the next option. Seen live: a claude run
    lost to the token "-Bqw45QVL2Rh3QAyV0kf-XK4E2NTGndd" while its three sibling
    backends, whose tokens began with alphanumerics, completed normally.

    Redrawing rather than trimming or substituting keeps every token the full
    length and the full alphabet after the first character.
    """

    while True:
        token = secrets.token_urlsafe(nbytes)
        if token and not token.startswith("-"):
            return token


def _apply_model_config(args: argparse.Namespace) -> None:
    """Fill the upstream settings from a ``config/provider.yml`` model entry."""

    try:
        from eval_framework.provider_config import ProviderConfigError, resolve_model as resolve_route
    except ImportError as exc:  # pragma: no cover - packaging error
        sys.exit(f"inference_gateway: --model needs the eval_framework package: {exc}")
    try:
        route = resolve_route(args.model, args.model_config or None)
        api_key = route.api_key()
    except ProviderConfigError as exc:
        sys.exit(f"inference_gateway: {exc}")
    args.upstream = route.gateway_upstream
    args.upstream_base_url = route.base_url or ""
    args.upstream_wire = route.wire or ""
    args.upstream_api_key = api_key
    args.default_model = route.model_name
    args.pin_model = True


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.model:
        _apply_model_config(args)
    if not args.upstream:
        sys.exit(
            "inference_gateway: choose an upstream with --model (from "
            "config/provider.yml) or --upstream"
        )
    token = args.auth_token or _generate_auth_token()
    config = GatewayConfig(
        host=args.host,
        port=args.port,
        upstream=args.upstream,
        upstream_base_url=args.upstream_base_url,
        upstream_api_key=args.upstream_api_key,
        upstream_wire=args.upstream_wire,
        default_model=args.default_model,
        default_task_id=args.default_task_id,
        auth_token=token,
        timeout=args.timeout,
        first_token_timeout=args.first_token_timeout,
        first_token_retries=args.first_token_retries,
        transient_retries=args.transient_retries,
        stream_stall_timeout=args.stream_stall_timeout,
        max_concurrency=args.max_concurrency,
        max_output_tokens=args.max_output_tokens,
        pin_model=bool(args.pin_model),
        min_interval_s=args.min_interval,
        max_backoff_s=args.max_backoff,
        upstream_proxy=args.upstream_proxy,
        trace=bool(args.trace),
        descriptor=Path(args.descriptor) if args.descriptor else None,
    )
    # Fail before binding a port: a missing key or base URL is a startup
    # error, not something the first request should discover.
    try:
        build_upstream(config, log=lambda *_a, **_k: None)
    except ValueError as exc:
        sys.exit(f"inference_gateway: {exc}")
    try:
        serve(config)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
