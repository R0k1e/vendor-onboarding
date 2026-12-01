"""Regression tests for cache identity, protocol translation and upstreams.

Cache keys must survive translation from any downstream wire to Responses.
"""

from __future__ import annotations

import json

import pytest

from eval_framework.backends.inference_gateway import (
    CACHE_KEY_DEFAULT,
    AnthropicAPIUpstream,
    ConfiguredUpstream,
    GatewayConfig,
    OpenAIResponsesUpstream,
    _parse_args,
    _quota_refusal,
    build_upstream,
    StreamStallError,
    _anthropic_usage_from_responses,
    _bounded_prompt_cache_key,
    _normalized_usage,
    _responses_usage,
    _sse_is_keepalive,
    _sse_line_probe,
    _StreamStallResponse,
    parse_sse_lines,
    anthropic_request_to_canonical,
    canonical_to_anthropic,
    canonical_to_responses,
    completions_request_to_canonical,
    responses_request_to_canonical,
)


def test_gateway_usage_normalizes_both_protocols_to_disjoint_buckets():
    """Equivalent usage on both wires normalizes to the same disjoint buckets."""

    responses = _normalized_usage(
        {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 900},
            "output_tokens": 25,
        },
        wire="openai-responses",
    )
    assert responses == {
        "input_tokens": 100,
        "cached_input_tokens": 900,
        "cache_write_tokens": 0,
        "output_tokens": 25,
    }

    anthropic = _normalized_usage(
        {
            "input_tokens": 100,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 850,
            "output_tokens": 25,
        },
        wire="anthropic",
    ) 
    assert anthropic == {
        "input_tokens": 100,
        "cached_input_tokens": 850,
        "cache_write_tokens": 50,
        "output_tokens": 25,
    }

    # The property that makes the convention worth having: a total is the sum
    # of the buckets, on either wire, with no per-wire correction.
    assert sum(responses.values()) == sum(anthropic.values()) == 1025


def test_a_cache_read_can_never_exceed_the_input_it_came_from():
    """Clamp inconsistent cache reads to keep all usage buckets nonnegative."""

    absurd = _normalized_usage(
        {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 9999},
            "output_tokens": 1,
        },
        wire="openai-responses",
    )
    assert all(value >= 0 for value in absurd.values()), absurd
    assert absurd["input_tokens"] == 0
    assert absurd["cached_input_tokens"] == 10


def test_responses_usage_becomes_disjoint_anthropic_components():
    usage = _anthropic_usage_from_responses(
        {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 900},
            "output_tokens": 25,
        }
    )

    assert usage == {
        "input_tokens": 100,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 900,
        "output_tokens": 25,
    }
    assert usage["input_tokens"] + usage["cache_read_input_tokens"] == 1000


def test_responses_cached_usage_is_clamped_to_total_input():
    usage = _anthropic_usage_from_responses(
        {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 12},
            "output_tokens": 1,
        }
    )

    assert usage["input_tokens"] == 0
    assert usage["cache_read_input_tokens"] == 10


def test_responses_usage_accepts_legacy_prompt_details_and_cache_writes():
    usage = {
        "input_tokens": 1000,
        "prompt_tokens_details": {
            "cached_tokens": 900,
            "cache_write_tokens": 50,
        },
        "output_tokens": 25,
    }

    normalized = _normalized_usage(usage, wire="openai-responses")
    assert normalized == {
        "input_tokens": 50,
        "cached_input_tokens": 900,
        "cache_write_tokens": 50,
        "output_tokens": 25,
    }

    anthropic = _anthropic_usage_from_responses(usage)
    assert anthropic == {
        "input_tokens": 50,
        "cache_creation_input_tokens": 50,
        "cache_read_input_tokens": 900,
        "output_tokens": 25,
    }


def test_responses_native_details_take_precedence_over_legacy_details():
    normalized = _normalized_usage(
        {
            "input_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 90},
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 1,
        },
        wire="openai-responses",
    )

    assert normalized["input_tokens"] == 100
    assert normalized["cached_input_tokens"] == 0


def test_translated_usage_keeps_cache_reads_and_writes_inside_responses_total():
    responses = _responses_usage(
        {
            "input_tokens": 50,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 50,
            "output_tokens": 25,
        }
    )

    assert responses == {
        "input_tokens": 1000,
        "input_tokens_details": {
            "cached_tokens": 900,
            "cache_write_tokens": 50,
        },
        "output_tokens": 25,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 1025,
    }


def _anthropic_request() -> dict:
    return {
        "model": "claude-sonnet-5",
        "system": [{
            "type": "text",
            "text": "stable instructions",
            "cache_control": {"type": "ephemeral"},
        }],
        "messages": [{
            "role": "user",
            "content": [{
                "type": "text",
                "text": "hello",
                "cache_control": {"type": "ephemeral"},
            }],
        }],
        "metadata": {"cache_key": "run-123"},
        "stream": True,
    }


def test_anthropic_cache_key_and_breakpoints_survive_canonicalization():
    canonical = anthropic_request_to_canonical(_anthropic_request())

    assert canonical["cache_key"] == "run-123"
    assert len(canonical["cache_breakpoints"]) == 2


def test_anthropic_native_encoder_keeps_content_markers_and_cache_identity():
    canonical = anthropic_request_to_canonical(_anthropic_request())
    payload = canonical_to_anthropic(canonical)

    assert payload["messages"][0]["content"][0]["cache_control"] == {
        "type": "ephemeral"
    }
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["metadata"]["cache_key"] == "run-123"
    assert payload["metadata"]["user_id"] == "run-123"


def test_translated_responses_request_keeps_cache_key_without_fake_marker():
    canonical = anthropic_request_to_canonical(_anthropic_request())
    payload = canonical_to_responses(canonical)

    assert payload["prompt_cache_key"] == "run-123"
    assert not any("cache_control" in item for item in payload["input"] if isinstance(item, dict))


# --------------------------------------------------------------------------- #
# Every downstream wire reaches a Responses upstream with a key
# --------------------------------------------------------------------------- #


def _responses_upstream() -> ConfiguredUpstream:
    """A plain Responses upstream, so the assertion is about the encoder.

    ``OpenAIResponsesUpstream`` is covered separately below; it strips
    parameters on every request, which would obscure what is being tested
    here.
    """

    return ConfiguredUpstream("https://example.invalid/v1", "key", wire="openai-responses")


def test_anthropic_metadata_user_id_reaches_a_responses_upstream():
    # Claude Code's spelling: the identity rides in metadata.user_id, which is
    # the only cache-identity envelope the Anthropic Messages API has.
    request = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"user_id": "session-abc"},
        "max_tokens": 64,
    }
    canonical = anthropic_request_to_canonical(request)
    payload = _responses_upstream().prepare(canonical)

    assert payload["prompt_cache_key"] == "session-abc"


def test_completions_request_reaches_a_responses_upstream_with_a_key():
    # A Chat Completions client crosses two translations to reach a Responses
    # upstream and used to arrive with no identity at all.
    request = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "hi"}],
        "prompt_cache_key": "session-def",
    }
    canonical = completions_request_to_canonical(request)
    payload = _responses_upstream().prepare(canonical)

    assert payload["prompt_cache_key"] == "session-def"


def test_completions_request_without_a_key_still_gets_the_fallback():
    canonical = completions_request_to_canonical(
        {"model": "gpt-5.4", "messages": [{"role": "user", "content": "hi"}]}
    )
    payload = _responses_upstream().prepare(canonical)

    assert payload["prompt_cache_key"] == CACHE_KEY_DEFAULT


def test_responses_request_keeps_its_own_key_through_the_canonical_form():
    # Responses -> Responses normally takes the native relay, but an Anthropic
    # upstream (or any path that canonicalises) must not drop the key either.
    canonical = responses_request_to_canonical(
        {"model": "gpt-5.4", "input": [], "prompt_cache_key": "session-ghi"}
    )
    payload = _responses_upstream().prepare(canonical)

    assert payload["prompt_cache_key"] == "session-ghi"
    # ... and it survives the other direction too, in Anthropic's envelope.
    assert canonical_to_anthropic(canonical)["metadata"]["user_id"] == "session-ghi"


def test_a_request_with_no_key_at_all_gets_the_fallback_not_nothing():
    # "No key" is the case that silently halved the cache rate: a Responses
    # upstream given none falls back to a provider default that varies between
    # requests, so consecutive turns of one conversation miss each other.
    for canonical in (
        anthropic_request_to_canonical({"messages": []}),
        completions_request_to_canonical({"messages": []}),
        responses_request_to_canonical({"input": []}),
    ):
        assert canonical["cache_key"] == CACHE_KEY_DEFAULT
        assert canonical["cache_key_explicit"] is False
        assert canonical_to_responses(canonical)["prompt_cache_key"] == CACHE_KEY_DEFAULT


def test_an_over_long_key_is_bounded_rather_than_refused():
    # Responses endpoints reject a prompt_cache_key longer than 64 characters,
    # and a refused request loses the cache for the whole conversation rather
    # than for the overflowing part.
    long_key = "s" * 200
    canonical = anthropic_request_to_canonical(
        {"messages": [], "metadata": {"user_id": long_key}}
    )
    payload = canonical_to_responses(canonical)

    assert payload["prompt_cache_key"] == _bounded_prompt_cache_key(long_key)
    assert len(payload["prompt_cache_key"]) == 64


def test_a_short_key_is_left_exactly_as_the_client_sent_it():
    assert _bounded_prompt_cache_key("run-123") == "run-123"


# --------------------------------------------------------------------------- #
# The OpenAI Responses API upstream
# --------------------------------------------------------------------------- #


def _openai_upstream() -> OpenAIResponsesUpstream:
    return OpenAIResponsesUpstream("sk-test", base_url="https://example.invalid/v1")


def test_openai_native_input_normalizes_chat_tool_exchange():
    upstream = _openai_upstream()
    payload = upstream.prepare_native(
        {
            "input": [
                {"role": "system", "content": "stable instructions"},
                {"role": "user", "content": "run the tool"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": "terminal",
                                "arguments": {"command": "true"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "content": "ok",
                },
            ]
        },
        model="gpt-5.4",
    )

    assert payload["instructions"] == "stable instructions"
    assert payload["input"] == [
        {"role": "user", "content": "run the tool"},
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "terminal",
            "arguments": '{"command":"true"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": "ok",
        },
    ]


def test_missing_cache_key_has_stable_compatibility_fallback():
    canonical = anthropic_request_to_canonical({"messages": []})
    assert canonical["cache_key"] == CACHE_KEY_DEFAULT
    assert canonical_to_responses(canonical)["prompt_cache_key"] == CACHE_KEY_DEFAULT


def test_native_responses_path_also_adds_cache_key():
    upstream = _openai_upstream()
    payload = upstream.prepare_native({"model": "gpt-5.4", "input": []}, model="gpt-5.4")
    assert payload["prompt_cache_key"] == CACHE_KEY_DEFAULT


def test_configured_native_responses_create_adds_cache_key():
    payload = _responses_upstream().prepare_native_response(
        {"model": "glm-5.3-flash", "input": []}, model="glm-5.3-flash"
    )
    assert payload["prompt_cache_key"] == CACHE_KEY_DEFAULT


def test_configured_native_responses_create_keeps_clients_own_key():
    payload = _responses_upstream().prepare_native_response(
        {
            "model": "glm-5.3-flash",
            "input": [],
            "prompt_cache_key": "openclaw-session",
        },
        model="glm-5.3-flash",
    )
    assert payload["prompt_cache_key"] == "openclaw-session"


def test_configured_native_chat_completions_does_not_add_responses_key():
    upstream = ConfiguredUpstream(
        "https://example.invalid/v1", "key", wire="openai-chat-completions"
    )
    payload = upstream.prepare_native_response(
        {"model": "glm-5.3-flash", "messages": []}, model="glm-5.3-flash"
    )
    assert "prompt_cache_key" not in payload


def test_native_responses_path_keeps_the_clients_own_key():
    upstream = _openai_upstream()
    payload = upstream.prepare_native(
        {"model": "gpt-5.4", "input": [], "prompt_cache_key": "session-jkl"},
        model="gpt-5.4",
    )
    assert payload["prompt_cache_key"] == "session-jkl"


def test_openai_native_responses_moves_system_items_to_instructions():
    upstream = _openai_upstream()
    payload = upstream.prepare_native(
        {
            "model": "gpt-5.4",
            "input": [
                {"role": "system", "content": "stable policy"},
                {"role": "user", "content": "hello"},
                {"type": "function_call", "call_id": "call_1", "name": "x", "arguments": "{}"},
            ],
        },
        model="gpt-5.4",
    )
    assert payload["instructions"] == "stable policy"
    assert payload["input"] == [
        {"role": "user", "content": "hello"},
        {"type": "function_call", "call_id": "call_1", "name": "x", "arguments": "{}"},
    ]
    assert payload["prompt_cache_key"] == CACHE_KEY_DEFAULT


def test_openai_native_responses_strips_unsupported_parameters():
    upstream = _openai_upstream()
    payload = upstream.prepare_native(
        {
            "model": "gpt-5.4",
            "input": [{"role": "user", "content": "hello"}],
            "max_output_tokens": 4096,
            "temperature": 0.2,
            "top_p": 0.9,
            "prompt_cache_options": {"mode": "explicit"},
        },
        model="gpt-5.4",
    )
    assert "max_output_tokens" not in payload
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert "prompt_cache_options" not in payload


def test_openai_native_responses_strips_nested_cache_breakpoints():
    upstream = _openai_upstream()
    payload = upstream.prepare_native(
        {
            "model": "gpt-5.4",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "hello",
                            "prompt_cache_breakpoint": True,
                        }
                    ],
                }
            ],
        },
        model="gpt-5.4",
    )
    assert payload["input"][0]["content"][0] == {"type": "input_text", "text": "hello"}


def test_openai_compact_endpoint_is_adjacent_to_responses():
    upstream = OpenAIResponsesUpstream("sk-test")

    assert upstream.endpoint() == "https://api.openai.com/v1/responses"
    assert upstream.compact_endpoint() == "https://api.openai.com/v1/responses/compact"


def test_openai_upstream_sends_bearer_key_only():
    headers = _openai_upstream().headers()

    assert headers["Authorization"] == "Bearer sk-test"
    assert "x-api-key" not in headers
    lowered = {name.lower() for name in headers}
    assert not lowered & {"origin", "referer", "chatgpt-account-id"}


def test_openai_native_create_forces_store_false_and_asks_for_reasoning(monkeypatch):
    monkeypatch.delenv("VENDOR_GATEWAY_ENCRYPTED_REASONING", raising=False)
    payload = _openai_upstream().prepare_native_response(
        {
            "model": "gpt-5.4",
            "input": [
                {"role": "system", "content": "policy"},
                {"role": "user", "content": "hi"},
            ],
            "temperature": 0.3,
        },
        model="gpt-5.4",
    )

    assert payload["store"] is False
    assert payload["include"] == ["reasoning.encrypted_content"]
    assert payload["instructions"] == "policy"
    assert payload["input"] == [{"role": "user", "content": "hi"}]
    assert "temperature" not in payload


# --------------------------------------------------------------------------- #
# The Anthropic Messages API upstream
# --------------------------------------------------------------------------- #


def _anthropic_upstream() -> AnthropicAPIUpstream:
    return AnthropicAPIUpstream("sk-ant-test", base_url="https://example.invalid")


def test_anthropic_upstream_sends_api_key_and_no_bearer():
    upstream = _anthropic_upstream()
    headers = upstream.headers()

    assert upstream.endpoint() == "https://example.invalid/v1/messages"
    assert AnthropicAPIUpstream("k").endpoint() == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-ant-test"
    assert headers["anthropic-version"] == "2023-06-01"
    lowered = {name.lower() for name in headers}
    assert "authorization" not in lowered
    assert "anthropic-beta" not in lowered
    assert "x-app" not in lowered


def test_anthropic_upstream_strips_unsupported_params_on_both_paths():
    request = {
        "model": "claude-opus-5",
        "system": "You are Hermes Agent.",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
        "temperature": 0.5,
        "context_management": {"edits": []},
        "tools": [{"name": "terminal", "input_schema": {"type": "object"}}],
    }
    native = _anthropic_upstream().prepare_native(request, model="claude-opus-5")
    translated = _anthropic_upstream().prepare(anthropic_request_to_canonical(request))

    for payload in (native, translated):
        assert "temperature" not in payload
        assert "context_management" not in payload
        # No identity preamble and no tool renaming: the request is the client's.
        assert payload["tools"][0]["name"] == "terminal"
    assert native["system"] == "You are Hermes Agent."
    assert native["messages"] == request["messages"]


# --------------------------------------------------------------------------- #
# Upstream selection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["anthropic", "openai", "configured"])
def test_build_upstream_requires_an_api_key(kind):
    config = GatewayConfig(upstream=kind, upstream_base_url="https://example.invalid/v1")
    with pytest.raises(ValueError, match="API key"):
        build_upstream(config, log=lambda *a, **k: None)


def test_build_upstream_requires_an_upstream():
    with pytest.raises(ValueError, match="no upstream selected"):
        build_upstream(GatewayConfig(upstream_api_key="k"), log=lambda *a, **k: None)


def test_build_upstream_selects_api_key_upstreams():
    log = lambda *a, **k: None  # noqa: E731
    anthropic = build_upstream(
        GatewayConfig(upstream="anthropic", upstream_api_key="k"), log=log
    )
    openai = build_upstream(GatewayConfig(upstream="openai", upstream_api_key="k"), log=log)

    assert isinstance(anthropic, AnthropicAPIUpstream)
    assert anthropic.base_url() == "https://api.anthropic.com"
    assert isinstance(openai, OpenAIResponsesUpstream)
    assert openai.base_url() == "https://api.openai.com/v1"


def test_argparse_rejects_unknown_upstream_kind(monkeypatch, capsys):
    monkeypatch.delenv("VENDOR_GATEWAY_UPSTREAM", raising=False)
    with pytest.raises(SystemExit):
        _parse_args(["--upstream", "unknown-provider"])
    assert "invalid choice" in capsys.readouterr().err


def test_main_requires_an_upstream_or_model(monkeypatch):
    from eval_framework.backends.inference_gateway import main

    monkeypatch.delenv("VENDOR_GATEWAY_UPSTREAM", raising=False)
    monkeypatch.delenv("VENDOR_GATEWAY_CONFIG_MODEL", raising=False)
    assert _parse_args([]).upstream is None
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert "--model" in str(excinfo.value)
    monkeypatch.setenv("VENDOR_GATEWAY_UPSTREAM", "openai")
    assert _parse_args([]).upstream == "openai"


def test_model_config_fills_the_upstream_from_provider_yml(tmp_path, monkeypatch):
    from eval_framework.backends.inference_gateway import _apply_model_config

    config = tmp_path / "provider.yml"
    config.write_text(
        "models:\n"
        "  glm-5.3-flash:\n"
        "    upstream: openai-compatible\n"
        "    base_url: https://open.bigmodel.cn/api/paas/v4\n"
        "    model_name: glm-provider-id\n"
        "    api_key_env: TEST_GLM_KEY\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_GLM_KEY", "k")
    args = _parse_args(["--model-config", str(config), "--model", "glm-5.3-flash"])
    _apply_model_config(args)
    assert args.upstream == "configured"
    assert args.upstream_wire == "openai-chat-completions"
    assert args.upstream_base_url == "https://open.bigmodel.cn/api/paas/v4"
    assert args.upstream_api_key == "k"
    assert args.default_model == "glm-provider-id"
    assert args.pin_model is True
    upstream = build_upstream(
        GatewayConfig(
            upstream=args.upstream,
            upstream_base_url=args.upstream_base_url,
            upstream_api_key=args.upstream_api_key,
            upstream_wire=args.upstream_wire,
        ),
        log=lambda *_a, **_k: None,
    )
    assert upstream.endpoint() == "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    monkeypatch.delenv("TEST_GLM_KEY")
    with pytest.raises(SystemExit) as excinfo:
        _apply_model_config(args)
    assert "TEST_GLM_KEY" in str(excinfo.value)


def test_translated_request_to_anthropic_gets_cache_breakpoints():
    from eval_framework.backends.inference_gateway import canonical_to_anthropic

    payload = canonical_to_anthropic(
        {
            "model": "claude-opus-5",
            "system": "You coordinate vendor onboarding.",
            "messages": [
                {"role": "user", "content": "Business day 1."},
                {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
                {"role": "user", "content": "Business day 2."},
            ],
        }
    )
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][0]["content"] == "Business day 1."


def test_request_with_its_own_cache_breakpoints_is_left_alone():
    from eval_framework.backends.inference_gateway import canonical_to_anthropic

    system = [{"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}]
    messages = [{"role": "user", "content": "Business day 1."}]
    payload = canonical_to_anthropic(
        {"model": "claude-opus-5", "system": system, "messages": messages}
    )
    assert payload["system"] == system
    assert payload["messages"] == messages


def test_cache_breakpoint_skips_a_trailing_thinking_block():
    from eval_framework.backends.inference_gateway import canonical_to_anthropic

    payload = canonical_to_anthropic(
        {
            "model": "claude-opus-5",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Done."},
                        {"type": "thinking", "thinking": "t", "signature": "s"},
                    ],
                }
            ],
        }
    )
    content = payload["messages"][-1]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in content[1]


def test_anthropic_ping_is_keepalive_not_model_output():
    ping_event = "event: ping"
    ping_data = 'data: {"type": "ping"}'
    comment = ": ping"
    thinking = (
        'data: {"type":"content_block_start","content_block":{"type":"thinking"}}'
    )
    assert _sse_is_keepalive(ping_event) is True
    assert _sse_is_keepalive(ping_data) is True
    assert _sse_is_keepalive(comment) is True
    assert _sse_is_keepalive(ping_data, current_event="ping") is True
    assert _sse_is_keepalive(thinking) is False
    assert _sse_line_probe(ping_data, wire="anthropic", current_event="ping")[0] is False
    assert _sse_line_probe(thinking, wire="anthropic")[0] is True


def test_parse_sse_lines_yields_official_and_comment_pings():
    frames = list(
        parse_sse_lines(
            [
                "event: ping",
                'data: {"type": "ping"}',
                "",
                ": ping",
                "event: content_block_delta",
                'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}}',
                "",
            ]
        )
    )
    assert frames[0] == ("ping", {"type": "ping"})
    assert frames[1] == ("ping", {"type": "ping"})
    assert frames[2][0] == "content_block_delta"


def test_stream_stall_treats_anthropic_ping_as_liveness():
    import time

    thinking = [
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
        "",
    ]
    ping = ["event: ping", 'data: {"type":"ping"}', ""]

    class _Pinging:
        def iter_lines(self):
            for line in thinking:
                yield line
            for _ in range(4):
                time.sleep(0.08)
                for line in ping:
                    yield line

        def close(self) -> None:
            pass

    watchdog = _StreamStallResponse(_Pinging(), wire="anthropic", idle_timeout=0.2)
    lines = list(watchdog.iter_lines())
    assert any(line.startswith("event: ping") for line in lines)


def test_stream_stall_still_fires_on_silence_after_first_output():
    import time

    class _Hang:
        def iter_lines(self):
            yield "event: content_block_start"
            yield 'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}'
            yield ""
            time.sleep(0.25)

        def close(self) -> None:
            pass

    watchdog = _StreamStallResponse(_Hang(), wire="anthropic", idle_timeout=0.12)
    try:
        list(watchdog.iter_lines())
    except StreamStallError:
        return
    raise AssertionError("expected StreamStallError on silent stream")


def test_edge_forbidden_is_replayed_and_a_permission_error_is_not():
    from eval_framework.backends.inference_gateway import _retryable_upstream_signal

    edge = '{"error": {"type": "forbidden", "message": "Request not allowed"}}'
    denied = '{"type": "error", "error": {"type": "permission_error", "message": "no"}}'
    assert _retryable_upstream_signal(403, edge, payload={}) == "forbidden_request_not_allowed"
    assert _retryable_upstream_signal(403, denied, payload={}) is None


def test_edge_forbidden_retries_do_not_share_the_transport_budget():
    from eval_framework.backends.inference_gateway import (
        FORBIDDEN_REQUEST_REPLAYS,
        _edge_forbidden_client_body,
        _precommit_refusal_action,
    )

    # TLS retries have already spent the shared transient budget.
    assert (
        _precommit_refusal_action(
            signal="forbidden_request_not_allowed",
            transient_attempt=5,
            transient_retries=5,
            forbidden_attempt=0,
        )
        == "forbidden"
    )
    assert (
        _precommit_refusal_action(
            signal="forbidden_request_not_allowed",
            transient_attempt=5,
            transient_retries=5,
            forbidden_attempt=FORBIDDEN_REQUEST_REPLAYS,
        )
        == "rewrite"
    )
    assert (
        _precommit_refusal_action(
            signal="status 503",
            transient_attempt=5,
            transient_retries=5,
            forbidden_attempt=0,
        )
        == "return"
    )
    body = _edge_forbidden_client_body()
    assert "Request not allowed" not in body
    assert "forbidden" not in body
    assert "api_error" in body


# --------------------------------------------------------------------------- #
# Official-API compatibility of the API-key upstreams
# --------------------------------------------------------------------------- #


def _codex_item(text: str) -> dict:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
        "internal_chat_message_metadata_passthrough": {"turn": 1},
    }


def test_openai_native_create_drops_codex_private_item_fields():
    """Codex stamps a ChatGPT-backend-only field on its input items; the
    public Responses API does not define it.  It is client bookkeeping, so the
    item reaches the upstream otherwise unchanged."""

    payload = _openai_upstream().prepare_native_response(
        {"model": "gpt-5.4", "input": [_codex_item("hello")], "store": False},
        model="gpt-5.4",
    )

    assert payload["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        }
    ]


def test_openai_native_compact_drops_codex_private_item_fields():
    payload = _openai_upstream().prepare_native(
        {"model": "gpt-5.4", "input": [_codex_item("summarise")]},
        model="gpt-5.4",
    )

    assert all(
        "internal_chat_message_metadata_passthrough" not in item
        for item in payload["input"]
    )
    assert payload["input"][0]["content"][0]["text"] == "summarise"


def test_configured_upstream_still_drops_codex_private_item_fields():
    upstream = ConfiguredUpstream(
        "https://example.invalid/v1", "sk-test", wire="openai-responses"
    )
    payload = upstream.prepare_native(
        {"model": "m", "input": [_codex_item("hi")]}, model="m"
    )

    assert "internal_chat_message_metadata_passthrough" not in payload["input"][0]


def test_insufficient_quota_is_terminal():
    body = json.dumps({"error": {"code": "insufficient_quota"}})
    assert _quota_refusal(429, body) == {"signal": "insufficient_quota"}


@pytest.mark.parametrize("code", ["1113", 1308, "1309", "1310"])
def test_glm_quota_codes_are_terminal_quota_refusals(code):
    body = json.dumps({"error": {"code": code, "message": "quota"}})

    quota = _quota_refusal(429, body)

    assert quota is not None
    assert quota["signal"] == f"glm_{code}"


@pytest.mark.parametrize("code", ["1302", "1305"])
def test_glm_rate_limit_and_overload_stay_retryable(code):
    body = json.dumps({"error": {"code": code, "message": "busy 1113"}})

    assert _quota_refusal(429, body) is None
