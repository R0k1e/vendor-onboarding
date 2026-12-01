# Inference gateway

Every harness reaches its model through one local process,
`eval_framework/backends/inference_gateway.py`. Each CLI keeps speaking the
protocol it was built for; the gateway translates to whichever API serves the
configured model, using that provider's official API key.

```
  harness (what it speaks)                    upstream (one API key)
  claude    ── Anthropic Messages ─┐        ┌─→ anthropic          Anthropic Messages API
  openclaw  ── OpenAI Responses ───┤        │
  hermes    ── OpenAI Responses ───┼─ gateway ─→ openai             OpenAI Responses API
  codex     ── OpenAI Responses ───┘        │
                                            └─→ openai-compatible  any base URL + key
                                                                    (Chat Completions by default)
```

Because one gateway serves one model to every harness, "same model, same
credential" is a property of construction: a run cannot quietly reach a different
model through a different path. Harnesses never see a provider key; they get the
gateway URL and a random per-process token.

## Configuring models

```bash
cp config/provider.example.yml config/provider.yml   # git-ignored
```

Each entry is keyed by the model name you pass as `VENDOR_MODEL` (the harnesses are
given that name) and says which API serves it:

```yaml
models:
  claude-opus-5:
    upstream: anthropic            # anthropic | openai | openai-compatible
    model_name: <provider model id>
    api_key_env: ANTHROPIC_API_KEY # the variable that holds the key
    # base_url: ...                # optional for anthropic/openai
  glm-5.3-flash:
    upstream: openai-compatible
    base_url: https://open.bigmodel.cn/api/paas/v4
    wire: openai-chat-completions  # or openai-responses / anthropic
    model_name: <provider model id>
    api_key_env: GLM_API_KEY
```

Put the keys in `.env` (git-ignored; see `.env.example`). Check an entry without
starting anything:

```bash
uv run python -m eval_framework.provider_config check claude-opus-5
```

The gateway serves `model_name` for every request (`--pin-model`), including the
harnesses' own side queries (compaction, titles, small-model calls), so one model
answers everything in a run.

## Starting and stopping

```bash
VENDOR_MODEL=claude-opus-5 bash scripts/inference_gateway.sh start
bash scripts/inference_gateway.sh status
bash scripts/inference_gateway.sh stop
```

`start` reads `config/provider.yml` (or `VENDOR_PROVIDER_CONFIG`), loads `.env`,
binds `127.0.0.1:8788` (`VENDOR_GATEWAY_HOST`, `VENDOR_GATEWAY_PORT`; port `0`
picks a free one) and writes a descriptor with the URL and token to
`.vendor-onboarding-eval-gateway.json` (mode 0600, git-ignored).
`scripts/vendor_onboarding_run.sh` finds the gateway through that descriptor, or
through `VENDOR_GATEWAY_URL` and `VENDOR_GATEWAY_TOKEN`. Run the gateway in the
same place as the harnesses — normally inside the container (`./docker_exec.sh`).

The module can also be started directly:

```bash
uv run python -m eval_framework.backends.inference_gateway \
  --upstream openai --upstream-api-key "$OPENAI_API_KEY" \
  --default-model <provider model id> --pin-model --port 8788
```

Run `--help` for pacing, retry and timeout options (`--max-concurrency`,
`--transient-retries`, `--first-token-timeout`, `--stream-stall-timeout`,
`--max-output-tokens`, `--upstream-proxy`).

## Endpoints

| Path | Purpose |
| --- | --- |
| `POST /v1/messages` | Anthropic Messages (Claude Code) |
| `POST /v1/responses`, `/v1/responses/compact` | OpenAI Responses (Codex, OpenClaw, Hermes) |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `GET /health` | liveness, no auth |
| `GET /v1/gateway/provenance` | upstream, model resolutions, usage totals, anomalies |

Clients authenticate with the gateway token as `x-api-key` or
`Authorization: Bearer`.

## Failure semantics

The gateway never fabricates a successful completion. It obtains the upstream
status before committing a response, retries transient refusals (429/5xx,
in-band overload errors, dropped connections) only while nothing has reached the
client, and reports a failure after that point as a protocol-level error event
(Anthropic `error`, Responses `response.failed`) without a success terminator.
Quota refusals (`insufficient_quota` and similar) are terminal. Every request's
outcome and token usage are recorded, and the run exports them in
`provider_health.json` and `telemetry/`.

## Provenance

`GET /v1/gateway/provenance` reports the upstream kind, wire and base URL (no
credentials), and for each requested model id the provider id actually served,
plus request and token totals. Each run's `trajectory/manifest.json` records the
route, the gateway URL (credentials and query strings removed), the model name and
the harness versions.
