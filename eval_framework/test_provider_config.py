"""config/provider.yml resolution for the inference gateway."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_framework.provider_config import (
    EXAMPLE_CONFIG_PATH,
    ProviderConfigError,
    load_config,
    resolve_model,
)


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "provider.yml"
    path.write_text(body, encoding="utf-8")
    return path


def test_missing_config_points_at_the_example(tmp_path):
    with pytest.raises(ProviderConfigError, match="provider.example.yml"):
        load_config(tmp_path / "provider.yml")


def test_example_lists_the_four_paper_model_ids():
    models = load_config(EXAMPLE_CONFIG_PATH)["models"]
    assert set(models) == {"claude-opus-5", "claude-sonnet-5", "gpt-5.6-terra", "glm-5.3-flash"}
    for name in models:
        route = resolve_model(name, EXAMPLE_CONFIG_PATH)
        assert route.model_name == name
    assert all("api_key" not in entry for entry in models.values())


def test_official_and_compatible_routes(tmp_path, monkeypatch):
    path = _write(
        tmp_path,
        "models:\n"
        "  a:\n    upstream: anthropic\n    model_name: m-a\n    api_key_env: KEY_A\n"
        "  o:\n    upstream: openai\n    model_name: m-o\n    api_key_env: KEY_O\n"
        "  g:\n    upstream: openai-compatible\n    base_url: https://example.test/v4\n"
        "    model_name: m-g\n    api_key_env: KEY_G\n",
    )
    a, o, g = (resolve_model(name, path) for name in ("a", "o", "g"))
    assert (a.gateway_upstream, a.base_url, a.wire) == ("anthropic", None, None)
    assert (o.gateway_upstream, o.base_url, o.wire) == ("openai", None, None)
    assert (g.gateway_upstream, g.wire) == ("configured", "openai-chat-completions")
    monkeypatch.setenv("KEY_A", "secret")
    assert a.api_key() == "secret"
    monkeypatch.delenv("KEY_O", raising=False)
    with pytest.raises(ProviderConfigError, match="KEY_O"):
        o.api_key()


def test_invalid_entries_are_rejected(tmp_path):
    path = _write(
        tmp_path,
        "models:\n"
        "  nobase:\n    upstream: openai-compatible\n    model_name: m\n    api_key_env: K\n"
        "  badup:\n    upstream: unknown-provider\n    model_name: m\n    api_key_env: K\n"
        "  nokey:\n    upstream: openai\n    model_name: m\n",
    )
    with pytest.raises(ProviderConfigError, match="base_url"):
        resolve_model("nobase", path)
    with pytest.raises(ProviderConfigError, match="upstream"):
        resolve_model("badup", path)
    with pytest.raises(ProviderConfigError, match="api_key_env"):
        resolve_model("nokey", path)
    with pytest.raises(ProviderConfigError, match="not in"):
        resolve_model("unknown", path)
