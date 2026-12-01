"""Model/provider configuration for the inference gateway.

Models are declared in ``config/provider.yml`` (copy it from
``config/provider.example.yml``). Each entry is keyed by the model name a run
uses (``VENDOR_MODEL``) and says which official API serves it and which
environment variable holds the API key. Keys are never stored in the file.

Example entry::

    models:
      claude-opus-5:
        upstream: anthropic          # anthropic | openai | openai-compatible
        model_name: claude-opus-5    # id sent to the provider API
        api_key_env: ANTHROPIC_API_KEY
        # base_url: https://api.anthropic.com      (optional for anthropic/openai)
        # wire: openai-chat-completions            (openai-compatible only)

``python -m eval_framework.provider_config list`` prints the configured models;
``python -m eval_framework.provider_config check <model>`` validates one entry
and reports whether its API key variable is set (never the key itself).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "provider.yml"
EXAMPLE_CONFIG_PATH = REPO_ROOT / "config" / "provider.example.yml"

#: provider.yml ``upstream`` value -> inference gateway ``--upstream`` kind.
UPSTREAMS = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openai-compatible": "configured",
}
WIRES = ("openai-chat-completions", "openai-responses", "anthropic")


class ProviderConfigError(ValueError):
    """The provider configuration is missing or invalid."""


@dataclass(frozen=True)
class ModelRoute:
    """How the gateway reaches one configured model."""

    name: str
    model_name: str
    upstream: str  # provider.yml spelling
    gateway_upstream: str  # inference_gateway --upstream kind
    wire: str | None
    base_url: str | None
    api_key_env: str

    def api_key(self, environ: dict[str, str] | None = None) -> str:
        env = os.environ if environ is None else environ
        value = (env.get(self.api_key_env) or "").strip()
        if not value:
            raise ProviderConfigError(
                f"model {self.name!r}: environment variable {self.api_key_env} "
                "is not set (put the API key there, e.g. in .env)"
            )
        return value


def config_path(path: str | os.PathLike[str] | None = None) -> Path:
    if path:
        return Path(path)
    env_path = os.environ.get("VENDOR_PROVIDER_CONFIG", "").strip()
    return Path(env_path) if env_path else DEFAULT_CONFIG_PATH


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    resolved = config_path(path)
    if not resolved.is_file():
        raise ProviderConfigError(
            f"{resolved} not found. Copy the example and fill in the model ids:\n"
            f"    cp {EXAMPLE_CONFIG_PATH.relative_to(REPO_ROOT)} "
            f"{DEFAULT_CONFIG_PATH.relative_to(REPO_ROOT)}"
        )
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ProviderConfigError(f"{resolved}: invalid YAML: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), dict):
        raise ProviderConfigError(f"{resolved}: expected a top-level 'models' mapping")
    return payload


def resolve_model(
    name: str, path: str | os.PathLike[str] | None = None
) -> ModelRoute:
    payload = load_config(path)
    models = payload["models"]
    if name not in models:
        known = ", ".join(sorted(models)) or "(none)"
        raise ProviderConfigError(
            f"model {name!r} is not in {config_path(path)}; configured: {known}"
        )
    entry = models[name]
    if not isinstance(entry, dict):
        raise ProviderConfigError(f"model {name!r}: entry must be a mapping")
    upstream = str(entry.get("upstream") or "").strip()
    if upstream not in UPSTREAMS:
        raise ProviderConfigError(
            f"model {name!r}: upstream must be one of {sorted(UPSTREAMS)}, got {upstream!r}"
        )
    model_name = str(entry.get("model_name") or "").strip()
    if not model_name or model_name.startswith("<"):
        raise ProviderConfigError(
            f"model {name!r}: set model_name to the provider's model id "
            f"(currently {model_name or 'empty'!r})"
        )
    api_key_env = str(entry.get("api_key_env") or "").strip()
    if not api_key_env:
        raise ProviderConfigError(f"model {name!r}: api_key_env is required")
    base_url = str(entry.get("base_url") or "").strip() or None
    if base_url and base_url.startswith("<"):
        raise ProviderConfigError(f"model {name!r}: set base_url (currently {base_url!r})")
    wire = str(entry.get("wire") or "").strip() or None
    if upstream == "openai-compatible":
        if not base_url:
            raise ProviderConfigError(
                f"model {name!r}: an openai-compatible upstream needs base_url"
            )
        wire = wire or "openai-chat-completions"
        if wire not in WIRES:
            raise ProviderConfigError(
                f"model {name!r}: wire must be one of {list(WIRES)}, got {wire!r}"
            )
    elif wire:
        raise ProviderConfigError(
            f"model {name!r}: wire applies only to openai-compatible upstreams"
        )
    return ModelRoute(
        name=name,
        model_name=model_name,
        upstream=upstream,
        gateway_upstream=UPSTREAMS[upstream],
        wire=wire,
        base_url=base_url,
        api_key_env=api_key_env,
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect config/provider.yml")
    parser.add_argument("--config", default=None, help="path (default: config/provider.yml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list configured models")
    check = sub.add_parser("check", help="validate one model entry and its key variable")
    check.add_argument("model")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for name in sorted(load_config(args.config)["models"]):
                print(name)
            return 0
        route = resolve_model(args.model, args.config)
        key_set = bool((os.environ.get(route.api_key_env) or "").strip())
        print(
            f"{route.name}: upstream={route.upstream} model_name={route.model_name} "
            f"base_url={route.base_url or '(official default)'}"
            + (f" wire={route.wire}" if route.wire else "")
            + f" api_key_env={route.api_key_env} ({'set' if key_set else 'NOT SET'})"
        )
        return 0 if key_set else 1
    except ProviderConfigError as exc:
        print(f"provider config: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(_main())
