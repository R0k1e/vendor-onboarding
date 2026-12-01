"""Backend registry vs. runner CLI wiring.

`claude` and `openclaw` were registered in `BACKENDS` and implemented a full
agent-session contract for months while never appearing in the runner's
`--backends` choices, so no argv could reach them. The registry and the CLI are
two hand-maintained lists that have to agree; these tests make them agree
mechanically instead of by review.
"""

from __future__ import annotations

import argparse
from typing import Any

from eval_framework import runner as runner_module
from eval_framework.adapters.vendor_onboarding_adapter import _SYNTHETIC_BACKENDS
from eval_framework.backends import BACKENDS
from eval_framework.backends.base import BaseBackend

_CHOICES_SITE = "eval_framework/runner.py :: _parse_args() --backends choices"


class _ParserCaptured(Exception):
    """Carries the built parser out of `_parse_args` before it parses argv."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("parser captured")
        self.parser = parser


def _backends_choices() -> tuple[str, ...]:
    """The `--backends` choices, read off the parser the runner actually builds.

    Introspecting the built parser -- rather than re-declaring the list here --
    is the whole point: a copy would drift the same way the two real lists did.
    `_parse_args()` builds and immediately parses, so the parser is intercepted
    at its `parse_args` call and identified by option string, not by position.
    """

    original = argparse.ArgumentParser.parse_args

    def _capture(self: argparse.ArgumentParser, *args: Any, **kwargs: Any) -> Any:
        raise _ParserCaptured(self)

    argparse.ArgumentParser.parse_args = _capture  # type: ignore[method-assign]
    try:
        runner_module._parse_args()
    except _ParserCaptured as captured:
        parser = captured.parser
    else:  # pragma: no cover - _parse_args always parses
        raise AssertionError("_parse_args() returned without parsing any argv")
    finally:
        argparse.ArgumentParser.parse_args = original  # type: ignore[method-assign]

    for action in parser._actions:
        if "--backends" in action.option_strings:
            assert action.choices is not None, (
                f"--backends has no `choices` at {_CHOICES_SITE}; this test cannot "
                "check the registry against an unconstrained argument."
            )
            return tuple(action.choices)
    raise AssertionError(f"no --backends argument found at {_CHOICES_SITE}")


def _runner_option(option: str) -> argparse.Action:
    original = argparse.ArgumentParser.parse_args

    def _capture(self: argparse.ArgumentParser, *args: Any, **kwargs: Any) -> Any:
        raise _ParserCaptured(self)

    argparse.ArgumentParser.parse_args = _capture  # type: ignore[method-assign]
    try:
        runner_module._parse_args()
    except _ParserCaptured as captured:
        parser = captured.parser
    finally:
        argparse.ArgumentParser.parse_args = original  # type: ignore[method-assign]
    for action in parser._actions:
        if option in action.option_strings:
            return action
    raise AssertionError(f"runner option not found: {option}")


def _own_start_agent_session(cls: type) -> Any:
    """The function `cls` would run for `start_agent_session`.

    Resolved through the MRO and unwrapped to the plain function so the
    comparison is between implementations, not between bound-method objects
    (which never compare equal across two lookups).
    """

    attr = cls.start_agent_session
    return getattr(attr, "__func__", attr)


def _session_capable_backends() -> tuple[str, ...]:
    base = _own_start_agent_session(BaseBackend)
    return tuple(
        name
        for name, cls in BACKENDS.items()
        if _own_start_agent_session(cls) is not base
    )


def test_session_capable_backends_are_reachable_from_the_cli():
    """Implementing `start_agent_session` and being unreachable is a wiring bug.

    A backend that overrides `start_agent_session` has done the work to be
    driven by a benchmark; if it is not a `--backends` choice, that work cannot
    be invoked and the failure looks like the backend not existing.
    """

    choices = set(_backends_choices())
    unreachable = sorted(
        name for name in _session_capable_backends() if name not in choices
    )
    assert not unreachable, (
        f"backend(s) {unreachable} implement start_agent_session and are "
        f"registered in eval_framework/backends/__init__.py :: BACKENDS, but are "
        f"not valid --backends values. Add them to the choices list at "
        f"{_CHOICES_SITE}. Current choices: {sorted(choices)}"
    )


def test_codex_turn_timeout_is_bounded_by_default():
    action = _runner_option("--codex-timeout")
    assert action.default == 300.0


def test_every_cli_backend_choice_names_something_real():
    """The reverse direction: a choice that builds nothing is also a wiring bug.

    `--backends` accepting a name that neither `get_backend` can construct nor a
    benchmark recognises as a synthetic strategy fails late, inside a run,
    rather than at parse time.
    """

    choices = _backends_choices()
    assert choices, f"--backends has an empty choices list at {_CHOICES_SITE}"

    # The synthetic escape hatch must stay an escape hatch: if a synthetic name
    # ever collided with a registered backend it would silently excuse that
    # backend from having to be constructible, which is what this test checks.
    assert _SYNTHETIC_BACKENDS.isdisjoint(BACKENDS), (
        "synthetic strategy name(s) "
        f"{sorted(_SYNTHETIC_BACKENDS & set(BACKENDS))} collide with real "
        "backend names in BACKENDS; one of the two must be renamed."
    )

    unknown = sorted(
        name
        for name in choices
        if name not in BACKENDS and name not in _SYNTHETIC_BACKENDS
    )
    assert not unknown, (
        f"--backends choice(s) {unknown} at {_CHOICES_SITE} name neither a "
        f"backend in BACKENDS ({sorted(BACKENDS)}) nor a known synthetic "
        f"strategy ({sorted(_SYNTHETIC_BACKENDS)}). Register the backend or "
        "drop the choice."
    )

    for name in choices:
        cls = BACKENDS.get(name)
        if cls is None:
            continue
        assert isinstance(cls, type) and issubclass(cls, BaseBackend), (
            f"--backends choice {name!r} maps to {cls!r}, which is not a "
            "BaseBackend subclass and so cannot be built by get_backend()."
        )
