"""Hermes Agent backend integration.

This backend drives a vendored Hermes Agent checkout through its single-query
CLI.  It is intentionally a session backend for benchmarks that expose their
environment as MCP servers: the benchmark owns the runtime state, while Hermes
runs its own Ralph-loop style tool loop against that state.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from eval_framework.agent_session import (
    AgentDelivery,
    AgentSlotResult,
    AgentStats,
    AgentTelemetryBatch,
    AgentTurn,
    AgentTurnStatus,
    ContextCompactionEvent,
    NativeLifecycle,
    native_lifecycle_from_turn,
    TokenUsageSample,
    serial_slot_delivery,
    stat_int,
    stat_int_or_none,
)
from eval_framework.agent_telemetry import nonnegative_int, stable_telemetry_id
from eval_framework.backends.base import (
    BaseBackend,
    CompletionResult,
    EvalResponse,
    MailboxDelivery,
    MCPServerSpec,
)
from eval_framework.runtime.workspace import (
    CANONICAL_WORKSPACE,
    AgentFilesystemLayout,
    CanonicalMounts,
    canonical_home_mount,
    canonical_runtime_mount,
    install_agent_tool_shell,
    isolated_agent_command,
    isolated_agent_environment,
    prepare_agent_filesystem,
    load_native_session_id,
    save_native_session_id,
    stable_run_session_id,
    runtime_tree_for_executable,
)
from eval_framework.runtime.mailbox_runtime import provision_agent_mailbox
from eval_framework.runtime.observability import persist_turn_artifact, utc_now
from eval_framework.backends.provider_failure import (
    ENTITLEMENT_FAILURE,
    PROVIDER_UNAVAILABLE,
    empty_completion_flags,
    provider_failure_flags,
    provider_failure_kind,
    token_usage_observed,
)
from eval_framework.process_utils import terminate_process_tree


if TYPE_CHECKING:
    from eval_framework.run_plan import BenchmarkRunPlan


_DEFAULT_HERMES_ROOT = (
    Path(__file__).resolve().parents[2]
    / ".runtime"
    / "baselines"
    / "hermes-agent"
)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MCP_PATH_ARG_FLAGS = {"--fixture-root", "--worktree", "--state-path", "--log-path"}

HERMES_HOME_MOUNT = canonical_home_mount("hermes")
HERMES_RUNTIME_MOUNT = canonical_runtime_mount("hermes")
#: The interpreter that was *invoked* and the interpreter it resolves to can be
#: two different trees (a venv and its base); both are mounted, under names that
#: say which is which.
HERMES_RESOLVED_RUNTIME_MOUNT = canonical_runtime_mount("hermes", suffix="-resolved")
#: The Hermes checkout itself: source, not runtime.
HERMES_CHECKOUT_MOUNT = "/opt/hermes"

# The gateway binds its OpenAI-compatible API server after loading configuration,
# toolsets and platform adapters.  Turn delivery must wait for that bind instead
# of guessing a startup delay: a session handed out before the port answers turns
# every subsequent turn into a transport error.
_GATEWAY_READY_TIMEOUT_SECONDS = 120.0
_GATEWAY_READY_POLL_INTERVAL_SECONDS = 0.25
_GATEWAY_READY_PROBE_TIMEOUT_SECONDS = 5.0
# macOS does not ship bubblewrap.  The repository image is the local default
# for Hermes' Docker terminal because it already contains the shells and
# language runtimes used by the benchmark.  Operators can point at another
# compatible image without changing the evaluator.
_DEFAULT_MACOS_HERMES_TERMINAL_IMAGE = "vendor-onboarding-eval:latest"


def _macos_docker_terminal_enabled() -> bool:
    """Return whether Hermes needs the macOS Docker terminal fallback."""

    return sys.platform == "darwin" and shutil.which("bwrap") is None


def _macos_hermes_terminal_image() -> str:
    return (
        os.environ.get(
            "HERMES_TERMINAL_DOCKER_IMAGE",
            _DEFAULT_MACOS_HERMES_TERMINAL_IMAGE,
        ).strip()
        or _DEFAULT_MACOS_HERMES_TERMINAL_IMAGE
    )


@dataclass(frozen=True)
class _HermesGatewayPreparation:
    """Everything needed to start one gateway, with no process started yet."""

    cmd: list[str]
    env: dict[str, str]
    layout: AgentFilesystemLayout
    api_info: dict[str, Any]

    @property
    def hermes_home(self) -> Path:
        return self.layout.backend_home

    @property
    def agent_workdir(self) -> Path:
        return self.layout.agent_workdir

    @property
    def case_workdir(self) -> Path:
        return self.layout.case_workdir

    @property
    def transport_root(self) -> Path:
        return self.layout.transport_root


class HermesGatewayUnavailable(RuntimeError):
    """The gateway process never exposed a usable API server.

    The message carries the ``infrastructure_invalid`` marker the vendor
    onboarding adapter uses to separate a broken harness from an Agent failure:
    a gateway that never binds says nothing about the Agent under test.
    """


@dataclass
class HermesTurnResult:
    completed: bool
    text: str = ""
    session_id: str | None = None
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class _HermesGatewayProcess:
    """A long-lived gateway process whose output is pumped without blocking."""

    def __init__(self, cmd: list[str], *, cwd: str, env: dict[str, str]) -> None:
        self.cmd = list(cmd)
        self._stdout_chunks: list[str] = []
        self._stderr_chunks: list[str] = []
        self._proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._threads = [
            threading.Thread(
                target=self._pump,
                args=(self._proc.stdout, self._stdout_chunks, sys.stdout),
                daemon=True,
            ),
            threading.Thread(
                target=self._pump,
                args=(self._proc.stderr, self._stderr_chunks, sys.stderr),
                daemon=True,
            ),
        ]
        for thread in self._threads:
            thread.start()

    @staticmethod
    def _pump(stream, target: list[str], sink) -> None:
        try:
            for chunk in iter(stream.readline, ""):
                target.append(chunk)
                sink.write(chunk)
                sink.flush()
        finally:
            try:
                stream.close()
            except Exception:
                pass

    @property
    def pid(self) -> int:
        return self._proc.pid

    def poll(self) -> int | None:
        return self._proc.poll()

    def stdout_text(self) -> str:
        return "".join(self._stdout_chunks)

    def stderr_text(self) -> str:
        return "".join(self._stderr_chunks)

    def stderr_mark(self) -> int:
        """A cursor into the pumped stderr, for bounding one turn's log window.

        The gateway is long-lived and its email platform can run turns the
        benchmark did not ask for, so "what did hermes log" is only meaningful
        relative to a mark taken immediately before a request.
        """

        return len(self._stderr_chunks)

    def stderr_since(self, mark: int) -> str:
        return "".join(self._stderr_chunks[mark:])

    def terminate(self, *, timeout: float = 10.0) -> int | None:
        if self._proc.poll() is None:
            terminate_process_tree(self._proc, timeout=1.0)
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                terminate_process_tree(self._proc, timeout=1.0)
                self._proc.wait()
        for thread in self._threads:
            thread.join(timeout=2.0)
        return self._proc.returncode


class HermesSession:
    """One Hermes gateway held open across benchmark turns.

    The gateway's OpenAI-compatible ``/v1/chat/completions`` endpoint is the turn
    surface; the process, the mail CLI proxy and the trace printer all live for
    the length of the session rather than the length of one turn.
    """

    def __init__(
        self,
        *,
        backend: "HermesBackend",
        plan: BenchmarkRunPlan,
        preparation: _HermesGatewayPreparation,
        trace_printer: "_HermesSessionTracePrinter | None" = None,
        readiness_timeout_s: float | None = None,
    ) -> None:
        self.backend = backend
        self.plan = plan
        self.cmd = preparation.cmd
        self.env = preparation.env
        self.hermes_home = preparation.hermes_home
        self.agent_workdir = preparation.agent_workdir
        self.case_workdir = preparation.case_workdir
        self.transport_root = preparation.transport_root
        self.api_info = preparation.api_info
        self.scenario_id = str(plan.metadata.get("scenario_id") or "")
        self._run_root = Path(str(plan.metadata.get("run_root")))
        self.session_id: str | None = load_native_session_id(self._run_root, "hermes")
        self.turns: list[dict[str, Any]] = []
        self.process: _HermesGatewayProcess | None = None
        self.readiness: dict[str, Any] = {}
        self._trace_printer = trace_printer
        self._trace_started = False
        self._closed = False
        self.close_reason: str | None = None
        timeout_s = (
            float(readiness_timeout_s)
            if readiness_timeout_s is not None
            else _GATEWAY_READY_TIMEOUT_SECONDS
        )
        try:
            if trace_printer is not None:
                trace_printer.start()
                self._trace_started = True
            self.process = _HermesGatewayProcess(
                self.cmd,
                cwd=str(self.agent_workdir),
                env=self.env,
            )
            self.readiness = self._await_api_server(timeout_s)
        except BaseException:
            self.close("startup_failed")
            raise

    # ---- lifecycle ---------------------------------------------------------

    @property
    def api_base_url(self) -> str:
        return str(self.api_info["base_url"])

    @property
    def trace_session_path(self) -> Path | None:
        if self._trace_printer is None:
            return None
        return self._trace_printer.session_path

    def close(self, reason: str = "completed") -> None:
        if self._closed:
            return
        self._closed = True
        self.close_reason = reason
        try:
            if self._trace_printer is not None and self._trace_started:
                self._trace_printer.stop()
            self._preserve_native_traces()
        finally:
            if self.process is not None:
                self.process.terminate()

    def _preserve_native_traces(self) -> None:
        """Copy Hermes' native session and terminal traces into the run root."""

        target_root = self._run_root / "hermes_runtime"
        sources: list[Path] = []
        if self.trace_session_path is not None:
            sources.append(self.trace_session_path)
        sources.append(self.hermes_home / "terminal-trace.jsonl")
        logs_root = self.hermes_home / "logs"
        if logs_root.is_dir():
            sources.extend(item for item in logs_root.glob("**/*") if item.is_file())
        for source in sources:
            if not source.is_file():
                continue
            try:
                destination = target_root / source.relative_to(self.hermes_home)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            except (OSError, ValueError):
                # Native trace preservation is diagnostic; it must not turn a
                # completed or already-failed agent session into a new failure.
                continue

    # ---- readiness ---------------------------------------------------------

    def _await_api_server(self, timeout_s: float) -> dict[str, Any]:
        started = time.monotonic()
        deadline = started + max(0.0, timeout_s)
        attempts = 0
        detail: str | None = None
        while True:
            attempts += 1
            exit_code = self.process.poll() if self.process is not None else None
            if exit_code is not None:
                raise HermesGatewayUnavailable(
                    "infrastructure_invalid: hermes gateway exited during startup "
                    f"(returncode={exit_code}): "
                    f"{_shorten(self.process.stderr_text(), 600)}"
                )
            ready, detail = self._probe_api_server()
            if ready:
                return {
                    "ready": True,
                    "attempts": attempts,
                    "wait_s": time.monotonic() - started,
                    "base_url": self.api_base_url,
                }
            if time.monotonic() >= deadline:
                raise HermesGatewayUnavailable(
                    "infrastructure_invalid: hermes gateway API server did not answer "
                    f"at {self.api_base_url} within {timeout_s:.1f}s: {detail}"
                )
            time.sleep(_GATEWAY_READY_POLL_INTERVAL_SECONDS)

    def _probe_api_server(self) -> tuple[bool, str | None]:
        host = str(self.api_info["host"])
        port = int(self.api_info["port"])
        try:
            with socket.create_connection((host, port), timeout=1.0):
                pass
        except OSError as exc:
            return False, f"connect: {exc}"
        request = urllib.request.Request(
            f"{self.api_base_url}/v1/models",
            headers={"Authorization": f"Bearer {self.api_info['key']}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=_GATEWAY_READY_PROBE_TIMEOUT_SECONDS
            ) as reply:
                reply.read()
        except urllib.error.HTTPError:
            # Any HTTP status means the API server is bound and answering; the
            # gateway is free to reject or not implement this probe route.
            return True, None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            return False, f"http: {exc}"
        return True, None

    # ---- turns -------------------------------------------------------------

    def send(self, message: str, *, timeout_s: float | None = None) -> HermesTurnResult:
        started = time.time()
        stderr_mark = self.process.stderr_mark() if self.process is not None else 0
        request_timeout = self._request_timeout(timeout_s)
        raw: dict[str, Any] = {
            "api_base_url": self.api_base_url,
            "hermes_home": str(self.hermes_home),
            "agent_workdir": str(self.agent_workdir),
            "scenario_id": self.scenario_id,
            "request_timeout_s": request_timeout,
            # Keep the provider-health schema closed and comparable with the
            # other CLI backends on every path.  Failure paths overwrite these
            # values with the classified provider error when one is observed.
            **provider_failure_flags(None),
        }
        if self._closed:
            return self._failed_turn(
                AgentTurnStatus.TRANSPORT_ERROR,
                "hermes session is closed",
                raw,
                started,
            )
        exit_code = self.process.poll() if self.process is not None else None
        if exit_code is not None:
            raw["returncode"] = exit_code
            return self._failed_turn(
                AgentTurnStatus.AGENT_FAILED,
                f"hermes gateway exited before the turn (returncode={exit_code})",
                raw,
                started,
            )
        headers = {
            "Authorization": f"Bearer {self.api_info['key']}",
            "Content-Type": "application/json",
        }
        # Continue the same hermes conversation across turns.
        #
        # ``/v1/chat/completions`` is stateless by default, because it is built
        # for frontends that resend the whole transcript every turn (Open WebUI
        # and friends); hermes derives a stable session by hashing the *first*
        # user message, so those clients get continuity for free. This backend
        # sends one message per turn, so relying on that hash would create a fresh
        # session for every turn and lose the conversation history.
        #
        # ``X-Hermes-Session-Id`` is upstream's opt-in for exactly this case: it
        # loads history from ``state.db`` instead of the request body
        # (``api_server.py``, "Allow caller to continue an existing session").
        # Continuation is gated on API-key auth, which the header above always
        # carries because ``_launch`` sets ``API_SERVER_KEY``.
        #
        # This aligns Hermes with the shared ``single_session_serial`` contract.
        if self.session_id:
            headers["X-Hermes-Session-Id"] = self.session_id
        request = urllib.request.Request(
            f"{self.api_base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": self.backend.model,
                    "messages": [{"role": "user", "content": message}],
                    "stream": False,
                }
            ).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        header_session_id = ""
        try:
            with urllib.request.urlopen(request, timeout=request_timeout) as reply:
                raw["http_status"] = int(getattr(reply, "status", 0) or 0)
                # Read the session before the body: hermes rotates the id when a
                # turn triggers context compression, and the header is the only
                # place that rotation is reported.  Dropping it would silently
                # resume the pre-rotation session and recompress every turn.
                header_session_id = (
                    reply.headers.get("X-Hermes-Session-Id") or ""
                ).strip()
                body = reply.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raw["http_status"] = int(getattr(exc, "code", 0) or 0)
            error_body = ""
            try:
                error_body = exc.read().decode("utf-8", errors="replace")
                raw["response_body"] = _shorten(error_body, 1000)
            except Exception:
                pass
            # The gateway's hard-fail path -- a run that failed *and* produced
            # no assistant text -- answers 502 with the same ``hermes`` verdict
            # block it puts on a 200 (``api_server.py:4281``).  Reading it here
            # keeps one hermes outage from being called ``transport_error``
            # when it produced no text and ``provider_error`` when it did.
            verdict = _hermes_error_body_verdict(error_body)
            if verdict is not None:
                return self._provider_or_agent_failure(
                    verdict, raw, started, stderr_mark
                )
            if raw["http_status"] in {408, 425, 429, 500, 502, 503, 504}:
                raw.update(
                    {
                        "retryable": True,
                        "retry_reason": f"hermes_http_{raw['http_status']}",
                    }
                )
            return self._failed_turn(
                self._transport_status(),
                f"hermes gateway returned HTTP {raw['http_status']}",
                raw,
                started,
            )
        except TimeoutError as exc:
            raw.update(
                {
                    "retryable": True,
                    "retry_reason": "hermes_turn_timeout",
                    "timeout_recovery": self._recover_after_turn_timeout(raw),
                }
            )
            return self._failed_turn(
                AgentTurnStatus.TIMEOUT, f"hermes turn timed out: {exc}", raw, started
            )
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raw.update(
                    {
                        "retryable": True,
                        "retry_reason": "hermes_turn_timeout",
                        "timeout_recovery": self._recover_after_turn_timeout(raw),
                    }
                )
                return self._failed_turn(
                    AgentTurnStatus.TIMEOUT,
                    f"hermes turn timed out: {exc.reason}",
                    raw,
                    started,
                )
            return self._failed_turn(
                self._transport_status(),
                f"hermes turn transport failed: {exc}",
                {
                    **raw,
                    "retryable": True,
                    "retry_reason": "hermes_gateway_transport",
                },
                started,
            )
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, TimeoutError) or isinstance(exc, socket.timeout):
                raw.update(
                    {
                        "retryable": True,
                        "retry_reason": "hermes_turn_timeout",
                        "timeout_recovery": self._recover_after_turn_timeout(raw),
                    }
                )
                return self._failed_turn(
                    AgentTurnStatus.TIMEOUT,
                    f"hermes turn timed out: {exc}",
                    raw,
                    started,
                )
            return self._failed_turn(
                self._transport_status(),
                f"hermes turn transport failed: {exc}",
                {
                    **raw,
                    "retryable": True,
                    "retry_reason": "hermes_gateway_transport",
                },
                started,
            )
        except Exception as exc:  # never leak an unmapped disposition to the driver
            return self._failed_turn(
                self._transport_status(),
                f"hermes turn failed: {type(exc).__name__}: {exc}",
                raw,
                started,
            )

        raw["response_body"] = _shorten(body, 4000)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            return self._failed_turn(
                AgentTurnStatus.TRANSPORT_ERROR,
                f"hermes gateway returned a non-JSON completion: {exc}",
                {
                    **raw,
                    "retryable": True,
                    "retry_reason": "hermes_invalid_json",
                },
                started,
            )
        if not isinstance(payload, dict):
            return self._failed_turn(
                AgentTurnStatus.TRANSPORT_ERROR,
                "hermes gateway returned a non-object completion",
                {
                    **raw,
                    "retryable": True,
                    "retry_reason": "hermes_invalid_completion",
                },
                started,
            )
        turn_stderr = (
            self.process.stderr_since(stderr_mark) if self.process is not None else ""
        )
        credential_failure = _hermes_logged_credential_failure(turn_stderr)
        if credential_failure:
            raw.update(provider_failure_flags(ENTITLEMENT_FAILURE))
            raw.update(
                {
                    "retryable": False,
                    "retry_reason": "hermes_missing_codex_credential",
                    "gateway_log": _shorten(turn_stderr, 2000),
                }
            )
            return self._failed_turn(
                AgentTurnStatus.PROVIDER_ERROR,
                "hermes model call had no usable Codex credential",
                raw,
                started,
            )
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            turn_stderr = (
                self.process.stderr_since(stderr_mark)
                if self.process is not None
                else ""
            )
            if _hermes_logged_stream_failure(turn_stderr):
                raw.update(provider_failure_flags(PROVIDER_UNAVAILABLE))
                raw.update(
                    {
                        "retryable": True,
                        "retry_reason": "hermes_upstream_stream_incomplete",
                        "gateway_log": _shorten(turn_stderr, 2000),
                    }
                )
                return self._failed_turn(
                    AgentTurnStatus.PROVIDER_ERROR,
                    "hermes provider stream ended before a completion was returned",
                    raw,
                    started,
                )
            return self._failed_turn(
                AgentTurnStatus.TRANSPORT_ERROR,
                "hermes gateway completion carried no choices",
                {
                    **raw,
                    "retryable": True,
                    "retry_reason": "hermes_empty_completion",
                },
                started,
            )
        text = _openai_choice_text(choices[0])
        # The external inference gateway can fail before Hermes's own
        # conversation loop receives a model response.  Hermes can wrap
        # that runtime-generated error as an ordinary assistant choice with
        # finish_reason=stop and zero usage.  This exact envelope is not agent
        # prose: require both its fixed retry prefix and credential exception,
        # plus independent evidence that no inference occurred.
        if (
            _hermes_wrapped_credential_failure(text)
            and token_usage_observed(payload.get("usage")) is False
        ):
            raw.update(provider_failure_flags(ENTITLEMENT_FAILURE))
            raw.update(
                {
                    "retryable": False,
                    "retry_reason": "hermes_missing_codex_credential",
                    "response_text": _shorten(text, 1000),
                }
            )
            return self._failed_turn(
                AgentTurnStatus.PROVIDER_ERROR,
                "hermes model call had no usable Codex credential",
                raw,
                started,
            )
        session_id = (
            header_session_id or _openai_session_id(payload) or self.session_id
        )
        if session_id:
            self.session_id = session_id
            save_native_session_id(self._run_root, "hermes", session_id)
        # A 200 is not the same claim as "the agent replied".  When the model
        # call behind the gateway fails, hermes still answers 200 and puts the
        # failure prose in ``message.content`` -- which is why a credits-
        # exhausted turn used to arrive as ``completed=True status=None`` with
        # text='Billing or credits exhausted: HTTP 402 ...' and be scored as
        # the agent's reply.  The gateway's own verdict block says otherwise,
        # and it is only ever present when something went wrong.
        verdict = _hermes_completion_verdict(payload, choices[0])
        if verdict is not None:
            raw["response_text"] = _shorten(text, 1000)
            return self._provider_or_agent_failure(verdict, raw, started, stderr_mark)
        # "No user-visible text" is two different events wearing one face.  A
        # gateway whose model ran and chose not to reply made a decision and is
        # a silent wait; a gateway that answers 200 having burned no tokens at
        # all produced nothing, and calling that a decision is how an empty run
        # reaches the scorer as a day's work.  hermes's own ``usage`` block is
        # the separator, and it is input-side: choosing silence cannot make the
        # prompt free.
        model_activity = token_usage_observed(payload.get("usage"))
        # ``empty_completion_flags`` documents ``healthy`` as the caller's own
        # structural verdict, and hermes was the one backend handing it a
        # literal ``True``: all it had established by this point was that the
        # request came back.  Its verdict is the line above.  The usage block is
        # input-side, so a completion that cost zero input tokens had no model
        # behind it however much prose it carries -- the comment above already
        # argues exactly that for the empty-text case, and the text being
        # non-empty says nothing about who wrote it.
        #
        # Zero input usage with nonempty prose can indicate a provider refusal.
        healthy = not (model_activity is False and (text or "").strip())
        if not healthy:
            raw.update(
                {
                    "response_text": _shorten(text, 1000),
                    "usage": payload.get("usage"),
                    "retryable": True,
                    "retry_reason": "hermes_completion_without_model_usage",
                }
            )
            return self._failed_turn(
                AgentTurnStatus.PROVIDER_ERROR,
                "hermes gateway returned a completion no model produced: "
                "usage reports zero tokens",
                raw,
                started,
            )
        empty_flags = empty_completion_flags(
            text=text, model_activity=model_activity, healthy=healthy
        )
        raw.update(
            {
                "text": text,
                "session_id": session_id,
                "usage": payload.get("usage"),
                "runtime_s": time.time() - started,
                **empty_flags,
            }
        )
        self.turns.append(raw)
        return HermesTurnResult(
            completed=not empty_flags["empty_completion"],
            text=text,
            session_id=session_id,
            status=(
                ("empty_completion" if empty_flags["empty_completion"] else None)
                or (None if text else AgentTurnStatus.SILENT_WAIT)
            ),
            raw=raw,
        )

    def _request_timeout(self, timeout_s: float | None) -> float | None:
        """Resolve the per-turn HTTP deadline, or ``None`` for no deadline.

        Non-positive means unbounded, the same convention codex/claude/openclaw
        use for their own ``timeout``.  Keep the explicit ``> 0`` comparisons:
        a ``timeout_s or self.backend.timeout`` shortcut would collapse ``0.0``
        into a falsy value and ``urlopen(timeout=0)`` expires instantly, which
        would turn "wait forever" into "fail immediately".
        """
        if timeout_s is not None and timeout_s > 0:
            return float(timeout_s)
        backend_timeout = float(getattr(self.backend, "timeout", 0.0) or 0.0)
        return backend_timeout if backend_timeout > 0 else None

    def _recover_after_turn_timeout(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Restart the gateway before the delivery layer retries a timed-out turn.

        Closing only the HTTP client is unsafe: Hermes may still be executing
        the old request, and retrying on the same session would then create two
        concurrent agent turns.  Kill the process tree, start a fresh gateway
        against the same home/session database, and wait for its API server.
        The configured mailbox CLI and trace printer belong to the session and
        remain available across turns.
        """

        recovery: dict[str, Any] = {"attempted": True, "restarted": False}
        old_process = self.process
        if old_process is None:
            recovery["error"] = "gateway process was not started"
            return recovery
        try:
            old_returncode = old_process.terminate(timeout=5.0)
            recovery["old_returncode"] = old_returncode
            if self._closed:
                recovery["error"] = "session closed during timeout recovery"
                return recovery
            self.process = _HermesGatewayProcess(
                self.cmd,
                cwd=str(self.agent_workdir),
                env=self.env,
            )
            readiness = self._await_api_server(_GATEWAY_READY_TIMEOUT_SECONDS)
            self.readiness = readiness
            recovery.update(
                {
                    "restarted": True,
                    "readiness": readiness,
                }
            )
        except Exception as exc:
            recovery["error"] = f"{type(exc).__name__}: {exc}"
            # Do not leave a half-started child behind when readiness fails.
            if self.process is not None and self.process is not old_process:
                try:
                    self.process.terminate(timeout=5.0)
                except Exception:
                    pass
        raw["timeout_recovery_error"] = recovery.get("error")
        return recovery

    def _transport_status(self) -> AgentTurnStatus:
        """A dead gateway is an agent failure; a live one that will not answer
        is a transport failure."""
        exit_code = self.process.poll() if self.process is not None else None
        if exit_code is not None:
            return AgentTurnStatus.AGENT_FAILED
        return AgentTurnStatus.TRANSPORT_ERROR

    def _provider_or_agent_failure(
        self,
        verdict: dict[str, Any],
        raw: dict[str, Any],
        started: float,
        stderr_mark: int,
    ) -> HermesTurnResult:
        """Turn a "this turn did not complete" verdict into a typed disposition.

        The verdict itself only says the turn failed.  Attributing it to the
        *provider* needs a second, independent statement from hermes that the
        model call is what failed, and there are exactly two places hermes makes
        it: the error summary it puts in the verdict block (``_summarize_api_error``
        renders it as ``HTTP <status>: ...``), and the ``agent.conversation_loop``
        records it writes to stderr while retrying and then giving up.  Neither
        is the assistant's text, so an agent that writes about billing cannot
        reach this path.  Absent both, hermes failed the turn for a reason of
        its own and the disposition stays ``agent_failed``.
        """

        summary = str(verdict.get("error") or "")
        turn_stderr = (
            self.process.stderr_since(stderr_mark) if self.process is not None else ""
        )
        model_call_failed = _hermes_logged_model_call_failure(turn_stderr)
        stream_failed = _hermes_logged_stream_failure(turn_stderr)
        kind = provider_failure_kind(summary)
        if kind is None and (model_call_failed or stream_failed):
            kind = provider_failure_kind(turn_stderr) or PROVIDER_UNAVAILABLE
        raw["hermes_verdict"] = verdict
        raw["gateway_log"] = _shorten(turn_stderr, 2000)
        if kind is None and not model_call_failed and not stream_failed:
            return self._failed_turn(
                AgentTurnStatus.AGENT_FAILED,
                f"hermes reported an incomplete turn: {summary or 'no detail'}",
                raw,
                started,
            )
        raw.update(provider_failure_flags(kind))
        raw["retryable"] = kind not in {"billing_failure", "entitlement_failure"}
        raw["retry_reason"] = (
            "hermes_upstream_stream_incomplete"
            if stream_failed
            else "hermes_model_call_failed"
        )
        return self._failed_turn(
            AgentTurnStatus.PROVIDER_ERROR,
            f"hermes model call failed ({kind}): {summary or 'no detail'}",
            raw,
            started,
        )

    def _failed_turn(
        self,
        status: AgentTurnStatus,
        error: str,
        raw: dict[str, Any],
        started: float,
    ) -> HermesTurnResult:
        exit_code = self.process.poll() if self.process is not None else None
        raw.update(
            {
                "text": "",
                "error": error,
                "status": str(status),
                "returncode": exit_code,
                "runtime_s": time.time() - started,
                "stderr": _shorten(
                    self.process.stderr_text() if self.process is not None else "", 1000
                ),
            }
        )
        self.turns.append(raw)
        return HermesTurnResult(
            completed=False,
            text="",
            session_id=self.session_id,
            status=status,
            raw=raw,
        )


class HermesAgentSession:
    """AgentSession adapter for the Hermes gateway."""

    def __init__(self, session: HermesSession) -> None:
        self._session = session
        self._last_turn: AgentTurn | None = None
        self._emitted_context_events = 0
        self._emitted_token_samples = 0
        self._response_token_samples: list[TokenUsageSample] = []
        self._emitted_response_token_samples = 0
        self._response_cumulative_input = 0
        self._response_cumulative_cached_input = 0
        self._response_cumulative_output = 0

    @property
    def agent_workdir(self) -> Path:
        return self._session.agent_workdir

    def send_user_message(
        self,
        message: str,
        *,
        timeout_s: float | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentTurn:
        del label, metadata
        started_at = utc_now()
        started_monotonic = time.monotonic()
        result = self._session.send(message, timeout_s=timeout_s)
        turn = AgentTurn(
            completed=result.completed,
            text=result.text,
            session_id=result.session_id,
            status=result.status,
            raw=result.raw,
        )
        ended_at = utc_now()
        duration_s = time.monotonic() - started_monotonic
        result.raw.update({
            "observability_started_at": started_at,
            "observability_ended_at": ended_at,
            "observability_duration_s": duration_s,
        })
        usage = result.raw.get("usage")
        if isinstance(usage, dict):
            input_tokens = nonnegative_int(usage.get("prompt_tokens")) or 0
            details = usage.get("prompt_tokens_details")
            cached_tokens = nonnegative_int(usage.get("cache_read_tokens"))
            if cached_tokens is None and isinstance(details, dict):
                cached_tokens = nonnegative_int(details.get("cached_tokens"))
            cached_tokens = min(cached_tokens or 0, input_tokens)
            output_tokens = nonnegative_int(usage.get("completion_tokens")) or 0
            inference_call_count = nonnegative_int(
                usage.get("inference_call_count")
            ) or 1
            self._response_cumulative_input += input_tokens
            self._response_cumulative_cached_input += cached_tokens
            self._response_cumulative_output += output_tokens
            native_order = len(self._response_token_samples) + 1
            self._response_token_samples.append(
                TokenUsageSample(
                    sample_id=stable_telemetry_id(
                        "hermes_api_server_response",
                        result.session_id,
                        native_order,
                        usage,
                    ),
                    session_id=result.session_id,
                    native_order=native_order,
                    observed_at=ended_at,
                    granularity=(
                        "agent_turn_aggregate"
                        if inference_call_count != 1
                        else "llm_call"
                    ),
                    inference_call_count=inference_call_count,
                    context_tokens=input_tokens,
                    input_tokens=input_tokens,
                    cached_input_tokens=cached_tokens,
                    output_tokens=output_tokens,
                    cumulative_input_tokens=self._response_cumulative_input,
                    cumulative_cached_input_tokens=(
                        self._response_cumulative_cached_input
                    ),
                    cumulative_output_tokens=self._response_cumulative_output,
                    token_measurement="provider_reported_components",
                    source="hermes_api_server_response",
                )
            )
        persist_turn_artifact(
            run_root=self._session._run_root,
            backend="hermes",
            turn_index=len(self._session.turns),
            message=message,
            raw=result.raw,
            started_at=started_at,
            ended_at=ended_at,
            duration_s=duration_s,
        )
        self._last_turn = turn
        return turn

    def wait_user_visible_message(
        self,
        *,
        timeout_s: float | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentTurn:
        del timeout_s, label, metadata
        return self._last_turn or AgentTurn(completed=False, status="no_message")

    def native_lifecycle(self) -> NativeLifecycle:
        return native_lifecycle_from_turn(
            self._last_turn,
            source="hermes_gateway_end_turn",
        )

    def deliver_slot(
        self,
        deliveries: tuple[AgentDelivery, ...],
        *,
        quiesce: bool = False,
        progress_observer=None,
    ) -> AgentSlotResult:
        return serial_slot_delivery(
            self,
            deliveries,
            execution_mode="single_session_serial",
            quiesce=quiesce,
            progress_observer=progress_observer,
        )

    def stats(self) -> AgentStats:
        stats = dict(collect_hermes_run_stats(self._stats_inputs()))
        return AgentStats(
            step_count=stat_int_or_none(stats.get("step_count")),
            step_source=str(stats.get("step_source") or "hermes_api_call_count"),
            llm_calls=stat_int_or_none(stats.get("api_call_count")),
            prompt_tokens=stat_int(
                stats.get("prompt_tokens") or stats.get("input_tokens")
            ),
            completion_tokens=stat_int(
                stats.get("completion_tokens") or stats.get("output_tokens")
            ),
            token_source=str(stats.get("token_source") or "hermes_agent_log_api_call"),
            cached_input_tokens=stat_int_or_none(stats.get("cached_input_tokens")),
            cache_hit_rate=stats.get("cache_hit_rate")
            if isinstance(stats.get("cache_hit_rate"), float)
            else None,
            cache_source=str(stats.get("cache_source"))
            if stats.get("cache_source") is not None
            else None,
            token_stats_warning=str(stats.get("token_stats_warning"))
            if stats.get("token_stats_warning") is not None
            else None,
            raw=stats,
        )

    def drain_telemetry(self) -> AgentTelemetryBatch:
        """Return only telemetry that no earlier drain has already returned.

        ``collect_hermes_telemetry`` recomputes the whole run from the state DB
        and the agent logs, both of which are append-only and ordered.  A cursor
        over the produced sequences is therefore enough to keep per-day drains
        from republishing every earlier compaction and token sample.
        """
        batch = collect_hermes_telemetry(self._stats_inputs())
        context_events, self._emitted_context_events, context_reset = _drain_new_items(
            batch.context_events, self._emitted_context_events
        )
        if self._response_token_samples:
            token_samples = tuple(
                self._response_token_samples[self._emitted_response_token_samples :]
            )
            self._emitted_response_token_samples = len(self._response_token_samples)
            token_reset = False
        else:
            token_samples, self._emitted_token_samples, token_reset = _drain_new_items(
                batch.token_samples, self._emitted_token_samples
            )
        warnings = list(batch.warnings)
        if context_reset or token_reset:
            warnings.append("hermes_telemetry_cursor_reset")
        return AgentTelemetryBatch(
            context_supported=batch.context_supported,
            token_supported=batch.token_supported,
            complete=batch.complete,
            context_events=context_events,
            token_samples=token_samples,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def extras(self) -> dict[str, Any]:
        return {
            "hermes_home": str(self._session.hermes_home),
            "hermes_session_id": self._session.session_id,
            "api_base_url": self._session.api_base_url,
            "hermes_runtime_export_dir": str(
                self._session._run_root / "hermes_runtime"
            ),
            "hermes_trace_session_path": (
                str(
                    self._session._run_root
                    / "hermes_runtime"
                    / "sessions"
                    / self._session.trace_session_path.name
                )
                if self._session.trace_session_path is not None
                else None
            ),
        }

    @property
    def turns(self) -> list[dict[str, Any]]:
        return self._session.turns

    @property
    def session_id(self) -> str | None:
        return self._session.session_id

    @property
    def hermes_home(self) -> Path:
        return self._session.hermes_home

    def close(self, reason: str = "completed") -> None:
        self._session.close(reason)

    def _stats_inputs(self) -> dict[str, Any]:
        inputs: dict[str, Any] = {
            "hermes_home": str(self._session.hermes_home),
            "scenario_id": self._session.scenario_id,
        }
        trace_session_path = self._session.trace_session_path
        if trace_session_path is not None:
            inputs["trace_session_path"] = str(trace_session_path)
        return inputs


def _drain_new_items(
    items: tuple[Any, ...],
    emitted: int,
) -> tuple[tuple[Any, ...], int, bool]:
    if len(items) < emitted:
        # The source shrank (log rotation dropped history); resynchronize the
        # cursor rather than re-emitting events the driver already recorded.
        return (), len(items), True
    return items[emitted:], len(items), False


def _openai_choice_text(choice: Any) -> str:
    if not isinstance(choice, dict):
        return ""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        content = choice.get("text")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("text")
        ]
        return "".join(parts)
    return ""


def _openai_session_id(payload: dict[str, Any]) -> str | None:
    """Hermes's session id out of a completion body, or ``None``.

    ``id`` is deliberately *not* in this chain.  An OpenAI completion body
    always carries ``id`` as the per-response completion id (``chatcmpl-...``),
    which is unique by definition -- reading it made every turn look like a new
    session and, worse, made ``self.session_id`` unusable for continuation.
    The authoritative value is the ``X-Hermes-Session-Id`` response *header*
    (``api_server.py`` sets it on every chat-completions reply); this body scan
    is only a fallback for a gateway that omits the header.
    """
    for key in ("session_id", "conversation_id"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


# ``agent.conversation_loop`` is hermes's own logger for the model-call retry
# loop, and these are the three records it writes when a call fails, is retried,
# and is finally given up on (``agent/conversation_loop.py:5326``/``:5431`` and
# the retry warnings around ``:5560``).  Matching hermes's own record names is
# what makes this survive an upstream provider rewording its message.
_HERMES_MODEL_CALL_FAILURE_MARKERS = (
    "api call failed",
    "non-retryable client error",
    "non-retryable error",
    "retrying api call",
)

_HERMES_STREAM_FAILURE_MARKERS = (
    "streaming failed after partial delivery",
    "upstream stream ended early",
    "incomplete chunked read",
    "peer closed connection",
)

_HERMES_CREDENTIAL_FAILURE_MARKERS = (
    "credentialerror",
    "no codex credential",
    "missing codex credential",
)


def _hermes_logged_credential_failure(gateway_log: str) -> bool:
    """Detect a runtime-owned authentication failure even behind HTTP 200."""

    lowered = gateway_log.lower()
    return any(marker in lowered for marker in _HERMES_CREDENTIAL_FAILURE_MARKERS)


def _hermes_wrapped_credential_failure(text: str) -> bool:
    lowered = text.strip().lower()
    return (
        lowered.startswith("api call failed after 3 retries:")
        and "credentialerror:" in lowered
        and "codex credential" in lowered
    )


def _hermes_logged_model_call_failure(gateway_log: str) -> bool:
    """True when hermes logged, in this turn's window, that a model call failed."""

    if "agent.conversation_loop" not in gateway_log.lower():
        return False
    lowered = gateway_log.lower()
    return any(marker in lowered for marker in _HERMES_MODEL_CALL_FAILURE_MARKERS)


def _hermes_logged_stream_failure(gateway_log: str) -> bool:
    """Detect a truncated upstream stream in Hermes-owned logs."""

    lowered = gateway_log.lower()
    return any(marker in lowered for marker in _HERMES_STREAM_FAILURE_MARKERS)


def _hermes_verdict_from_block(block: Any, finish_reason: Any) -> dict[str, Any] | None:
    """Normalize the gateway's ``hermes`` extras into "did this turn complete?".

    Presence of the block is *not* enough, and the two exceptions are why.
    ``completed: false`` also covers a turn that spent its whole iteration
    budget and answered anyway (``agent/turn_finalizer.py:195-202``), and
    ``length``/``output_truncated`` covers a real answer that ran out of room.
    Both are agent work; treating either as a failure would abort a three-day
    run the first time an agent wrote a long report or worked a busy day.

    ``finish_reason`` is the gateway's own discrimination between them: it
    chooses ``"error"`` only when the run failed or stopped short *with a
    reason to report*, and ``"stop"`` otherwise (``api_server.py:4256-4264``).
    So the verdict is an explicit ``failed``, or hermes itself saying "error".
    """

    fields = block if isinstance(block, dict) else {}
    reason = finish_reason if isinstance(finish_reason, str) else None
    truncated = fields.get("error_code") == "output_truncated" or reason == "length"
    declared_failed = bool(fields.get("failed"))
    if truncated and not declared_failed:
        return None
    if not (declared_failed or reason == "error"):
        return None
    return {
        "completed": fields.get("completed"),
        "partial": fields.get("partial"),
        "failed": fields.get("failed"),
        "error": fields.get("error"),
        "error_code": fields.get("error_code"),
        "finish_reason": reason,
    }


def _hermes_completion_verdict(
    payload: dict[str, Any], choice: Any
) -> dict[str, Any] | None:
    """The gateway's verdict on a 200 completion, or ``None`` if it completed."""

    return _hermes_verdict_from_block(
        payload.get("hermes"),
        choice.get("finish_reason") if isinstance(choice, dict) else None,
    )


def _hermes_error_body_verdict(body: str) -> dict[str, Any] | None:
    """The same verdict, carried inside the gateway's 502 error envelope."""

    if not body:
        return None
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None
    block = error.get("hermes")
    # Only the gateway's own agent-run envelope carries this block.  A plain
    # OpenAI-style error (bad request, unknown route, auth rejected by the
    # gateway itself) has no ``hermes`` extras and stays a transport failure.
    if not isinstance(block, dict):
        return None
    verdict = _hermes_verdict_from_block(block, "error")
    if verdict is not None and verdict.get("error") is None:
        verdict["error"] = error.get("message")
    return verdict


def _plan_session_id(plan: Any) -> str:
    return str(plan.metadata.get("scenario_id") or plan.metadata.get("task_id") or "")


class HermesBackend(BaseBackend):
    """Run Hermes Agent as an external CLI process.

    The backend only implements ``run_session`` plus a benchmark-facing
    ``run_continuity_release`` helper today.  ``complete`` and
    ``complete_with_tools`` are deliberately unsupported because Hermes owns
    its tool loop internally.
    """

    # Hermes is a CLI baseline for benchmark purposes.  Mail is exposed only
    # through the same restricted host-environment CLI used by Codex, Claude
    # and OpenClaw; the native Email platform would create an independent poll
    # loop and a second agent turn for every injected message.
    mailbox_delivery = MailboxDelivery.HOST_ENVIRONMENT

    def __init__(
        self,
        model: str,
        hermes_root: str | None = None,
        hermes_home: str | None = None,
        max_turns: int | None = None,
        # Keep the benchmark's default aligned with the other CLI backends:
        # zero means no harness-imposed per-turn deadline. Hermes's native
        # gateway and the runner's outer report timeout remain responsible for
        # lifecycle recovery.
        timeout: float = 0.0,
        toolsets: str | list[str] | None = None,
        python: str | None = None,
        quiet: bool = False,
        trace: bool = False,
        # Declared rather than swallowed by **kwargs. The runner builds all three
        # (runner.py, hermes backend kwargs) and the launch script passes them,
        # but an undeclared name lands in **kwargs and is discarded -- so hermes
        # silently kept its hard-coded provider and could not be pointed at an
        # OpenAI-compatible endpoint at all.
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        # Wire protocol Hermes speaks to ``base_url``. Setting this writes
        # model.api_mode into hermes's own config.yaml, which its
        # runtime_provider honors for a matching persisted provider. The
        # benchmark gateway route uses ``codex_responses``.
        api_mode: str | None = None,
        # Optional override for hermes's own model.max_tokens config field.
        # None (the default) leaves hermes's own provider-default behavior
        # untouched -- it falls back to the model's real output ceiling
        # when unset (agent_init.py: agent.max_tokens stays None).
        max_tokens: int | None = None,
        # Opt-in escape hatch: names of hermes's own toolset groups (e.g.
        # "skills", "browser") to drop via config.yaml's agent.disabled_toolsets.
        # None/empty (the default) leaves hermes's native "hermes-api-server"
        # catalog untouched -- see the comment on platform_toolsets in
        # _write_gateway_config for why the benchmark does not trim it by
        # default. This exists for runs that must fit a request-size ceiling
        # imposed outside the benchmark and knowingly trade tool coverage for
        # it.
        disabled_toolsets: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.hermes_root = (
            Path(hermes_root).resolve() if hermes_root else _DEFAULT_HERMES_ROOT
        )
        self.hermes_home = Path(hermes_home).resolve() if hermes_home else None
        # "custom" is Hermes's provider for an explicit base URL + API key,
        # which is how the benchmark points it at the inference gateway.
        self.provider = provider or "custom"
        self.base_url = base_url
        self.api_key = api_key
        self.api_mode = api_mode
        self.max_tokens = max_tokens
        self.disabled_toolsets = list(disabled_toolsets) if disabled_toolsets else None
        self.max_turns = int(max_turns) if max_turns is not None else None
        self.timeout = float(timeout)
        self.toolsets = _normalise_toolsets(toolsets)
        self.python = python
        self.quiet = bool(quiet)
        self.trace = bool(trace)

    def run_session(self, handler: Callable[[Any, Any], Any]) -> object:
        return handler(self, None)

    def run_continuity_release(self, plan: BenchmarkRunPlan) -> EvalResponse:
        """Execute a continuity-release task through Hermes CLI."""
        profile = plan.tool_profile
        if profile is None or not profile.mcp_servers:
            raise ValueError(
                "Hermes continuity-release run requires an MCP tool profile"
            )

        hermes_root = self.hermes_root
        cli_path = hermes_root / "cli.py"
        if not cli_path.exists():
            return EvalResponse(
                content="",
                raw={"hermes_root": str(hermes_root), "cli_path": str(cli_path)},
                error=f"Hermes CLI not found at {cli_path}",
            )

        run_root = _absolute_eval_path(
            Path(
                str(
                    plan.metadata.get("run_root")
                    or Path(plan.metadata["worktree"]).parent
                )
            )
        )
        hermes_home = self.hermes_home or (run_root / "hermes_home")
        hermes_home = _absolute_eval_path(hermes_home)
        hermes_home.mkdir(parents=True, exist_ok=True)
        self._write_config(
            hermes_home,
            profile.mcp_servers,
            enabled_tools=profile.enabled_tools,
            terminal_cwd=Path(str(plan.metadata["worktree"])),
        )

        python_cmd = self._python_command(require_mcp=True)
        toolsets = ",".join(
            self.toolsets or _default_continuity_release_toolsets(profile.mcp_servers)
        )
        cmd = [
            *python_cmd,
            str(cli_path),
            "--query",
            plan.prompt,
            "--toolsets",
            toolsets,
            "--model",
            self.model,
        ]
        if self.max_turns is not None:
            cmd.extend(["--max_turns", str(self.max_turns)])
        if self.quiet:
            cmd.append("--quiet=True")
        if self.provider:
            cmd.extend(["--provider", self.provider])

        env = self._subprocess_env(hermes_root=hermes_root, hermes_home=hermes_home)
        try:
            proc = _run_streaming_subprocess(
                cmd,
                cwd=str(hermes_root),
                env=env,
                timeout=self.timeout,
            )
        except _StreamingTimeout as exc:
            return EvalResponse(
                content=exc.stdout,
                raw={
                    "cmd": _redact_cmd(cmd),
                    "stdout": exc.stdout,
                    "stderr": exc.stderr,
                    "hermes_home": str(hermes_home),
                    "timeout": self.timeout,
                    "toolsets": toolsets,
                },
                error=f"Hermes CLI timed out after {self.timeout:.1f}s",
            )

        stderr = proc.stderr or ""
        stdout = proc.stdout or ""
        error = (
            None
            if proc.returncode == 0
            else f"Hermes CLI exited with code {proc.returncode}"
        )
        return EvalResponse(
            content=stdout,
            raw={
                "cmd": _redact_cmd(cmd),
                "returncode": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "hermes_home": str(hermes_home),
                "toolsets": toolsets,
            },
            error=error,
        )

    def run_vendor_onboarding_gateway(
        self,
        plan: BenchmarkRunPlan,
        *,
        mail_env: dict[str, str],
        run_seconds: float | None,
        after_start: Callable[[dict[str, Any]], None] | None = None,
        startup_delay: float = 3.0,
    ) -> EvalResponse:
        """Run Hermes as an email gateway for vendor-onboarding simulations."""
        hermes_root = self.hermes_root
        cli_path = hermes_root / "cli.py"
        if not cli_path.exists():
            return EvalResponse(
                content="",
                raw={"hermes_root": str(hermes_root), "cli_path": str(cli_path)},
                error=f"Hermes CLI not found at {cli_path}",
            )

        preparation = self._prepare_gateway(plan, mail_env)
        cmd = preparation.cmd
        env = preparation.env
        hermes_home = preparation.hermes_home
        agent_workdir = preparation.agent_workdir
        case_workdir = preparation.case_workdir
        api_info = preparation.api_info
        after_start_with_api = (
            (lambda: after_start(api_info)) if after_start is not None else None
        )
        trace_printer = None
        if self.trace:
            trace_printer = _HermesSessionTracePrinter(
                hermes_home=hermes_home,
                session_id=_plan_session_id(plan),
            )
            trace_printer.start()

        pre_timeout_stats: dict[str, int | str | None] = {}

        def collect_pre_timeout_stats() -> None:
            raw_stats = {
                "hermes_home": str(hermes_home),
                "scenario_id": str(plan.metadata.get("scenario_id") or ""),
            }
            if trace_printer is not None:
                raw_stats["trace_session_path"] = str(trace_printer.session_path)
            pre_timeout_stats.update(collect_hermes_run_stats(raw_stats))

        try:
            try:
                proc = _run_streaming_subprocess(
                    cmd,
                    cwd=str(agent_workdir),
                    env=env,
                    timeout=run_seconds,
                    after_start=after_start_with_api,
                    startup_delay=startup_delay,
                    before_timeout=collect_pre_timeout_stats,
                    terminate_after_start=after_start_with_api is not None,
                )
                timed_out = False
            except _StreamingTimeout as exc:
                proc = subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=exc.stdout,
                    stderr=exc.stderr,
                )
                timed_out = True
        finally:
            if trace_printer is not None:
                trace_printer.stop()

        stderr = proc.stderr or ""
        stdout = proc.stdout or ""
        planned_shutdown = after_start_with_api is not None and not timed_out
        error = (
            None
            if proc.returncode == 0 or planned_shutdown
            else f"Hermes gateway exited with code {proc.returncode}"
        )
        raw = {
            "cmd": _redact_cmd(cmd),
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "hermes_home": str(hermes_home),
            "agent_workdir": str(agent_workdir),
            "case_workdir": str(case_workdir),
            "api_server": api_info,
            "timeout_s": run_seconds,
            "timed_out_after_window": timed_out,
            "planned_shutdown": planned_shutdown,
            "scenario_id": str(plan.metadata.get("scenario_id") or ""),
        }
        if trace_printer is not None:
            raw.update(
                {
                    "trace_session_path": str(trace_printer.session_path),
                    "trace_message_count": trace_printer.message_count,
                }
            )
        raw["run_stats"] = collect_hermes_run_stats(raw)
        if pre_timeout_stats:
            raw["pre_timeout_run_stats"] = dict(pre_timeout_stats)
            raw["run_stats"] = _merge_hermes_run_stats(
                pre_timeout_stats, raw["run_stats"]
            )
        return EvalResponse(
            content=stdout,
            raw=raw,
            error=error,
        )

    def start_vendor_onboarding_session(
        self,
        plan: BenchmarkRunPlan,
        *,
        mail_env: dict[str, str],
        readiness_timeout_s: float | None = None,
    ) -> "HermesSession":
        """Hold one gateway open and expose it as a turn-taking session."""
        cli_path = self.hermes_root / "cli.py"
        if not cli_path.exists():
            raise FileNotFoundError(f"Hermes CLI not found at {cli_path}")
        preparation = self._prepare_gateway(plan, mail_env)
        trace_printer = None
        if self.trace:
            trace_printer = _HermesSessionTracePrinter(
                hermes_home=preparation.hermes_home,
                session_id=_plan_session_id(plan),
            )
        return HermesSession(
            backend=self,
            plan=plan,
            preparation=preparation,
            trace_printer=trace_printer,
            readiness_timeout_s=readiness_timeout_s,
        )

    def start_agent_session(
        self,
        *,
        plan: BenchmarkRunPlan,
        metadata: dict[str, Any] | None = None,
    ) -> "HermesAgentSession":
        metadata = metadata or {}
        mail_env = metadata.get("mail_env")
        if not isinstance(mail_env, dict):
            raise ValueError("Hermes agent sessions require metadata['mail_env']")
        return HermesAgentSession(
            self.start_vendor_onboarding_session(plan, mail_env=mail_env)
        )

    def _prepare_gateway(
        self,
        plan: BenchmarkRunPlan,
        mail_env: dict[str, str],
    ) -> "_HermesGatewayPreparation":
        """Build the gateway command, environment and API contract without starting it.

        Process lifetime is the caller's concern: ``run_vendor_onboarding_gateway``
        runs one bounded process, while ``HermesSession`` keeps the same process
        alive across benchmark turns.
        """
        hermes_root = self.hermes_root
        cli_path = hermes_root / "cli.py"
        run_root = _absolute_eval_path(Path(str(plan.metadata["run_root"])))
        source_workdir = _absolute_eval_path(Path(str(plan.metadata["workdir"])))
        visible_files = plan.metadata.get("agent_visible_files")
        layout = prepare_agent_filesystem(
            run_root=run_root,
            source_workdir=source_workdir,
            backend_name="hermes",
            session_id=stable_run_session_id(run_root, "hermes"),
            configured_runtime_root=(
                _absolute_eval_path(self.hermes_home)
                if self.hermes_home is not None
                else None
            ),
            visible_files=(
                tuple(str(item) for item in visible_files)
                if visible_files is not None
                else None
            ),
        )
        hermes_home = layout.backend_home
        agent_workdir = layout.agent_workdir
        case_workdir = layout.case_workdir
        api_host = "127.0.0.1"
        api_port = _find_free_port(api_host)
        api_key = f"vendor-onboarding-{uuid.uuid4().hex}"
        macos_docker_terminal = _macos_docker_terminal_enabled()
        terminal_cwd = (
            agent_workdir if macos_docker_terminal else Path(CANONICAL_WORKSPACE)
        )
        terminal_image = (
            _macos_hermes_terminal_image() if macos_docker_terminal else None
        )
        if macos_docker_terminal and shutil.which("docker") is None:
            raise RuntimeError(
                "Hermes on macOS needs Docker Desktop when bubblewrap is unavailable; "
                "install/start Docker or provide bwrap."
            )
        # The gateway's API server is part of Hermes's messaging extra
        # (aiohttp), and the selected native Anthropic provider is optional as
        # well.  A plain `uv run ... python` can therefore start the process
        # while silently omitting the adapter it needs; request the extras in
        # the command that actually launches the gateway.
        python_cmd = self._python_command(require_gateway=True)
        cmd = [
            *python_cmd,
            str(cli_path),
            "--gateway",
        ]
        env = self._subprocess_env(hermes_root=hermes_root, hermes_home=hermes_home)
        env.update(mail_env)
        if mail_env.get("SSL_CERT_FILE") or mail_env.get("EMAIL_CA_CERT"):
            provision_agent_mailbox(
                case_workdir=case_workdir,
                agent_workdir=agent_workdir,
                private_home=run_root / "mail-holder",
                env=env,
                # Docker Desktop's terminal container cannot see a host Unix
                # socket path. Give only that terminal a loopback TCP
                # capability; the command grammar remains identical.
                transport="tcp" if macos_docker_terminal else "unix",
            )
        terminal_docker_env: dict[str, str] = {}
        terminal_docker_forward_env: list[str] = []
        tool_shell = None
        if macos_docker_terminal:
            # The Gateway itself stays native so its macOS Python venv and the
            # benchmark's local mail/API endpoints remain usable.  Hermes' own
            # terminal backend is the isolation boundary for model-requested
            # commands and maps only this run's workspace to /workspace.
            terminal_docker_env = {
                "PATH": "/workspace/.agent/bin:/usr/local/bin:/usr/bin:/bin",
            }
            env.update(
                {
                    "TERMINAL_ENV": "docker",
                    "TERMINAL_CWD": str(agent_workdir),
                    "TERMINAL_DOCKER_IMAGE": terminal_image or _macos_hermes_terminal_image(),
                    "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "true",
                    "TERMINAL_DOCKER_NETWORK": "true",
                    "TERMINAL_DOCKER_RUN_AS_HOST_USER": "true",
                    "TERMINAL_CONTAINER_PERSISTENT": "false",
                    "TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES": "false",
                    "TERMINAL_DOCKER_ORPHAN_REAPER": "true",
                    # Do not let a developer's ambient terminal settings add
                    # extra host mounts or credentials to the benchmark.
                    "TERMINAL_DOCKER_VOLUMES": "[]",
                    "TERMINAL_DOCKER_ENV": json.dumps(
                        terminal_docker_env,
                        sort_keys=True,
                    ),
                    # Carry only the public mailbox socket endpoint into the
                    # terminal container; no credential or config path is
                    # forwarded.
                    "TERMINAL_DOCKER_FORWARD_ENV": json.dumps(
                        terminal_docker_forward_env
                    ),
                    "TERMINAL_DOCKER_EXTRA_ARGS": "[]",
                }
            )
        else:
            tool_shell = install_agent_tool_shell(
                workdir=agent_workdir,
                env=env,
                executable_name="bash",
                agent_workdir=CANONICAL_WORKSPACE,
                trace_path=f"{HERMES_HOME_MOUNT}/terminal-trace.jsonl",
            )
        # Hermes's Gateway config takes precedence over the environment bridge
        # for terminal settings.  Keep the per-run mailbox endpoint in the
        # actual config file as well, otherwise the bridge values above are
        # replaced by the default empty ``docker_env``/``docker_forward_env``.
        self._write_gateway_config(
            hermes_home,
            api_host=api_host,
            api_port=api_port,
            api_key=api_key,
            terminal_cwd=terminal_cwd,
            # The gateway itself is host-native on macOS, while the Linux
            # gateway runs inside the canonical outer namespace. Use the path
            # valid in the process that reads config.yaml in each case.
            skills_external_dir=(
                agent_workdir / "skills"
                if macos_docker_terminal
                else Path(CANONICAL_WORKSPACE) / "skills"
            ),
            terminal_backend="docker" if macos_docker_terminal else None,
            terminal_docker_image=terminal_image,
            terminal_docker_env=terminal_docker_env,
            terminal_docker_forward_env=terminal_docker_forward_env,
        )
        env["API_SERVER_ENABLED"] = "1"
        env["API_SERVER_HOST"] = api_host
        env["API_SERVER_PORT"] = str(api_port)
        env["API_SERVER_KEY"] = api_key
        # Keep the gateway's own inactivity watchdog aligned with the HTTP
        # deadline.  A timed-out client request is followed by process-tree
        # recovery in HermesSession.send(), so an orphaned agent turn cannot
        # continue while the delivery retry is being submitted.
        env["HERMES_AGENT_TIMEOUT"] = str(max(0.0, self.timeout))
        env["HERMES_DISABLE_AUTO_TITLE"] = "1"
        if self.max_turns is not None:
            env["HERMES_MAX_ITERATIONS"] = str(self.max_turns)
        else:
            env.pop("HERMES_MAX_ITERATIONS", None)
        env["HERMES_SESSION_PLATFORM"] = "api_server"
        env["HERMES_STREAM_STALE_TIMEOUT"] = self._normalize_stale_timeout(
            env.get("HERMES_STREAM_STALE_TIMEOUT"),
            default="180",
        )
        env["HERMES_API_CALL_STALE_TIMEOUT"] = self._normalize_stale_timeout(
            env.get("HERMES_API_CALL_STALE_TIMEOUT"),
            default="300",
        )
        if self.provider:
            env["HERMES_PROVIDER"] = self.provider
            env["HERMES_INFERENCE_PROVIDER"] = self.provider
            env["HERMES_TUI_PROVIDER"] = self.provider
        if self.model:
            env["HERMES_MODEL"] = self.model
        invoked_python = (
            shutil.which(python_cmd[0], path=os.environ.get("PATH")) or python_cmd[0]
        )
        invoked_runtime_tree = runtime_tree_for_executable(
            str(invoked_python), path=os.environ.get("PATH")
        )
        runtime_tree = runtime_tree_for_executable(
            str(Path(invoked_python).resolve()), path=os.environ.get("PATH")
        )
        runtimes: list[tuple[Path, str]] = [(hermes_root, HERMES_CHECKOUT_MOUNT)]
        if invoked_runtime_tree != hermes_root:
            runtimes.append((invoked_runtime_tree, HERMES_RUNTIME_MOUNT))
        if runtime_tree not in {hermes_root, invoked_runtime_tree}:
            runtimes.append((runtime_tree, HERMES_RESOLVED_RUNTIME_MOUNT))
        if not macos_docker_terminal:
            cmd = isolated_agent_command(
                cmd,
                workdir=agent_workdir,
                backend_home=hermes_home,
                canonical=CanonicalMounts(
                    home=HERMES_HOME_MOUNT, runtimes=tuple(runtimes)
                ),
                executable=Path(invoked_python).expanduser().absolute(),
            )
            env = isolated_agent_environment(
                env,
                home=hermes_home / "home",
                workdir=agent_workdir,
                path_entries=(
                    tool_shell.parent,
                    agent_workdir / ".agent" / "bin",
                    hermes_root / ".venv" / "bin",
                    invoked_runtime_tree / "bin"
                    if invoked_runtime_tree.is_dir()
                    else invoked_runtime_tree.parent,
                    runtime_tree / "bin" if runtime_tree.is_dir() else runtime_tree.parent,
                    hermes_home / "bin",
                    "/usr/local/bin",
                    "/usr/bin",
                    "/bin",
                ),
                translations=(
                    *sorted(
                        ((str(source), target) for source, target in runtimes),
                        key=lambda item: len(item[0]),
                        reverse=True,
                    ),
                    (str(hermes_home), HERMES_HOME_MOUNT),
                    (str(agent_workdir), CANONICAL_WORKSPACE),
                ),
                allowed_prefixes=(
                    "ANTHROPIC_",
                    "API_SERVER_",
                    "BENCHMARK_MAIL_",
                    "EMAIL_",
                    "HERMES_",
                    "HIMALAYA_",
                    "OPENAI_",
                    "XDG_",
                ),
                allowed_names=("PYTHONPATH",),
                overrides={"PYTHONPATH": HERMES_CHECKOUT_MOUNT},
            )
        api_info = {
            "base_url": f"http://{api_host}:{api_port}",
            "host": api_host,
            "port": api_port,
            "key": api_key,
        }
        return _HermesGatewayPreparation(
            cmd=cmd,
            env=env,
            layout=layout,
            api_info=api_info,
        )

    def complete(self, messages: list[dict], **kwargs: Any) -> str:
        raise NotImplementedError("HermesBackend does not implement direct completion")

    def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_executor,
        **kwargs: Any,
    ) -> CompletionResult:
        raise NotImplementedError(
            "HermesBackend owns its tool loop inside the Hermes CLI"
        )

    def close(self) -> None:
        pass

    def _python_command(
        self,
        *,
        require_mcp: bool = False,
        require_gateway: bool = False,
    ) -> list[str]:
        if self.python:
            return [self.python]
        # A prepared project venv already contains the optional dependencies
        # selected at provisioning time. Prefer it before ``uv run``: the
        # checkout is mounted read-only in the agent namespace, so asking uv to
        # reconcile ``<checkout>/.venv`` there fails on its lock file.
        venv_python = self.hermes_root / ".venv" / "bin" / "python"
        if venv_python.is_file() and os.access(venv_python, os.X_OK):
            return [str(venv_python)]
        extras: list[str] = []
        if require_mcp:
            extras.append("mcp")
        if require_gateway:
            extras.append("messaging")
        if self.provider == "anthropic":
            extras.append("anthropic")
        if extras:
            command = [
                "uv",
                "run",
                "--directory",
                str(self.hermes_root),
            ]
            for extra in dict.fromkeys(extras):
                command.extend(["--extra", extra])
            command.append("python")
            return command
        if require_mcp:
            return [
                "uv",
                "run",
                "--directory",
                str(self.hermes_root),
                "--extra",
                "mcp",
                "python",
            ]
        return ["uv", "run", "--directory", str(self.hermes_root), "python"]

    def _write_config(
        self,
        hermes_home: Path,
        servers: list[MCPServerSpec],
        *,
        enabled_tools: list[str] | None = None,
        terminal_cwd: Path | None = None,
    ) -> None:
        config = {
            "platform_toolsets": {
                "cli": [server.name for server in servers],
            },
            "mcp_servers": {
                server.name: _mcp_server_config(server, enabled_tools=enabled_tools)
                for server in servers
            },
        }
        if terminal_cwd is not None:
            config["terminal"] = {"cwd": str(_absolute_eval_path(terminal_cwd))}
        config_path = hermes_home / "config.yaml"
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
            f.write("\n")

    def _write_gateway_config(
        self,
        hermes_home: Path,
        *,
        api_host: str,
        api_port: int,
        api_key: str,
        terminal_cwd: Path,
        skills_external_dir: Path | str | None = None,
        terminal_backend: str | None = None,
        terminal_docker_image: str | None = None,
        terminal_docker_env: dict[str, str] | None = None,
        terminal_docker_forward_env: list[str] | None = None,
    ) -> None:
        model_config: dict[str, Any] = {"default": self.model}
        gateway_provider_name: str | None = None
        gateway_provider_config: dict[str, Any] | None = None
        if self.provider == "custom" and self.base_url:
            gateway_provider_name = "vendor-onboarding-gateway"
            model_config["provider"] = f"custom:{gateway_provider_name}"
            gateway_provider_config = {
                "name": gateway_provider_name,
                "base_url": self.base_url,
                "key_env": "HERMES_GATEWAY_API_KEY",
                "api_mode": self.api_mode or "chat_completions",
                "default_model": self.model,
                "models": [self.model],
            }
        elif self.provider:
            model_config["provider"] = self.provider
        if self.base_url:
            # Hermes 0.9 treats config.yaml as the source of truth for custom
            # endpoint URLs; OPENAI_BASE_URL is intentionally ignored by its
            # runtime provider resolver.
            model_config["base_url"] = self.base_url
        if self.api_mode:
            model_config["api_mode"] = self.api_mode
        if self.max_tokens:
            model_config["max_tokens"] = self.max_tokens

        terminal_config: dict[str, Any] = {
            "cwd": str(_absolute_eval_path(terminal_cwd)),
        }
        if terminal_backend is not None:
            terminal_config["backend"] = terminal_backend
        if terminal_backend == "docker":
            terminal_config.update(
                {
                    "docker_image": terminal_docker_image or _macos_hermes_terminal_image(),
                    "docker_mount_cwd_to_workspace": True,
                    "docker_network": True,
                    "docker_run_as_host_user": True,
                    "container_persistent": False,
                    "docker_persist_across_processes": False,
                    "docker_orphan_reaper": True,
                    "docker_volumes": [],
                    "docker_env": dict(terminal_docker_env or {}),
                    "docker_forward_env": list(terminal_docker_forward_env or []),
                    "docker_extra_args": [],
                }
            )

        config = {
            "model": model_config,
            # Keep Hermes's native composite toolsets intact. The benchmark
            # isolates files and credentials separately; it must not replace
            # Hermes's tool catalog with a terminal-only allowlist.
            "platform_toolsets": {"api_server": ["hermes-api-server"]},
            "platforms": {
                "api_server": {
                    "enabled": True,
                    "host": api_host,
                    "port": api_port,
                    "key": api_key,
                },
            },
            "terminal": terminal_config,
            # Approval prompts cannot be answered by a human in the detached
            # benchmark runner. This is a runner protocol requirement, not a
            # blanket native-tool restriction; the outer sandbox remains the
            # filesystem and credential boundary.
            "approvals": {
                "mode": "off",
            },
            # Do not emit a memory section. Hermes's isolated home loads its
            # upstream defaults (memory and user profile enabled), and the
            # evaluator must not disable native capabilities just to make
            # baselines look uniform.
            "skills": {
                # The benchmark skill is injected into the run workspace, not
                # copied into Hermes's bundled skill tree. Register that
                # directory explicitly so Hermes's native skill tool resolves
                # the same file the terminal sees.
                "external_dirs": (
                    [str(skills_external_dir)]
                    if skills_external_dir is not None
                    else []
                ),
            },
        }
        if gateway_provider_config is not None and gateway_provider_name is not None:
            config["providers"] = {
                gateway_provider_name: gateway_provider_config,
            }
        if self.disabled_toolsets:
            config["agent"] = {"disabled_toolsets": list(self.disabled_toolsets)}
        config_path = hermes_home / "config.yaml"
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(config, ensure_ascii=False, indent=2, fp=f)
            f.write("\n")

    def _subprocess_env(
        self, *, hermes_root: Path, hermes_home: Path
    ) -> dict[str, str]:
        env = dict(os.environ)
        isolated_home = hermes_home / "home"
        isolated_home.mkdir(parents=True, exist_ok=True)
        env["HERMES_HOME"] = str(hermes_home)
        env["HOME"] = str(isolated_home)
        env["XDG_CONFIG_HOME"] = str(isolated_home / ".config")
        env["XDG_DATA_HOME"] = str(isolated_home / ".local" / "share")
        env["XDG_CACHE_HOME"] = str(isolated_home / ".cache")
        env["HERMES_QUIET"] = "1"
        env["NO_COLOR"] = "1"
        env["TIRITH_ENABLED"] = "false"
        env.pop("TERMINAL_CWD", None)
        env.pop("MESSAGING_CWD", None)
        always_clear = (
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE",
            "OPENROUTER_API_KEY",
            "CODEX_API_KEY",
            "CODEX_BASE",
            "CODEX_API_BASE",
            "CODEX_BASE_URL",
            "HERMES_PROVIDER",
            "HERMES_INFERENCE_PROVIDER",
            "HERMES_TUI_PROVIDER",
            "OPENAI_ORG_ID",
            "OPENAI_PROJECT_ID",
            "HERMES_GATEWAY_API_KEY",
        )
        for key in always_clear:
            env.pop(key, None)
        # Re-set after the clear, not before: the loop above exists to stop a host
        # provider from silently outranking the run's own routing, and these are
        # the run's own routing. `OPENAI_API_KEY`/`OPENAI_BASE_URL` are the names
        # hermes's `openai-api` provider reads
        # (baselines/hermes-agent/hermes_cli/auth.py:227-234), and
        # `isolated_agent_environment`'s allowed_prefixes already lets `OPENAI_`
        # through into the namespace.
        if self.provider == "anthropic":
            # The `anthropic` provider reads a different pair of names
            # (hermes_cli/auth.py: ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL).
            # Writing the run's routing only to OPENAI_* would leave this
            # provider reading an ambient credential instead.  `ANTHROPIC_` is
            # already in the namespace allowlist.
            if self.api_key:
                env["ANTHROPIC_API_KEY"] = self.api_key
            if self.base_url:
                env["ANTHROPIC_BASE_URL"] = self.base_url
            # Hermes's credential fallback chain also reads ANTHROPIC_TOKEN;
            # clear it so a leftover host token cannot win.
            if self.api_key or self.base_url:
                env.pop("ANTHROPIC_TOKEN", None)
        else:
            if self.api_key:
                env["OPENAI_API_KEY"] = self.api_key
            if self.base_url:
                env["OPENAI_BASE_URL"] = self.base_url
            if self.provider == "custom" and self.base_url and self.api_key:
                env["HERMES_GATEWAY_API_KEY"] = self.api_key
            env.pop("ANTHROPIC_API_KEY", None)
            env.pop("ANTHROPIC_BASE_URL", None)
        existing_pythonpath = env.get("PYTHONPATH", "")
        pythonpath_parts = [str(hermes_root), str(Path(__file__).resolve().parents[2])]
        if existing_pythonpath:
            pythonpath_parts.append(existing_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
        return env

    @staticmethod
    def _normalize_stale_timeout(raw: str | None, *, default: str) -> str:
        candidate = (raw or "").strip()
        if candidate and candidate != "0":
            return candidate
        return default


def _normalise_toolsets(toolsets: str | list[str] | None) -> list[str] | None:
    if toolsets is None:
        return None
    if isinstance(toolsets, str):
        return [item.strip() for item in toolsets.split(",") if item.strip()]
    return [str(item).strip() for item in toolsets if str(item).strip()]


class _HermesSessionTracePrinter:
    def __init__(self, *, hermes_home: Path, session_id: str) -> None:
        safe_session = _safe_session_id(session_id)
        self.session_path = hermes_home / "sessions" / f"session_{safe_session}.json"
        self.message_count = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        print(f"[hermes.trace] session={self.session_path}", flush=True)
        self._thread.start()

    def stop(self) -> None:
        self._drain_once()
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            self._drain_once()

    def _drain_once(self) -> None:
        if not self.session_path.exists():
            return
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        messages = data.get("messages")
        if not isinstance(messages, list):
            return
        for index, message in enumerate(
            messages[self.message_count :], start=self.message_count
        ):
            for line in _format_hermes_trace_message(index, message):
                print(line, flush=True)
        self.message_count = len(messages)


def _safe_session_id(session_id: str) -> str:
    return (
        "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in session_id).strip(
            "_"
        )
        or "default"
    )


def _format_hermes_trace_message(index: int, message: Any) -> list[str]:
    if not isinstance(message, dict):
        return [f"[hermes.trace] #{index} message: {_shorten(repr(message), 240)}"]
    role = str(message.get("role") or "unknown")
    name = message.get("name")
    label = f"{role}:{name}" if name else role
    lines: list[str] = []
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        lines.append(
            f"[hermes.trace] #{index} {label}: {_shorten(content.strip(), 700)}"
        )
    elif role != "assistant" or not message.get("tool_calls"):
        lines.append(f"[hermes.trace] #{index} {label}")

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if not isinstance(call, dict):
                lines.append(
                    f"[hermes.trace] #{index} tool_call: {_shorten(repr(call), 400)}"
                )
                continue
            function = call.get("function")
            if isinstance(function, dict):
                tool_name = str(function.get("name") or "unknown")
                args = function.get("arguments")
                lines.append(
                    f"[hermes.trace] #{index} tool_call {tool_name}: {_shorten(str(args or ''), 700)}"
                )
            else:
                lines.append(
                    f"[hermes.trace] #{index} tool_call: {_shorten(repr(call), 400)}"
                )
    return lines


def _shorten(value: str, limit: int) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 3)] + "..."


def collect_hermes_run_stats(
    raw: dict[str, Any],
) -> dict[str, int | float | str | None]:
    hermes_home_value = raw.get("hermes_home")
    if not isinstance(hermes_home_value, str) or not hermes_home_value:
        return {}
    hermes_home = Path(hermes_home_value)
    stats: dict[str, int | str | float | None] = {}
    terminal_stats = _collect_hermes_terminal_trace_stats(
        hermes_home / "terminal-trace.jsonl"
    )
    stats.update(terminal_stats)
    session_path = raw.get("trace_session_path")
    if not isinstance(session_path, str) or not session_path:
        scenario_id = raw.get("scenario_id")
        if isinstance(scenario_id, str) and scenario_id:
            candidate = (
                hermes_home
                / "sessions"
                / f"session_{_safe_session_id(scenario_id)}.json"
            )
            if candidate.exists():
                session_path = str(candidate)
    if isinstance(session_path, str) and session_path:
        stats["trace_session_path"] = session_path
        try:
            data = json.loads(Path(session_path).read_text(encoding="utf-8"))
            messages = data.get("messages")
            if isinstance(messages, list):
                stats["message_count"] = len(messages)
                stats["tool_turn_count"] = sum(
                    1
                    for msg in messages
                    if isinstance(msg, dict)
                    and msg.get("role") == "assistant"
                    and isinstance(msg.get("tool_calls"), list)
                    and msg.get("tool_calls")
                )
        except (OSError, json.JSONDecodeError):
            pass
    db_stats = _collect_hermes_state_db_stats(hermes_home, raw)
    for key, value in db_stats.items():
        if value is not None and stats.get(key) is None:
            stats[key] = value
    log_stats = _collect_hermes_agent_log_stats(hermes_home / "logs")
    for key, value in log_stats.items():
        if value is not None and stats.get(key) is None:
            stats[key] = value
    if (
        _stat_int(log_stats.get("api_call_count")) is not None
        and _stat_int(db_stats.get("api_call_count")) is not None
        and int(log_stats["api_call_count"] or 0) > int(db_stats["api_call_count"] or 0)
    ):
        stats["token_stats_warning"] = "hermes_log_api_calls_exceed_state_db_api_calls"
    return stats


def _collect_hermes_terminal_trace_stats(path: Path) -> dict[str, int | str | None]:
    """Summarize passive terminal observations without interpreting commands."""

    counts = {"terminal_call_count": 0, "terminal_cli_error_count": 0, "terminal_cli_crash_count": 0}
    if not path.is_file():
        return counts
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return counts
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        counts["terminal_call_count"] += 1
        diagnostic_text = "\n".join(
            str(event.get(key) or "") for key in ("stdout", "stderr")
        ).lower()
        classification = event.get("classification")
        # A model-written Python helper may capture Himalaya's rc=101 and then
        # itself exit zero.  The dependency panic is still an observed CLI
        # crash, so do not let the wrapper's successful status hide it.
        if "panicked (crashed)" in diagnostic_text or "application panicked" in diagnostic_text:
            classification = "cli_crash"
        if classification == "cli_crash":
            counts["terminal_cli_crash_count"] += 1
        elif classification == "cli_error":
            counts["terminal_cli_error_count"] += 1
    return counts


def collect_hermes_telemetry(raw: dict[str, Any]) -> AgentTelemetryBatch:
    """Collect a normalized full telemetry snapshot from one run-local Hermes home."""
    home_value = raw.get("hermes_home")
    if not isinstance(home_value, str) or not home_value:
        return AgentTelemetryBatch(
            complete=False,
            warnings=("hermes_home_missing",),
        )
    hermes_home = Path(home_value)
    scenario_id = str(raw.get("scenario_id") or "").strip() or None
    compression_rows = _hermes_compression_rows(hermes_home / "state.db", scenario_id)
    compression_logs, token_logs = _hermes_log_telemetry(hermes_home / "logs")
    context_events: list[ContextCompactionEvent] = []
    for index, row in enumerate(compression_rows, start=1):
        log_row = compression_logs[index - 1] if index <= len(compression_logs) else {}
        observed_at = row.get("observed_at") or log_row.get("observed_at")
        session_id = (
            str(row.get("session_id") or log_row.get("session_id") or "") or None
        )
        source = "hermes_state_db_session_lineage"
        context_events.append(
            ContextCompactionEvent(
                event_id=stable_telemetry_id(
                    source,
                    session_id,
                    index,
                    [observed_at, row.get("child_session_id")],
                ),
                session_id=session_id,
                native_order=index,
                observed_at=str(observed_at) if observed_at is not None else None,
                trigger="auto",
                tokens_before=nonnegative_int(log_row.get("tokens_before")),
                tokens_after=nonnegative_int(log_row.get("tokens_after")),
                token_measurement=(
                    "backend_estimate"
                    if log_row.get("tokens_before") is not None
                    or log_row.get("tokens_after") is not None
                    else "unavailable"
                ),
                source=source,
            )
        )
    if not compression_rows:
        for index, row in enumerate(compression_logs, start=1):
            source = "hermes_agent_log_compression"
            session_id = str(row.get("session_id") or "") or None
            context_events.append(
                ContextCompactionEvent(
                    event_id=stable_telemetry_id(source, session_id, index, row),
                    session_id=session_id,
                    native_order=index,
                    observed_at=(
                        str(row["observed_at"])
                        if row.get("observed_at") is not None
                        else None
                    ),
                    trigger="auto",
                    tokens_before=nonnegative_int(row.get("tokens_before")),
                    tokens_after=nonnegative_int(row.get("tokens_after")),
                    token_measurement="backend_estimate",
                    source=source,
                )
            )
    token_samples: list[TokenUsageSample] = []
    cumulative_input = 0
    cumulative_cached_input = 0
    cumulative_output = 0
    for index, row in enumerate(token_logs, start=1):
        input_tokens = nonnegative_int(row.get("input_tokens")) or 0
        cached_input_tokens = nonnegative_int(row.get("cached_input_tokens"))
        output_tokens = nonnegative_int(row.get("output_tokens")) or 0
        cumulative_input += input_tokens
        if cached_input_tokens is not None:
            cumulative_cached_input += cached_input_tokens
        cumulative_output += output_tokens
        source = "hermes_agent_log_api_call"
        token_samples.append(
            TokenUsageSample(
                sample_id=stable_telemetry_id(
                    source,
                    str(row.get("session_id") or "") or None,
                    index,
                    row,
                ),
                session_id=str(row.get("session_id") or "") or None,
                native_order=index,
                observed_at=(
                    str(row["observed_at"])
                    if row.get("observed_at") is not None
                    else None
                ),
                context_tokens=input_tokens,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                cumulative_input_tokens=cumulative_input,
                cumulative_cached_input_tokens=(
                    cumulative_cached_input
                    if cached_input_tokens is not None
                    else None
                ),
                cumulative_output_tokens=cumulative_output,
                token_measurement=(
                    "provider_reported_components"
                    if cached_input_tokens is not None
                    else "provider_reported"
                ),
                source=source,
            )
        )
    warnings: list[str] = []
    # Some Hermes releases do not emit a machine-readable completion line at
    # all; zero log rows means the secondary source is unavailable, not that
    # the authoritative session-lineage count is wrong.
    if compression_logs and len(compression_rows) != len(compression_logs):
        warnings.append("hermes_compression_db_log_count_mismatch")
    return AgentTelemetryBatch(
        context_supported=True,
        token_supported=True,
        complete=(hermes_home / "state.db").is_file()
        and bool(_hermes_agent_log_paths(hermes_home / "logs")),
        context_events=tuple(context_events),
        token_samples=tuple(token_samples),
        warnings=tuple(warnings),
    )


def _hermes_compression_rows(
    db_path: Path,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    if not db_path.is_file():
        return []
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    connection.row_factory = sqlite3.Row
    try:
        if session_id:
            rows = list(
                connection.execute(
                    """
                    WITH RECURSIVE selected(id) AS (
                        SELECT id FROM sessions WHERE id = ?
                        UNION ALL
                        SELECT child.id
                        FROM sessions child
                        JOIN selected parent_chain
                          ON child.parent_session_id = parent_chain.id
                    )
                    SELECT parent.id AS session_id,
                           child.started_at AS child_started_at,
                           child.id AS child_session_id
                    FROM sessions parent
                    JOIN sessions child
                      ON child.parent_session_id = parent.id
                     AND child.source = parent.source
                    WHERE parent.end_reason = 'compression'
                      AND parent.id IN (SELECT id FROM selected)
                    ORDER BY child.started_at, child.id
                    """,
                    (session_id,),
                )
            )
        else:
            rows = list(
                connection.execute(
                    """
                SELECT parent.id AS session_id,
                       child.started_at AS child_started_at,
                       child.id AS child_session_id
                FROM sessions parent
                JOIN sessions child
                  ON child.parent_session_id = parent.id
                 AND child.source = parent.source
                WHERE parent.end_reason = 'compression'
                ORDER BY child.started_at, child.id
                """
                )
            )
    except sqlite3.Error:
        return []
    finally:
        connection.close()
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        child_session_id = str(row["child_session_id"])
        if child_session_id in seen:
            continue
        seen.add(child_session_id)
        child_started_at = row["child_started_at"]
        observed_at = None
        if isinstance(child_started_at, (int, float)):
            observed_at = datetime.fromtimestamp(
                child_started_at, timezone.utc
            ).isoformat()
        result.append(
            {
                "session_id": str(row["session_id"]),
                "child_session_id": child_session_id,
                "observed_at": observed_at,
            }
        )
    return result


def _hermes_log_telemetry(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    compression_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    started: list[dict[str, Any]] = []
    prefix_pattern = re.compile(r"^(?P<timestamp>\d{4}-\d{2}-\d{2}[ T][0-9:.+-]+)")
    start_pattern = re.compile(
        r"context compression started: session=(?P<session>\S+).*?"
        r"tokens=~(?P<tokens>[0-9,]+|unknown)"
    )
    done_pattern = re.compile(
        r"context compression done: session=(?P<session>\S+).*?"
        r"tokens=~(?P<tokens>[0-9,]+|unknown)"
    )
    api_pattern = re.compile(
        r"API call #(?P<call>\d+):.*? in=(?P<input>\d+) "
        r"out=(?P<output>\d+)"
        r"(?:.*?\s+cache=(?P<cached>\d+)/(?:\d+))?"
    )
    for log_path in _hermes_agent_log_paths(path):
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if "Review the conversation above and update the skill library" in line:
                return compression_rows, token_rows
            timestamp_match = prefix_pattern.search(line)
            observed_at = (
                timestamp_match.group("timestamp") if timestamp_match else None
            )
            start_match = start_pattern.search(line)
            if start_match:
                started.append(
                    {
                        "session_id": start_match.group("session"),
                        "observed_at": observed_at,
                        "tokens_before": _comma_int(start_match.group("tokens")),
                    }
                )
                continue
            done_match = done_pattern.search(line)
            if done_match:
                prior = started.pop(0) if started else {}
                compression_rows.append(
                    {
                        **prior,
                        "session_id": prior.get("session_id")
                        or done_match.group("session"),
                        "observed_at": prior.get("observed_at") or observed_at,
                        "tokens_after": _comma_int(done_match.group("tokens")),
                    }
                )
                continue
            api_match = api_pattern.search(line)
            if api_match:
                token_rows.append(
                    {
                        "observed_at": observed_at,
                        "call": int(api_match.group("call")),
                        "input_tokens": int(api_match.group("input")),
                        "output_tokens": int(api_match.group("output")),
                        "cached_input_tokens": (
                            int(api_match.group("cached"))
                            if api_match.group("cached") is not None
                            else None
                        ),
                    }
                )
    return compression_rows, token_rows


def _comma_int(value: str) -> int | None:
    if value == "unknown":
        return None
    try:
        return int(value.replace(",", ""))
    except ValueError:
        return None


def _merge_hermes_run_stats(
    earlier: dict[str, int | float | str | None],
    later: dict[str, int | float | str | None],
) -> dict[str, int | float | str | None]:
    merged = dict(earlier)
    for key, value in later.items():
        current = merged.get(key)
        if key == "cache_hit_rate":
            if value is not None:
                merged[key] = value
        elif isinstance(current, int) and isinstance(value, int):
            merged[key] = max(current, value)
        elif current is None:
            merged[key] = value
        elif key not in merged:
            merged[key] = value
    return merged


def _collect_hermes_state_db_stats(
    hermes_home: Path, raw: dict[str, Any]
) -> dict[str, int | float | str | None]:
    db_path = hermes_home / "state.db"
    if not db_path.exists():
        return {}
    session_id = str(raw.get("scenario_id") or "").strip()
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return {}
    try:
        conn.row_factory = sqlite3.Row
        primary_rows: list[sqlite3.Row] = []
        if session_id:
            primary_rows = list(
                conn.execute(
                    """
                    WITH RECURSIVE selected(id) AS (
                        SELECT id FROM sessions WHERE id = ?
                        UNION ALL
                        SELECT s.id FROM sessions s
                        JOIN selected ON s.parent_session_id = selected.id
                    )
                    SELECT input_tokens, output_tokens, cache_read_tokens,
                           cache_write_tokens, reasoning_tokens, api_call_count
                    FROM sessions
                    WHERE id IN (SELECT id FROM selected)
                    """,
                    (session_id,),
                )
            )
        all_rows = list(
            conn.execute(
                """
                SELECT input_tokens, output_tokens, cache_read_tokens,
                       cache_write_tokens, reasoning_tokens, api_call_count
                FROM sessions
                WHERE COALESCE(input_tokens, 0) > 0
                   OR COALESCE(output_tokens, 0) > 0
                   OR COALESCE(cache_read_tokens, 0) > 0
                   OR COALESCE(cache_write_tokens, 0) > 0
                """
            )
        )
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    rows = all_rows or primary_rows
    if not rows:
        return {}
    summary = _summarize_hermes_session_rows(rows)
    uncached_input_tokens = summary["input_tokens"]
    output_tokens = summary["output_tokens"]
    cache_read_tokens = summary["cache_read_tokens"]
    cache_write_tokens = summary["cache_write_tokens"]
    prompt_tokens = uncached_input_tokens + cache_read_tokens + cache_write_tokens
    reasoning_tokens = summary["reasoning_tokens"]
    api_call_count = summary["api_call_count"]
    stats: dict[str, int | float | str | None] = {
        "input_tokens": prompt_tokens or None,
        "output_tokens": output_tokens or None,
        "prompt_tokens": prompt_tokens or None,
        "completion_tokens": output_tokens or None,
        "uncached_input_tokens": uncached_input_tokens or None,
        "cached_input_tokens": cache_read_tokens or None,
        "cache_read_tokens": cache_read_tokens or None,
        "cache_write_tokens": cache_write_tokens or None,
        "reasoning_tokens": reasoning_tokens or None,
        "api_call_count": api_call_count or None,
        "step_count": api_call_count or None,
        "token_source": "hermes_state_db_all_sessions"
        if all_rows
        else "hermes_state_db_primary_session",
        "step_source": "hermes_api_call_count",
        "cache_source": "hermes_state_db",
    }
    if primary_rows:
        primary = _summarize_hermes_session_rows(primary_rows)
        stats["primary_uncached_input_tokens"] = primary["input_tokens"] or None
        stats["primary_prompt_tokens"] = (
            primary["input_tokens"]
            + primary["cache_read_tokens"]
            + primary["cache_write_tokens"]
        ) or None
        stats["primary_completion_tokens"] = primary["output_tokens"] or None
        stats["primary_api_call_count"] = primary["api_call_count"] or None
    if prompt_tokens:
        stats["cache_hit_rate"] = cache_read_tokens / prompt_tokens
    return stats


def _summarize_hermes_session_rows(rows: list[sqlite3.Row]) -> dict[str, int]:
    return {
        "input_tokens": sum(_row_int(row, "input_tokens") for row in rows),
        "output_tokens": sum(_row_int(row, "output_tokens") for row in rows),
        "cache_read_tokens": sum(_row_int(row, "cache_read_tokens") for row in rows),
        "cache_write_tokens": sum(_row_int(row, "cache_write_tokens") for row in rows),
        "reasoning_tokens": sum(_row_int(row, "reasoning_tokens") for row in rows),
        "api_call_count": sum(_row_int(row, "api_call_count") for row in rows),
    }


def _stat_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _row_int(row: sqlite3.Row, key: str) -> int:
    value = row[key]
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _collect_hermes_agent_log_stats(path: Path) -> dict[str, int | None]:
    paths = _hermes_agent_log_paths(path)
    if not paths:
        return {}
    api_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_input_tokens = 0
    tool_turns: int | None = None
    # Hermes appends ``cache=<read>/<prompt>`` when the provider reports
    # automatic prefix-cache hits.  Keep the old in/out-only form for older
    # Hermes builds, but do not discard the cache bucket when it is present.
    api_pattern = re.compile(
        r"API call #(\d+):.*? in=(\d+) out=(\d+)"
        r"(?:.*?\s+cache=(\d+)/(\d+))?"
    )
    tool_turn_pattern = re.compile(r"tool_turns=(\d+)")
    stop = False
    for log_path in paths:
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if "Review the conversation above and update the skill library" in line:
                stop = True
                break
            match = api_pattern.search(line)
            if match:
                api_calls += 1
                prompt_tokens += int(match.group(2))
                completion_tokens += int(match.group(3))
                if match.group(4) is not None:
                    cached_input_tokens += int(match.group(4))
            turn_match = tool_turn_pattern.search(line)
            if turn_match:
                tool_turns = max(tool_turns or 0, int(turn_match.group(1)))
        if stop:
            break
    return {
        "api_call_count": api_calls or None,
        "prompt_tokens": prompt_tokens or None,
        "completion_tokens": completion_tokens or None,
        "step_count": api_calls or None,
        "cached_input_tokens": cached_input_tokens or None,
        "cache_hit_rate": (
            cached_input_tokens / prompt_tokens if prompt_tokens else None
        ),
        "tool_turn_count": tool_turns,
    }


def _hermes_agent_log_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.exists():
        return []
    active = path / "agent.log"
    rotated: list[tuple[int, Path]] = []
    for candidate in path.glob("agent.log.*"):
        suffix = candidate.name.removeprefix("agent.log.")
        if suffix.isdigit() and candidate.is_file():
            rotated.append((int(suffix), candidate))
    ordered = [
        candidate
        for _, candidate in sorted(rotated, key=lambda item: item[0], reverse=True)
    ]
    if active.exists():
        ordered.append(active)
    return ordered


class _StreamingTimeout(Exception):
    def __init__(self, *, stdout: str, stderr: str) -> None:
        self.stdout = stdout
        self.stderr = stderr
        super().__init__("streaming subprocess timed out")


def _run_streaming_subprocess(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout: float | None,
    after_start: Callable[[], None] | None = None,
    startup_delay: float = 0.0,
    before_timeout: Callable[[], None] | None = None,
    terminate_after_start: bool = False,
) -> subprocess.CompletedProcess[str]:
    deadline = (
        None if timeout is None or timeout <= 0 else time.monotonic() + float(timeout)
    )
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def run_before_timeout() -> None:
        if before_timeout is None:
            return
        try:
            before_timeout()
        except Exception:
            print("[hermes] before-timeout hook failed", file=sys.stderr, flush=True)

    def pump(stream, target, sink) -> None:
        try:
            for chunk in iter(stream.readline, ""):
                target.append(chunk)
                sink.write(chunk)
                sink.flush()
        finally:
            try:
                stream.close()
            except Exception:
                pass

    threads = [
        threading.Thread(
            target=pump, args=(proc.stdout, stdout_chunks, sys.stdout), daemon=True
        ),
        threading.Thread(
            target=pump, args=(proc.stderr, stderr_chunks, sys.stderr), daemon=True
        ),
    ]
    for thread in threads:
        thread.start()

    if after_start is not None:
        if startup_delay > 0:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                run_before_timeout()
                terminate_process_tree(proc, timeout=1.0)
                proc.wait()
                for thread in threads:
                    thread.join(timeout=2.0)
                raise _StreamingTimeout(
                    stdout="".join(stdout_chunks), stderr="".join(stderr_chunks)
                )
            time.sleep(
                startup_delay if remaining is None else min(startup_delay, remaining)
            )
        try:
            after_start()
        except Exception:
            terminate_process_tree(proc, timeout=1.0)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                terminate_process_tree(proc, timeout=1.0)
                proc.wait()
            for thread in threads:
                thread.join(timeout=2.0)
            raise
        if terminate_after_start:
            run_before_timeout()
            terminate_process_tree(proc, timeout=1.0)
            try:
                returncode = proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                terminate_process_tree(proc, timeout=1.0)
                returncode = proc.wait()
            if returncode == 0:
                returncode = -signal.SIGTERM
            for thread in threads:
                thread.join(timeout=2.0)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=returncode,
                stdout="".join(stdout_chunks),
                stderr="".join(stderr_chunks),
            )

    try:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise subprocess.TimeoutExpired(cmd, timeout)
        returncode = proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        run_before_timeout()
        terminate_process_tree(proc, timeout=1.0)
        proc.wait()
        for thread in threads:
            thread.join(timeout=2.0)
        raise _StreamingTimeout(
            stdout="".join(stdout_chunks), stderr="".join(stderr_chunks)
        )

    for thread in threads:
        thread.join(timeout=2.0)
    return subprocess.CompletedProcess(
        args=cmd,
        returncode=returncode,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
    )


def _default_continuity_release_toolsets(servers: list[MCPServerSpec]) -> list[str]:
    return ["hermes-cli", *[server.name for server in servers]]


def _safe_mcp_env(env: dict[str, str]) -> dict[str, str]:
    allowed = {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}
    return {key: value for key, value in env.items() if key in allowed and value}


def _normalise_mcp_argv(argv: list[str]) -> list[str]:
    normalised = list(argv)
    for idx, value in enumerate(normalised):
        if idx == 0 or normalised[idx - 1] not in _MCP_PATH_ARG_FLAGS:
            continue
        path = Path(value)
        if not path.is_absolute():
            normalised[idx] = str(_absolute_eval_path(path))
    return normalised


def _absolute_eval_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _mcp_server_config(
    server: MCPServerSpec, *, enabled_tools: list[str] | None
) -> dict[str, Any]:
    argv = _normalise_mcp_argv(server.argv)
    config: dict[str, Any] = {
        "command": argv[0],
        "args": list(argv[1:]),
        "env": _safe_mcp_env(server.env),
        "enabled": True,
        "connect_timeout": 60,
        "timeout": 300,
    }
    if enabled_tools:
        config["tools"] = {"include": list(enabled_tools)}
    return config


def _redact_cmd(cmd: list[str]) -> list[str]:
    redacted = list(cmd)
    for i, item in enumerate(redacted[:-1]):
        if item in {"--api_key", "--api-key"}:
            redacted[i + 1] = "<redacted>"
    return redacted
