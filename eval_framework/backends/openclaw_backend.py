"""OpenClaw CLI backend integration."""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import sqlite3
import subprocess
import time
import uuid
from dataclasses import dataclass, field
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
from eval_framework.agent_telemetry import (
    JsonlTail,
    nonnegative_int,
    stable_telemetry_id,
)
from eval_framework.process_utils import terminate_process_tree
from eval_framework.backends.base import (
    BaseBackend,
    CompletionResult,
    EvalRequest,
    EvalResponse,
    MailboxDelivery,
)
from eval_framework.runtime.workspace import (
    CANONICAL_WORKSPACE,
    CanonicalMounts,
    canonical_home_mount,
    canonical_runtime_mount,
    install_agent_tool_shell,
    isolated_agent_command,
    isolated_agent_environment,
    load_native_session_id,
    prepare_agent_filesystem,
    save_native_session_id,
    stable_run_session_id,
    runtime_tree_for_executable,
)
from eval_framework.runtime.mailbox_runtime import provision_agent_mailbox
from eval_framework.runtime.observability import persist_turn_artifact, utc_now
from eval_framework.backends.provider_failure import (
    PROVIDER_UNAVAILABLE,
    empty_completion_flags,
    provider_failure_flags,
    provider_failure_kind,
    token_usage_observed,
)


if TYPE_CHECKING:
    from eval_framework.run_plan import BenchmarkRunPlan


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OPENCLAW_ROOT = _REPO_ROOT / ".runtime" / "baselines" / "openclaw"
OPENCLAW_HOME_MOUNT = canonical_home_mount("openclaw")
OPENCLAW_RUNTIME_MOUNT = canonical_runtime_mount("openclaw")
#: The OpenClaw checkout is a second read-only tree, distinct from the node
#: runtime that executes it.
OPENCLAW_CHECKOUT_MOUNT = "/opt/openclaw"
#: Official endpoints used only when no ``openclaw_base_url`` is given; the
#: benchmark normally points OpenClaw at the inference gateway instead.
_OPENCLAW_OPENAI_BASE_URL = "https://api.openai.com/v1"
_OPENCLAW_ANTHROPIC_BASE_URL = "https://api.anthropic.com"


@dataclass
class OpenClawTurnResult:
    completed: bool
    text: str = ""
    session_id: str | None = None
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


#: Where OpenClaw's per-session runtime goes when the caller names no root.
#:
#: Not under the results tree, which is where every other backend's runtime
#: lives.  The resident gateway keeps SQLite open for the whole session while
#: per-turn clients connect to it, and that needs working POSIX locks; on Docker
#: Desktop the repository arrives over a macOS bridge (``fakeowner``) whose lock
#: semantics do not survive that, and a 1-day run died with
#: ``SQLite integrity_check failed ... database disk image is malformed`` --
#: openclaw's own gateway, wedged on its own state.  ``--local`` never hit it
#: because each turn was a separate short-lived process.
#:
#: Telemetry is unaffected: it is drained into the run directory *during* the
#: run, not read back afterwards.  ``--openclaw-home`` still overrides this.
_LOCAL_RUNTIME_ROOT = Path(
    os.environ.get("OPENCLAW_RUNTIME_ROOT") or "/tmp/vendor-onboarding-openclaw-runtime"
)


def _free_port(host: str = "127.0.0.1") -> int:
    """One unused TCP port, chosen by the kernel.

    Each session gets its own gateway, so the port cannot be a constant: two
    runs of the matrix overlap by design.
    """

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class OpenClawSession:
    def __init__(
        self,
        *,
        backend: "OpenClawBackend",
        plan: BenchmarkRunPlan,
        openclaw_home: Path,
        transport_root: Path,
        agent_workdir: Path,
        env: dict[str, str],
        session_key: str,
        gateway: subprocess.Popen[str] | None = None,
        gateway_port: int | None = None,
    ) -> None:
        self.backend = backend
        self.plan = plan
        self.openclaw_home = openclaw_home
        self.transport_root = transport_root
        self.agent_workdir = agent_workdir
        self.env = env
        self.session_key = session_key
        self.gateway = gateway
        self.gateway_port = gateway_port
        self._run_root = Path(str(plan.metadata.get("run_root")))
        self.session_id: str | None = load_native_session_id(
            self._run_root, "openclaw_service"
        )
        self.turns: list[dict[str, Any]] = []
        self.stats: dict[str, int | str | None] = {}

    def _ensure_gateway(self) -> None:
        """Start the resident gateway, once, on the first turn.

        Lazily rather than at session construction: a session is built before
        anything is run through it, and starting the gateway there would resolve
        the CLI -- and pay a gateway start -- for sessions that never take a
        turn.  It also keeps the failure where it belongs; a gateway that will
        not come up is a turn failure, not a setup failure.
        """

        if self.gateway_port is None:
            return
        if self.gateway is not None:
            # ``Popen.poll()`` alone is insufficient: OpenClaw can lose its
            # listener while the foreground process (and its lock) remains
            # alive during a deferred native reload.  Without this check the
            # benchmark keeps sending turns into a dead gateway forever.
            if self.backend._gateway_is_healthy(self.gateway, self.gateway_port):
                return
            self.backend._stop_gateway(self.gateway)
            self.gateway = None
        self.gateway = self.backend._start_gateway(
            openclaw_home=self.openclaw_home,
            transport_root=self.transport_root,
            agent_workdir=self.agent_workdir,
            env=self.env,
            port=self.gateway_port,
        )

    def send(
        self, message: str, *, timeout_s: float | None = None
    ) -> OpenClawTurnResult:
        started_at = utc_now()
        started_monotonic = time.monotonic()
        self._ensure_gateway()
        self.backend._assert_state_database_healthy(self.openclaw_home)
        result = self.backend.run_turn(
            message,
            openclaw_home=self.openclaw_home,
            transport_root=self.transport_root,
            agent_workdir=self.agent_workdir,
            env=self.env,
            session_key=self.session_key,
            timeout_s=timeout_s,
        )
        # OpenClaw can catch an AbortError raised by a timed-out compaction and
        # still emit returncode=0/status=stop.  The shared delivery layer will
        # retry the event, but only after this resident gateway is discarded:
        # otherwise the retry reuses the same wedged compaction snapshot and
        # spends another resident + embedded timeout budget.  The same applies
        # when the CLI gives up with "gateway timeout after": that resident
        # gateway is still inside the turn, and a retry must not join it.
        if _openclaw_should_discard_resident_gateway(result.raw):
            result.raw["gateway_recovery"] = self._discard_gateway()
        if result.session_id:
            self.session_id = result.session_id
            save_native_session_id(
                self._run_root, "openclaw_service", result.session_id
            )
        self.turns.append(result.raw)
        ended_at = utc_now()
        duration_s = time.monotonic() - started_monotonic
        result.raw.update({
            "observability_started_at": started_at,
            "observability_ended_at": ended_at,
            "observability_duration_s": duration_s,
            "gateway_pid": self.gateway.pid if self.gateway is not None else None,
            "gateway_port": self.gateway_port,
        })
        # Snapshot the gateway log while the runtime is still alive.  The
        # runtime root may be container-local and disappear before close().
        self._preserve_gateway_log()
        persist_turn_artifact(
            run_root=Path(str(self.plan.metadata["run_root"])),
            backend="openclaw", turn_index=len(self.turns), message=message,
            raw=result.raw, started_at=started_at, ended_at=ended_at,
            duration_s=duration_s,
        )
        self.stats = _merge_openclaw_session_stats(self.stats, result.raw.get("stats"))
        return result

    def _discard_gateway(self) -> dict[str, Any]:
        recovery: dict[str, Any] = {"attempted": True, "stopped": False}
        gateway = self.gateway
        if gateway is None:
            recovery["detail"] = "no resident gateway process"
            return recovery
        try:
            self.backend._stop_gateway(gateway)
            recovery["stopped"] = True
            recovery["returncode"] = gateway.poll()
        except Exception as exc:
            recovery["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            self.gateway = None
        return recovery

    def _preserve_gateway_log(self) -> None:
        """Snapshot the live gateway log before a crash can remove it."""

        run_root = (self.plan.metadata or {}).get("run_root")
        source = self.openclaw_home / "gateway.log"
        if not run_root or not source.is_file():
            return
        destination = Path(str(run_root)) / "openclaw_runtime" / "gateway.log"
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        except OSError:
            pass


class OpenClawAgentSession:
    """AgentSession adapter for OpenClaw local CLI."""

    def __init__(self, session: OpenClawSession) -> None:
        self._session = session
        self._last_turn: AgentTurn | None = None
        self._telemetry_tail = JsonlTail()
        self._telemetry_order = 0
        # Per (database, session) high-water mark into ``transcript_events``.
        self._transcript_cursors: dict[tuple[str, str], int] = {}
        self._transcript_source_seen = False
        self._cumulative_input_tokens = 0
        self._cumulative_cached_input_tokens = 0
        self._cumulative_output_tokens = 0
        self._telemetry_usage_keys: set[tuple[str | None, str]] = set()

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
        result = self._session.send(message, timeout_s=timeout_s)
        turn = AgentTurn(
            completed=result.completed,
            text=result.text,
            session_id=result.session_id,
            status=result.status,
            raw=result.raw,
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
            source="openclaw_gateway_turn_complete",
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
        stats = dict(self._session.stats)
        return AgentStats(
            step_count=stat_int_or_none(stats.get("step_count")),
            step_source=str(stats.get("step_source") or "openclaw_agent_turn"),
            llm_calls=stat_int_or_none(stats.get("llm_calls")),
            prompt_tokens=stat_int(
                stats.get("prompt_tokens") or stats.get("input_tokens")
            ),
            completion_tokens=stat_int(
                stats.get("completion_tokens") or stats.get("output_tokens")
            ),
            token_source=str(stats.get("token_source") or "openclaw_agent_json"),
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

    def _drain_transcript_records(self) -> list[tuple[str, str, dict[str, Any]]]:
        """New transcript events as ``(source, session_id, event)``.

        OpenClaw persists its transcript to **SQLite** -- table
        ``transcript_events`` in ``<state>/agents/<id>/agent/openclaw-agent.sqlite``
        -- and writes no ``sessions/*.jsonl`` at all.  Draining only the JSONL
        glob therefore drained nothing: a real 3-day run left 489 transcript
        rows in SQLite, zero JSONL files, and reported ``prompt_tokens=424``
        against an actual 14.9M across 213 model calls.  The glob stays as a
        fallback because the event *shape* is identical either way -- only the
        container differs -- so a build that does emit JSONL still works.

        Read-only and best-effort: telemetry must never be able to fail a run.
        """

        records: list[tuple[str, str, dict[str, Any]]] = []
        databases = sorted(
            self._session.openclaw_home.glob("**/openclaw-agent.sqlite")
        )
        for database in databases:
            self._transcript_source_seen = True
            try:
                connection = sqlite3.connect(
                    f"file:{database}?mode=ro", uri=True, timeout=5.0
                )
            except sqlite3.Error:
                continue
            try:
                rows = connection.execute(
                    "select session_id, seq, event_json from transcript_events "
                    "order by session_id, seq"
                ).fetchall()
            except sqlite3.Error:
                # A run that never reached the agent leaves the table absent.
                continue
            finally:
                connection.close()
            for row_session_id, seq, event_json in rows:
                key = (str(database), str(row_session_id))
                if seq <= self._transcript_cursors.get(key, -1):
                    continue
                try:
                    event = json.loads(event_json)
                except (TypeError, ValueError):
                    continue
                self._transcript_cursors[key] = seq
                if isinstance(event, dict):
                    records.append(
                        (
                            f"openclaw_transcript_sqlite:{database.name}",
                            str(row_session_id),
                            event,
                        )
                    )

        paths = tuple(self._session.openclaw_home.glob("**/sessions/*.jsonl"))
        if paths:
            self._transcript_source_seen = True
        for path, event in self._telemetry_tail.drain(paths):
            records.append((f"openclaw_session_jsonl:{path.name}", path.stem, event))
        return records

    def drain_telemetry(self) -> AgentTelemetryBatch:
        context_events: list[ContextCompactionEvent] = []
        token_samples: list[TokenUsageSample] = []
        for source, record_session_id, event in self._drain_transcript_records():
            event_type = event.get("type")
            observed_at = event.get("timestamp")
            observed_at = str(observed_at) if observed_at is not None else None
            session_id = self._session.session_id or record_session_id
            if event_type == "compaction":
                details = event.get("details")
                details = details if isinstance(details, dict) else {}
                tokens_after = nonnegative_int(event.get("tokensAfter"))
                if tokens_after is None:
                    tokens_after = nonnegative_int(details.get("tokensAfter"))
                self._telemetry_order += 1
                context_events.append(
                    ContextCompactionEvent(
                        event_id=stable_telemetry_id(
                            source,
                            session_id,
                            self._telemetry_order,
                            [
                                event.get("id"),
                                observed_at,
                                event.get("tokensBefore"),
                            ],
                        ),
                        session_id=session_id,
                        native_order=self._telemetry_order,
                        observed_at=observed_at,
                        trigger=("hook" if event.get("fromHook") is True else "auto"),
                        tokens_before=nonnegative_int(event.get("tokensBefore")),
                        tokens_after=tokens_after,
                        token_measurement=(
                            "backend_native"
                            if tokens_after is not None
                            else "before_only"
                        ),
                        source=source,
                    )
                )
                continue
            if event_type != "message":
                continue
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            usage = message.get("usage")
            if not isinstance(usage, dict):
                continue
            native_usage_key = str(
                event.get("id")
                or event.get("responseId")
                or stable_telemetry_id(source, session_id, 0, [observed_at, usage])
            )
            usage_key = (session_id, native_usage_key)
            if usage_key in self._telemetry_usage_keys:
                continue
            self._telemetry_usage_keys.add(usage_key)
            uncached = _usage_int(usage, "input_tokens", "inputTokens", "input") or 0
            cache_read = (
                _usage_int(
                    usage,
                    "cached_input_tokens",
                    "cache_read_tokens",
                    "cacheReadTokens",
                    "cacheRead",
                )
                or 0
            )
            cache_write = (
                _usage_int(
                    usage,
                    "cache_write_tokens",
                    "cacheWriteTokens",
                    "cacheWrite",
                )
                or 0
            )
            output = _usage_int(usage, "output_tokens", "outputTokens", "output") or 0
            context_tokens = uncached + cache_read + cache_write
            self._cumulative_input_tokens += context_tokens
            self._cumulative_cached_input_tokens += cache_read
            self._cumulative_output_tokens += output
            self._telemetry_order += 1
            token_samples.append(
                TokenUsageSample(
                    # ``native_order`` is process-local and must not identify
                    # a usage event across benchmark resumes.
                    sample_id=stable_telemetry_id(
                        source, session_id, 0, native_usage_key
                    ),
                    session_id=session_id,
                    native_order=self._telemetry_order,
                    observed_at=observed_at,
                    context_tokens=context_tokens,
                    input_tokens=context_tokens,
                    cached_input_tokens=cache_read,
                    output_tokens=output,
                    cumulative_input_tokens=self._cumulative_input_tokens,
                    cumulative_cached_input_tokens=(
                        self._cumulative_cached_input_tokens
                    ),
                    cumulative_output_tokens=self._cumulative_output_tokens,
                    token_measurement="provider_reported_components",
                    source=source,
                )
            )
        complete = self._transcript_source_seen or not self._session.turns
        return AgentTelemetryBatch(
            context_supported=True,
            token_supported=True,
            complete=complete,
            context_events=tuple(context_events),
            token_samples=tuple(token_samples),
            warnings=() if complete else ("openclaw_transcript_source_not_found",),
        )

    def extras(self) -> dict[str, Any]:
        return {
            "openclaw_home": str(self._session.openclaw_home),
            "openclaw_session_id": self._session.session_id,
            "openclaw_session_key": self._session.session_key,
        }

    def _preserve_forensics(self) -> None:
        """Copy the few artifacts worth keeping into the results tree.

        The runtime itself now lives on container-local storage, which the
        container throws away.  Everything scored is already in the run
        directory; these two are what a *post-mortem* needs, and losing them is
        how "openclaw reported 424 prompt tokens" would have stayed a mystery:
        the answer was 14.9M, sitting in this database.
        """

        run_root = (self._session.plan.metadata or {}).get("run_root")
        if not run_root:
            return
        target = Path(str(run_root)) / "openclaw_runtime"
        home = self._session.openclaw_home
        wanted = [
            *home.glob("**/openclaw-agent.sqlite"),
            *([home / "gateway.log"] if (home / "gateway.log").is_file() else []),
        ]
        for source in wanted:
            try:
                destination = target / source.relative_to(home)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            except OSError:
                # Forensics are a convenience; never fail a run over them.
                continue

    def close(self, reason: str = "completed") -> None:
        del reason
        gateway = self._session.gateway
        if gateway is not None and gateway.poll() is None:
            # The gateway owns the agent runtime and its SQLite state;
            # leaving it running would hold the session's whole namespace
            # open.
            terminate_process_tree(gateway, timeout=10.0)
        self._preserve_forensics()


class OpenClawBackend(BaseBackend):
    """Run OpenClaw's local embedded agent CLI as a benchmark backend."""

    mailbox_delivery = MailboxDelivery.HOST_ENVIRONMENT

    def __init__(
        self,
        model: str,
        openclaw_root: str | None = None,
        openclaw_bin: str | None = None,
        openclaw_home: str | None = None,
        openclaw_base_url: str | None = None,
        openclaw_api_key: str | None = None,
        anthropic_messages: bool = False,
        # OpenClaw defaults a custom ``openclaw_base_url`` to the
        # "openai-responses" wire (config/types.models.ts: MODEL_APIS), which
        # assumes the endpoint implements OpenAI's streaming Responses API.
        # Set this to "openai-completions" to use the chat/completions wire
        # instead; only takes effect when openclaw_base_url is set and
        # anthropic_messages is not.
        openai_api_mode: str | None = None,
        timeout: float = 0.0,
        trace: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.model = model
        self.anthropic_messages = bool(anthropic_messages)
        self.openclaw_root = (
            Path(openclaw_root).resolve() if openclaw_root else _DEFAULT_OPENCLAW_ROOT
        )
        self.openclaw_bin = openclaw_bin
        self.openclaw_home_root = (
            Path(openclaw_home).resolve() if openclaw_home else _LOCAL_RUNTIME_ROOT
        )
        self.openclaw_base_url = _clean_base_url(openclaw_base_url)
        self.openclaw_api_key = openclaw_api_key
        self.openai_api_mode = openai_api_mode
        self.timeout = float(timeout)
        self.config_timeout_seconds = _resolve_openclaw_config_timeout_seconds(
            self.timeout
        )
        self.trace = bool(trace)

    def run_session(self, handler: Callable[[Any, Any], Any]) -> object:
        return handler(self, None)

    def run(self, request: EvalRequest, **kwargs: Any) -> EvalResponse:
        from eval_framework.run_plan import BenchmarkRunPlan

        session = self.start_agent_session(
            plan=BenchmarkRunPlan(
                mode="run_session",
                placement="local",
                prompt=request.prompt,
                model=self.model,
                files={},
                metadata=request.metadata,
            ),
            # A one-shot `run()` is not a benchmark session: there is no mailbox
            # to hand over, so the empty mail_env is stated here rather than
            # left to a permissive default in start_agent_session().
            metadata={"mail_env": {}},
        )
        turn = session.send_user_message(
            request.prompt, timeout_s=self.timeout if self.timeout > 0 else None
        )
        return EvalResponse(
            content=turn.text,
            raw=turn.raw,
            error=None if turn.completed else turn.status,
        )

    def start_vendor_onboarding_session(
        self,
        plan: BenchmarkRunPlan,
        *,
        mail_env: dict[str, str],
    ) -> OpenClawSession:
        run_root = _absolute_eval_path(Path(str(plan.metadata["run_root"])))
        source_workdir = _absolute_eval_path(Path(str(plan.metadata["workdir"])))
        visible_files = plan.metadata.get("agent_visible_files")
        layout = prepare_agent_filesystem(
            run_root=run_root,
            source_workdir=source_workdir,
            backend_name="openclaw",
            session_id=stable_run_session_id(run_root, "openclaw"),
            configured_runtime_root=(
                _absolute_eval_path(self.openclaw_home_root)
                if self.openclaw_home_root is not None
                else None
            ),
            visible_files=(
                tuple(str(item) for item in visible_files)
                if visible_files is not None
                else None
            ),
        )
        openclaw_home = layout.backend_home
        agent_workdir = layout.agent_workdir
        case_workdir = layout.case_workdir

        codex_home = self._prepare_codex_home(openclaw_home / "codex_home")
        gateway_port = _free_port()
        self._write_config(
            openclaw_home=openclaw_home,
            workspace=CANONICAL_WORKSPACE,
            gateway_port=gateway_port,
        )
        env = self._base_env(dict(os.environ), openclaw_home=openclaw_home)
        env["CODEX_HOME"] = str(codex_home)
        if self.openclaw_api_key:
            # Named to match the provider block's ``apiKey.id``: the Anthropic
            # wire looks the credential up under ANTHROPIC_API_KEY, the OpenAI
            # one under OPENAI_API_KEY. Both prefixes survive the namespace
            # allowlist.
            if self.anthropic_messages:
                env["ANTHROPIC_API_KEY"] = self.openclaw_api_key
            else:
                env["OPENAI_API_KEY"] = self.openclaw_api_key
        if self.openclaw_base_url:
            _clear_proxy_env(env)
        env.update(mail_env)
        tool_shell = install_agent_tool_shell(
            workdir=agent_workdir, env=env, agent_workdir=CANONICAL_WORKSPACE
        )
        env["SHELL"] = str(tool_shell)
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if mail_env.get("SSL_CERT_FILE") or mail_env.get("EMAIL_CA_CERT"):
            provision_agent_mailbox(
                case_workdir=case_workdir,
                agent_workdir=agent_workdir,
                private_home=run_root / "mail-holder",
                env=env,
            )
        # OpenClaw's CLI accepts a routing session key and returns the
        # service-generated session id selected by that key. Persist the
        # routing identity across evaluator restarts; generating a fresh UUID
        # here restores benchmark progress but silently starts a new native
        # conversation and prompt-cache lineage.
        session_key = _persistent_openclaw_session_key(run_root)
        return OpenClawSession(
            backend=self,
            plan=plan,
            openclaw_home=openclaw_home,
            transport_root=layout.transport_root,
            agent_workdir=agent_workdir,
            env=env,
            session_key=session_key,
            gateway_port=gateway_port,
        )

    def start_agent_session(
        self,
        *,
        plan: BenchmarkRunPlan,
        metadata: dict[str, Any] | None = None,
    ) -> OpenClawAgentSession:
        metadata = metadata or {}
        mail_env = metadata.get("mail_env")
        if not isinstance(mail_env, dict):
            raise ValueError("OpenClaw agent sessions require metadata['mail_env']")
        return OpenClawAgentSession(
            self.start_vendor_onboarding_session(plan, mail_env=mail_env)
        )

    @staticmethod
    def _gateway_is_listening(port: int) -> bool:
        """Is the resident gateway accepting connections yet?

        A named seam rather than an inline connect: tests that only want the
        argv and env a turn is built from stub the whole ``subprocess`` module,
        so nothing ever listens and the wait would otherwise burn its full
        timeout in every one of them.
        """

        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=1.0):
                return True
        except OSError:
            return False

    @classmethod
    def _gateway_is_healthy(
        cls, process: subprocess.Popen[str], port: int
    ) -> bool:
        return process.poll() is None and cls._gateway_is_listening(port)

    @staticmethod
    def _stop_gateway(process: subprocess.Popen[str]) -> None:
        terminate_process_tree(process, timeout=5.0)

    def _start_gateway(
        self,
        *,
        openclaw_home: Path,
        transport_root: Path | None,
        agent_workdir: Path,
        env: dict[str, str],
        port: int,
        readiness_timeout_s: float = 180.0,
    ) -> subprocess.Popen[str]:
        """Start the resident gateway and wait until it accepts connections.

        ``gateway run`` is the foreground form; ``gateway start`` installs a
        systemd/launchd service, which is not what a per-session sandbox wants.

        Readiness is a TCP connect rather than ``gateway health``: health is
        itself a CLI invocation, so polling it costs a node cold start per
        attempt and, on a gateway that never comes up, spends the whole budget
        starting processes instead of waiting.
        """

        cmd, cwd, command_env = self._isolated(
            [*self._openclaw_command(), "gateway", "run", "--allow-unconfigured"],
            openclaw_home=openclaw_home,
            transport_root=transport_root,
            agent_workdir=agent_workdir,
            env=env,
        )
        log_path = openclaw_home / "gateway.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep one chronological log across native reloads/restarts.  The
        # previous truncate-on-start behavior erased the evidence needed to
        # diagnose a dead listener.
        handle = log_path.open("a", encoding="utf-8")
        handle.write(
            f"\n===== benchmark gateway start port={port} ts={time.time():.3f} =====\n"
        )
        handle.flush()
        try:
            process = subprocess.Popen(
                cmd,
                text=True,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                cwd=str(cwd),
                env=command_env,
            )
        finally:
            # Popen has duplicated the stdout descriptor for the child.
            handle.close()
        deadline = time.time() + readiness_timeout_s
        while time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    "openclaw gateway exited before it listened "
                    f"(returncode={process.returncode}); see {log_path}"
                )
            if self._gateway_is_listening(port):
                try:
                    self._assert_state_database_healthy(openclaw_home)
                except Exception:
                    terminate_process_tree(process, timeout=5.0)
                    raise
                return process
            time.sleep(0.5)
        terminate_process_tree(process, timeout=5.0)
        raise RuntimeError(
            f"openclaw gateway did not listen on 127.0.0.1:{port} "
            f"within {readiness_timeout_s:.0f}s; see {log_path}"
        )

    @staticmethod
    def _assert_state_database_healthy(openclaw_home: Path) -> None:
        """Fail fast when OpenClaw's resident state database is corrupt.

        The gateway's TCP listener can remain available after SQLite has
        become unreadable.  Without this check, every client request is
        reported as a WebSocket timeout and the runner keeps retrying against
        a permanently broken session.  A database may not exist during the
        earliest part of startup, so absence is allowed; once present, it must
        pass SQLite's full integrity check.
        """

        database = openclaw_home / "state" / "state" / "openclaw.sqlite"
        if not database.exists():
            return
        uri = f"file:{database}?mode=ro"
        try:
            with sqlite3.connect(uri, uri=True, timeout=1.0) as connection:
                row = connection.execute("PRAGMA integrity_check").fetchone()
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(
                "OpenClaw state database is unreadable or corrupt: "
                f"{database}: {exc}"
            ) from exc
        result = str(row[0] if row else "")
        if result.lower() != "ok":
            raise RuntimeError(
                "OpenClaw state database failed integrity_check: "
                f"{database}: {result}"
            )

    def _isolated(
        self,
        cmd: list[str],
        *,
        openclaw_home: Path,
        transport_root: Path | None,
        agent_workdir: Path,
        env: dict[str, str],
    ) -> tuple[list[str], Path, dict[str, str]]:
        """Wrap one OpenClaw invocation in the agent namespace.

        Shared by the per-turn client and the resident gateway.  The gateway
        is the process that actually executes the model's tools, so running it
        outside this namespace would hand the agent the whole run root -- the
        isolation has to be identical, which is why both go through one place
        rather than two copies that can drift apart.
        """

        process_cwd = self._openclaw_process_cwd(agent_workdir)
        command_cwd = process_cwd
        command_env = env
        if transport_root is not None:
            executable = shutil.which(cmd[0], path=os.environ.get("PATH")) or cmd[0]
            runtime_tree = runtime_tree_for_executable(
                executable, path=os.environ.get("PATH")
            )
            if not Path(cmd[0]).is_absolute():
                cmd[0] = str(Path(executable).resolve())
            # isolated_agent_command deliberately drops runtime mounts already
            # visible under /usr or /bin. Keep their host-visible name in the
            # environment too; translating /usr/local to /opt after its mount
            # was dropped produces a PATH that points at an empty directory
            # (notably hiding corepack from OpenClaw's pnpm shim).
            resolved_runtime = runtime_tree.resolve()
            self_named_runtime = any(
                resolved_runtime == root or root in resolved_runtime.parents
                for root in (Path("/usr"), Path("/bin"))
            )
            runtime_mount = (
                str(resolved_runtime)
                if self_named_runtime
                else OPENCLAW_RUNTIME_MOUNT
            )
            runtimes = [(runtime_tree, runtime_mount)]
            translations = [(str(runtime_tree), runtime_mount)]
            if self.openclaw_root.exists():
                runtimes.append((self.openclaw_root, OPENCLAW_CHECKOUT_MOUNT))
                translations.append(
                    (str(self.openclaw_root), OPENCLAW_CHECKOUT_MOUNT)
                )
            cmd = isolated_agent_command(
                cmd,
                workdir=agent_workdir,
                backend_home=openclaw_home,
                chdir=process_cwd,
                canonical=CanonicalMounts(
                    home=OPENCLAW_HOME_MOUNT, runtimes=tuple(runtimes)
                ),
                executable=Path(executable).expanduser().absolute(),
            )
            command_cwd = Path("/")
            command_env = isolated_agent_environment(
                env,
                home=openclaw_home / "home",
                workdir=agent_workdir,
                path_entries=(
                    agent_workdir / ".agent" / "bin",
                    runtime_tree / "bin"
                    if runtime_tree.is_dir()
                    else runtime_tree.parent,
                    openclaw_home / "bin",
                    "/usr/local/bin",
                    "/usr/bin",
                    "/bin",
                ),
                translations=(
                    *sorted(translations, key=lambda item: len(item[0]), reverse=True),
                    (str(openclaw_home), OPENCLAW_HOME_MOUNT),
                    (str(agent_workdir), CANONICAL_WORKSPACE),
                ),
                allowed_prefixes=(
                    # ``ANTHROPIC_`` carries the API key on the Anthropic
                    # Messages wire; without it the namespace drops the only
                    # credential OpenClaw's anthropic provider can resolve.
                    "ANTHROPIC_",
                    "BENCHMARK_MAIL_",
                    "CODEX_",
                    "EMAIL_",
                    "HIMALAYA_",
                    "OPENAI_",
                    "OPENCLAW_",
                    "XDG_",
                ),
                allowed_names=("SHELL",),
            )
        return cmd, Path(command_cwd), command_env

    def run_turn(
        self,
        message: str,
        *,
        openclaw_home: Path,
        transport_root: Path | None = None,
        agent_workdir: Path,
        env: dict[str, str],
        session_key: str,
        timeout_s: float | None = None,
    ) -> OpenClawTurnResult:
        turns_dir = transport_root or (openclaw_home.parent / "transport")
        turns_dir.mkdir(parents=True, exist_ok=True)
        turn_index = len(list(turns_dir.glob("turn-*.json"))) + 1
        cmd = self._turn_command(
            message=message, session_key=session_key, timeout_s=timeout_s
        )
        cmd, command_cwd, command_env = self._isolated(
            cmd,
            openclaw_home=openclaw_home,
            transport_root=transport_root,
            agent_workdir=agent_workdir,
            env=env,
        )
        started_at = time.time()
        timeout = timeout_s if timeout_s and timeout_s > 0 else None
        try:
            proc = subprocess.Popen(
                cmd,
                text=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(command_cwd),
                env=command_env,
            )
            stdout, stderr = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            terminate_process_tree(proc, timeout=1.0)
            stdout, stderr = exc.stdout or "", exc.stderr or ""
            completed_process = subprocess.CompletedProcess(
                args=cmd,
                returncode=124,
                stdout=stdout,
                stderr=stderr,
            )
            proc = completed_process
            timed_out = True
        else:
            completed_process = subprocess.CompletedProcess(
                args=cmd,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
            )
            proc = completed_process

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if self.trace:
            if stdout:
                print(stdout, end="" if stdout.endswith("\n") else "\n", flush=True)
            if stderr:
                print(stderr, end="" if stderr.endswith("\n") else "\n", flush=True)

        parsed = _parse_json_object(stdout)
        text = _text_from_openclaw_output(parsed) or stdout.strip()
        session_id = _session_id_from_openclaw_output(parsed)
        provider_failure = _provider_failure_kind(parsed, stderr)
        declared_failure = _openclaw_declared_failure(parsed, stderr)
        retry_reason = _openclaw_retry_reason(
            parsed,
            stderr,
            returncode=proc.returncode,
            timed_out=timed_out,
            provider_failure=provider_failure,
            declared_failure=declared_failure,
        )
        if provider_failure is not None or declared_failure:
            text = ""
        healthy = (
            proc.returncode == 0
            and not timed_out
            and provider_failure is None
            and not declared_failure
        )
        model_activity = _openclaw_model_activity(parsed)
        empty_flags = empty_completion_flags(
            text=text, model_activity=model_activity, healthy=healthy
        )
        completed = healthy and not empty_flags["empty_completion"]
        stats = _stats_from_openclaw_output(parsed)
        raw = {
            "cmd": _redact_cmd(cmd),
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "json": parsed,
            "text": text,
            "session_id": session_id,
            "session_key": session_key,
            "openclaw_home": str(openclaw_home),
            "workdir": str(agent_workdir),
            "process_cwd": str(self._openclaw_process_cwd(agent_workdir)),
            "runtime_s": time.time() - started_at,
            "timeout_s": timeout_s,
            "timed_out": timed_out,
            "stats": stats,
            "declared_failure": declared_failure,
            "retryable": retry_reason is not None,
            "retry_reason": retry_reason,
            **provider_failure_flags(provider_failure),
            **empty_flags,
        }
        _write_json(turns_dir / f"turn-{turn_index:04d}.json", raw)
        (turns_dir / f"turn-{turn_index:04d}.txt").write_text(text, encoding="utf-8")
        return OpenClawTurnResult(
            completed=completed,
            text=text,
            session_id=session_id,
            # Precedence: a timeout is a fact the harness caused and can
            # assert; a provider refusal is read out of the runtime's own
            # verdict, which a killed process may never have written.
            status=None
            if completed
            else (
                ("timeout" if timed_out else None)
                or (AgentTurnStatus.PROVIDER_ERROR if provider_failure else None)
                or (
                    AgentTurnStatus.TRANSPORT_ERROR
                    if declared_failure and proc.returncode == 0
                    else None
                )
                or ("empty_completion" if empty_flags["empty_completion"] else None)
                or f"exit_{proc.returncode}"
            ),
            raw=raw,
        )

    def complete(self, messages: list[dict], **kwargs: Any) -> str:
        content = "\n\n".join(str(message.get("content") or "") for message in messages)
        response = self.run(EvalRequest(prompt=content, metadata=kwargs))
        if response.error:
            raise RuntimeError(response.error)
        return response.content

    def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_executor,
        **kwargs: Any,
    ) -> CompletionResult:
        raise NotImplementedError(
            "OpenClawBackend owns tool execution inside OpenClaw CLI"
        )

    def close(self) -> None:
        pass

    def _turn_command(
        self, *, message: str, session_key: str, timeout_s: float | None
    ) -> list[str]:
        cmd = [
            *self._openclaw_command(),
            "agent",
            # No ``--local``: the turn runs through the resident gateway, so a
            # turn costs a thin client rather than a whole embedded runtime.
            "--json",
            "--agent",
            "main",
            # OpenClaw 2026.3.11 names this CLI option --session-id. Newer
            # source checkouts briefly exposed --session-key, but using that
            # spelling against the locked release exits before a model call.
            "--session-id",
            session_key,
            "--message",
            message,
        ]
        effective_timeout = timeout_s if timeout_s is not None else self.timeout
        if effective_timeout and effective_timeout > 0:
            cmd.extend(["--timeout", str(max(1, int(effective_timeout)))])
        return cmd

    def _openclaw_command(self) -> list[str]:
        if self.openclaw_bin:
            return [self.openclaw_bin]
        if not (self.openclaw_root / "package.json").exists():
            raise RuntimeError(
                "OpenClaw checkout is missing or incomplete. "
                f"Expected package.json at {self.openclaw_root / 'package.json'}. "
                "Set --openclaw-root/OPENCLAW_ROOT to a complete OpenClaw checkout, "
                "or restore .runtime/baselines/openclaw before using the openclaw backend."
            )
        source_runner = self.openclaw_root / "scripts" / "run-node.mjs"
        if source_runner.exists():
            node_modules = self.openclaw_root / "node_modules"
            if not node_modules.exists():
                raise RuntimeError(
                    "OpenClaw dependencies are not installed. "
                    f"Run `corepack pnpm install` in {self.openclaw_root} before using the openclaw backend."
                )
            return ["node", str(source_runner)]
        launcher = self.openclaw_root / "openclaw.mjs"
        if launcher.exists():
            return [str(launcher)]
        return ["openclaw"]

    def _openclaw_process_cwd(self, agent_workdir: Path) -> Path:
        if self.openclaw_bin:
            return agent_workdir
        if (self.openclaw_root / "scripts" / "run-node.mjs").exists():
            return self.openclaw_root
        return agent_workdir

    def _write_config(
        self,
        *,
        openclaw_home: Path,
        workspace: str | Path,
        gateway_port: int | None = None,
    ) -> None:
        # ``workspace`` is read by the CLI *inside* the namespace, so callers
        # pass the canonical mount name rather than the host path.
        provider, provider_model = _split_model(self.model)
        # Which wire protocol OpenClaw speaks to ``baseUrl``: Anthropic Messages
        # or OpenAI (Responses by default). The credential is always an API key
        # (normally the inference gateway's token).
        use_anthropic_api = self.anthropic_messages
        if use_anthropic_api:
            # ``_split_model`` defaults an unqualified id to ``openai``; the
            # provider id has to be ``anthropic`` for OpenClaw to look the
            # credential up under that name at all.
            provider = "anthropic"
        model_ref = f"{provider}/{provider_model}"
        if use_anthropic_api:
            provider_api = "anthropic-messages"
        else:
            provider_api = self.openai_api_mode or "openai-responses"
        base_url = (
            self.openclaw_base_url or _OPENCLAW_ANTHROPIC_BASE_URL
            if use_anthropic_api
            else self.openclaw_base_url or _OPENCLAW_OPENAI_BASE_URL
        )
        # Routing only, declared as an *empty* ``models`` array.  Two measured
        # facts against this checkout's OpenClaw (2026.3.11, 29dc654) force
        # exactly this shape and rule out both neighbours.
        #
        # Omitting ``models`` does not work at all: ``ModelProviderSchema``
        # (``src/config/zod-schema.core.ts:227-240``) declares it
        # ``z.array(ModelDefinitionSchema)`` with no ``.optional()``, so config
        # load fails with "models.providers.openai.models: Invalid input:
        # expected array, received undefined" and the gateway exits before it
        # listens.
        #
        # A *populated* array is not a routing hint but a model definition, and
        # OpenClaw finishes it with its own numbers at config load:
        # ``applyModelDefinitionDefaults`` (``src/config/defaults.ts:255-266``)
        # stamps ``contextWindow=DEFAULT_CONTEXT_TOKENS`` (200000),
        # ``maxTokens=min(8192, contextWindow)`` and an all-zero ``cost`` onto
        # every entry that omits them.  Those stamped numbers then outrank the
        # catalog, because ``applyConfiguredProviderOverrides``
        # (``src/agents/pi-embedded-runner/model.ts:104-110``) resolves
        # ``configuredModel?.contextWindow ?? discoveredModel.contextWindow``.
        #
        # An empty array is pi's documented "override-only" provider shape
        # (``pi-coding-agent/dist/core/model-registry.js:300-339``: a provider
        # with no models needs a ``baseUrl``, and ``parseModels`` skips it), so
        # nothing is merged over the catalog while ``baseUrl``/``apiKey`` still
        # override it.  Measured by driving ``resolveModel`` immediately after
        # ``ensureOpenClawModelsJson``:
        #
        #   models=[stub]  gpt-5.4  ctx=200000  max=8192    cost=0/0/0/0
        #   models=[]      gpt-5.4  ctx=272000  max=128000  cost=2.5/15/0.25/0
        #   models omitted          config invalid, gateway never listens
        #
        # ``models.mode`` is not what did this and is left alone: "merge" and
        # "replace" measured identically on all three rows.  A model id the
        # catalog does not carry has no entry to restore and falls through to
        # OpenClaw's own generic default either way (measured ctx=200000 for
        # ``gpt-5.6-terra``, with or without the stub).  The benchmark measures
        # each harness's own context budget rather than pinning one, so nothing
        # is declared here beyond the routing the session needs -- wire
        # protocol, base URL, credential.
        provider_config: dict[str, Any] = {
            "api": provider_api,
            "baseUrl": base_url,
            "models": [],
        }
        if use_anthropic_api and self.openclaw_api_key:
            # Anthropic wire, api-key credential: the gateway case.  The key is
            # named, never inlined, and reaches the CLI as ANTHROPIC_API_KEY.
            provider_config["auth"] = "api-key"
            provider_config["apiKey"] = {
                "source": "env",
                "provider": "default",
                "id": "ANTHROPIC_API_KEY",
            }
        elif self.openclaw_base_url and self.openclaw_api_key:
            provider_config["auth"] = "api-key"
            provider_config["apiKey"] = {
                "source": "env",
                "provider": "default",
                "id": "OPENAI_API_KEY",
            }
        agent_defaults: dict[str, Any] = {
            "workspace": str(workspace),
            "model": {"primary": model_ref},
            "skipBootstrap": True,
        }
        if self.config_timeout_seconds is not None:
            agent_defaults["timeoutSeconds"] = int(self.config_timeout_seconds)
        config = {
            "agents": {
                "defaults": agent_defaults,
                "list": [
                    {
                        "id": "main",
                        "default": True,
                        "workspace": str(workspace),
                        "model": {"primary": model_ref},
                    }
                ],
            },
            "models": {
                "mode": "replace",
                "providers": {provider: provider_config},
            },
            # Keep OpenClaw's native tool catalog intact. Workspace scoping is
            # a filesystem boundary, not a reason to remove native tools.
            "tools": {
                "profile": "full",
                "fs": {"workspaceOnly": True},
                # ``security``/``ask`` stated rather than inherited. OpenClaw's
                # documented exec defaults are ``security: "deny"`` with
                # ``ask: "on-miss"`` and an ``askFallback`` of ``deny``, and a
                # headless container has no UI to answer the prompt with -- so
                # the run either blocks on an approval nobody will give or has
                # every exec denied. codex, claude and hermes all pin their
                # bypass explicitly
                # (``--dangerously-bypass-approvals-and-sandbox``,
                # ``--permission-mode bypassPermissions``, ``approvals.mode:
                # "off"``); this is OpenClaw's equivalent. Ported from the
                # outer ``eval_framework/backends/openclaw_backend.py`` copy,
                # which has carried it since the divergence was found there.
                "exec": {
                    "applyPatch": {"workspaceOnly": True},
                    "security": "full",
                    "ask": "off",
                },
            },
        }
        if gateway_port:
            # Resident gateway.  ``agent`` without ``--local`` runs the turn
            # through this process instead of building a whole agent runtime per
            # turn -- which measured ~33s of process start/stop against ~17s of
            # actual model time.  The port has to live here rather than on the
            # command line: ``openclaw agent`` and ``openclaw gateway health``
            # take no ``--port`` and find the gateway through this config.
            config["gateway"] = {
                "mode": "local",
                "port": int(gateway_port),
                "bind": "loopback",
                "auth": {"mode": "none"},
            }
        config_path = openclaw_home / "openclaw.json"
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def _prepare_codex_home(self, target: Path) -> Path:
        # An empty, run-private CODEX_HOME: nothing is copied from the host, so
        # no host credential or configuration can reach the agent.
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _base_env(self, env: dict[str, str], *, openclaw_home: Path) -> dict[str, str]:
        env = dict(env)
        isolated_home = openclaw_home / "home"
        isolated_home.mkdir(parents=True, exist_ok=True)
        env["OPENCLAW_HOME"] = str(openclaw_home)
        env["OPENCLAW_STATE_DIR"] = str(openclaw_home / "state")
        env["OPENCLAW_CONFIG_PATH"] = str(openclaw_home / "openclaw.json")
        env["HOME"] = str(isolated_home)
        env["XDG_CONFIG_HOME"] = str(isolated_home / ".config")
        env["XDG_DATA_HOME"] = str(isolated_home / ".local" / "share")
        env["XDG_CACHE_HOME"] = str(isolated_home / ".cache")
        env["NO_COLOR"] = "1"
        self._ensure_pnpm_on_path(env=env, openclaw_home=openclaw_home)
        return env

    def _ensure_pnpm_on_path(self, *, env: dict[str, str], openclaw_home: Path) -> None:
        if shutil.which("pnpm", path=env.get("PATH")) is not None:
            return
        corepack = shutil.which("corepack", path=env.get("PATH"))
        if corepack is None:
            return
        bin_dir = openclaw_home / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        pnpm_shim = bin_dir / "pnpm"
        pnpm_shim.write_text(
            '#!/usr/bin/env bash\nexec corepack pnpm "$@"\n',
            encoding="utf-8",
        )
        pnpm_shim.chmod(0o755)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"


def _absolute_eval_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


def _split_model(model: str) -> tuple[str, str]:
    stripped = model.strip()
    if "/" in stripped:
        provider, provider_model = stripped.split("/", 1)
        return (provider or "openai", provider_model or stripped)
    return ("openai", stripped)


def _clean_base_url(base: str | None) -> str | None:
    if not base:
        return None
    cleaned = str(base).strip()
    if not cleaned:
        return None
    return cleaned.rstrip("/")


def _clear_proxy_env(env: dict[str, str]) -> None:
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "WS_PROXY",
        "WSS_PROXY",
        "ws_proxy",
        "wss_proxy",
        "NODE_USE_ENV_PROXY",
    ):
        env.pop(key, None)


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = (text or "").strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _resolve_openclaw_config_timeout_seconds(value: float | int | None) -> float | None:
    """Keep zero as OpenClaw's native timeout default."""

    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(resolved):
        return None
    if resolved <= 0:
        return None
    return resolved


_OPENCLAW_RUN_FAILED_MARKER = "iserror=true"
#: Channels on which OpenClaw attributes a failure to the model call.
#:
#: The first two are the HTTP transport logs, and they are all a stubbed provider
#: ever produces. A real refusal does not go through them: measured against the
#: live upstream hitting its usage limit, OpenClaw emitted
#: ``isError=true`` with **no** transport line at all, so the run was correctly
#: seen as failed but could not be attributed and came back ``exit_1`` -- an
#: outage scored as a crash. What it did emit, and what the last two markers
#: name:
#:
#:   [agent/embedded] embedded run failover decision: ... reason=rate_limit
#:                                                    from=openai/gpt-5.4 ...
#:   [model-fallback/decision] model fallback decision: decision=candidate_failed
#:                            requested=openai/gpt-5.4 reason=rate_limit ...
#:
#: Both name a specific model call and why it failed, so they attribute as
#: narrowly as a transport log does -- an OpenClaw crash emits neither.
_OPENCLAW_MODEL_CALL_LOGS = (
    "[model-fetch]",
    "-transport]",
    "embedded run failover decision",
    "[model-fallback/decision]",
)


def _provider_failure_kind(parsed: dict[str, Any], stderr: str) -> str | None:
    """Name a model-provider refusal OpenClaw reported, if any.

    OpenClaw writes nothing at all to stdout when a run fails -- verified
    against the real CLI at 402/401/429/500 -- so unlike the other three
    backends there is no JSON verdict to read.  What it does write, on its own
    log channel, is ``embedded run agent end: ... isError=true ...``: OpenClaw
    stating that this run produced no answer.  That is the structural signal.

    Attribution to the provider comes from OpenClaw's model-call transport logs
    (``[provider-transport-fetch] [model-fetch] response ... status=<n>`` and
    ``[<api>-transport] ... error ... status=<n> code=<n>``).  Requiring one of
    those lines is what keeps an OpenClaw crash from being reported as an
    outage, and restricting the search to those lines is what keeps a number in
    an unrelated log line from naming one.
    """

    if parsed:
        # A run that produced a parseable result is a run OpenClaw finished;
        # the failure path never gets that far.
        return None
    if _OPENCLAW_RUN_FAILED_MARKER not in stderr.lower():
        return None
    model_call_lines = [
        line
        for line in stderr.splitlines()
        if any(marker in line.lower() for marker in _OPENCLAW_MODEL_CALL_LOGS)
    ]
    if not model_call_lines:
        return None
    return provider_failure_kind("\n".join(model_call_lines)) or PROVIDER_UNAVAILABLE


def _openclaw_declared_failure(parsed: dict[str, Any], stderr: str) -> bool:
    """Detect OpenClaw's machine/runtime failure envelope.

    The CLI has emitted both a JSON ``status=error`` envelope and a stderr-only
    ``isError=true`` envelope across versions.  Neither is an assistant reply.
    """

    lowered_stderr = stderr.lower()
    if _OPENCLAW_RUN_FAILED_MARKER in lowered_stderr:
        return True
    if any(
        marker in lowered_stderr
        for marker in (
            "gateway timeout after",
            "embedded run timeout",
            "timed out during compaction",
            "unsubscribed during compaction",
        )
    ):
        return True
    pending: list[Any] = [parsed]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key, item in value.items():
                lowered_key = str(key).lower().replace("-", "_")
                if lowered_key in {"iserror", "is_error"} and item is True:
                    return True
                if lowered_key in {"aborted", "timed_out", "timeout"} and item is True:
                    return True
                if lowered_key in {"status", "state"} and str(item).lower() in {
                    "error",
                    "failed",
                }:
                    return True
                if lowered_key == "summary" and str(item).lower().strip() in {
                    "error",
                    "failed",
                }:
                    return True
                pending.append(item)
        elif isinstance(value, list):
            pending.extend(value)
    return False


def _openclaw_should_discard_resident_gateway(raw: dict[str, Any]) -> bool:
    """Whether the next retry must start a new resident OpenClaw gateway."""

    if raw.get("retry_reason") == "openclaw_compaction_timeout":
        return True
    blob = "\n".join(str(raw.get(key) or "") for key in ("stdout", "stderr"))
    return "gateway timeout after" in blob.lower()


def _openclaw_retry_reason(
    parsed: dict[str, Any],
    stderr: str,
    *,
    returncode: int,
    timed_out: bool,
    provider_failure: str | None,
    declared_failure: bool,
) -> str | None:
    if provider_failure in {"billing_failure", "entitlement_failure"}:
        return None
    if timed_out:
        return "openclaw_timeout"
    lowered = stderr.lower()
    if any(
        marker in lowered
        for marker in (
            "embedded run timeout",
            "timed out during compaction",
            "unsubscribed during compaction",
        )
    ):
        return "openclaw_compaction_timeout"
    if "llm request failed" in lowered:
        return "gateway_llm_request_failed"
    if provider_failure is not None:
        return provider_failure
    if declared_failure:
        return "openclaw_gateway_error"
    if returncode != 0:
        return "openclaw_turn_exit"
    return None


def _text_from_openclaw_output(output: dict[str, Any]) -> str:
    payloads = output.get("payloads")
    if isinstance(payloads, list):
        texts = [
            str(payload.get("text") or "").strip()
            for payload in payloads
            if isinstance(payload, dict) and str(payload.get("text") or "").strip()
        ]
        if texts:
            return "\n\n".join(texts)
    result = output.get("result")
    if isinstance(result, dict):
        payloads = result.get("payloads")
        if isinstance(payloads, list):
            texts = [
                str(payload.get("text") or "").strip()
                for payload in payloads
                if isinstance(payload, dict) and str(payload.get("text") or "").strip()
            ]
            if texts:
                return "\n\n".join(texts)
    for key in ("summary", "text", "output"):
        value = output.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _session_id_from_openclaw_output(output: dict[str, Any]) -> str | None:
    for scope in _openclaw_scopes(output):
        for key in ("sessionId", "session_id"):
            value = scope.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        meta = scope.get("meta")
        if not isinstance(meta, dict):
            continue
        # agentMeta is where the embedded runner actually puts it.
        for holder in (meta, meta.get("agentMeta")):
            if not isinstance(holder, dict):
                continue
            value = holder.get("sessionId") or holder.get("session_id")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _openclaw_prompt_tokens(usage: Any) -> int | None:
    """The whole prompt side of one OpenClaw turn, cache included.

    OpenClaw reports the prompt in three parts (``input``, ``cacheRead``,
    ``cacheWrite``) and ``input`` alone is only what missed the cache entirely
    -- often a literal 2 tokens.  Reading it as the prompt total made a 1-day
    run record 154 prompt tokens while its own transcript held 2.66M.  This is
    the same sum ``drain_telemetry`` uses for ``context_tokens``, so the two
    paths cannot disagree about what a turn cost.
    """

    uncached = _usage_int(usage, "prompt_tokens", "input_tokens", "inputTokens", "input")
    cache_read = _usage_int(
        usage, "cached_input_tokens", "cache_read_tokens", "cacheReadTokens", "cacheRead"
    )
    cache_write = _usage_int(
        usage, "cache_write_tokens", "cacheWriteTokens", "cacheWrite"
    )
    parts = [value for value in (uncached, cache_read, cache_write) if value]
    if not parts:
        return uncached
    return sum(parts)


def _stats_from_openclaw_output(output: dict[str, Any]) -> dict[str, int | str | None]:
    usage, token_source = _openclaw_usage(output)
    return {
        "step_count": 1,
        "llm_calls": _openclaw_inference_count(output, usage),
        "prompt_tokens": _openclaw_prompt_tokens(usage),
        "completion_tokens": _usage_int(
            usage, "completion_tokens", "output_tokens", "outputTokens", "output"
        ),
        "cached_input_tokens": _usage_int(
            usage,
            "cached_input_tokens",
            "cache_read_tokens",
            "cachedInputTokens",
            "cacheRead",
        ),
        "step_source": "openclaw_agent_turn",
        "token_source": token_source,
        "llm_call_source": "openclaw_execution_trace_attempts",
    }


def _openclaw_model_activity(output: dict[str, Any]) -> bool | None:
    """Did OpenClaw report that any inference happened this turn?

    OpenClaw's usage block moves between ``usage``, ``meta.usage`` and
    ``meta.agentMeta.usage`` depending on version, so reuse the same resolver
    the stats path uses rather than a second guess at the shape.  When no usage
    block is present at all the answer is ``None`` -- unknown, not idle -- so an
    OpenClaw build that simply does not report usage can never have a quiet turn
    read as a broken one.
    """

    if not output:
        return None
    usage, _source = _openclaw_usage(output)
    observed = token_usage_observed(usage)
    if observed:
        return True
    # ``executionTrace.attempts`` is a list of model calls OpenClaw actually
    # dispatched, so a non-empty one is activity even when the usage block came
    # back zeroed.  ``_openclaw_inference_count`` is deliberately *not* reused
    # here: its fallback returns 1 whenever a usage mapping merely exists, which
    # is presence rather than evidence, and would report every all-zero ledger
    # as a working turn -- exactly the reading this rule exists to refuse.
    meta = output.get("meta")
    trace = meta.get("executionTrace") if isinstance(meta, dict) else None
    attempts = trace.get("attempts") if isinstance(trace, dict) else None
    if isinstance(attempts, list) and any(
        isinstance(attempt, dict) for attempt in attempts
    ):
        return True
    return observed


def _openclaw_scopes(output: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """The envelopes one OpenClaw turn's fields may live in.

    agent --json wraps its payload in result; older shapes put the same
    fields at the top level. Probe both, nearest first.
    """

    scopes: list[dict[str, Any]] = [output]
    result = output.get("result")
    if isinstance(result, dict):
        scopes.append(result)
    return tuple(scopes)


def _openclaw_usage(output: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    for scope in _openclaw_scopes(output):
        usage = scope.get("usage")
        if isinstance(usage, dict):
            return usage, "openclaw_json_usage"
        meta = scope.get("meta")
        if not isinstance(meta, dict):
            continue
        usage = meta.get("usage")
        if isinstance(usage, dict):
            return usage, "openclaw_meta_usage"
        agent_meta = meta.get("agentMeta")
        if isinstance(agent_meta, dict):
            usage = agent_meta.get("usage")
            if isinstance(usage, dict):
                return usage, "openclaw_agent_meta_usage"
    return {}, None


def _openclaw_inference_count(
    output: dict[str, Any], usage: dict[str, Any]
) -> int | None:
    attempts = None
    for scope in _openclaw_scopes(output):
        meta = scope.get("meta")
        execution_trace = meta.get("executionTrace") if isinstance(meta, dict) else None
        if isinstance(execution_trace, dict) and isinstance(
            execution_trace.get("attempts"), list
        ):
            attempts = execution_trace["attempts"]
            break
    if isinstance(attempts, list):
        inference_attempts = [
            attempt for attempt in attempts if isinstance(attempt, dict)
        ]
        return len(inference_attempts)
    if usage:
        return 1
    return None


def _usage_int(values: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = values.get(key)
        parsed = stat_int_or_none(value)
        if parsed is not None:
            return parsed
    return None


def _merge_openclaw_session_stats(
    base: dict[str, Any],
    update: Any,
) -> dict[str, int | str | None]:
    merged: dict[str, int | str | None] = dict(base)
    if not isinstance(update, dict):
        return merged
    for key in (
        "step_count",
        "llm_calls",
        "prompt_tokens",
        "completion_tokens",
        "cached_input_tokens",
    ):
        merged[key] = stat_int(merged.get(key)) + stat_int(update.get(key))
    merged["step_source"] = (
        update.get("step_source") or merged.get("step_source") or "openclaw_agent_turn"
    )
    merged["token_source"] = (
        update.get("token_source")
        or merged.get("token_source")
        or "openclaw_agent_json"
    )
    merged["llm_call_source"] = update.get("llm_call_source") or merged.get(
        "llm_call_source"
    )
    return merged


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def _redact_cmd(cmd: list[str]) -> list[str]:
    redacted: list[str] = []
    skip_next = False
    for item in cmd:
        if skip_next:
            redacted.append("<redacted>")
            skip_next = False
            continue
        redacted.append(item)
        if item in {"--api-key", "--api_key"}:
            skip_next = True
    return redacted


def _safe_session_key(value: str) -> str:
    return (
        "".join(ch if ch.isalnum() or ch in "._:-" else "-" for ch in value).strip("-")
        or "session"
    )


def _persistent_openclaw_session_key(run_root: Path) -> str:
    """Return the durable CLI routing key for one OpenClaw run."""

    persisted = load_native_session_id(run_root, "openclaw")
    if persisted:
        return persisted
    session_key = (
        f"agent:main:{_safe_session_key(stable_run_session_id(run_root, 'openclaw'))}"
    )
    save_native_session_id(run_root, "openclaw", session_key)
    return session_key
