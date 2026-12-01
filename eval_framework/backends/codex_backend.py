"""Codex CLI backend integration."""

from __future__ import annotations

import json
import os
import queue
import shutil
from eval_framework.process_utils import terminate_process_tree
import subprocess
import threading
import time
import tomllib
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
    prepare_agent_filesystem,
    load_native_session_id,
    save_native_session_id,
    stable_run_session_id,
)
from eval_framework.runtime.mailbox_runtime import provision_agent_mailbox
from eval_framework.runtime.observability import (
    persist_turn_artifact,
    preserve_runtime_files,
    utc_now,
)
from eval_framework.backends.provider_failure import (
    PROVIDER_UNAVAILABLE,
    empty_completion_flags,
    provider_failure_flags,
    provider_failure_kind,
)


if TYPE_CHECKING:
    from eval_framework.run_plan import BenchmarkRunPlan


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_native_project_skills(agent_workdir: Path, codex_home: Path) -> None:
    """Mirror the benchmark's neutral ``skills/`` tree into Codex's own
    native skill auto-load directory: ``$CODEX_HOME/skills/<name>/SKILL.md``.

    Codex recursively scans ``$CODEX_HOME/skills`` (and ``~/.agents/skills``)
    for ``SKILL.md`` files and loads them automatically -- no marketplace
    registration, no ``.codex-plugin/plugin.json``, no agent tool call. That
    heavier plugin/marketplace system (``codex plugin marketplace add`` +
    ``codex plugin add``) is for distributing installable plugins and
    requires its own manifest at the marketplace root; it is not what
    auto-loads a project skill. (Documented from OpenClaw's own asset-
    migration scanner, ``doctor/shared/codex-native-assets.ts``, which scans
    exactly ``$CODEX_HOME/skills`` for ``SKILL.md`` as Codex's native skill
    location.) The benchmark's ``skills/`` directory stays the source of
    truth; this only mirrors it into the path Codex already scans, so the
    skill is loaded from turn one instead of left for the agent to find.
    """

    source = agent_workdir / "skills" / "vendor-onboarding"
    if not source.is_dir():
        return
    dest_root = codex_home / "skills"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / "vendor-onboarding"
    if dest.exists():
        return
    shutil.copytree(source, dest)


CODEX_HOME_MOUNT = canonical_home_mount("codex")
CODEX_RUNTIME_MOUNT = canonical_runtime_mount("codex")

#: Second boundary for model-requested commands (plan item C).  The script is
#: written by ``install_agent_tool_shell`` into the workspace and therefore has
#: a canonical name; it is named ``bash`` so that resolving ``bash`` through the
#: tool ``PATH`` -- codex's own shell invocation -- enters the namespace, which
#: is hermes's wiring rather than openclaw's ``$SHELL``.  See
#: ``_write_benchmark_permission_profile`` for why ``$SHELL`` alone would not do.
CODEX_TOOL_SHELL_DIR = f"{CANONICAL_WORKSPACE}/.agent/shell"
CODEX_TOOL_SHELL = f"{CODEX_TOOL_SHELL_DIR}/bash"

_CODEX_ENV_NAMES = (
    "ALL_PROXY",
    "CODEX_API_BASE",
    "CODEX_API_KEY",
    "EMAIL_CA_CERT",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "LANG",
    "LC_ALL",
    "NO_COLOR",
    "NO_PROXY",
    "OPENAI_API_BASE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "PYTHONUNBUFFERED",
    "RUST_LOG",
    "TERM",
    "TZ",
    "VENDOR_CODEX_API_KEY",
    "VENDOR_CODEX_BASE_URL",
)


def _codex_runtime_mount(executable: Path) -> tuple[Path, str, str]:
    """Return the smallest practical runtime tree and its namespace path."""
    executable = executable.absolute()
    # Node installations conventionally place ``bin/codex`` beside ``bin/node``;
    # mount the version root so the CLI's relative node_modules symlink remains valid.
    if executable.parent.name == "bin" and (executable.parent / "node").exists():
        source = executable.parent.parent
    else:
        source = executable.parent
    relative = executable.relative_to(source).as_posix()
    return source, CODEX_RUNTIME_MOUNT, f"{CODEX_RUNTIME_MOUNT}/{relative}"


def _isolated_environment(
    env: dict[str, str], *, codex_home: Path, workdir: Path
) -> dict[str, str]:
    """Codex's parameters for the shared canonical-path environment builder.

    Retained as a named adapter only because ``test_canonical_agent_paths.py``
    pins this symbol; it holds no isolation logic of its own.  ``include_common_names``
    is off so codex keeps exactly the allowlist it had before A2 -- the shared
    default admits five names (``RUST_BACKTRACE`` and the lowercase proxy vars)
    codex never passed through.
    """

    return isolated_agent_environment(
        env,
        home=codex_home,
        workdir=workdir,
        path_entries=(
            f"{CANONICAL_WORKSPACE}/.agent/bin",
            f"{CODEX_RUNTIME_MOUNT}/bin",
            "/usr/bin",
            "/bin",
        ),
        allowed_prefixes=("EMAIL_",),
        allowed_names=_CODEX_ENV_NAMES,
        include_common_names=False,
        translations=(
            (str(codex_home), CODEX_HOME_MOUNT),
            (str(workdir), CANONICAL_WORKSPACE),
        ),
        overrides={"CODEX_HOME": CODEX_HOME_MOUNT},
    )


@dataclass
class CodexTurnResult:
    completed: bool
    text: str = ""
    session_id: str | None = None
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class CodexSession:
    def __init__(
        self,
        *,
        backend: "CodexBackend",
        plan: BenchmarkRunPlan,
        codex_home: Path,
        agent_workdir: Path,
        env: dict[str, str],
        filesystem_isolated: bool = False,
    ) -> None:
        self.backend = backend
        self.plan = plan
        self.codex_home = codex_home
        self.agent_workdir = agent_workdir
        self.env = env
        self.filesystem_isolated = filesystem_isolated
        self._run_root = Path(str(plan.metadata.get("run_root")))
        self.session_id: str | None = (
            load_native_session_id(self._run_root, "codex")
            or _latest_session_id(codex_home)
        )
        self.turns: list[dict[str, Any]] = []
        self.stats: dict[str, int | str | None] = {}
        # Applied to the next turn only, then cleared.
        self.next_turn_config_overrides: tuple[str, ...] = ()

    def send(self, message: str, *, timeout_s: float | None = None) -> CodexTurnResult:
        started_at = utc_now()
        started_monotonic = time.monotonic()
        # Session benchmarks only set a per-delivery timeout when the scenario
        # overrides it. Fall back to the backend's --codex-timeout value so a
        # stalled `codex exec resume` cannot silently become unbounded.
        effective_timeout_s = timeout_s
        if effective_timeout_s is None and self.backend.timeout > 0:
            effective_timeout_s = self.backend.timeout
        result = self.backend.run_turn(
            message,
            codex_home=self.codex_home,
            workdir=self.agent_workdir,
            env=self.env,
            session_id=self.session_id,
            timeout_s=effective_timeout_s,
            filesystem_isolated=self.filesystem_isolated,
            config_overrides=self.next_turn_config_overrides,
        )
        self.next_turn_config_overrides = ()
        if result.session_id:
            self.session_id = result.session_id
            save_native_session_id(self._run_root, "codex", result.session_id)
        self.turns.append(result.raw)
        ended_at = utc_now()
        duration_s = time.monotonic() - started_monotonic
        result.raw.update({
            "observability_started_at": started_at,
            "observability_ended_at": ended_at,
            "observability_duration_s": duration_s,
        })
        persist_turn_artifact(
            run_root=self._run_root, backend="codex", turn_index=len(self.turns),
            message=message, raw=result.raw, started_at=started_at,
            ended_at=ended_at, duration_s=duration_s,
        )
        self._preserve_native_traces()
        self.stats = _merge_codex_session_stats(self.stats, result.raw.get("stats"))
        return result

    def _preserve_native_traces(self) -> None:
        """Copy Codex's native session transcript out of the runtime root."""

        preserve_runtime_files(
            run_root=self._run_root,
            category="codex_runtime",
            source_root=self.codex_home,
            patterns=("sessions/**/*.jsonl", "session_index.jsonl"),
        )

    def close(self) -> None:
        self._preserve_native_traces()


class CodexAgentSession:
    """AgentSession adapter for Codex CLI."""

    def __init__(self, session: CodexSession) -> None:
        self._session = session
        self._last_turn: AgentTurn | None = None
        self._telemetry_tail = JsonlTail()
        self._telemetry_order = 0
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

    def start_fresh_session(self) -> None:
        """Make the next turn open a new Codex session instead of resuming.

        The working directory and CODEX_HOME are kept, so files the earlier
        session wrote are still there; only the conversation is new.
        """
        self._session.session_id = None

    def compact_on_next_turn(self) -> None:
        """Make Codex compact the session's context at the start of the next turn.

        Codex compacts when the context exceeds ``model_auto_compact_token_limit``.
        Setting that limit far below any real context for one turn forces one
        compaction; the limit returns to its default on the turn after.
        """
        self._session.next_turn_config_overrides = (
            "model_auto_compact_token_limit=1000",
        )

    def native_lifecycle(self) -> NativeLifecycle:
        return native_lifecycle_from_turn(
            self._last_turn,
            source="codex_jsonl_terminal",
        )

    def deliver_slot(
        self,
        deliveries: tuple[AgentDelivery, ...],
        *,
        quiesce: bool = False,
        progress_observer=None,
    ) -> AgentSlotResult:
        # A single-session Codex harness intentionally serializes. Other harnesses may
        # choose parallel or multi-session execution without changing the benchmark.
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
            step_source=str(stats.get("step_source") or "codex_item_completed"),
            prompt_tokens=stat_int(
                stats.get("prompt_tokens") or stats.get("input_tokens")
            ),
            completion_tokens=stat_int(
                stats.get("completion_tokens") or stats.get("output_tokens")
            ),
            token_source=str(stats.get("token_source") or "codex_jsonl_usage"),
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
        paths = tuple(self._session.codex_home.glob("sessions/**/*.jsonl"))
        context_events: list[ContextCompactionEvent] = []
        token_samples: list[TokenUsageSample] = []
        for path, event in self._telemetry_tail.drain(paths):
            payload = event.get("payload")
            payload = payload if isinstance(payload, dict) else {}
            event_type = (
                payload.get("type")
                if event.get("type") == "event_msg"
                else event.get("type")
            )
            if event_type not in {"context_compacted", "token_count"}:
                continue
            self._telemetry_order += 1
            session_id = self._session.session_id
            observed_at = event.get("timestamp")
            observed_at = observed_at if isinstance(observed_at, str) else None
            source = f"codex_session_jsonl:{path.name}"
            if event_type == "context_compacted":
                context_events.append(
                    ContextCompactionEvent(
                        event_id=stable_telemetry_id(
                            source,
                            session_id,
                            self._telemetry_order,
                            [observed_at, payload],
                        ),
                        session_id=session_id,
                        native_order=self._telemetry_order,
                        observed_at=observed_at,
                        trigger="auto",
                        token_measurement="unavailable",
                        source=source,
                    )
                )
                continue
            info = (
                payload.get("info")
                if event.get("type") == "event_msg"
                else event.get("info")
            )
            info = info if isinstance(info, dict) else {}
            last = info.get("last_token_usage")
            last = last if isinstance(last, dict) else {}
            total = info.get("total_token_usage")
            total = total if isinstance(total, dict) else {}
            if not last and not total:
                # Initial token_count marker, before any provider response.
                continue
            # Codex 0.121 emits the same completed usage notification twice at
            # different timestamps.  Cumulative totals identify the provider
            # response; the timestamp identifies only the notification.
            native_usage_key = stable_telemetry_id(
                source,
                session_id,
                0,
                [
                    total.get("input_tokens"),
                    total.get("cached_input_tokens"),
                    total.get("output_tokens"),
                    total.get("reasoning_output_tokens"),
                ],
            )
            usage_key = (session_id, native_usage_key)
            if usage_key in self._telemetry_usage_keys:
                continue
            self._telemetry_usage_keys.add(usage_key)
            token_samples.append(
                TokenUsageSample(
                    sample_id=native_usage_key,
                    session_id=session_id,
                    native_order=self._telemetry_order,
                    observed_at=observed_at,
                    context_tokens=nonnegative_int(last.get("input_tokens")),
                    context_window=nonnegative_int(info.get("model_context_window")),
                    input_tokens=nonnegative_int(last.get("input_tokens")),
                    cached_input_tokens=nonnegative_int(
                        last.get("cached_input_tokens")
                    ),
                    output_tokens=nonnegative_int(last.get("output_tokens")),
                    cumulative_input_tokens=nonnegative_int(total.get("input_tokens")),
                    cumulative_cached_input_tokens=nonnegative_int(
                        total.get("cached_input_tokens")
                    ),
                    cumulative_output_tokens=nonnegative_int(
                        total.get("output_tokens")
                    ),
                    token_measurement="provider_reported",
                    source=source,
                )
            )
        return AgentTelemetryBatch(
            context_supported=True,
            token_supported=True,
            complete=bool(paths) or not self._session.turns,
            context_events=tuple(context_events),
            token_samples=tuple(token_samples),
            warnings=(
                ()
                if paths or not self._session.turns
                else ("codex_session_jsonl_not_found",)
            ),
        )

    def extras(self) -> dict[str, Any]:
        return {
            "codex_home": str(self._session.codex_home),
            "codex_session_id": self._session.session_id,
            "codex_runtime_export_dir": str(
                self._session._run_root / "codex_runtime"
            ),
        }

    @property
    def turns(self) -> list[dict[str, Any]]:
        return self._session.turns

    @property
    def session_id(self) -> str | None:
        return self._session.session_id

    @property
    def codex_home(self) -> Path:
        return self._session.codex_home

    def close(self, reason: str = "completed") -> None:
        del reason
        self._session.close()


class CodexBackend(BaseBackend):
    """Run OpenAI Codex CLI as a benchmark backend."""

    mailbox_delivery = MailboxDelivery.HOST_ENVIRONMENT

    def __init__(
        self,
        model: str,
        codex_bin: str | None = None,
        codex_home: str | None = None,
        codex_base_url: str | None = None,
        codex_api_key: str | None = None,
        sandbox: str = "danger-full-access",
        bypass_approvals_and_sandbox: bool = True,
        timeout: float = 0.0,
        trace: bool = False,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.codex_bin = codex_bin or "codex"
        self.codex_home_root = Path(codex_home).resolve() if codex_home else None
        self.codex_base_url = _clean_base_url(codex_base_url)
        self.codex_api_key = codex_api_key
        self.sandbox = sandbox
        self.bypass_approvals_and_sandbox = bool(bypass_approvals_and_sandbox)
        self.timeout = float(timeout)
        self.trace = bool(trace)

    def run_session(self, handler: Callable[[Any, Any], Any]) -> object:
        return handler(self, None)

    def run(self, request: EvalRequest, **kwargs: Any) -> EvalResponse:
        run_root = Path(
            str(request.metadata.get("run_root") or Path.cwd() / "codex_run")
        )
        codex_home = self._prepare_codex_home(run_root / "codex_home")
        workdir = Path(str(request.metadata.get("workdir") or Path.cwd())).resolve()
        env = self._subprocess_env(dict(os.environ), mail_env={}, codex_home=codex_home)
        result = self.run_turn(
            request.prompt,
            codex_home=codex_home,
            workdir=workdir,
            env=env,
            timeout_s=self.timeout if self.timeout > 0 else None,
        )
        return EvalResponse(
            content=result.text,
            raw=result.raw,
            error=None if result.completed else result.status,
            usage=_stats_from_turns([result.raw]),
        )

    def start_vendor_onboarding_session(
        self,
        plan: BenchmarkRunPlan,
        *,
        mail_env: dict[str, str],
    ) -> CodexSession:
        run_root = _absolute_eval_path(Path(str(plan.metadata["run_root"])))
        source_workdir = _absolute_eval_path(Path(str(plan.metadata["workdir"])))
        visible_files = plan.metadata.get("agent_visible_files")
        layout = prepare_agent_filesystem(
            run_root=run_root,
            source_workdir=source_workdir,
            backend_name="codex",
            session_id=stable_run_session_id(run_root, "codex"),
            configured_runtime_root=(
                _absolute_eval_path(self.codex_home_root)
                if self.codex_home_root is not None
                else None
            ),
            visible_files=(
                tuple(str(item) for item in visible_files)
                if visible_files is not None
                else None
            ),
        )
        codex_home = self._prepare_codex_home(layout.backend_home)
        agent_workdir = layout.agent_workdir
        case_workdir = layout.case_workdir
        _install_native_project_skills(agent_workdir, codex_home)

        env = self._subprocess_env(
            dict(os.environ),
            mail_env=mail_env,
            codex_home=codex_home,
            inherit_api_env=False,
        )
        self._write_explicit_provider_config(codex_home=codex_home, env=env)
        # Plan item C.  The permission profile below already confines
        # model-requested tools to the workspace, but only for as long as the
        # codex process honours its own config.  The tool shell adds a second,
        # kernel-enforced boundary underneath it: whatever codex decides, the
        # command child re-enters a namespace in which the native codex home
        # simply does not exist.  Nothing about the *outer* namespace changes --
        # the argv and environment pinned by ``test_canonical_agent_paths.py``
        # are untouched, because ``[shell_environment_policy] inherit = "none"``
        # means the command environment is built from the profile alone.
        install_agent_tool_shell(
            workdir=agent_workdir,
            env=env,
            executable_name="bash",
            agent_workdir=CANONICAL_WORKSPACE,
        )
        self._write_benchmark_permission_profile(
            codex_home=codex_home,
            agent_workdir=agent_workdir,
        )
        env["CODEX_HOME"] = str(codex_home)
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if mail_env.get("SSL_CERT_FILE") or mail_env.get("EMAIL_CA_CERT"):
            env.pop("CODEX_CA_CERTIFICATE", None)
            provision_agent_mailbox(
                case_workdir=case_workdir,
                agent_workdir=agent_workdir,
                private_home=run_root / "mail-holder",
                env=env,
            )
        return CodexSession(
            backend=self,
            plan=plan,
            codex_home=codex_home,
            agent_workdir=agent_workdir,
            env=env,
            filesystem_isolated=True,
        )

    def start_agent_session(
        self,
        *,
        plan: BenchmarkRunPlan,
        metadata: dict[str, Any] | None = None,
    ) -> CodexAgentSession:
        metadata = metadata or {}
        mail_env = metadata.get("mail_env")
        if not isinstance(mail_env, dict):
            raise ValueError("Codex agent sessions require metadata['mail_env']")
        return CodexAgentSession(
            self.start_vendor_onboarding_session(plan, mail_env=mail_env)
        )

    def run_turn(
        self,
        message: str,
        *,
        codex_home: Path,
        workdir: Path,
        env: dict[str, str],
        session_id: str | None = None,
        timeout_s: float | None = None,
        filesystem_isolated: bool = False,
        config_overrides: tuple[str, ...] = (),
    ) -> CodexTurnResult:
        codex_home.mkdir(parents=True, exist_ok=True)
        cmd = self._turn_command(
            workdir=workdir,
            session_id=session_id,
            tool_isolated=filesystem_isolated,
            config_overrides=config_overrides,
        )
        command_cwd = workdir
        command_env = env
        if filesystem_isolated:
            cmd = self._isolated_turn_command(
                cmd,
                codex_home=codex_home,
                workdir=workdir,
            )
            command_cwd = Path("/")
            command_env = _isolated_environment(
                env, codex_home=codex_home, workdir=workdir
            )
        started_at = time.time()
        if self.trace:
            (
                proc,
                stdout,
                stderr,
                timed_out,
                terminal_event_seen,
                process_forced_shutdown,
            ) = _run_codex_streaming(
                cmd,
                message=message,
                cwd=command_cwd,
                env=command_env,
                timeout_s=timeout_s,
            )
        else:
            try:
                proc = subprocess.run(
                    cmd,
                    input=message,
                    text=True,
                    capture_output=True,
                    cwd=str(command_cwd),
                    env=command_env,
                    timeout=timeout_s if timeout_s and timeout_s > 0 else None,
                )
                timed_out = False
            except subprocess.TimeoutExpired as exc:
                proc = subprocess.CompletedProcess(
                    args=cmd,
                    returncode=124,
                    stdout=exc.stdout or "",
                    stderr=exc.stderr or "",
                )
                timed_out = True
            # ``TimeoutExpired.stdout``/``stderr`` are bytes even when the
            # subprocess was started with ``text=True``.  Normalize at the
            # backend boundary so AgentTurn.text remains the declared str
            # contract on both the success and timeout paths.
            stdout = _as_text(proc.stdout)
            stderr = _as_text(proc.stderr)
            terminal_event_seen = any(
                _is_codex_terminal_event(event) for event in _parse_jsonl(stdout)
            )
            process_forced_shutdown = False
        events = _parse_jsonl(stdout)
        if self.trace and stderr.strip():
            print(f"[codex.trace] stderr: {stderr.strip()[:1000]}", flush=True)
        text = _last_text_from_events(events) or (stdout.strip() if not events else "")
        discovered_session_id = (
            session_id
            or _session_id_from_events(events)
            or _latest_session_id(codex_home)
        )
        model_activity = any(
            event.get("type") in {"item.completed", "response_item", "token_count"}
            or (
                event.get("type") == "event_msg"
                and event.get("payload", {}).get("type")
                in {"agent_message", "token_count"}
            )
            for event in events
        )
        # Only a turn codex did not finish can be a refusal.  Codex logs
        # "Reconnecting... 1/5 (<upstream error>)" for every retried model call,
        # including the ones it goes on to recover from, so classifying without
        # this gate would abort a three-day run on a blip codex already
        # absorbed -- the opposite failure to the one this detector exists for.
        # A terminal event is the logical completion signal.  If the native
        # CLI stayed alive and the harness had to stop it afterward, preserve
        # the actual return code in raw diagnostics but classify the turn using
        # the logical return code.
        logical_returncode = 0 if terminal_event_seen else proc.returncode
        provider_failure = (
            _provider_failure_kind(events, stderr)
            if _codex_turn_failed(
                events, returncode=logical_returncode, timed_out=timed_out
            )
            else None
        )
        compaction_protocol_failure = _codex_compaction_protocol_failure(events, stderr)
        retry_reason = _codex_retry_reason(
            events,
            stderr,
            returncode=logical_returncode,
            timed_out=timed_out,
            provider_failure=provider_failure,
        )
        if provider_failure is not None:
            # ``_last_text_from_events`` walks the event list backwards for any
            # string field, so on a refusal it returns the provider's error
            # prose out of codex's own error event.  That is not agent output
            # and must not be handed to the scorer as a turn's reply.
            text = ""
        # codex is the one runtime whose "no activity" is affirmative rather
        # than merely absent: ``--experimental-json`` emits a ``token_count``
        # for every turn that reaches a model, so an event list with none of
        # them is codex stating no inference occurred, not codex staying quiet
        # about it.  Hence a plain bool here, where the other three pass a
        # tri-state.
        healthy = (
            logical_returncode == 0
            and not timed_out
            and provider_failure is None
            and not compaction_protocol_failure
        )
        empty_flags = empty_completion_flags(
            text=text,
            model_activity=model_activity,
            healthy=healthy,
        )
        empty_completion = bool(empty_flags["empty_completion"])
        completed = healthy and not empty_completion
        raw = {
            "cmd": _redact_cmd(cmd),
            "returncode": proc.returncode,
            "logical_returncode": logical_returncode,
            "stdout": stdout,
            "stderr": stderr,
            "events": events,
            "text": text,
            "session_id": discovered_session_id,
            "codex_home": str(codex_home),
            "workdir": str(workdir),
            "runtime_s": time.time() - started_at,
            "timed_out": timed_out,
            "terminal_event_seen": terminal_event_seen,
            "process_forced_shutdown": process_forced_shutdown,
            "retryable": retry_reason is not None,
            "retry_reason": retry_reason,
            "compaction_protocol_failure": compaction_protocol_failure,
            "inference_error_kind": (
                "compaction_protocol" if compaction_protocol_failure else None
            ),
            **empty_flags,
            **provider_failure_flags(provider_failure),
            "stats": _stats_from_events(events),
        }
        # The disposition is the closed-vocabulary ``provider_error`` for every
        # kind of refusal; the kind itself stays in ``raw["provider_error"]``,
        # which is where ``provider_health``'s ``provider_flags`` reads it.
        # Emitting the kind *as* the status was what made codex's account of an
        # outage differ in shape from the other three backends'.
        # Precedence: a timeout is a fact the harness caused and can assert; a
        # provider refusal is read out of codex's own verdict, which a killed
        # process may never have written.  Same order in all three CLI backends.
        status = (
            None
            if completed
            else ("timeout" if timed_out else None)
            or (AgentTurnStatus.PROVIDER_ERROR if provider_failure else None)
            or (
                AgentTurnStatus.PROVIDER_ERROR
                if compaction_protocol_failure
                else None
            )
            or ("empty_completion" if empty_completion else None)
            or f"exit_{proc.returncode}"
        )
        return CodexTurnResult(
            completed=completed,
            text=text,
            session_id=discovered_session_id,
            status=status,
            raw=raw,
        )

    def _isolated_turn_command(
        self,
        cmd: list[str],
        *,
        codex_home: Path,
        workdir: Path,
    ) -> list[str]:
        """Codex's parameters for the shared canonical-path command builder.

        Retained as a named adapter only because ``test_canonical_agent_paths.py``
        pins this symbol; it holds no isolation logic of its own.  The explicit
        ``setenv`` block reproduces codex's pinned ``--setenv PATH``, which is
        *not* the environment dict's ``PATH`` -- see the A2 report.
        """

        if shutil.which("bwrap") is None:
            raise RuntimeError(
                "vendor-onboarding requires bubblewrap filesystem isolation"
            )
        codex_executable = shutil.which(self.codex_bin) or self.codex_bin
        executable = Path(codex_executable).expanduser().absolute()
        if not executable.exists():
            raise FileNotFoundError(f"Codex executable not found: {executable}")

        runtime_source, runtime_target, _isolated_executable = _codex_runtime_mount(
            executable
        )
        return isolated_agent_command(
            cmd,
            workdir=workdir,
            backend_home=codex_home,
            canonical=CanonicalMounts(
                home=CODEX_HOME_MOUNT,
                runtimes=((runtime_source, runtime_target),),
            ),
            executable=executable,
            setenv={
                "HOME": CODEX_HOME_MOUNT,
                "CODEX_HOME": CODEX_HOME_MOUNT,
                "PWD": CANONICAL_WORKSPACE,
                "PATH": f"{runtime_target}/bin:{CODEX_HOME_MOUNT}/bin:/usr/bin:/bin",
            },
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
            "CodexBackend owns tool execution inside the Codex CLI"
        )

    def close(self) -> None:
        pass

    def _turn_command(
        self,
        *,
        workdir: Path,
        session_id: str | None,
        tool_isolated: bool = False,
        config_overrides: tuple[str, ...] = (),
    ) -> list[str]:
        # The evaluator's outer bwrap is the permission boundary. Codex 0.121
        # predates named permission profiles, so passing the profile generated
        # for newer CLIs makes it fail before the first turn.
        isolation_args: list[str] = []
        web_search_mode = os.environ.get("VENDOR_CODEX_WEB_SEARCH", "").strip()
        if web_search_mode:
            if web_search_mode != "disabled":
                raise ValueError("VENDOR_CODEX_WEB_SEARCH currently accepts only disabled")
            isolation_args.extend(["-c", 'web_search="disabled"'])
        if session_id:
            cmd = [
                self.codex_bin,
                "exec",
                *isolation_args,
                "resume",
                session_id,
                "-",
                "-m",
                self.model,
                "--json",
                "--skip-git-repo-check",
            ]
            # The evaluator's outer bwrap is the filesystem boundary for a
            # benchmark session. When it is active, Codex must not create a
            # second mount namespace for apply_patch; the nested helper cannot
            # remount paths that the outer namespace did not expose as mounts.
            for override in config_overrides:
                cmd.extend(["-c", override])
            if self.bypass_approvals_and_sandbox:
                cmd.append("--dangerously-bypass-approvals-and-sandbox")
            elif tool_isolated:
                cmd.extend(["--sandbox", "danger-full-access"])
            return cmd

        cmd = [
            self.codex_bin,
            "exec",
            *isolation_args,
            "-",
            "-m",
            self.model,
            "--json",
            "--skip-git-repo-check",
            "-C",
            str(workdir),
        ]
        if self.bypass_approvals_and_sandbox:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        elif not tool_isolated:
            cmd.extend(["--sandbox", self.sandbox])
        else:
            # Preserve the explicit no-bypass option while still disabling
            # Codex's nested filesystem sandbox. The outer evaluator bwrap
            # continues to enforce the actual boundary.
            cmd.extend(["--sandbox", "danger-full-access"])
        return cmd

    def _write_benchmark_permission_profile(
        self,
        *,
        codex_home: Path,
        agent_workdir: Path,
    ) -> Path:
        """Deny tool reads outside the workspace while preserving CLI state.

        ``[shell_environment_policy]`` is also the *only* route by which the
        benchmark can reach a model-requested command: ``inherit = "none"``
        means such a command inherits nothing from the codex process, so the
        environment pinned in ``test_canonical_agent_paths.py`` cannot carry
        the tool shell.  ``PATH`` puts the tool shell directory first, so
        codex's ``bash -lc`` resolves to the namespace entrypoint; ``SHELL`` is
        set for the same reason, covering harnesses that consult it instead of
        searching ``PATH``.  An absolute ``/bin/bash`` invocation would bypass
        both -- see the C report.
        """

        del agent_workdir
        profile_path = codex_home / "benchmark-workspace-only.config.toml"
        profile_path.write_text(
            "\n".join(
                (
                    'approval_policy = "never"',
                    'default_permissions = "benchmark-workspace-only"',
                    "",
                    "[features]",
                    "goals = false",
                    "",
                    "[permissions.benchmark-workspace-only]",
                    'extends = ":workspace"',
                    'description = "Benchmark workspace only; native session state is private."',
                    "",
                    "[permissions.benchmark-workspace-only.filesystem]",
                    '":root" = "deny"',
                    '":minimal" = "read"',
                    '":tmpdir" = "deny"',
                    '":slash_tmp" = "deny"',
                    '"/opt/codex-runtime" = "read"',
                    "",
                    "[permissions.benchmark-workspace-only.network]",
                    "enabled = true",
                    "dangerously_allow_all_unix_sockets = true",
                    "",
                    "[shell_environment_policy]",
                    'inherit = "none"',
                    "ignore_default_excludes = false",
                    "",
                    "[shell_environment_policy.set]",
                    'HOME = "/workspace/.agent/home"',
                    f'PATH = "{CODEX_TOOL_SHELL_DIR}:/workspace/.agent/bin:/usr/local/bin:/usr/bin:/bin"',
                    'PWD = "/workspace"',
                    f'SHELL = "{CODEX_TOOL_SHELL}"',
                    'TMPDIR = "/tmp"',
                )
            )
            + "\n",
            encoding="utf-8",
        )
        return profile_path

    def _prepare_codex_home(self, target: Path) -> Path:
        # An empty, run-private CODEX_HOME: nothing is copied from the host, so
        # Codex authenticates only with the API key this run hands it.
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _write_explicit_provider_config(
        self, *, codex_home: Path, env: dict[str, str]
    ) -> None:
        base_url = self._resolve_codex_base_url(env)
        if not base_url:
            return
        config_path = codex_home / "config.toml"
        model_name = self.model
        existing = ""
        if config_path.exists():
            existing = config_path.read_text(encoding="utf-8")
            try:
                parsed = tomllib.loads(existing)
            except tomllib.TOMLDecodeError:
                parsed = {}
            providers = parsed.get("model_providers")
            if (
                parsed.get("model_provider") == "OpenAI"
                and parsed.get("model") == model_name
                and parsed.get("review_model") == model_name
                and isinstance(providers, dict)
                and isinstance(providers.get("OpenAI"), dict)
                and providers["OpenAI"].get("name") == "Vendor Gateway"
                and providers["OpenAI"].get("base_url") == base_url
            ):
                return
        config_path.write_text(
            "\n".join(
                (
                    'model_provider = "OpenAI"',
                    f'model = "{model_name}"',
                    f'review_model = "{model_name}"',
                    'model_reasoning_effort = "medium"',
                    # `disable_response_storage`, `network_access` and
                    # `windows_wsl_setup_acknowledged` used to sit here. Codex
                    # 0.121.0 rejects each one -- "Error loading config.toml:
                    # unknown configuration field" -- and refuses to start, so a
                    # session never reached a turn. Only this half of the file
                    # was stale: `_write_benchmark_permission_profile` already
                    # uses the current profile syntax, so pinning an older codex
                    # would break that instead. Network is expressed by the
                    # profile's own `[permissions.….network] enabled = true`.
                    "",
                    "[model_providers.OpenAI]",
                    # Codex selects remote /responses/compact solely for a
                    # provider literally named "OpenAI"; giving the gateway its
                    # own provider name keeps compaction on Codex's local
                    # compactor, which uses the ordinary /responses path that
                    # every gateway upstream supports.
                    'name = "Vendor Gateway"',
                    f'base_url = "{base_url}"',
                    'env_key = "VENDOR_CODEX_API_KEY"',
                    'wire_api = "responses"',
                    "requires_openai_auth = true",
                )
            )
            + "\n",
            encoding="utf-8",
        )

    def _subprocess_env(
        self,
        env: dict[str, str],
        *,
        mail_env: dict[str, str],
        codex_home: Path,
        inherit_api_env: bool = True,
    ) -> dict[str, str]:
        env = dict(env)
        env.update(mail_env)
        env["CODEX_HOME"] = str(codex_home)
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        api_key = (
            self._resolve_codex_api_key(env) if inherit_api_env else self.codex_api_key
        )
        base_url = (
            self._resolve_codex_base_url(env)
            if inherit_api_env
            else self.codex_base_url
        )
        for key in (
            "CODEX_API_KEY",
            "CODEX_API_BASE",
            "CODEX_BASE",
            "CODEX_BASE_URL",
            "CODEX_API_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE",
            "OPENROUTER_API_KEY",
            "HERMES_INFERENCE_PROVIDER",
            "HERMES_TUI_PROVIDER",
            "HERMES_PROVIDER",
            "HERMES_BASE_URL",
            "HERMES_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "VENDOR_CODEX_API_KEY",
            "VENDOR_CODEX_BASE_URL",
        ):
            env.pop(key, None)
        if api_key:
            env["CODEX_API_KEY"] = api_key
            env["OPENAI_API_KEY"] = api_key
            env["VENDOR_CODEX_API_KEY"] = api_key
        if base_url:
            env["CODEX_API_BASE"] = base_url
            env["OPENAI_API_BASE"] = base_url
            env["OPENAI_BASE_URL"] = base_url
            env["VENDOR_CODEX_BASE_URL"] = base_url
        return env

    def _resolve_codex_base_url(self, env: dict[str, str]) -> str | None:
        explicit = self.codex_base_url
        if explicit:
            return _clean_base_url(explicit)
        for key in (
            "CODEX_API_BASE",
            "CODEX_BASE_URL",
            "CODEX_BASE",
            "OPENAI_API_BASE",
            "OPENAI_BASE_URL",
        ):
            value = env.get(key)
            if value:
                return _clean_base_url(value)
        return None

    def _resolve_codex_api_key(self, env: dict[str, str]) -> str | None:
        if self.codex_api_key:
            return self.codex_api_key
        return env.get("CODEX_API_KEY") or env.get("OPENAI_API_KEY")


def _absolute_eval_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


def _as_text(value: Any) -> str:
    """Normalize subprocess output without widening the session text contract."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return str(value)


def _clean_base_url(base: str | None) -> str | None:
    if not base:
        return None
    base = base.strip().rstrip("/")
    if not base:
        return None
    return base


def _parse_jsonl(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _run_codex_streaming(
    cmd: list[str],
    *,
    message: str,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float | None,
) -> tuple[subprocess.CompletedProcess, str, str, bool, bool, bool]:
    timeout = timeout_s if timeout_s and timeout_s > 0 else None
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(cwd),
        env=env,
        bufsize=1,
    )
    output_queue: queue.Queue[tuple[str, str]] = queue.Queue()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    event_index = 0
    terminal_event_seen = False
    terminal_deadline: float | None = None
    process_forced_shutdown = False

    def read_pipe(kind: str, target: list[str], pipe) -> None:
        try:
            for line in pipe:
                target.append(line)
                output_queue.put((kind, line))
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    stdout_thread = threading.Thread(
        target=read_pipe,
        args=("stdout", stdout_lines, proc.stdout),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=read_pipe,
        args=("stderr", stderr_lines, proc.stderr),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    if proc.stdin is not None:
        proc.stdin.write(message)
        proc.stdin.close()

    timed_out = False
    deadline = time.time() + timeout if timeout is not None else None
    while proc.poll() is None or not output_queue.empty():
        if (
            terminal_deadline is not None
            and proc.poll() is None
            and time.monotonic() >= terminal_deadline
        ):
            process_forced_shutdown = True
            terminate_process_tree(
                proc,
                timeout=_CODEX_TERMINAL_SHUTDOWN_WAIT_SECONDS,
            )
            # ``terminate_process_tree`` normally reaps the complete tree.  A
            # bounded fallback prevents an unusual child that keeps a pipe
            # open from turning this terminal path back into an infinite wait.
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            terminal_deadline = None
        if deadline is not None and time.time() >= deadline and proc.poll() is None:
            timed_out = True
            terminate_process_tree(proc, timeout=1.0)
        try:
            kind, line = output_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        if kind != "stdout":
            continue
        event = _json_event_from_line(line)
        if event is None:
            continue
        if _is_codex_terminal_event(event):
            terminal_event_seen = True
            terminal_deadline = (
                time.monotonic() + _CODEX_TERMINAL_SHUTDOWN_GRACE_SECONDS
            )
        for formatted in _format_codex_trace_event(event_index, event):
            print(formatted, flush=True)
        event_index += 1

    stdout_thread.join(timeout=1)
    stderr_thread.join(timeout=1)
    returncode = proc.poll()
    if returncode is None:
        returncode = 124
    if timed_out and returncode == 0:
        returncode = 124
    stdout = "".join(stdout_lines)
    stderr = "".join(stderr_lines)
    completed = subprocess.CompletedProcess(
        args=cmd, returncode=returncode, stdout=stdout, stderr=stderr
    )
    return (
        completed,
        stdout,
        stderr,
        timed_out,
        terminal_event_seen,
        process_forced_shutdown,
    )


def _json_event_from_line(line: str) -> dict[str, Any] | None:
    try:
        value = json.loads(line.strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _is_codex_terminal_event(event: dict[str, Any]) -> bool:
    """Return whether a JSONL event terminates the logical Codex turn."""

    if str(event.get("type") or "") == "task_complete":
        return True
    if str(event.get("type") or "") != "event_msg":
        return False
    payload = event.get("payload")
    return isinstance(payload, dict) and str(payload.get("type") or "") == (
        "task_complete"
    )


def _session_id_from_events(events: list[dict[str, Any]]) -> str | None:
    for event in events:
        found = _find_string_key(event, {"session_id", "conversation_id", "thread_id"})
        if found:
            return found
        event_type = str(event.get("type") or "")
        event_id = event.get("id")
        if "session" in event_type and isinstance(event_id, str):
            return event_id
    return None


def _latest_session_id(codex_home: Path) -> str | None:
    index = codex_home / "session_index.jsonl"
    if not index.exists():
        return None
    latest: str | None = None
    try:
        for line in index.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                latest = item["id"]
    except OSError:
        return None
    return latest


def _find_string_key(value: Any, keys: set[str]) -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and isinstance(item, str) and item:
                return item
        for item in value.values():
            found = _find_string_key(item, keys)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_string_key(item, keys)
            if found:
                return found
    return None


# Codex's own vocabulary for "I retried the model call and gave up".  Matching
# these rather than the upstream message is what lets a 5xx be recognised at
# all: for a persistent 500 codex replaces the provider's body with its own
# prose ("We're currently experiencing high demand ...") carrying no status and
# no billing/quota token, so the retry-exhaustion wording is the only thing left
# that says the model call is what failed.  Verified against the real CLI.
_CODEX_RETRY_EXHAUSTED_MARKERS = (
    "reconnecting...",
    "exceeded retry limit",
)

_CODEX_TRANSIENT_ERROR_MARKERS = (
    "incomplete chunked read",
    "peer closed connection",
)

_CODEX_COMPACTION_PROTOCOL_MARKERS = (
    "remote compaction",
    "expected exactly one compaction output item",
    "failed to run pre-sampling compact",
)

# A persistent-goal Codex session can emit its logical turn terminator while
# keeping the native CLI alive for a future continuation.  The benchmark owns
# the turn transport, so it must not wait indefinitely for that process.
_CODEX_TERMINAL_SHUTDOWN_GRACE_SECONDS = 0.5
_CODEX_TERMINAL_SHUTDOWN_WAIT_SECONDS = 1.5


_CODEX_TURN_FAILURE_EVENTS = {"turn.failed", "turn.aborted"}


def _codex_turn_failed(
    events: list[dict[str, Any]], *, returncode: int, timed_out: bool
) -> bool:
    """Codex's structural verdict that this turn produced no answer.

    A non-zero exit is the coarse form; ``turn.failed`` is codex's explicit one
    and is checked as well so a future codex that fails a turn while exiting 0
    is still caught.
    """

    if returncode != 0 or timed_out:
        return True
    return any(
        str(event.get("type") or "") in _CODEX_TURN_FAILURE_EVENTS for event in events
    )


def _codex_error_text(events: list[dict[str, Any]], stderr: str) -> str:
    """Codex's error channel for one turn: stderr plus its error/failure events.

    ``turn.failed`` is included explicitly.  Its ``type`` contains neither
    "error" nor "abort", so the original type-substring filter dropped the one
    event that carries codex's terminal verdict for a turn.
    """

    fragments = [stderr]
    for event in events:
        event_type = str(event.get("type") or "").lower()
        payload = event.get("payload")
        payload_type = (
            str(payload.get("type") or "").lower() if isinstance(payload, dict) else ""
        )
        if (
            "error" in event_type
            or "error" in payload_type
            or "abort" in payload_type
            or event_type.endswith(".failed")
            or isinstance(event.get("error"), dict)
        ):
            fragments.append(json.dumps(event, default=str))
    return "\n".join(fragments)


def _provider_failure_kind(events: list[dict[str, Any]], stderr: str) -> str | None:
    """Name a model-provider refusal codex reported, if any.

    Codex exposes the upstream status in its own error events for 401/402
    ("unexpected status <n> ...") and 429 ("exceeded retry limit, last status:
    <n> ..."), and that status is the primary signal.  Where it drops the status
    -- a persistent 5xx -- the retry-exhaustion wording still identifies the
    failure as a model call, and the kind falls back to
    ``provider_unavailable``.  Only codex's error channel is searched, never the
    assistant's message text.
    """

    text = _codex_error_text(events, stderr)
    kind = provider_failure_kind(text)
    if kind is not None:
        return kind
    lowered = text.lower()
    if any(marker in lowered for marker in _CODEX_RETRY_EXHAUSTED_MARKERS):
        return PROVIDER_UNAVAILABLE
    return None


def _codex_compaction_protocol_failure(
    events: list[dict[str, Any]], stderr: str
) -> bool:
    """Return whether Codex failed its native remote-compaction protocol.

    This is not a transient model request failure. Retrying the same delivery
    on the same session re-enters the pre-sampling compaction path and repeats
    the deterministic failure, while also wasting another turn timeout.
    """

    text = _codex_error_text(events, stderr).lower()
    return any(marker in text for marker in _CODEX_COMPACTION_PROTOCOL_MARKERS)


def _codex_retry_reason(
    events: list[dict[str, Any]],
    stderr: str,
    *,
    returncode: int,
    timed_out: bool,
    provider_failure: str | None,
) -> str | None:
    """Classify transient Codex turn failures for the common delivery retry."""

    if not _codex_turn_failed(events, returncode=returncode, timed_out=timed_out):
        return None
    if provider_failure in {"billing_failure", "entitlement_failure"}:
        return None
    text = _codex_error_text(events, stderr).lower()
    if any(marker in text for marker in _CODEX_COMPACTION_PROTOCOL_MARKERS):
        # The session is poisoned at the compaction boundary. Do not let the
        # common retry layer resend the same logical event on that session.
        return None
    for marker in _CODEX_TRANSIENT_ERROR_MARKERS:
        if marker in text:
            return marker.replace(" ", "_")
    if timed_out:
        return "codex_timeout"
    if provider_failure is not None:
        return provider_failure
    if returncode != 0:
        return "codex_turn_exit"
    return "codex_turn_failed"


def _last_text_from_events(events: list[dict[str, Any]]) -> str | None:
    for event in reversed(events):
        for key in ("message", "content", "text", "delta"):
            value = event.get(key)
            if isinstance(value, str) and value.strip():
                return value
        item = event.get("item")
        if isinstance(item, dict):
            for key in ("message", "content", "text", "delta"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value
    return None


def _stats_from_events(events: list[dict[str, Any]]) -> dict[str, int | str | None]:
    stats: dict[str, int | str | None] = {
        "step_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "step_source": "codex_item_completed",
        "token_source": "codex_jsonl_usage",
        "usage_mode": "cumulative_or_delta",
    }
    for event in events:
        event_type = str(event.get("type") or "")
        if event_type == "item.completed":
            stats["step_count"] = int(stats["step_count"] or 0) + 1
        usage_source = _event_usage_mapping(event)
        if usage_source is not None:
            _, usage = usage_source
            stats["prompt_tokens"] = int(stats["prompt_tokens"] or 0) + _int_value(
                usage,
                "input_tokens",
                "prompt_tokens",
            )
            stats["completion_tokens"] = int(
                stats["completion_tokens"] or 0
            ) + _int_value(
                usage,
                "output_tokens",
                "completion_tokens",
            )
    return stats


def _event_usage_mapping(event: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    for key in ("usage", "token_usage", "tokens"):
        value = event.get(key)
        if isinstance(value, dict):
            return key, value
    return None


def _stats_from_turns(turns: list[dict[str, Any]]) -> dict[str, int | str | None]:
    stats: dict[str, int | str | None] = {
        "step_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "step_source": "codex_item_completed",
        "token_source": "codex_jsonl_usage",
    }
    for turn in turns:
        turn_stats = turn.get("stats")
        if not isinstance(turn_stats, dict):
            turn_stats = _stats_from_events(
                turn.get("events") if isinstance(turn.get("events"), list) else []
            )
        stats["step_count"] = int(stats["step_count"] or 0) + int(
            turn_stats.get("step_count") or 0
        )
        stats["prompt_tokens"] = int(stats["prompt_tokens"] or 0) + int(
            turn_stats.get("prompt_tokens") or 0
        )
        stats["completion_tokens"] = int(stats["completion_tokens"] or 0) + int(
            turn_stats.get("completion_tokens") or 0
        )
    return stats


def _merge_codex_session_stats(
    current: dict[str, int | str | None],
    turn_stats: object,
) -> dict[str, int | str | None]:
    if not isinstance(turn_stats, dict):
        return current
    merged = dict(current)
    merged["step_count"] = int(merged.get("step_count") or 0) + int(
        turn_stats.get("step_count") or 0
    )
    merged["step_source"] = str(
        turn_stats.get("step_source")
        or merged.get("step_source")
        or "codex_item_completed"
    )
    merged["token_source"] = str(
        turn_stats.get("token_source")
        or merged.get("token_source")
        or "codex_jsonl_usage"
    )
    merged["usage_mode"] = str(
        turn_stats.get("usage_mode")
        or merged.get("usage_mode")
        or "cumulative_or_delta"
    )

    # Codex CLI resume reports token usage as cumulative session totals on
    # turn.completed. Keep the latest cumulative total instead of summing the
    # same history once per delivered benchmark message.
    for key in ("prompt_tokens", "completion_tokens"):
        current_value = int(merged.get(key) or 0)
        next_value = int(turn_stats.get(key) or 0)
        if next_value:
            merged[key] = max(current_value, next_value)
    return merged


def _merge_stats(
    earlier: dict[str, int | str | None],
    later: dict[str, int | str | None],
) -> dict[str, int | str | None]:
    merged = dict(earlier)
    for key, value in later.items():
        if isinstance(value, int):
            merged[key] = value
        elif value is not None:
            merged[key] = value
    return merged


def _int_value(mapping: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return 0


def _format_codex_trace(
    events: list[dict[str, Any]], *, stdout: str, stderr: str
) -> list[str]:
    lines: list[str] = []
    for index, event in enumerate(events):
        lines.extend(_format_codex_trace_event(index, event))
    if not events and stdout.strip():
        lines.append(f"[codex.trace] stdout: {stdout.strip()[:1000]}")
    if stderr.strip():
        lines.append(f"[codex.trace] stderr: {stderr.strip()[:1000]}")
    return lines


def _format_codex_trace_event(index: int, event: dict[str, Any]) -> list[str]:
    event_type = event.get("type") or event.get("event") or "event"
    text = _last_text_from_events([event])
    suffix = f": {text[:700]}" if text else ""
    return [f"[codex.trace] #{index} {event_type}{suffix}"]


def _redact_cmd(cmd: list[str]) -> list[str]:
    return [
        "***" if "key" in part.lower() or "token" in part.lower() else part
        for part in cmd
    ]
