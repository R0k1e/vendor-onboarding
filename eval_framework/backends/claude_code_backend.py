"""Claude Code CLI backend integration."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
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
    prepare_agent_filesystem,
    load_native_session_id,
    save_native_session_id,
    stable_run_session_id,
    runtime_tree_for_executable,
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
    provider_failure_kind_for_http_status,
    token_usage_observed,
)


if TYPE_CHECKING:
    from eval_framework.run_plan import BenchmarkRunPlan


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_native_project_skills(agent_workdir: Path) -> None:
    """Mirror the benchmark's neutral ``skills/`` tree into Claude Code's own
    project-skill convention (``<cwd>/.claude/skills/<name>/SKILL.md``).

    The benchmark places skills at a plain ``skills/`` directory so the task
    prompt stays backend-neutral (see ``test_backend_prompt_contains_no_...``).
    Claude Code's native Skill tool only auto-discovers skills under the
    dot-prefixed project path, and only that path is unaffected by whichever
    account happens to be authenticated (an authenticated account can load
    its own marketplace skills too, which can shadow an unregistered
    "vendor-onboarding" name with a genuine "Unknown skill" tool error).
    Registering it here means the agent finds the skill active on its first
    ``skill`` lookup instead of having to fall back to reading the plain
    directory itself.
    """

    source = agent_workdir / "skills" / "vendor-onboarding"
    if not source.is_dir():
        return
    dest_root = agent_workdir / ".claude" / "skills"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / "vendor-onboarding"
    if dest.exists():
        return
    shutil.copytree(source, dest)

CLAUDE_HOME_MOUNT = canonical_home_mount("claude")
CLAUDE_RUNTIME_MOUNT = canonical_runtime_mount("claude")

#: Second boundary for model-requested commands (plan item C).  Named ``bash``
#: and placed first on the tool ``PATH`` so a ``bash``/``sh -c`` launch enters
#: the namespace (hermes's wiring), *and* exported as ``$SHELL`` (openclaw's
#: wiring) because the Claude Code CLI selects its Bash-tool shell from
#: ``$SHELL`` when it recognises the basename.  Both routes are cheap and it is
#: not observable from here which one the CLI takes.
CLAUDE_TOOL_SHELL_DIR = f"{CANONICAL_WORKSPACE}/.agent/shell"
CLAUDE_TOOL_SHELL = f"{CLAUDE_TOOL_SHELL_DIR}/bash"

#: Where the CLI puts the unix sockets its own sandbox needs.
#:
#: Two sandboxes compose here, and only one of them can own ``/tmp``.  The CLI
#: creates a socket per sandboxed Bash call (``/tmp/claude-http-<id>.sock``,
#: ``/tmp/cc-socks/``, ``/tmp/srt-mux-*.sock``) and then bind-mounts it into the
#: namespace it launches the command in.  Our tool shell is that launcher and it
#: mounts a fresh ``--tmpfs /tmp`` (``agent_filesystem.py:726``), so by the time
#: the CLI's own ``bwrap`` runs the socket it created is no longer on the path it
#: named:
#:
#:     bwrap: Can't find source path /tmp/claude-http-<id>.sock: No such file or directory
#:
#: Every Bash call fails that way -- including ``echo`` -- while turns keep
#: completing normally, so the run looks alive and does nothing.  The CLI honours
#: ``TMPDIR`` for these sockets (measured), so pointing it inside the workspace
#: puts them somewhere both namespaces agree on.  It grants the agent nothing:
#: the socket is the sandbox's own egress proxy, which remains governed by the
#: CLI's network sandbox settings.
CLAUDE_TOOL_TMPDIR = f"{CANONICAL_WORKSPACE}/.agent/tmp"


@dataclass
class ClaudeCodeTurnResult:
    completed: bool
    text: str = ""
    session_id: str | None = None
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class ClaudeCodeSession:
    def __init__(
        self,
        *,
        backend: "ClaudeCodeBackend",
        plan: BenchmarkRunPlan,
        claude_home: Path,
        transport_root: Path,
        agent_workdir: Path,
        env: dict[str, str],
    ) -> None:
        self.backend = backend
        self.plan = plan
        self.claude_home = claude_home
        self.transport_root = transport_root
        self.agent_workdir = agent_workdir
        self.env = env
        self._run_root = Path(str(plan.metadata.get("run_root")))
        persisted_session_id = load_native_session_id(self._run_root, "claude")
        self._resuming_native_session = persisted_session_id is not None
        self.session_id: str | None = persisted_session_id or str(uuid.uuid4())
        self.turns: list[dict[str, Any]] = []
        self.stats: dict[str, int | str | None] = {}

    def send(
        self, message: str, *, timeout_s: float | None = None
    ) -> ClaudeCodeTurnResult:
        started_at = utc_now()
        started_monotonic = time.monotonic()
        effective_timeout = timeout_s
        if effective_timeout is None and self.backend.timeout > 0:
            effective_timeout = self.backend.timeout
        result = self.backend.run_turn(
            message,
            claude_home=self.claude_home,
            transport_root=self.transport_root,
            workdir=self.agent_workdir,
            env=self.env,
            session_id=self.session_id,
            timeout_s=effective_timeout,
            # A freshly constructed backend object is not necessarily a new
            # Claude conversation.  After an evaluator restart ``turns`` is
            # empty, while the durable native session id must be resumed.
            new_session=not self.turns and not self._resuming_native_session,
        )
        if result.session_id:
            self.session_id = result.session_id
            save_native_session_id(self._run_root, "claude", result.session_id)
            self._resuming_native_session = True
        self.turns.append(result.raw)
        ended_at = utc_now()
        duration_s = time.monotonic() - started_monotonic
        result.raw.update({
            "observability_started_at": started_at,
            "observability_ended_at": ended_at,
            "observability_duration_s": duration_s,
        })
        persist_turn_artifact(
            run_root=self._run_root, backend="claude", turn_index=len(self.turns),
            message=message, raw=result.raw, started_at=started_at,
            ended_at=ended_at, duration_s=duration_s,
        )
        self._preserve_native_traces()
        self.stats = _merge_claude_session_stats(self.stats, result.raw.get("stats"))
        return result

    def _preserve_native_traces(self) -> None:
        """Copy Claude's native transcript out of the disposable runtime."""

        preserve_runtime_files(
            run_root=self._run_root,
            category="claude_runtime",
            source_root=self.claude_home,
            patterns=("projects/**/*.jsonl", "history.jsonl"),
        )

    def close(self) -> None:
        self._preserve_native_traces()

    def stats_snapshot(self) -> dict[str, int | str | None]:
        return dict(self.stats)


class ClaudeCodeAgentSession:
    """AgentSession adapter for Claude Code CLI."""

    def __init__(self, session: ClaudeCodeSession) -> None:
        self._session = session
        self._last_turn: AgentTurn | None = None
        self._telemetry_tail = JsonlTail()
        self._telemetry_order = 0
        self._telemetry_usage_keys: set[tuple[str | None, str]] = set()
        self._cumulative_input_tokens = 0
        self._cumulative_cached_input_tokens = 0
        self._cumulative_output_tokens = 0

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
            source="claude_stream_json_terminal",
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
        stats = self._session.stats_snapshot()
        return AgentStats(
            step_count=stat_int_or_none(stats.get("step_count")),
            step_source=str(stats.get("step_source") or "claude_code_turn"),
            llm_calls=stat_int_or_none(stats.get("llm_calls")),
            prompt_tokens=stat_int(
                stats.get("prompt_tokens") or stats.get("input_tokens")
            ),
            completion_tokens=stat_int(
                stats.get("completion_tokens") or stats.get("output_tokens")
            ),
            token_source=str(stats.get("token_source") or "claude_code_json_usage"),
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
        paths = tuple(self._session.claude_home.glob("projects/**/*.jsonl"))
        context_events: list[ContextCompactionEvent] = []
        token_samples: list[TokenUsageSample] = []
        for path, event in self._telemetry_tail.drain(paths):
            event_type = event.get("type")
            subtype = event.get("subtype")
            session_id = event.get("sessionId")
            if not isinstance(session_id, str):
                session_id = self._session.session_id
            observed_at = event.get("timestamp")
            observed_at = observed_at if isinstance(observed_at, str) else None
            source = f"claude_transcript_jsonl:{path.name}"
            if event_type == "system" and subtype == "compact_boundary":
                metadata = event.get("compactMetadata")
                metadata = metadata if isinstance(metadata, dict) else {}
                self._telemetry_order += 1
                context_events.append(
                    ContextCompactionEvent(
                        event_id=stable_telemetry_id(
                            source,
                            session_id,
                            self._telemetry_order,
                            [event.get("uuid"), observed_at, metadata],
                        ),
                        session_id=session_id,
                        native_order=self._telemetry_order,
                        observed_at=observed_at,
                        trigger=(
                            str(metadata["trigger"])
                            if metadata.get("trigger") is not None
                            else None
                        ),
                        tokens_before=nonnegative_int(metadata.get("preTokens")),
                        tokens_after=nonnegative_int(metadata.get("postTokens")),
                        duration_ms=nonnegative_int(metadata.get("durationMs")),
                        token_measurement="backend_native",
                        source=source,
                    )
                )
                continue
            if event_type != "assistant":
                continue
            message = event.get("message")
            if not isinstance(message, dict):
                continue
            usage = message.get("usage")
            if not isinstance(usage, dict):
                continue
            native_usage_key = str(
                event.get("requestId")
                or message.get("id")
                or stable_telemetry_id(source, session_id, 0, usage)
            )
            usage_key = (session_id, native_usage_key)
            if usage_key in self._telemetry_usage_keys:
                continue
            self._telemetry_usage_keys.add(usage_key)
            uncached = nonnegative_int(usage.get("input_tokens")) or 0
            cache_create = (
                nonnegative_int(usage.get("cache_creation_input_tokens")) or 0
            )
            cache_read = nonnegative_int(usage.get("cache_read_input_tokens")) or 0
            output = nonnegative_int(usage.get("output_tokens")) or 0
            context_tokens = uncached + cache_create + cache_read
            self._cumulative_input_tokens += context_tokens
            self._cumulative_cached_input_tokens += cache_read
            self._cumulative_output_tokens += output
            self._telemetry_order += 1
            token_samples.append(
                TokenUsageSample(
                    # The native request/message id is stable across a
                    # telemetry rescan.  Do not include native_order: that
                    # counter is process-local and changes after resume.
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
        return AgentTelemetryBatch(
            context_supported=True,
            token_supported=True,
            complete=bool(paths) or not self._session.turns,
            context_events=tuple(context_events),
            token_samples=tuple(token_samples),
            warnings=(
                ()
                if paths or not self._session.turns
                else ("claude_transcript_jsonl_not_found",)
            ),
        )

    def extras(self) -> dict[str, Any]:
        return {
            "claude_home": str(self._session.claude_home),
            "claude_session_id": self._session.session_id,
            "claude_runtime_export_dir": str(
                self._session._run_root / "claude_runtime"
            ),
        }

    @property
    def turns(self) -> list[dict[str, Any]]:
        return self._session.turns

    @property
    def session_id(self) -> str | None:
        return self._session.session_id

    @property
    def claude_home(self) -> Path:
        return self._session.claude_home

    def close(self, reason: str = "completed") -> None:
        """Release only what this session owns.

        The backend is not: its lifetime belongs to whoever built it --
        ``LocalPlacement.run_session`` closes it in a ``finally`` once the
        whole handler is done.
        """

        del reason
        self._session.close()


class ClaudeCodeBackend(BaseBackend):
    """Run Claude Code CLI as a benchmark backend."""

    mailbox_delivery = MailboxDelivery.HOST_ENVIRONMENT

    def __init__(
        self,
        model: str,
        claude_bin: str | None = None,
        claude_home: str | None = None,
        base_url: str | None = None,
        port: int | str | None = None,
        api_key: str | None = None,
        timeout: float = 0.0,
        trace: bool = False,
        dangerously_skip_permissions: bool = True,
        permission_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.claude_bin = claude_bin or "claude"
        self.claude_home_root = Path(claude_home).resolve() if claude_home else None
        self.base_url = _resolve_base_url(base_url=base_url, port=port)
        self.api_key = api_key
        self.timeout = float(timeout)
        self.trace = bool(trace)
        self.dangerously_skip_permissions = bool(dangerously_skip_permissions)
        self.permission_mode = permission_mode

    def run_session(self, handler: Callable[[Any, Any], Any]) -> object:
        return handler(self, None)

    def run(self, request: EvalRequest, **kwargs: Any) -> EvalResponse:
        run_root = Path(
            str(request.metadata.get("run_root") or Path.cwd() / "claude_run")
        )
        claude_home = self._prepare_claude_home(run_root / "claude_home")
        workdir = Path(str(request.metadata.get("workdir") or Path.cwd())).resolve()
        result = self.run_turn(
            request.prompt,
            claude_home=claude_home,
            workdir=workdir,
            env=self._base_env(dict(os.environ), claude_home=claude_home),
            session_id=str(uuid.uuid4()),
            timeout_s=self.timeout if self.timeout > 0 else None,
            new_session=True,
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
    ) -> ClaudeCodeSession:
        run_root = _absolute_eval_path(Path(str(plan.metadata["run_root"])))
        source_workdir = _absolute_eval_path(Path(str(plan.metadata["workdir"])))
        visible_files = plan.metadata.get("agent_visible_files")
        layout = prepare_agent_filesystem(
            run_root=run_root,
            source_workdir=source_workdir,
            backend_name="claude",
            session_id=stable_run_session_id(run_root, "claude"),
            configured_runtime_root=(
                _absolute_eval_path(self.claude_home_root)
                if self.claude_home_root is not None
                else None
            ),
            visible_files=(
                tuple(str(item) for item in visible_files)
                if visible_files is not None
                else None
            ),
        )
        claude_home = self._prepare_claude_home(layout.backend_home)
        agent_workdir = layout.agent_workdir
        case_workdir = layout.case_workdir
        _install_native_project_skills(agent_workdir)

        env = self._base_env(
            dict(os.environ),
            claude_home=claude_home,
            transport_root=layout.transport_root,
        )
        env.update(mail_env)
        # Plan item C. The settings file below declares filesystem, network and
        # credential boundaries; this adds the kernel-enforced second namespace
        # openclaw and hermes already have, so those boundaries survive a
        # harness that stops honouring its own settings. Native Claude tools
        # remain selected by Claude itself.
        tool_shell = install_agent_tool_shell(
            workdir=agent_workdir,
            env=env,
            executable_name="bash",
            agent_workdir=CANONICAL_WORKSPACE,
            # The CLI's own sandbox is built *inside* this namespace and
            # re-binds its config dir, so ``/claude`` has to resolve here or its
            # bwrap dies with "Can't mkdir /claude: Read-only file system"
            # before the command runs.  Empty: the CLI's credentials stay in the
            # outer namespace, where the agent's shell cannot reach them.
            extra_dirs=(CLAUDE_HOME_MOUNT,),
        )
        # Stored as the host path; ``isolated_agent_environment`` translates it
        # to the canonical name, exactly as openclaw does.
        env["SHELL"] = str(tool_shell)
        # See CLAUDE_TOOL_TMPDIR: the CLI's sandbox sockets have to live where
        # the tool shell's namespace can still see them.
        (agent_workdir / ".agent" / "tmp").mkdir(parents=True, exist_ok=True)
        self._write_benchmark_tool_settings(
            claude_home=claude_home,
            agent_workdir=CANONICAL_WORKSPACE,
        )
        env["NO_COLOR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if mail_env.get("SSL_CERT_FILE") or mail_env.get("EMAIL_CA_CERT"):
            provision_agent_mailbox(
                case_workdir=case_workdir,
                agent_workdir=agent_workdir,
                private_home=run_root / "mail-holder",
                env=env,
            )
        return ClaudeCodeSession(
            backend=self,
            plan=plan,
            claude_home=claude_home,
            transport_root=layout.transport_root,
            agent_workdir=agent_workdir,
            env=env,
        )

    def start_agent_session(
        self,
        *,
        plan: BenchmarkRunPlan,
        metadata: dict[str, Any] | None = None,
    ) -> ClaudeCodeAgentSession:
        metadata = metadata or {}
        mail_env = metadata.get("mail_env")
        if not isinstance(mail_env, dict):
            raise ValueError("Claude Code agent sessions require metadata['mail_env']")
        return ClaudeCodeAgentSession(
            self.start_vendor_onboarding_session(plan, mail_env=mail_env)
        )

    def run_turn(
        self,
        message: str,
        *,
        claude_home: Path,
        transport_root: Path | None = None,
        workdir: Path,
        env: dict[str, str],
        session_id: str | None,
        timeout_s: float | None = None,
        new_session: bool = False,
    ) -> ClaudeCodeTurnResult:
        claude_home.mkdir(parents=True, exist_ok=True)
        turns_dir = transport_root or (claude_home.parent / "transport")
        turns_dir.mkdir(parents=True, exist_ok=True)
        turn_index = len(list(turns_dir.glob("turn-*.json"))) + 1
        cmd = self._turn_command(
            session_id=session_id,
            new_session=new_session,
            tool_isolated=transport_root is not None,
            settings_path=claude_home / "benchmark-settings.json",
        )
        command_cwd = workdir
        command_env = env
        if transport_root is not None:
            executable = Path(
                shutil.which(self.claude_bin, path=os.environ.get("PATH"))
                or self.claude_bin
            ).expanduser().absolute()
            runtime_tree = runtime_tree_for_executable(
                self.claude_bin, path=os.environ.get("PATH")
            )
            canonical = CanonicalMounts(
                home=CLAUDE_HOME_MOUNT,
                runtimes=((runtime_tree, CLAUDE_RUNTIME_MOUNT),),
            )
            cmd = isolated_agent_command(
                cmd,
                workdir=workdir,
                backend_home=claude_home,
                canonical=canonical,
                executable=executable,
            )
            command_cwd = Path("/")
            command_env = isolated_agent_environment(
                env,
                home=claude_home / "home",
                workdir=workdir,
                path_entries=(
                    # First, so an unqualified ``bash`` is the tool shell.
                    workdir / ".agent" / "shell",
                    workdir / ".agent" / "bin",
                    runtime_tree / "bin"
                    if runtime_tree.is_dir()
                    else runtime_tree.parent,
                    claude_home / "bin",
                    "/usr/local/bin",
                    "/usr/bin",
                    "/bin",
                ),
                translations=(
                    (str(runtime_tree), CLAUDE_RUNTIME_MOUNT),
                    (str(claude_home), CLAUDE_HOME_MOUNT),
                    (str(workdir), CANONICAL_WORKSPACE),
                ),
                allowed_prefixes=(
                    "ANTHROPIC_",
                    "BENCHMARK_MAIL_",
                    "CLAUDE_",
                    "EMAIL_",
                    "HIMALAYA_",
                ),
                allowed_names=("DISABLE_AUTOUPDATER", "SHELL"),
                overrides={"TMPDIR": CLAUDE_TOOL_TMPDIR},
            )
        started_at = time.time()
        if self.trace:
            proc, stdout, stderr, timed_out = _run_claude_streaming(
                cmd,
                message=message,
                cwd=command_cwd,
                env=command_env,
                timeout_s=timeout_s,
            )
        else:
            try:
                proc = _launch_with_update_retry(
                    lambda: subprocess.run(
                        cmd,
                        input=message,
                        text=True,
                        capture_output=True,
                        cwd=str(command_cwd),
                        env=command_env,
                        timeout=timeout_s if timeout_s and timeout_s > 0 else None,
                    )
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
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""

        parsed = _parse_json_object(stdout)
        text = _text_from_claude_output(parsed)
        if not text and not parsed:
            text = stdout.strip()
        discovered_session_id = _session_id_from_claude_output(parsed) or session_id
        provider_failure = _provider_failure_kind(parsed, stderr)
        if provider_failure is not None:
            # ``result`` on this path is the CLI's own error string ("API Error:
            # 402 ..."), not the agent's reply.  Handing it back as turn text is
            # what would let a provider outage be scored as a day's work, so the
            # turn carries no text at all and the string stays in ``raw``.
            text = ""
        healthy = proc.returncode == 0 and not timed_out and provider_failure is None
        model_activity = _claude_model_activity(parsed)
        empty_flags = empty_completion_flags(
            text=text, model_activity=model_activity, healthy=healthy
        )
        completed = healthy and not empty_flags["empty_completion"]
        stats = _stats_from_claude_output(parsed, model=self.model)
        raw = {
            "cmd": _redact_cmd(cmd),
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "json": parsed,
            "text": text,
            "session_id": discovered_session_id,
            "claude_home": str(claude_home),
            "workdir": str(workdir),
            "runtime_s": time.time() - started_at,
            "timeout_s": timeout_s,
            "timed_out": timed_out,
            "stats": stats,
            **provider_failure_flags(provider_failure),
            **empty_flags,
        }
        _write_json(turns_dir / f"turn-{turn_index:04d}.json", raw)
        (turns_dir / f"turn-{turn_index:04d}.txt").write_text(text, encoding="utf-8")
        return ClaudeCodeTurnResult(
            completed=completed,
            text=text,
            session_id=discovered_session_id,
            # Precedence: a timeout is a fact the harness caused and can
            # assert; a provider refusal is read out of the runtime's own
            # verdict, which a killed process may never have written.
            status=None
            if completed
            else (
                ("timeout" if timed_out else None)
                or (AgentTurnStatus.PROVIDER_ERROR if provider_failure else None)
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
            "ClaudeCodeBackend owns tool execution inside the Claude Code CLI"
        )

    def close(self) -> None:
        return None

    def _turn_command(
        self,
        *,
        session_id: str | None,
        new_session: bool,
        tool_isolated: bool = False,
        settings_path: Path | None = None,
    ) -> list[str]:
        cmd = [
            self.claude_bin,
            "--print",
            "--output-format",
            "json",
        ]
        # The CLI authenticates with the API key handed to it through
        # ANTHROPIC_API_KEY (normally the inference gateway's token).
        cmd.append("--bare")
        cmd.extend(["--model", self.model])
        if self.permission_mode:
            cmd.extend(["--permission-mode", self.permission_mode])
        elif tool_isolated:
            # ``bypassPermissions`` precisely *because* the turn is tool-isolated.
            #
            # Under ``dontAsk`` the CLI statically parses each command to decide
            # whether it can be sandboxed, and denies whatever it cannot prove
            # safe -- there being nobody to ask.  Its bash parser gives up on a
            # heredoc that feeds a pipeline, which is the ordinary way to send a
            # multi-line email:
            #
            #     cat <<'EOF' | himalaya template send      -> denied
            #     himalaya template send <<'EOF'            -> allowed
            #     printf '...' | himalaya template send     -> allowed
            #
            # One 1-day run lost all 18 actions to that (claude wrote a perfect
            # report and sent nothing); another recovered only because the model
            # happened to retry with ``printf``.  Whether a run scores should not
            # turn on which shell idiom a model reaches for.
            #
            # Nothing is given up by bypassing it here.  ``tool_isolated`` means
            # ``install_agent_tool_shell`` is the SHELL, so model-requested
            # commands run inside a mount namespace that holds only the
            # workspace -- verified directly: a file one directory *above* the
            # workspace answers "No such file or directory", not "permission
            # denied", because it is not in the namespace at all.  CLI-internal
            # tools (Read/Write/Edit) never see the shell, but they are inside
            # the *outer* namespace, which exposes only ``/claude`` and
            # ``/workspace``. The CLI's native tool catalog remains selected by
            # the CLI; this adapter does not replace it with a whitelist.
            #
            # The enforcement is the kernel's either way; this only stops the CLI
            # from second-guessing it with a parser that gives up.
            # The outer bwrap namespace is the baseline's isolation boundary.
            # Claude's own sandbox cannot reliably recognize multiline shell
            # commands and otherwise strands native CLIs that need loopback
            # access behind a second network boundary.
            cmd.append("--dangerously-skip-permissions")
        if self.dangerously_skip_permissions and not tool_isolated:
            cmd.append("--dangerously-skip-permissions")
        if tool_isolated:
            if settings_path is None:
                raise ValueError("tool-isolated Claude turns require settings_path")
            cmd.extend(["--settings", str(settings_path)])
        if session_id:
            if new_session:
                cmd.extend(["--session-id", session_id])
            else:
                cmd.extend(["--resume", session_id])
        return cmd

    def _write_benchmark_tool_settings(
        self, *, claude_home: Path, agent_workdir: str | Path
    ) -> Path:
        # ``agent_workdir`` is the name the *sandboxed* process resolves, so
        # callers pass the canonical mount name, not the host path.
        settings_path = claude_home / "benchmark-settings.json"
        settings = {
            # Declared here as well as in the process environment: the settings
            # file is the one place the CLI reads *after* it has decided which
            # shell to launch tools with (plan item C).
            "env": {"SHELL": f"{agent_workdir}/.agent/shell/bash"},
            "sandbox": {"enabled": False},
            "permissions": {
                # Matches the ``--permission-mode`` the launcher passes; the flag
                # wins either way, but a settings file that disagreed with it
                # would be a trap for anyone reading one without the other.
                "defaultMode": "bypassPermissions",
            },
        }
        settings_path.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return settings_path

    def _base_env(
        self,
        env: dict[str, str],
        *,
        claude_home: Path,
        transport_root: Path | None = None,
    ) -> dict[str, str]:
        env = dict(env)
        resolved_base_url = self.base_url
        resolved_api_key = self.api_key
        for key in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE",
            "OPENROUTER_API_KEY",
            "CODEX_API_KEY",
            "CODEX_API_BASE",
            "CODEX_BASE",
            "CODEX_BASE_URL",
            "CODEX_API_BASE_URL",
            "HERMES_INFERENCE_PROVIDER",
            "HERMES_TUI_PROVIDER",
            "HERMES_PROVIDER",
            "HERMES_BASE_URL",
            "HERMES_API_KEY",
        ):
            env.pop(key, None)

        if resolved_base_url:
            env["ANTHROPIC_BASE_URL"] = resolved_base_url
        if resolved_api_key:
            env["ANTHROPIC_API_KEY"] = resolved_api_key
        env["CLAUDE_CODE_BENCHMARK_HOME"] = str(claude_home)
        env["CLAUDE_CONFIG_DIR"] = str(claude_home)
        # Disable the claude CLI auto-updater for the lifetime of a run. A multi-day session can run
        # for hours; if the updater fires mid-run it removes/rewrites the claude binary, and the next
        # turn's subprocess launch dies with FileNotFoundError on the (briefly missing) executable.
        env["DISABLE_AUTOUPDATER"] = "1"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        return env

    def _prepare_claude_home(self, target: Path) -> Path:
        target.mkdir(parents=True, exist_ok=True)
        return target



def _absolute_eval_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


def _drain_pipe_to_log(pipe, log_handle) -> None:
    try:
        for line in pipe:
            log_handle.write(line)
            log_handle.flush()
    finally:
        try:
            log_handle.close()
        except Exception:
            pass


def _resolve_base_url(*, base_url: str | None, port: int | str | None) -> str | None:
    if base_url:
        return str(base_url).rstrip("/")
    if port is None:
        return None
    raw = str(port).strip()
    if not raw:
        return None
    return f"http://127.0.0.1:{raw}"


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _provider_failure_kind(parsed: dict[str, Any], stderr: str) -> str | None:
    """Name a model-provider refusal the Claude Code CLI reported, if any.

    The CLI's own structured verdict decides *whether* the turn failed:
    ``is_error`` is claude's statement that this run produced no answer.
    Attribution to the provider is separate, and claude states it twice --
    ``terminal_reason: "api_error"`` and ``api_error_status: <int>``, both
    observed on a 402/401/429 (a real CLI driven against a refusing provider).
    ``result`` is only consulted when claude has already said ``api_error``,
    because on that path ``result`` holds the CLI's error string rather than
    anything the agent wrote.
    """

    if parsed.get("is_error") is not True:
        return None
    status = parsed.get("api_error_status")
    kind = provider_failure_kind_for_http_status(
        status if isinstance(status, int) and not isinstance(status, bool) else None
    )
    if kind is not None:
        return kind
    if parsed.get("terminal_reason") != "api_error":
        # ``is_error`` without an API-error terminal reason is claude failing
        # the run for its own reasons (an aborted stream, a tool crash).  That
        # is still a failed turn -- it keeps ``exit_<n>`` and stays fatal -- but
        # it is not an outage and must not be labelled one.
        return None
    return (
        provider_failure_kind(str(parsed.get("result") or ""))
        or provider_failure_kind(stderr)
        or PROVIDER_UNAVAILABLE
    )


def _claude_model_activity(parsed: dict[str, Any]) -> bool | None:
    """Did the Claude Code CLI report that any inference happened this turn?

    Read only from claude's own accounting, never from what the agent wrote.
    ``usage`` and ``modelUsage`` are the CLI's record of what the turn consumed;
    ``permission_denials`` is its record of tools the agent tried to use.  Both
    are input-side: they say the turn *ran*, not that it produced a reply, so a
    deliberately silent turn still registers as active.

    ``num_turns`` is deliberately not consulted.  It counts protocol turns, not
    model calls, and reads ``2`` on a turn where nothing reached a model at all
    -- it is exactly the field that made 63 dead turns look alive.

    Returns ``None`` when the CLI emitted no accounting to read, because an
    absent ledger is ignorance and must not convict.
    """

    if not parsed:
        return None
    denials = parsed.get("permission_denials")
    if isinstance(denials, list) and denials:
        return True
    usage = token_usage_observed(
        {"usage": parsed.get("usage"), "modelUsage": parsed.get("modelUsage")}
    )
    if usage:
        return True
    cost = parsed.get("total_cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0:
        return True
    return usage


def _text_from_claude_output(output: dict[str, Any]) -> str:
    for key in ("result", "content", "text", "message", "response"):
        value = output.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _session_id_from_claude_output(output: dict[str, Any]) -> str | None:
    for key in ("session_id", "conversation_id", "thread_id"):
        value = output.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _stats_from_claude_output(
    output: dict[str, Any],
    *,
    model: str | None = None,
) -> dict[str, int | str | None]:
    usage = _find_usage_mapping(output, model=model)
    stats: dict[str, int | str | None] = {
        "step_count": 1 if output else 0,
        "llm_calls": _int_value(output, "num_turns"),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "step_source": "claude_code_turn",
        "token_source": "claude_code_json_usage",
    }
    if usage:
        uncached = _int_value(
            usage,
            "input_tokens",
            "prompt_tokens",
            "inputTokens",
            "promptTokens",
        )
        stats["completion_tokens"] = _int_value(
            usage,
            "output_tokens",
            "completion_tokens",
            "outputTokens",
            "completionTokens",
        )
        cache_read = _int_value(
            usage,
            "cache_read_input_tokens",
            "cached_input_tokens",
            "cacheReadInputTokens",
            "cachedInputTokens",
        )
        if cache_read:
            stats["cached_input_tokens"] = cache_read
        cache_create = _int_value(
            usage, "cache_creation_input_tokens", "cacheCreationInputTokens"
        )
        if cache_create:
            stats["cache_creation_input_tokens"] = cache_create
        # ``prompt_tokens`` is the whole prompt side, cache included.
        #
        # Anthropic splits it three ways -- ``input_tokens`` counts only what
        # was neither read from nor written to the cache -- so reporting
        # ``input_tokens`` alone made a 3-day run read as 10,077 prompt tokens
        # when its own telemetry recorded 18.0M, 98.7% of it cache reads.  The
        # other three backends report the full prompt side (hermes and codex
        # natively, openclaw as ``uncached + cache_read + cache_write``), so
        # counting the parts here is what makes the four comparable at all.
        # The split survives in ``cached_input_tokens`` /
        # ``cache_creation_input_tokens`` above.
        stats["prompt_tokens"] = (
            (uncached or 0) + (cache_read or 0) + (cache_create or 0)
        ) or uncached
    return stats


def _find_usage_mapping(
    value: Any, *, model: str | None = None
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    _collect_usage_candidates(value, candidates, model=model)
    if not candidates:
        return None
    return max(candidates, key=_usage_value_score)


def _collect_usage_candidates(
    value: Any, candidates: list[dict[str, Any]], *, model: str | None = None
) -> None:
    if isinstance(value, dict):
        if "modelUsage" in value and isinstance(value["modelUsage"], dict):
            model_usage = value["modelUsage"]
            model_usage_for_model = model_usage.get(model) if model else None
            if isinstance(model_usage_for_model, dict):
                candidates.append(model_usage_for_model)
            for item in model_usage.values():
                if isinstance(item, dict):
                    candidates.append(item)
        for key in ("usage", "token_usage", "tokens"):
            item = value.get(key)
            if isinstance(item, dict):
                candidates.append(item)
        for item in value.values():
            _collect_usage_candidates(item, candidates, model=model)
    elif isinstance(value, list):
        for item in value:
            _collect_usage_candidates(item, candidates, model=model)


def _int_value(mapping: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return 0


def _usage_value_score(mapping: dict[str, Any]) -> int:
    return (
        _int_value(
            mapping, "input_tokens", "prompt_tokens", "inputTokens", "promptTokens"
        )
        + _int_value(
            mapping,
            "output_tokens",
            "completion_tokens",
            "outputTokens",
            "completionTokens",
        )
        + _int_value(
            mapping,
            "cache_read_input_tokens",
            "cached_input_tokens",
            "cacheReadInputTokens",
            "cachedInputTokens",
        )
        + _int_value(mapping, "cache_creation_input_tokens", "cacheCreationInputTokens")
        + _int_value(mapping, "cached_tokens", "cachedTokens")
    )


def _safe_parse_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except Exception:
        return None


def _stats_from_turns(turns: list[dict[str, Any]]) -> dict[str, int | str | None]:
    stats: dict[str, int | str | None] = {}
    for turn in turns:
        stats = _merge_claude_session_stats(stats, turn.get("stats"))
    return stats


def _merge_claude_session_stats(
    current: dict[str, int | str | None],
    update: Any,
) -> dict[str, int | str | None]:
    if not isinstance(update, dict):
        return current
    merged = dict(current)
    merged["step_count"] = int(merged.get("step_count") or 0) + int(
        update.get("step_count") or 0
    )
    merged["llm_calls"] = int(merged.get("llm_calls") or 0) + int(
        update.get("llm_calls") or 0
    )
    for key in ("prompt_tokens", "completion_tokens"):
        merged[key] = int(merged.get(key) or 0) + int(update.get(key) or 0)
    for key in ("cached_input_tokens", "cache_creation_input_tokens"):
        value = update.get(key)
        if value is not None:
            merged[key] = int(merged.get(key) or 0) + int(value or 0)
    merged["step_source"] = (
        update.get("step_source") or merged.get("step_source") or "claude_code_turn"
    )
    merged["token_source"] = (
        update.get("token_source")
        or merged.get("token_source")
        or "claude_code_json_usage"
    )
    return merged


def _launch_with_update_retry(launch, *, attempts: int = 6, delay_s: float = 2.0):
    """Run ``launch`` (a process spawn), retrying on FileNotFoundError.

    A claude auto-update removes/rewrites the binary in place; a turn that launches during that
    window hits FileNotFoundError on the briefly-missing executable. Auto-update is disabled in
    ``_base_env``, but this is a belt-and-suspenders guard against externally-triggered updates.
    """
    last_exc: FileNotFoundError | None = None
    for _ in range(max(1, attempts)):
        try:
            return launch()
        except FileNotFoundError as exc:
            last_exc = exc
            time.sleep(delay_s)
    assert last_exc is not None
    raise last_exc


def _run_claude_streaming(
    cmd: list[str],
    *,
    message: str,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float | None,
) -> tuple[subprocess.CompletedProcess, str, str, bool]:
    timeout = timeout_s if timeout_s and timeout_s > 0 else None
    proc = _launch_with_update_retry(
        lambda: subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cwd),
            env=env,
            bufsize=1,
        )
    )
    output_queue: queue.Queue[tuple[str, str]] = queue.Queue()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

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
        target=read_pipe, args=("stdout", stdout_lines, proc.stdout), daemon=True
    )
    stderr_thread = threading.Thread(
        target=read_pipe, args=("stderr", stderr_lines, proc.stderr), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()
    if proc.stdin is not None:
        proc.stdin.write(message)
        proc.stdin.close()

    timed_out = False
    deadline = time.time() + timeout if timeout is not None else None
    while proc.poll() is None or not output_queue.empty():
        if deadline is not None and time.time() >= deadline and proc.poll() is None:
            timed_out = True
            terminate_process_tree(proc, timeout=1.0)
            print(
                f"[claude.trace.stderr] timeout after {timeout_s:.1f}s; killed Claude Code process",
                flush=True,
            )
        try:
            kind, line = output_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        if kind == "stdout":
            print(f"[claude.trace] {line.rstrip()}", flush=True)
        elif line.strip():
            print(f"[claude.trace.stderr] {line.rstrip()}", flush=True)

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
    return completed, stdout, stderr, timed_out


def _redact_cmd(cmd: list[str]) -> list[str]:
    redacted: list[str] = []
    skip_secret = False
    for part in cmd:
        if skip_secret:
            redacted.append("***")
            skip_secret = False
            continue
        redacted.append(part)
        if part in {"--api-key"}:
            skip_secret = True
    return redacted


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
