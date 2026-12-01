"""Backend abstraction layer for M×N benchmark × baseline decoupling.

Each backend implements:
- complete(): plain text completion, no tools
- complete_with_tools(): one step of tool-or-text reasoning
- reset(): called at the start of each new episode

Stateless backends (LiteLLM, CodeAct) ignore reset().
Stateful backends (RLM, ReCAP) hold generator/session state across
multiple complete_with_tools() calls within one episode so the agent
can have a genuine multi-turn conversation with the user.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from eval_framework.agent_session import AgentSession


class MailboxDelivery(str, Enum):
    """How a backend expects a benchmark mailbox to reach its agent.

    A benchmark that owns a mailbox has to hand the agent a host, a port, a
    credential and a trust anchor. There is no single way to do that: a backend
    using a preconfigured mail CLI wants its settings staged before launch,
    while a runtime whose agent configures its own connection wants a file it can read.
    Naming the two
    lets a backend say which it is, instead of the benchmark keeping a list of
    backend names and guessing.
    """

    HOST_ENVIRONMENT = "host_environment"
    """The runtime stages a configured mailbox CLI for the agent process.

    The CLI reads its standard configuration directly; raw mailbox connection
    variables are not the agent's mailbox contract.
    """

    WORKSPACE_FILE = "workspace_file"
    """The mailbox arrives as a descriptor file in the agent's workspace.

    The agent reads it and configures its own connection, so the private CA
    scopes to that connection and the host process keeps its own trust store.
    """

    NATIVE_PROFILE = "native_profile"
    """The harness configures the runtime's native mailbox profile first.

    The agent only connects to and uses that profile.  This is distinct from
    ``WORKSPACE_FILE``: the descriptor may be kept as an audit/setup artifact,
    but the agent is not responsible for provisioning the connection.
    """


@dataclass
class EvalRequest:
    """Backend-neutral request built by benchmark adapters."""

    prompt: str = ""
    messages: list[dict] | None = None
    args: dict[str, Any] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    return_schema: Any | None = None
    tools: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    limits: Any | None = None


@dataclass(frozen=True)
class MCPServerSpec:
    """Backend-neutral MCP server declaration requested by a benchmark."""

    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class ToolProfile:
    """Tool surface requested by a benchmark run."""

    mcp_servers: list[MCPServerSpec] = field(default_factory=list)
    enabled_tools: list[str] | None = None
    search_enabled: bool | None = None
    builtin_modules: list[str] | None = None
    top_level_tools: list[str] | None = None


@dataclass
class EvalResponse:
    """Backend-neutral response consumed by benchmark adapters."""

    content: str = ""
    payload: Any = None
    run_id: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw: Any = None
    error: str | None = None


@dataclass
class CompletionResult:
    """Result from one complete_with_tools() call.

    Exactly one of (content, tool_name) is set:
    - tool_name set  → backend wants to call a tool (LiteLLM path)
    - content set    → backend produced a text reply for the user

    For stateful backends (RLM, ReCAP) that execute tools internally,
    tool_name is never set; content carries the final reply and
    raw["tool_call_log"] carries the list of executed tool calls
    as [{"name": str, "arguments": dict}, ...].
    """

    content: Optional[str] = None
    tool_name: Optional[str] = None
    tool_arguments: Optional[dict] = None
    tool_call_id: Optional[str] = None
    raw: Any = field(default=None, repr=False)

    @property
    def is_tool_call(self) -> bool:
        return self.tool_name is not None


class BaseBackend(ABC):
    """Abstract base for all inference backends."""

    mailbox_delivery: MailboxDelivery = MailboxDelivery.HOST_ENVIRONMENT
    """How this backend takes a benchmark mailbox. Override to change it.

    The default is what every backend predating this declaration already did,
    so declaring it changed no existing behavior.
    """

    def run(self, request: EvalRequest, **kwargs) -> EvalResponse:
        """Execute a benchmark-neutral request.

        Backends with richer runtime semantics should override this method.
        """
        raise NotImplementedError(f"{type(self).__name__}.run() is not implemented")

    @abstractmethod
    def complete(self, messages: list[dict], **kwargs) -> str:
        """Plain text completion (no tools)."""

    @abstractmethod
    def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_executor: Callable[[str, dict], str],
        **kwargs,
    ) -> CompletionResult:
        """One reasoning step that may call tools or reply to the user.

        Args:
            messages: Full conversation history in OpenAI format,
                      including the latest user message.
            tools: OpenAI function-calling schema list.
            tool_executor: callable(tool_name, arguments_dict) -> str.
                Stateful backends (RLM, ReCAP) call this directly inside
                their reasoning loop. LiteLLM returns a tool_name without
                calling it, leaving execution to CodeActAgent.

        Returns:
            CompletionResult. Stateful backends always return content (never
            tool_name); CodeActAgent reads tool_call_log from raw to build
            the trajectory.
        """

    def reset(self) -> None:
        """Reset episode state. Called by CodeActAgent at the start of each task.

        Stateful backends (RLM, ReCAP) must clear their internal generator /
        session so the next episode starts fresh.
        Stateless backends (LiteLLM, CodeAct) can leave this as a no-op.
        """

    def start_agent_session(
        self,
        *,
        plan: Any,
        metadata: dict[str, Any] | None = None,
    ) -> AgentSession:
        """Start a long-running agent session for benchmark drivers."""
        raise NotImplementedError(f"{type(self).__name__}.start_agent_session() is not implemented")

    def prepare_mailbox(
        self,
        *,
        plan: Any,
        mailbox: Mapping[str, str],
        descriptor_path: Any,
        allowed_senders: Iterable[str],
    ) -> dict[str, Any]:
        """Prepare a backend-native mailbox profile before its session starts.

        Only backends declaring ``MailboxDelivery.NATIVE_PROFILE`` implement
        this hook.  The contract intentionally carries provider-neutral
        mailbox fields and a descriptor path; each runtime owns the mapping to
        its own profile/configuration surface.
        """
        del plan, mailbox, descriptor_path, allowed_senders
        raise NotImplementedError(
            f"{type(self).__name__}.prepare_mailbox() is not implemented"
        )

    def close(self) -> None:
        """Release backend-owned resources."""
