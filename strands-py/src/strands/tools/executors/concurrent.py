"""Concurrent tool executor implementation."""

import asyncio
from collections.abc import AsyncGenerator, Iterable
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from ...telemetry.metrics import Trace
from ...types._events import ToolResultEvent, TypedEvent
from ...types.tools import ToolResult, ToolUse
from ._executor import ToolExecutor

if TYPE_CHECKING:  # pragma: no cover
    from ...agent import Agent
    from ...agent.invocation_context import InvocationContext
    from ...event_loop._eager_tools import _EagerToolRun
    from ..structured_output._structured_output_context import StructuredOutputContext


class ConcurrentToolExecutor(ToolExecutor):
    """Concurrent tool executor."""

    _eager_tools: frozenset[str] = frozenset()

    def __init__(self, *, eager_tools: Iterable[str] = ()) -> None:
        """Initialize the executor.

        Args:
            eager_tools: Names of tools to start as soon as the model finishes streaming their call, while it is still
                streaming the rest of its message, instead of after the whole message. A started call is kept only if
                the final message asks for the same tool with the same input; otherwise it is cancelled and its result
                dropped, for example when the model call is retried, the agent is cancelled, the response hits
                max_tokens, or a BeforeToolsEvent hook cancels or interrupts the batch. Interrupts a dropped call
                raised are forgotten, but its BeforeToolCallEvent and AfterToolCallEvent hooks, tool span, and tool
                metrics are not undone. A started call runs before AfterModelCallEvent, guardrail redaction, and
                BeforeToolsEvent (so a policy enforced only there does not gate it), and its tool sees
                ``agent.messages`` without the assistant message that called it. List only tools that are safe to run
                and discard, such as reads. Ignored for agents with checkpointing or background tasks. A subclass
                that overrides ``_execute`` must accept and honour ``eager_runs`` to use this.

        Raises:
            TypeError: If ``eager_tools`` is a single string rather than a collection of names.
        """
        if isinstance(eager_tools, str):
            raise TypeError("eager_tools takes a collection of tool names, not a single string")
        self._eager_tools = frozenset(eager_tools)

    @override
    def _eager_tool_names(self) -> frozenset[str]:
        return self._eager_tools

    @override
    async def _execute(
        self,
        agent: "Agent",
        tool_uses: list[ToolUse],
        tool_results: list[ToolResult],
        cycle_trace: Trace,
        cycle_span: Any,
        invocation_state: dict[str, Any],
        structured_output_context: "StructuredOutputContext | None" = None,
        invocation_context: "InvocationContext | None" = None,
        eager_runs: "dict[str, _EagerToolRun] | None" = None,
    ) -> AsyncGenerator[TypedEvent, None]:
        """Execute tools concurrently.

        Args:
            agent: The agent for which tools are being executed.
            tool_uses: Metadata and inputs for the tools to be executed.
            tool_results: List of tool results from each tool execution.
            cycle_trace: Trace object for the current event loop cycle.
            cycle_span: Span object for tracing the cycle.
            invocation_state: Context for the tool invocation.
            structured_output_context: Context for structured output handling.
            invocation_context: The request the tool calls belong to, handed to each tool's
                ``ToolContext``.
            eager_runs: Calls already started while the model streamed, keyed by toolUseId; their events are
                replayed instead of starting the tool again.

        Yields:
            Events from the tool execution stream.
        """
        eager_runs = eager_runs or {}
        task_queue: asyncio.Queue[tuple[int, Any]] = asyncio.Queue()
        task_events = [asyncio.Event() for _ in tool_uses]
        task_results: list[list[ToolResult]] = [[] for _ in tool_uses]
        completed_results: dict[int, ToolResult] = {}
        stop_event = object()

        tasks = []
        try:
            for task_id, tool_use in enumerate(tool_uses):
                tasks.append(
                    asyncio.create_task(
                        self._task(
                            agent,
                            tool_use,
                            task_results[task_id],
                            cycle_trace,
                            cycle_span,
                            invocation_state,
                            task_id,
                            task_queue,
                            task_events[task_id],
                            stop_event,
                            structured_output_context,
                            invocation_context,
                            eager_runs.get(tool_use["toolUseId"]),
                        )
                    )
                )

            task_count = len(tasks)
            while task_count:
                task_id, event = await task_queue.get()
                if event is stop_event:
                    task_count -= 1
                    continue

                if isinstance(event, BaseException):
                    raise event

                if isinstance(event, ToolResultEvent):
                    completed_results[task_id] = event.tool_result
                yield event
                task_events[task_id].set()
            for results in task_results:
                tool_results.extend(results)
        except asyncio.CancelledError:
            # The batch was cancelled. A task adds to task_results only after its last event is consumed, so report
            # finished tools from their result events instead, including results still in the queue.
            while not task_queue.empty():
                task_id, event = task_queue.get_nowait()
                if isinstance(event, ToolResultEvent):
                    completed_results[task_id] = event.tool_result
            tool_results.extend(completed_results[task_id] for task_id in sorted(completed_results))
            raise
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _task(
        self,
        agent: "Agent",
        tool_use: ToolUse,
        tool_results: list[ToolResult],
        cycle_trace: Trace,
        cycle_span: Any,
        invocation_state: dict[str, Any],
        task_id: int,
        task_queue: asyncio.Queue,
        task_event: asyncio.Event,
        stop_event: object,
        structured_output_context: "StructuredOutputContext | None",
        invocation_context: "InvocationContext | None" = None,
        eager_run: "_EagerToolRun | None" = None,
    ) -> None:
        """Execute a single tool and put results in the task queue.

        Args:
            agent: The agent executing the tool.
            tool_use: Tool use metadata and inputs.
            tool_results: List of tool results from each tool execution.
            cycle_trace: Trace object for the current event loop cycle.
            cycle_span: Span object for tracing the cycle.
            invocation_state: Context for tool execution.
            task_id: Unique identifier for this task.
            task_queue: Queue to put tool events into.
            task_event: Event to signal when task can continue.
            stop_event: Sentinel object to signal task completion.
            structured_output_context: Context for structured output handling.
            invocation_context: The request the tool call belongs to.
            eager_run: The call, when it already started while the model streamed.
        """
        try:
            events = (
                eager_run.events(tool_results)
                if eager_run
                else self._stream_tool(
                    agent,
                    tool_use,
                    tool_results,
                    cycle_trace,
                    cycle_span,
                    invocation_state,
                    structured_output_context,
                    invocation_context,
                )
            )
            async for event in events:
                task_queue.put_nowait((task_id, event))
                await task_event.wait()
                task_event.clear()

        except asyncio.CancelledError as e:
            # A tool's own CancelledError reaches the caller; re-raised so a task cancelled by _execute ends cancelled
            task_queue.put_nowait((task_id, e))
            raise

        except BaseException as e:
            task_queue.put_nowait((task_id, e))

        finally:
            task_queue.put_nowait((task_id, stop_event))
