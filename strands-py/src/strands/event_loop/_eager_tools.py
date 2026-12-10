"""Start opted-in tools while the model is still streaming the rest of its message."""

import asyncio
import copy
from collections.abc import AsyncGenerator, Callable
from types import TracebackType
from typing import Any

from ..types._events import TypedEvent
from ..types.streaming import StreamEvent
from ..types.tools import ToolResult, ToolUse
from .streaming import handle_content_block_delta, handle_content_block_start, handle_content_block_stop

_DONE = object()

_StartTool = Callable[[ToolUse, list[ToolResult]], AsyncGenerator[TypedEvent, None]]


class _EagerToolRun:
    """One tool call started before its model message finished, with its events buffered for the tool batch."""

    def __init__(self, tool_use: ToolUse, start: _StartTool) -> None:
        self.requested: ToolUse = copy.deepcopy(tool_use)
        self._results: list[ToolResult] = []
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task = asyncio.create_task(self._drain(start(tool_use, self._results)))

    async def _drain(self, events: AsyncGenerator[TypedEvent, None]) -> None:
        try:
            async for event in events:
                self._queue.put_nowait(event)
        except BaseException as error:
            # Handed to the consumer, so a failure surfaces where a non-eager run would raise it.
            self._queue.put_nowait(error)
            if isinstance(error, asyncio.CancelledError):
                raise
        finally:
            self._queue.put_nowait(_DONE)

    def matches(self, tool_use: ToolUse) -> bool:
        return self.requested["name"] == tool_use["name"] and self.requested["input"] == tool_use["input"]

    def cancel(self) -> None:
        self._task.cancel()

    async def events(self, tool_results: list[ToolResult]) -> AsyncGenerator[TypedEvent, None]:
        """Replay the run's events as they arrive, then add its result to ``tool_results``."""
        try:
            while (item := await self._queue.get()) is not _DONE:
                if isinstance(item, BaseException):
                    raise item
                yield item
            tool_results.extend(self._results)
        finally:
            self.cancel()


class _EagerToolStarter:
    """Watches a model stream and starts each opted-in tool as soon as its toolUse block closes.

    A run is kept only if the final message, after validation, still asks for the same tool with the same input;
    every other run is cancelled. Leaving the ``with`` block cancels runs nobody claimed.
    """

    def __init__(self, tool_names: frozenset[str], start: _StartTool) -> None:
        self._tool_names = tool_names
        self._start = start
        self._state = _new_stream_state()
        self._runs: dict[str, _EagerToolRun] = {}

    def __enter__(self) -> "_EagerToolStarter":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._cancel_unclaimed()

    def observe(self, chunk: StreamEvent) -> None:
        if not self._tool_names:
            return
        if "messageStart" in chunk:
            # A new message means the model call was retried; the previous attempt's runs are stale.
            self._cancel_unclaimed()
            self._state = _new_stream_state()
        elif "contentBlockStart" in chunk:
            self._state["current_tool_use"] = handle_content_block_start(chunk["contentBlockStart"])
        elif "contentBlockDelta" in chunk:
            handle_content_block_delta(chunk["contentBlockDelta"], self._state)
        elif "contentBlockStop" in chunk:
            block_count = len(self._state["content"])
            handle_content_block_stop(self._state)
            for block in self._state["content"][block_count:]:
                if "toolUse" in block:
                    self._start_run(block["toolUse"])

    def claim(self, tool_uses: list[ToolUse]) -> dict[str, _EagerToolRun]:
        """Return the runs that ``tool_uses`` asks for unchanged, keyed by toolUseId, and cancel the rest."""
        claimed: dict[str, _EagerToolRun] = {}
        for tool_use in tool_uses:
            run = self._runs.pop(tool_use["toolUseId"], None)
            if run is not None and run.matches(tool_use):
                claimed[tool_use["toolUseId"]] = run
            elif run is not None:
                run.cancel()
        self._cancel_unclaimed()
        return claimed

    def _start_run(self, tool_use: ToolUse) -> None:
        if tool_use["name"] in self._tool_names and tool_use["toolUseId"] not in self._runs:
            self._runs[tool_use["toolUseId"]] = _EagerToolRun(tool_use, self._start)

    def _cancel_unclaimed(self) -> None:
        for run in self._runs.values():
            run.cancel()
        self._runs = {}


def _new_stream_state() -> dict[str, Any]:
    return {"content": [], "current_tool_use": {}, "text": "", "reasoningText": "", "citationsContent": []}
