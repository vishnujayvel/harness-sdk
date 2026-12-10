"""Start opted-in tools while the model is still streaming the rest of its message."""

import asyncio
import contextvars
import copy
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from types import TracebackType
from typing import Any

from ..interrupt import _InterruptState
from ..types._events import ModelStreamChunkEvent, ToolInterruptEvent, TypedEvent
from ..types.tools import ToolResult, ToolUse

_DONE = object()

_StartTool = Callable[[ToolUse, list[ToolResult]], AsyncGenerator[TypedEvent, None]]

# Strong references for runs cancelled without being awaited, so they are not collected mid-unwind.
_UNWINDING: set[asyncio.Task[None]] = set()


class _EagerToolRun:
    """One tool call started before its model message finished, with its events buffered for the tool batch.

    Events are buffered without a bound: running ahead of the consumer is the point of an eager start.
    """

    def __init__(self, tool_use: ToolUse, start: _StartTool, context: contextvars.Context) -> None:
        self.requested: ToolUse = copy.deepcopy(tool_use)
        self._results: list[ToolResult] = []
        self._interrupt_ids: list[str] = []
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task = context.run(asyncio.create_task, self._drain(start(tool_use, self._results)))
        self._task.add_done_callback(lambda _: self._queue.put_nowait(_DONE))

    async def _drain(self, events: AsyncGenerator[TypedEvent, None]) -> None:
        try:
            async for event in events:
                if isinstance(event, ToolInterruptEvent):
                    self._interrupt_ids.extend(interrupt.id for interrupt in event.interrupts)
                self._queue.put_nowait(event)
        except BaseException as error:
            # Handed to the consumer, so a failure surfaces where a non-eager run would raise it.
            self._queue.put_nowait(error)
            if isinstance(error, asyncio.CancelledError):
                raise

    def matches(self, tool_use: ToolUse) -> bool:
        return self.requested["name"] == tool_use["name"] and self.requested["input"] == tool_use["input"]

    def cancel(self) -> None:
        if not self._task.done():
            self._task.cancel()
            _UNWINDING.add(self._task)
            self._task.add_done_callback(_UNWINDING.discard)

    async def discard(self, interrupt_state: _InterruptState) -> None:
        """Cancel the run, wait for it to unwind, and forget the interrupts it raised."""
        self.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        for interrupt_id in self._interrupt_ids:
            interrupt_state.interrupts.pop(interrupt_id, None)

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
            await asyncio.gather(self._task, return_exceptions=True)


class _EagerToolStarter:
    """Watches a model stream and starts each opted-in tool as soon as its toolUse block closes.

    ``claim`` hands over the runs the final message still asks for unchanged; ``aclose`` discards the rest. Leaving
    the ``with`` block cancels any run left over on an abnormal exit, without waiting for it.
    """

    def __init__(self, tool_names: frozenset[str], start: _StartTool, interrupt_state: _InterruptState) -> None:
        self._tool_names = tool_names
        self._start = start
        self._interrupt_state = interrupt_state
        self._context = contextvars.copy_context()
        self._block: dict[str, Any] = {}
        self._runs: dict[str, _EagerToolRun] = {}
        self._stale: list[_EagerToolRun] = []

    def __enter__(self) -> "_EagerToolStarter":
        # Runs start in the cycle's context, not that of the model span the chunks are yielded under.
        self._context = contextvars.copy_context()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        for run in [*self._stale, *self._runs.values()]:
            run.cancel()
        self._runs, self._stale = {}, []

    def observe(self, event: TypedEvent) -> None:
        if not self._tool_names or not isinstance(event, ModelStreamChunkEvent):
            return
        chunk = event.chunk
        if "messageStart" in chunk:
            # A new message means the model call was retried; the previous attempt's runs are stale.
            for run in self._runs.values():
                run.cancel()
            self._stale.extend(self._runs.values())
            self._runs = {}
        elif "contentBlockStart" in chunk:
            self._block = dict(chunk["contentBlockStart"].get("start", {}).get("toolUse") or {})
        elif "contentBlockDelta" in chunk:
            self._add_tool_delta(chunk["contentBlockDelta"].get("delta", {}).get("toolUse"))
        elif "contentBlockStop" in chunk:
            block, self._block = self._block, {}
            self._start_run(block)

    async def claim(self, tool_uses: list[ToolUse]) -> dict[str, _EagerToolRun]:
        """Return the runs that ``tool_uses`` asks for unchanged, keyed by toolUseId, and discard the rest."""
        claimed: dict[str, _EagerToolRun] = {}
        for tool_use in tool_uses:
            run = self._runs.get(tool_use["toolUseId"])
            if run is not None and run.matches(tool_use):
                claimed[tool_use["toolUseId"]] = self._runs.pop(tool_use["toolUseId"])
        await self.aclose()
        return claimed

    async def aclose(self) -> None:
        """Discard every run not claimed."""
        runs = [*self._stale, *self._runs.values()]
        self._runs, self._stale = {}, []
        for run in runs:
            await run.discard(self._interrupt_state)

    def _add_tool_delta(self, delta: Mapping[str, Any] | None) -> None:
        if delta is None:
            return
        self._block["input"] = self._block.get("input", "") + delta.get("input", "")
        for field in ("toolUseId", "name"):
            if field in delta:
                self._block.setdefault(field, delta[field])

    def _start_run(self, block: dict[str, Any]) -> None:
        if block.get("name") not in self._tool_names or not block.get("toolUseId") or block["toolUseId"] in self._runs:
            return
        tool_input = _parse_input(block.get("input", ""))
        if tool_input is None:
            return
        tool_use = ToolUse(toolUseId=block["toolUseId"], name=block["name"], input=tool_input)
        self._runs[tool_use["toolUseId"]] = _EagerToolRun(tool_use, self._start, self._context)


def _parse_input(raw_input: str) -> Any:
    """Parse streamed tool input as the stream processor does; None when it would fall back to an empty input."""
    if not raw_input.strip():
        return {}
    try:
        return json.loads(raw_input)
    except ValueError:
        return None
