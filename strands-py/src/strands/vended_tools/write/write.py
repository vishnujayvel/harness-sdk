"""Sandbox-routed write tool.

Creates or overwrites a text file through a
:class:`~strands.sandbox.base.Sandbox`: either one bound at creation (as the
built-in Docker/SSH sandboxes do when vending tools) or the agent's configured
sandbox read from ``tool_context.agent.sandbox`` at call time.

Pairs with the companion ``read`` and ``edit`` vended tools.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from ...tools.decorator import tool
from ...types.tools import ToolContext
from .._paths import validate_absolute_path
from .._stale_file_guard import StaleFileGuard

if TYPE_CHECKING:
    from ...sandbox.base import Sandbox
    from ...tools.decorator import DecoratedFunctionTool

DEFAULT_WRITE_DESCRIPTION = (
    "Create or overwrite a text file with the full provided content. Files must use absolute paths."
)


def make_write(
    *,
    sandbox: Sandbox | None = None,
    name: str = "write",
    description: str = DEFAULT_WRITE_DESCRIPTION,
    stale_file_guard: StaleFileGuard | None = None,
) -> DecoratedFunctionTool:
    """Create a sandbox-routed write tool.

    If a ``sandbox`` is passed, it is bound at creation time. Otherwise the tool
    reads the sandbox from ``tool_context.agent.sandbox`` at call time. Used by
    sandbox implementations in :meth:`~strands.sandbox.base.Sandbox.get_tools`
    and by users who want a customized write tool.

    Args:
        sandbox: Sandbox to bind at creation. When ``None``, the agent's
            configured sandbox is used at call time.
        name: Tool name. Defaults to ``"write"``.
        description: Tool description shown to the model.
        stale_file_guard: Refuse to overwrite a file that changed since the agent last read it.
            Share the same guard with the agent's ``read`` and ``edit`` tools.

    Returns:
        A decorated tool that writes files through the sandbox.

    Raises:
        ValueError: When ``path`` is not absolute or contains ``..`` segments
            (raised by the returned tool at call time).
    """

    @tool(name=name, description=description, context="tool_context")
    async def write_tool(
        path: str,
        content: str,
        tool_context: ToolContext,
    ) -> str:
        """Write a file, creating it or overwriting it.

        Args:
            path: Absolute path to the file.
            content: The full file content to write.
            tool_context: Injected by the framework. Not user-facing.

        Raises:
            ValueError: When ``path`` is not absolute or contains ``..``
                segments.
        """
        validate_absolute_path(path)
        active = sandbox if sandbox is not None else tool_context.agent.sandbox

        async with stale_file_guard._locked(path) if stale_file_guard is not None else nullcontext():
            if stale_file_guard is not None and stale_file_guard._needs_current(path):
                await _check_overwrite(active, path, stale_file_guard)
            await active.write_text(path, content)
            if stale_file_guard is not None:
                stale_file_guard._remember(path, content.encode("utf-8"))
        line_count = 0 if content == "" else len(content.removesuffix("\n").split("\n"))
        noun = "line" if line_count == 1 else "lines"
        return f"Wrote {line_count} {noun} to {path}."

    return write_tool


async def _check_overwrite(sandbox: Sandbox, path: str, guard: StaleFileGuard) -> None:
    try:
        current = await sandbox.read_file(path)
    except FileNotFoundError:
        return
    guard._check(path, current, "writing to")


write = make_write()
"""Default sandbox-routed write tool. Reads the sandbox from the agent's context at call time."""
