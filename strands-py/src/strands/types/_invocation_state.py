"""Keys the SDK writes into the caller's invocation_state."""

from typing import Any

# Agent attributes the tool executor writes into invocation_state for tools. Model calls and stream events leave them
# out, so they carry the caller's state rather than another copy of the conversation.
_TOOL_EXECUTOR_KEYS = frozenset({"model", "messages", "system_prompt", "tool_config"})


def _without_tool_executor_keys(invocation_state: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of invocation_state without the agent attributes the tool executor writes for tools."""
    return {key: value for key, value in invocation_state.items() if key not in _TOOL_EXECUTOR_KEYS}
