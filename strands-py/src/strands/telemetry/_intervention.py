"""Spans for steering and intervention handler decisions, internal to their dispatchers."""

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import opentelemetry.trace as trace_api

from ..interrupt import InterruptException
from ..types.tools import ToolUse
from ..types.traces import AttributeValue
from .tracer import get_tracer

logger = logging.getLogger(__name__)


class _Decision:
    """What a handler decided, filled in while its span is open."""

    def __init__(self) -> None:
        self.action: str | None = None
        self.reason: str | None = None
        self.error: Exception | None = None

    def record(self, action: object) -> None:
        """Record a steering or intervention action, reading its type and the text that explains it."""
        self.action = getattr(action, "type", None)
        if self.action is None and self.error is None:
            # The dispatcher rejects the value after the span closes, so mark the span failed here.
            self.error = TypeError(f"handler returned {action!r}, not an action")
        self.reason = (
            getattr(action, "reason", None) or getattr(action, "feedback", None) or getattr(action, "prompt", None)
        )

    def fail(self, error: Exception) -> None:
        """Record that the handler raised."""
        self.error = error


@contextmanager
def intervention_span(
    agent: Any, handler_name: str, lifecycle_event: str, tool_use: ToolUse | None = None
) -> Iterator[_Decision]:
    """Trace one handler evaluation as a child of the current span.

    The span is active while the handler runs, so model calls the handler makes nest under it. An exception
    raised out of the block ends the span with an error; an interrupt or cancellation ends it without a status.

    Args:
        agent: The agent the handler runs for; its ``trace_attributes`` are copied onto the span.
        handler_name: Name of the handler being evaluated.
        lifecycle_event: The lifecycle point evaluated, such as ``before_tool_call`` or ``after_model_call``.
        tool_use: The tool call being evaluated, for tool lifecycle points.

    Yields:
        The decision to fill in with the handler's action, or with the error it raised.
    """
    tracer = get_tracer()
    span = tracer._start_span(
        f"intervention {handler_name}", attributes=_start_attributes(agent, handler_name, lifecycle_event, tool_use)
    )
    decision = _Decision()
    try:
        with trace_api.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
            yield decision
    except InterruptException as interrupt:
        tracer.end_span_with_cancellation(span, interrupt)
        raise
    except Exception as error:
        tracer._end_span(span, error=error)
        raise
    except BaseException as cancellation:
        tracer.end_span_with_cancellation(span, cancellation)
        raise
    tracer._end_span(span, _end_attributes(decision), decision.error)


def _start_attributes(
    agent: Any, handler_name: str, lifecycle_event: str, tool_use: ToolUse | None
) -> dict[str, AttributeValue]:
    tracer = get_tracer()
    attributes: dict[str, AttributeValue] = tracer._get_common_attributes(operation_name="intervention")
    attributes["strands.intervention.handler"] = handler_name
    attributes["strands.intervention.lifecycle_event"] = lifecycle_event
    if tool_use is not None:
        tool_attributes = {
            "strands.intervention.tool_name": tool_use.get("name"),
            "strands.intervention.tool_use_id": tool_use.get("toolUseId"),
        }
        attributes.update({key: value for key, value in tool_attributes.items() if value is not None})
    if tracer.is_langfuse:
        attributes["langfuse.observation.type"] = "guardrail"
    # The agent protocol does not declare trace_attributes, so not every agent carries them.
    trace_attributes = getattr(agent, "trace_attributes", None)
    if isinstance(trace_attributes, Mapping):
        attributes.update(trace_attributes)
    return attributes


def _end_attributes(decision: _Decision) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {}
    if decision.action is not None:
        attributes["strands.intervention.action"] = decision.action
    if decision.reason:
        attributes["strands.intervention.reason"] = get_tracer()._redact("strands.intervention.reason", decision.reason)
    return attributes
