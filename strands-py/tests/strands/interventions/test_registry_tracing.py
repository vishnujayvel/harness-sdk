"""Tracing of intervention handler decisions."""

import unittest.mock

import pytest
from opentelemetry.trace import StatusCode

from strands.hooks import HookRegistry
from strands.hooks.events import AfterModelCallEvent, BeforeToolCallEvent
from strands.interrupt import _InterruptState
from strands.interventions.actions import Deny, Guide, Proceed
from strands.interventions.handler import InterventionHandler
from strands.interventions.registry import InterventionRegistry


class ProceedHandler(InterventionHandler):
    name = "audit"

    async def before_tool_call(self, event):
        return Proceed(reason="allowed by policy")


class DenyHandler(InterventionHandler):
    name = "policy"

    def before_tool_call(self, event):
        return Deny(reason="writes are blocked")


class GuideHandler(InterventionHandler):
    name = "style"

    async def after_model_call(self, event):
        return Guide(feedback="be more specific")


class FailOpenHandler(InterventionHandler):
    name = "flaky"

    @property
    def on_error(self):
        return "proceed"

    async def before_tool_call(self, event):
        raise RuntimeError("classifier timed out")


class FailClosedHandler(InterventionHandler):
    name = "strict"

    @property
    def on_error(self):
        return "deny"

    async def before_tool_call(self, event):
        raise RuntimeError("classifier timed out")


class ThrowingHandler(InterventionHandler):
    name = "throwing"

    @property
    def on_error(self):
        return "throw"

    async def before_tool_call(self, event):
        raise RuntimeError("classifier timed out")


@pytest.fixture
def agent():
    instance = unittest.mock.Mock(spec=["_interrupt_state", "messages"])
    instance._interrupt_state = _InterruptState()
    instance.messages = []
    return instance


def make_tool_event(agent):
    return BeforeToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "id-1", "name": "write_file", "input": {}},
        invocation_state={},
    )


def decisions(exporter):
    return [
        (
            span.attributes["strands.intervention.handler"],
            span.attributes["strands.intervention.lifecycle_event"],
            span.attributes.get("strands.intervention.tool_name"),
            span.attributes.get("strands.intervention.action"),
            span.attributes.get("strands.intervention.reason"),
            span.status.status_code,
        )
        for span in exporter.get_finished_spans()
    ]


@pytest.mark.asyncio
async def test_dispatch_records_one_span_per_evaluated_handler_until_short_circuit(intervention_span_exporter, agent):
    hooks = HookRegistry()
    InterventionRegistry([ProceedHandler(), DenyHandler(), FailOpenHandler()], hooks)

    event = make_tool_event(agent)
    await hooks.invoke_callbacks_async(event)

    tru_decisions = decisions(intervention_span_exporter)
    exp_decisions = [
        ("audit", "before_tool_call", "write_file", "proceed", "allowed by policy", StatusCode.OK),
        ("policy", "before_tool_call", "write_file", "deny", "writes are blocked", StatusCode.OK),
    ]
    assert tru_decisions == exp_decisions
    assert event.cancel_tool == "DENIED: writes are blocked"


@pytest.mark.asyncio
async def test_dispatch_records_guide_feedback_on_model_lifecycle_span(intervention_span_exporter, agent):
    hooks = HookRegistry()
    InterventionRegistry([GuideHandler()], hooks)

    event = AfterModelCallEvent(
        agent=agent,
        invocation_state={},
        stop_response=AfterModelCallEvent.ModelStopResponse(
            stop_reason="end_turn", message={"role": "assistant", "content": [{"text": "response"}]}
        ),
    )
    await hooks.invoke_callbacks_async(event)

    tru_decisions = decisions(intervention_span_exporter)
    exp_decisions = [("style", "after_model_call", None, "guide", "be more specific", StatusCode.OK)]
    assert tru_decisions == exp_decisions
    assert event.retry is True


@pytest.mark.parametrize(
    ("handler", "exp_decisions", "exp_cancel_tool"),
    [
        (
            FailOpenHandler(),
            [
                ("flaky", "before_tool_call", "write_file", None, None, StatusCode.ERROR),
                ("audit", "before_tool_call", "write_file", "proceed", "allowed by policy", StatusCode.OK),
            ],
            False,
        ),
        (
            FailClosedHandler(),
            [
                (
                    "strict",
                    "before_tool_call",
                    "write_file",
                    "deny",
                    "Handler threw: classifier timed out",
                    StatusCode.ERROR,
                )
            ],
            "DENIED: Handler threw: classifier timed out",
        ),
    ],
    ids=["fail-open", "fail-closed"],
)
@pytest.mark.asyncio
async def test_dispatch_records_handler_errors_with_their_on_error_outcome(
    intervention_span_exporter, agent, handler, exp_decisions, exp_cancel_tool
):
    hooks = HookRegistry()
    InterventionRegistry([handler, ProceedHandler()], hooks)

    event = make_tool_event(agent)
    await hooks.invoke_callbacks_async(event)

    assert decisions(intervention_span_exporter) == exp_decisions
    assert event.cancel_tool == exp_cancel_tool


@pytest.mark.asyncio
async def test_dispatch_ends_a_throwing_handler_span_before_the_error_propagates(intervention_span_exporter, agent):
    hooks = HookRegistry()
    InterventionRegistry([ThrowingHandler()], hooks)

    with pytest.raises(RuntimeError, match="classifier timed out"):
        await hooks.invoke_callbacks_async(make_tool_event(agent))

    exp_decisions = [("throwing", "before_tool_call", "write_file", None, None, StatusCode.ERROR)]
    assert decisions(intervention_span_exporter) == exp_decisions


@pytest.mark.asyncio
async def test_dispatch_still_rejects_a_handler_that_returns_none(intervention_span_exporter, agent):
    class NoneHandler(InterventionHandler):
        name = "broken"

        async def before_tool_call(self, event):
            return None

    hooks = HookRegistry()
    InterventionRegistry([NoneHandler()], hooks)

    with pytest.raises(TypeError, match="handler 'broken.before_tool_call' returned None"):
        await hooks.invoke_callbacks_async(make_tool_event(agent))

    assert decisions(intervention_span_exporter) == [
        ("broken", "before_tool_call", "write_file", None, None, StatusCode.ERROR)
    ]
