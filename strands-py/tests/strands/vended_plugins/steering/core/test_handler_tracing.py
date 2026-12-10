"""Tracing of steering decisions."""

from unittest.mock import AsyncMock, Mock

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.trace import StatusCode

from strands import Agent, tool
from strands.hooks.events import AfterModelCallEvent, BeforeToolCallEvent
from strands.vended_plugins.steering.core.action import Guide, Interrupt, Proceed
from strands.vended_plugins.steering.core.handler import SteeringHandler
from tests.fixtures.mocked_model_provider import MockedModelProvider


def make_tool_event():
    return BeforeToolCallEvent(
        agent=Mock(spec=[]),
        selected_tool=None,
        tool_use={"toolUseId": "id-1", "name": "delete_file", "input": {}},
        invocation_state={},
    )


def make_model_event():
    agent = Mock(spec=["_append_messages"])
    agent._append_messages = AsyncMock()
    return AfterModelCallEvent(
        agent=agent,
        invocation_state={},
        stop_response=AfterModelCallEvent.ModelStopResponse(
            stop_reason="end_turn", message={"role": "assistant", "content": [{"text": "done"}]}
        ),
    )


def decisions(exporter):
    return [
        (
            span.attributes["strands.intervention.lifecycle_event"],
            span.attributes.get("strands.intervention.tool_name"),
            span.attributes.get("strands.intervention.action"),
            span.attributes.get("strands.intervention.reason"),
            span.status.status_code,
        )
        for span in exporter.get_finished_spans()
        if span.name.startswith("intervention ")
    ]


@pytest.mark.asyncio
async def test_provide_tool_steering_guidance_records_guide(intervention_span_exporter):
    class GuideHandler(SteeringHandler):
        async def steer_before_tool(self, *, agent, tool_use, **kwargs):
            return Guide(reason="list the directory first")

    event = make_tool_event()
    await GuideHandler().provide_tool_steering_guidance(event)

    tru_decisions = decisions(intervention_span_exporter)
    exp_decisions = [("before_tool_call", "delete_file", "guide", "list the directory first", StatusCode.OK)]
    assert tru_decisions == exp_decisions
    assert (
        event.cancel_tool == "Tool call cancelled. list the directory first You MUST follow this guidance immediately."
    )


@pytest.mark.asyncio
async def test_provide_tool_steering_guidance_records_interrupt(intervention_span_exporter):
    class InterruptHandler(SteeringHandler):
        async def steer_before_tool(self, *, agent, tool_use, **kwargs):
            return Interrupt(reason="needs approval")

    event = Mock()
    event.agent = Mock(spec=[])
    event.tool_use = {"toolUseId": "id-1", "name": "delete_file", "input": {}}
    event.interrupt = Mock(return_value=True)
    await InterruptHandler().provide_tool_steering_guidance(event)

    tru_decisions = decisions(intervention_span_exporter)
    exp_decisions = [("before_tool_call", "delete_file", "interrupt", "needs approval", StatusCode.OK)]
    assert tru_decisions == exp_decisions


@pytest.mark.asyncio
async def test_provide_tool_steering_guidance_records_error_and_lets_tool_run(intervention_span_exporter):
    class FailingHandler(SteeringHandler):
        async def steer_before_tool(self, *, agent, tool_use, **kwargs):
            raise RuntimeError("judge unavailable")

    event = make_tool_event()
    await FailingHandler().provide_tool_steering_guidance(event)

    tru_decisions = decisions(intervention_span_exporter)
    exp_decisions = [("before_tool_call", "delete_file", None, None, StatusCode.ERROR)]
    assert tru_decisions == exp_decisions
    assert event.cancel_tool is False


@pytest.mark.asyncio
async def test_provide_tool_steering_guidance_rejects_a_missing_action(intervention_span_exporter):
    class NoneHandler(SteeringHandler):
        async def steer_before_tool(self, *, agent, tool_use, **kwargs):
            return None

    with pytest.raises(ValueError, match="Unknown steering action type for tool call: None"):
        await NoneHandler().provide_tool_steering_guidance(make_tool_event())

    assert decisions(intervention_span_exporter) == [("before_tool_call", "delete_file", None, None, StatusCode.ERROR)]


@pytest.mark.asyncio
async def test_provide_model_steering_guidance_records_guide(intervention_span_exporter):
    class ModelGuideHandler(SteeringHandler):
        async def steer_after_model(self, *, agent, message, stop_reason, **kwargs):
            return Guide(reason="cite a source")

    event = make_model_event()
    await ModelGuideHandler().provide_model_steering_guidance(event)

    tru_decisions = decisions(intervention_span_exporter)
    exp_decisions = [("after_model_call", None, "guide", "cite a source", StatusCode.OK)]
    assert tru_decisions == exp_decisions
    assert event.retry is True


@pytest.mark.asyncio
async def test_provide_model_steering_guidance_rejects_a_missing_action(intervention_span_exporter):
    class NoneHandler(SteeringHandler):
        async def steer_after_model(self, *, agent, message, stop_reason, **kwargs):
            return None

    with pytest.raises(ValueError, match="Unknown steering action type for model response: None"):
        await NoneHandler().provide_model_steering_guidance(make_model_event())


@pytest.mark.asyncio
async def test_default_steering_methods_open_no_span(intervention_span_exporter):
    class ToolOnlyHandler(SteeringHandler):
        async def steer_before_tool(self, *, agent, tool_use, **kwargs):
            return Proceed(reason="safe")

    await ToolOnlyHandler().provide_model_steering_guidance(make_model_event())
    await SteeringHandler().provide_tool_steering_guidance(make_tool_event())

    assert decisions(intervention_span_exporter) == []


def test_agent_steering_decision_nests_under_the_event_loop_cycle(intervention_span_exporter):
    @tool
    def delete_file(path: str) -> str:
        """Delete a file."""
        return "deleted"

    class NoDeletes(SteeringHandler):
        async def steer_before_tool(self, *, agent, tool_use, **kwargs):
            return Guide(reason="Archive instead of deleting.")

    model = MockedModelProvider(
        [
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "delete_file", "input": {}}}]},
            {"role": "assistant", "content": [{"text": "Archived it."}]},
        ]
    )
    agent = Agent(model=model, tools=[delete_file], plugins=[NoDeletes()], callback_handler=None)

    agent("delete a.txt")

    spans = intervention_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    [decision_span] = [span for span in spans if span.name == "intervention steering"]
    assert by_id[decision_span.parent.span_id].name == "execute_event_loop_cycle"
    assert decision_span.attributes["strands.intervention.action"] == "guide"
    assert "execute_event_loop_cycle" in {span.name for span in spans}
    assert not any(span.name == "execute_tool delete_file" for span in spans)
    assert trace_api.get_current_span() is trace_api.INVALID_SPAN


@pytest.mark.asyncio
async def test_provide_tool_steering_guidance_runs_an_override_assigned_on_the_instance(intervention_span_exporter):
    handler = SteeringHandler()
    handler.steer_before_tool = AsyncMock(return_value=Guide(reason="use the archive tool"))

    event = make_tool_event()
    await handler.provide_tool_steering_guidance(event)

    assert decisions(intervention_span_exporter) == [
        ("before_tool_call", "delete_file", "guide", "use the archive tool", StatusCode.OK)
    ]
