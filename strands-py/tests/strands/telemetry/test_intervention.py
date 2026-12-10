"""Tests for the intervention decision span."""

import asyncio
from unittest import mock
from unittest.mock import ANY

import pytest
from opentelemetry.trace import StatusCode, get_current_span, use_span

from strands.interrupt import Interrupt, InterruptException
from strands.interventions.actions import Confirm, Deny, Guide
from strands.telemetry import tracer as tracer_module
from strands.telemetry._intervention import intervention_span
from strands.telemetry.tracer import Tracer
from strands.vended_plugins.steering.core.action import Proceed


@pytest.fixture
def agent():
    return mock.Mock(spec=["trace_attributes"], trace_attributes={"session.id": "s-1"})


def finished_span(exporter):
    [span] = exporter.get_finished_spans()
    return span


def test_intervention_span_records_tool_decision(intervention_span_exporter, agent):
    tool_use = {"toolUseId": "id-1", "name": "write_file", "input": {}}

    with intervention_span(agent, "policy", "before_tool_call", tool_use=tool_use) as decision:
        decision.record(Deny(reason="writes are blocked"))

    span = finished_span(intervention_span_exporter)
    tru_attributes = dict(span.attributes)
    exp_attributes = {
        "gen_ai.operation.name": "intervention",
        "gen_ai.system": "strands-agents",
        "gen_ai.event.start_time": ANY,
        "gen_ai.event.end_time": ANY,
        "strands.intervention.handler": "policy",
        "strands.intervention.lifecycle_event": "before_tool_call",
        "strands.intervention.tool_name": "write_file",
        "strands.intervention.tool_use_id": "id-1",
        "strands.intervention.action": "deny",
        "strands.intervention.reason": "writes are blocked",
        "session.id": "s-1",
    }
    assert span.name == "intervention policy"
    assert tru_attributes == exp_attributes
    assert span.status.status_code == StatusCode.OK


@pytest.mark.parametrize(
    ("action", "exp_reason"),
    [
        (Proceed(reason="safe"), "safe"),
        (Guide(feedback="add more context"), "add more context"),
        (Guide(feedback="add more context", reason="missing ticket id"), "missing ticket id"),
        (Confirm(prompt="approve this write?"), "approve this write?"),
    ],
)
def test_intervention_span_records_the_text_that_explains_the_action(
    intervention_span_exporter, agent, action, exp_reason
):
    with intervention_span(agent, "style", "after_model_call") as decision:
        decision.record(action)

    span = finished_span(intervention_span_exporter)
    tru_decision = (span.attributes["strands.intervention.action"], span.attributes["strands.intervention.reason"])
    assert tru_decision == (action.type, exp_reason)
    assert "strands.intervention.tool_name" not in span.attributes


def test_intervention_span_parents_under_current_span(intervention_span_exporter, span_provider, agent):
    cycle_span = span_provider.get_tracer("test").start_span("execute_event_loop_cycle")
    with use_span(cycle_span, end_on_exit=True):
        with intervention_span(agent, "policy", "before_tool_call") as decision:
            decision.record(Proceed(reason="safe"))

    spans = {span.name: span for span in intervention_span_exporter.get_finished_spans()}
    assert spans["intervention policy"].parent.span_id == spans["execute_event_loop_cycle"].context.span_id


def test_intervention_span_is_active_while_the_handler_runs(intervention_span_exporter, span_provider, agent):
    with intervention_span(agent, "judge", "before_tool_call") as decision:
        span_provider.get_tracer("test").start_span("invoke_agent judge").end()
        decision.record(Proceed(reason="judge approved"))

    spans = {span.name: span for span in intervention_span_exporter.get_finished_spans()}
    assert spans["invoke_agent judge"].parent.span_id == spans["intervention judge"].context.span_id


def test_intervention_span_failed_decision_records_error_and_fallback_action(intervention_span_exporter, agent):
    error = RuntimeError("classifier timed out")

    with intervention_span(agent, "strict", "before_tool_call") as decision:
        decision.fail(error)
        decision.record(Deny(reason="Handler threw: classifier timed out"))

    span = finished_span(intervention_span_exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert span.attributes["strands.intervention.action"] == "deny"


def test_intervention_span_ends_with_error_when_the_block_raises(intervention_span_exporter, agent):
    with pytest.raises(RuntimeError, match="classifier timed out"):
        with intervention_span(agent, "throwing", "before_tool_call"):
            raise RuntimeError("classifier timed out")

    span = finished_span(intervention_span_exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert "strands.intervention.action" not in span.attributes


@pytest.mark.parametrize(
    "raised",
    [asyncio.CancelledError(), InterruptException(Interrupt(id="i-1", name="approve", reason="approve?"))],
    ids=["cancelled", "interrupted"],
)
def test_intervention_span_ends_without_status_when_paused_or_cancelled(intervention_span_exporter, agent, raised):
    with pytest.raises(type(raised)):
        with intervention_span(agent, "confirm", "before_tool_call"):
            raise raised

    span = finished_span(intervention_span_exporter)
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["strands.cancellation.type"] == type(raised).__name__


def test_intervention_span_redacts_reason_under_redaction_policy(
    intervention_span_exporter, span_provider, agent, monkeypatch
):
    monkeypatch.setenv("OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_unredacted_attributes=gen_ai.input.messages")
    redacting = Tracer()
    redacting.tracer = span_provider.get_tracer("test")
    monkeypatch.setattr(tracer_module, "_tracer_instance", redacting)

    with intervention_span(agent, "policy", "before_tool_call") as decision:
        decision.record(Deny(reason="contains the user's account number"))

    assert finished_span(intervention_span_exporter).attributes["strands.intervention.reason"] == "[REDACTED]"


def test_intervention_span_marks_langfuse_observation_as_guardrail(intervention_span_exporter, agent, monkeypatch):
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")

    with intervention_span(agent, "policy", "before_tool_call") as decision:
        decision.record(Proceed(reason="safe"))

    assert finished_span(intervention_span_exporter).attributes["langfuse.observation.type"] == "guardrail"


def test_intervention_span_skips_agents_without_trace_attributes(intervention_span_exporter):
    with intervention_span(mock.Mock(spec=[]), "policy", "before_tool_call") as decision:
        decision.record(Proceed(reason="safe"))

    assert "session.id" not in finished_span(intervention_span_exporter).attributes


@pytest.mark.parametrize("disable_var", ["OTEL_SDK_DISABLED", "STRANDS_OTEL_DISABLED"])
def test_intervention_span_is_non_recording_when_telemetry_disabled(disable_var, agent, monkeypatch):
    monkeypatch.setenv(disable_var, "true")
    disabled = Tracer()
    monkeypatch.setattr(tracer_module, "_tracer_instance", disabled)

    with intervention_span(agent, "policy", "before_tool_call") as decision:
        decision.record(Proceed(reason="safe"))
        tru_recording = get_current_span().is_recording()

    assert tru_recording is False


def test_intervention_span_marks_a_missing_action_as_failed(intervention_span_exporter, agent):
    with intervention_span(agent, "broken", "before_tool_call") as decision:
        decision.record(None)

    span = finished_span(intervention_span_exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "TypeError"
    assert "strands.intervention.action" not in span.attributes
