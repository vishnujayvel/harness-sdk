"""Tests for the spans Sandbox.execute and Sandbox.execute_code emit."""

import asyncio
from collections.abc import AsyncGenerator, Iterator
from typing import Any
from unittest import mock

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from strands.sandbox import ExecutionResult, Sandbox, StreamChunk
from strands.sandbox.errors import SandboxAbortError, SandboxTimeoutError
from strands.types.tools import AgentTool


class _ScriptedSandbox(Sandbox):
    """Runs nothing: each execution yields one chunk, then the scripted outcome."""

    def __init__(self, outcome: ExecutionResult | BaseException | None = None, inner_tracer: Any = None) -> None:
        self.outcome = outcome if outcome is not None else ExecutionResult(exit_code=0, stdout="hi\n", stderr="")
        self.inner_tracer = inner_tracer

    async def _run(self) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        if self.inner_tracer is not None:
            with self.inner_tracer.start_as_current_span("backend.call"):
                pass
        yield StreamChunk("hi\n")
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if isinstance(self.outcome, ExecutionResult):
            yield self.outcome

    async def execute_streaming(
        self, command: str, **kwargs: Any
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        async for chunk in self._run():
            yield chunk

    async def execute_code_streaming(
        self, code: str, language: str, **kwargs: Any
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        async for chunk in self._run():
            yield chunk

    async def read_file(self, path: str, **kwargs: Any) -> bytes:
        raise NotImplementedError

    async def write_file(self, path: str, content: bytes, **kwargs: Any) -> None:
        raise NotImplementedError

    async def remove_file(self, path: str, **kwargs: Any) -> None:
        raise NotImplementedError

    async def list_files(self, path: str, **kwargs: Any) -> list[Any]:
        raise NotImplementedError

    def get_tools(self) -> list[AgentTool]:
        return []


class _NoResultSandbox(_ScriptedSandbox):
    """Ends its stream without an ExecutionResult."""

    async def _run(self) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        yield StreamChunk("partial")


@pytest.fixture
def provider() -> TracerProvider:
    return TracerProvider()


@pytest.fixture
def exporter(provider: TracerProvider, monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.delenv("STRANDS_OTEL_DISABLED", raising=False)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    with (
        mock.patch("strands.telemetry.tracer._tracer_instance", None),
        mock.patch("strands.telemetry.tracer.trace_api.get_tracer_provider", return_value=provider),
    ):
        yield exporter


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, [span.name for span in spans]
    return spans[0]


@pytest.mark.asyncio
async def test_execute_emits_span_with_backend_exit_code_and_timeout(exporter: InMemorySpanExporter) -> None:
    result = await _ScriptedSandbox().execute("echo hi", timeout=30)

    assert result.stdout == "hi\n"
    span = _only_span(exporter)
    assert span.name == "sandbox.execute"
    assert span.status.status_code == StatusCode.OK
    attributes = dict(span.attributes or {})
    assert attributes["gen_ai.operation.name"] == "sandbox.execute"
    assert attributes["sandbox.type"] == "_ScriptedSandbox"
    assert attributes["sandbox.timeout"] == 30
    assert attributes["process.exit.code"] == 0
    assert "sandbox.code.language" not in attributes
    assert "error.type" not in attributes


@pytest.mark.asyncio
async def test_execute_code_emits_span_with_language(exporter: InMemorySpanExporter) -> None:
    await _ScriptedSandbox().execute_code("print('hi')", "python3")

    span = _only_span(exporter)
    assert span.name == "sandbox.execute_code"
    attributes = dict(span.attributes or {})
    assert attributes["gen_ai.operation.name"] == "sandbox.execute_code"
    assert attributes["sandbox.code.language"] == "python3"
    assert "sandbox.timeout" not in attributes


@pytest.mark.asyncio
async def test_span_does_not_record_command_or_output(exporter: InMemorySpanExporter) -> None:
    await _ScriptedSandbox().execute("export TOKEN=s3cret && echo hi")

    span = _only_span(exporter)
    recorded = [str(value) for value in (span.attributes or {}).values()]
    recorded += [str(value) for event in span.events for value in (event.attributes or {}).values()]
    assert not any("s3cret" in value or "hi\n" in value for value in recorded)


@pytest.mark.asyncio
async def test_nonzero_exit_code_keeps_status_ok(exporter: InMemorySpanExporter) -> None:
    result = await _ScriptedSandbox(ExecutionResult(exit_code=2, stdout="", stderr="no such file")).execute("ls x")

    assert result.exit_code == 2
    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.OK
    assert dict(span.attributes or {})["process.exit.code"] == 2


@pytest.mark.asyncio
async def test_timeout_marks_span_error_and_reraises(exporter: InMemorySpanExporter) -> None:
    with pytest.raises(SandboxTimeoutError):
        await _ScriptedSandbox(SandboxTimeoutError(5, stdout="hi\n")).execute("sleep 10", timeout=5)

    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    attributes = dict(span.attributes or {})
    assert attributes["error.type"] == "SandboxTimeoutError"
    assert "process.exit.code" not in attributes
    assert [event.name for event in span.events] == ["exception"]


@pytest.mark.asyncio
async def test_abort_ends_span_as_cancelled(exporter: InMemorySpanExporter) -> None:
    with pytest.raises(SandboxAbortError):
        await _ScriptedSandbox(SandboxAbortError()).execute("sleep 10")

    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.UNSET
    attributes = dict(span.attributes or {})
    assert attributes["strands.cancellation.type"] == "SandboxAbortError"
    assert "error.type" not in attributes
    assert span.events == ()


@pytest.mark.asyncio
async def test_task_cancellation_ends_span_as_cancelled(exporter: InMemorySpanExporter) -> None:
    with pytest.raises(asyncio.CancelledError):
        await _ScriptedSandbox(asyncio.CancelledError()).execute_code("pass", "python3")

    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.UNSET
    assert dict(span.attributes or {})["strands.cancellation.type"] == "CancelledError"


@pytest.mark.asyncio
async def test_stream_without_result_marks_span_error(exporter: InMemorySpanExporter) -> None:
    with pytest.raises(RuntimeError, match=r"^execute_streaming\(\) did not yield an ExecutionResult$"):
        await _NoResultSandbox().execute("echo")
    with pytest.raises(RuntimeError, match=r"^execute_code_streaming\(\) did not yield an ExecutionResult$"):
        await _NoResultSandbox().execute_code("pass", "python3")

    spans = exporter.get_finished_spans()
    assert [span.status.status_code for span in spans] == [StatusCode.ERROR, StatusCode.ERROR]
    assert all(dict(span.attributes or {})["error.type"] == "RuntimeError" for span in spans)


@pytest.mark.asyncio
async def test_span_nests_under_current_span_and_parents_backend_spans(
    exporter: InMemorySpanExporter, provider: TracerProvider
) -> None:
    host = provider.get_tracer("host")
    with host.start_as_current_span("execute_tool shell"):
        await _ScriptedSandbox(inner_tracer=host).execute("echo hi")

    spans = {span.name: span for span in exporter.get_finished_spans()}
    tool, sandbox, backend = spans["execute_tool shell"], spans["sandbox.execute"], spans["backend.call"]
    assert sandbox.parent is not None and sandbox.parent.span_id == tool.context.span_id
    assert backend.parent is not None and backend.parent.span_id == sandbox.context.span_id


@pytest.mark.asyncio
async def test_no_span_and_same_result_when_telemetry_disabled(
    exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRANDS_OTEL_DISABLED", "true")

    result = await _ScriptedSandbox().execute("echo hi")

    assert result == ExecutionResult(exit_code=0, stdout="hi\n", stderr="")
    assert exporter.get_finished_spans() == ()
