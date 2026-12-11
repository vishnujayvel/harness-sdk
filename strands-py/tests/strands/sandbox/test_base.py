"""Tests for the spans Sandbox.execute and Sandbox.execute_code emit."""

import asyncio
import sys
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
from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.stream_process import _stream_process


class _ScriptedSandbox(Sandbox):
    """Runs nothing: each execution yields one chunk, then the scripted outcome."""

    def __init__(self, outcome: ExecutionResult | BaseException | None = None, inner_tracer: Any = None) -> None:
        self.outcome = outcome if outcome is not None else ExecutionResult(exit_code=0, stdout="hi\n", stderr="")
        self.inner_tracer = inner_tracer
        self.closed = False

    async def _run(self) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        if self.inner_tracer is not None:
            with self.inner_tracer.start_as_current_span("backend.call"):
                pass
        yield StreamChunk("hi\n")
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        yield self.outcome

    async def execute_streaming(
        self, command: str, **kwargs: Any
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        try:
            async for chunk in self._run():
                yield chunk
        finally:
            self.closed = True

    async def execute_code_streaming(
        self, code: str, language: str, **kwargs: Any
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        try:
            async for chunk in self._run():
                yield chunk
        finally:
            self.closed = True

    async def read_file(self, path: str, **kwargs: Any) -> bytes:
        raise NotImplementedError

    async def write_file(self, path: str, content: bytes, **kwargs: Any) -> None:
        raise NotImplementedError

    async def remove_file(self, path: str, **kwargs: Any) -> None:
        raise NotImplementedError

    async def list_files(self, path: str, **kwargs: Any) -> list[Any]:
        raise NotImplementedError


class _NoResultSandbox(_ScriptedSandbox):
    """Ends its stream without an ExecutionResult."""

    async def _run(self) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        yield StreamChunk("partial")


class _LocalShellSandbox(PosixShellSandbox):
    """Runs commands in a local ``sh``."""

    async def execute_streaming(
        self, command: str, **kwargs: Any
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        async for chunk in _stream_process("sh", ["-c", command]):
            yield chunk


async def _run_execute(sandbox: Sandbox) -> ExecutionResult:
    return await sandbox.execute("echo hi", timeout=30)


async def _run_execute_code(sandbox: Sandbox) -> ExecutionResult:
    return await sandbox.execute_code("print('hi')", "python3", timeout=30)


_OPERATIONS = pytest.mark.parametrize(
    ("run", "span_name"),
    [(_run_execute, "sandbox.execute"), (_run_execute_code, "sandbox.execute_code")],
    ids=["execute", "execute_code"],
)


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


def _common_attributes(operation: str) -> dict[str, Any]:
    return {
        "gen_ai.operation.name": operation,
        "gen_ai.system": "strands-agents",
        "gen_ai.event.start_time": mock.ANY,
        "gen_ai.event.end_time": mock.ANY,
        "sandbox.type": "_ScriptedSandbox",
    }


@pytest.mark.asyncio
async def test_execute_emits_span_with_sandbox_type_timeout_and_exit_code(exporter: InMemorySpanExporter) -> None:
    sandbox = _ScriptedSandbox()

    tru_result = await sandbox.execute("echo hi", timeout=30)

    assert tru_result == ExecutionResult(exit_code=0, stdout="hi\n", stderr="")
    assert sandbox.closed
    span = _only_span(exporter)
    assert span.name == "sandbox.execute"
    assert span.status.status_code == StatusCode.OK
    tru_attributes = dict(span.attributes or {})
    exp_attributes = {**_common_attributes("sandbox.execute"), "sandbox.timeout": 30, "process.exit.code": 0}
    assert tru_attributes == exp_attributes
    assert span.events == ()


@pytest.mark.asyncio
async def test_execute_code_emits_span_with_language(exporter: InMemorySpanExporter) -> None:
    await _ScriptedSandbox().execute_code("print('hi')", "python3")

    span = _only_span(exporter)
    assert span.name == "sandbox.execute_code"
    tru_attributes = dict(span.attributes or {})
    exp_attributes = {
        **_common_attributes("sandbox.execute_code"),
        "sandbox.language": "python3",
        "process.exit.code": 0,
    }
    assert tru_attributes == exp_attributes


@pytest.mark.asyncio
async def test_execute_nonzero_exit_code_keeps_status_ok(exporter: InMemorySpanExporter) -> None:
    tru_result = await _ScriptedSandbox(ExecutionResult(exit_code=2, stdout="", stderr="no such file")).execute("ls")

    assert tru_result.exit_code == 2
    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.OK
    assert dict(span.attributes or {})["process.exit.code"] == 2


@_OPERATIONS
@pytest.mark.asyncio
async def test_operation_timeout_marks_span_error(exporter: InMemorySpanExporter, run: Any, span_name: str) -> None:
    sandbox = _ScriptedSandbox(SandboxTimeoutError(30, stdout="hi\n"))

    with pytest.raises(SandboxTimeoutError):
        await run(sandbox)

    span = _only_span(exporter)
    assert span.name == span_name
    assert span.status.status_code == StatusCode.ERROR
    tru_attributes = dict(span.attributes or {})
    assert tru_attributes["error.type"] == "SandboxTimeoutError"
    assert "process.exit.code" not in tru_attributes
    assert [event.name for event in span.events] == ["exception"]
    assert sandbox.closed


@_OPERATIONS
@pytest.mark.asyncio
async def test_operation_abort_ends_span_as_cancelled(exporter: InMemorySpanExporter, run: Any, span_name: str) -> None:
    with pytest.raises(SandboxAbortError):
        await run(_ScriptedSandbox(SandboxAbortError()))

    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.UNSET
    tru_attributes = dict(span.attributes or {})
    assert tru_attributes["strands.cancellation.type"] == "SandboxAbortError"
    assert "error.type" not in tru_attributes
    assert span.events == ()


@_OPERATIONS
@pytest.mark.asyncio
async def test_operation_task_cancellation_ends_span_as_cancelled(
    exporter: InMemorySpanExporter, run: Any, span_name: str
) -> None:
    with pytest.raises(asyncio.CancelledError):
        await run(_ScriptedSandbox(asyncio.CancelledError()))

    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.UNSET
    assert dict(span.attributes or {})["strands.cancellation.type"] == "CancelledError"


@_OPERATIONS
@pytest.mark.asyncio
async def test_operation_without_result_marks_span_error(
    exporter: InMemorySpanExporter, run: Any, span_name: str
) -> None:
    with pytest.raises(
        RuntimeError, match=rf"^{span_name.split('.')[1]}_streaming\(\) did not yield an ExecutionResult$"
    ):
        await run(_NoResultSandbox())

    span = _only_span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert dict(span.attributes or {})["error.type"] == "RuntimeError"


@pytest.mark.asyncio
async def test_execute_span_does_not_record_command_or_output(exporter: InMemorySpanExporter) -> None:
    await _ScriptedSandbox().execute("export TOKEN=s3cret && echo hi")

    span = _only_span(exporter)
    recorded = [str(value) for value in (span.attributes or {}).values()]
    recorded += [str(value) for event in span.events for value in (event.attributes or {}).values()]
    assert not any("s3cret" in value or "hi\n" in value for value in recorded)


@pytest.mark.asyncio
async def test_execute_span_nests_under_current_span_and_parents_backend_spans(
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
async def test_execute_emits_no_span_when_telemetry_disabled(
    exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRANDS_OTEL_DISABLED", "true")

    tru_result = await _ScriptedSandbox().execute("echo hi")

    assert tru_result == ExecutionResult(exit_code=0, stdout="hi\n", stderr="")
    assert exporter.get_finished_spans() == ()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell required")
@pytest.mark.asyncio
async def test_posix_file_operations_emit_one_execute_span_each(exporter: InMemorySpanExporter, tmp_path: Any) -> None:
    sandbox = _LocalShellSandbox()
    path = str(tmp_path / "notes.txt")

    await sandbox.write_text(path, "hello")
    tru_text = await sandbox.read_text(path)
    tru_names = [entry.name for entry in await sandbox.list_files(str(tmp_path))]
    await sandbox.remove_file(path)

    assert tru_text == "hello"
    assert tru_names == ["notes.txt"]
    tru_spans = [(span.name, dict(span.attributes or {})["sandbox.type"]) for span in exporter.get_finished_spans()]
    exp_spans = [("sandbox.execute", "_LocalShellSandbox")] * 4
    assert tru_spans == exp_spans
