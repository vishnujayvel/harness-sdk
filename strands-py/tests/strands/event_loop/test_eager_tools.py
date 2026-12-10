import asyncio
import json
import unittest.mock
from typing import Any

import pytest

import strands
from strands import Agent
from strands.event_loop._eager_tools import _EagerToolStarter
from strands.hooks import AfterModelCallEvent, BeforeToolsEvent
from strands.tools.executors import ConcurrentToolExecutor
from strands.types._events import ToolResultEvent
from tests.fixtures.mocked_model_provider import MockedModelProvider


class GatedModel(MockedModelProvider):
    """Streams each response, then waits for ``started`` before ending the message, recording whether it was set."""

    def __init__(self, responses: list[Any], started: asyncio.Event, wait_seconds: float = 0.2) -> None:
        super().__init__(responses)
        self.started = started
        self.wait_seconds = wait_seconds
        self.started_before_message_stop: list[bool] = []

    async def stream(self, *args: Any, **kwargs: Any):
        events = list(self.map_agent_message_to_events(self.agent_responses[self.index]))
        self.index += 1
        for event in events:
            if "messageStop" in event and event["messageStop"]["stopReason"] == "tool_use":
                try:
                    await asyncio.wait_for(self.started.wait(), self.wait_seconds)
                except asyncio.TimeoutError:
                    pass
                self.started_before_message_stop.append(self.started.is_set())
            yield event


def tool_use_message(tool_name: str, tool_use_id: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"toolUse": {"toolUseId": tool_use_id, "name": tool_name, "input": tool_input}}],
    }


def tool_use_chunks(tool_name: str, tool_use_id: str, tool_input: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"contentBlockStart": {"start": {"toolUse": {"name": tool_name, "toolUseId": tool_use_id}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}},
        {"contentBlockStop": {}},
    ]


@pytest.fixture
def started():
    return asyncio.Event()


@pytest.fixture
def lookup_tool(started):
    calls: list[str] = []

    @strands.tool(name="lookup")
    async def lookup(city: str) -> str:
        """Look up a city."""
        started.set()
        calls.append(city)
        return f"sunny in {city}"

    lookup.calls = calls
    return lookup


def end_message() -> dict[str, Any]:
    return {"role": "assistant", "content": [{"text": "done"}]}


@pytest.mark.asyncio
async def test_eager_tool_starts_before_the_message_ends(started, lookup_tool):
    model = GatedModel([tool_use_message("lookup", "t1", {"city": "Paris"}), end_message()], started)
    agent = Agent(model=model, tools=[lookup_tool], tool_executor=ConcurrentToolExecutor(eager_tools=["lookup"]))

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [True]
    assert lookup_tool.calls == ["Paris"]


@pytest.mark.asyncio
async def test_eager_tool_gives_the_same_history_as_a_normal_run(lookup_tool):
    responses = [tool_use_message("lookup", "t1", {"city": "Paris"}), end_message()]

    async def run(executor: ConcurrentToolExecutor) -> list[Any]:
        agent = Agent(model=GatedModel(responses, asyncio.Event(), 0), tools=[lookup_tool], tool_executor=executor)
        await agent.invoke_async("weather?")
        return [{key: value for key, value in message.items() if key != "tracking_id"} for message in agent.messages]

    tru_messages = await run(ConcurrentToolExecutor(eager_tools=["lookup"]))
    exp_messages = await run(ConcurrentToolExecutor())
    assert tru_messages == exp_messages


@pytest.mark.asyncio
async def test_tool_not_listed_waits_for_the_message(started, lookup_tool):
    model = GatedModel([tool_use_message("lookup", "t1", {"city": "Paris"}), end_message()], started, 0.05)
    agent = Agent(model=model, tools=[lookup_tool], tool_executor=ConcurrentToolExecutor(eager_tools=["other"]))

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [False]
    assert lookup_tool.calls == ["Paris"]


@pytest.mark.asyncio
async def test_retried_model_call_cancels_the_first_attempts_run():
    first_attempt_released = asyncio.Event()
    calls: list[str] = []
    cancelled: list[str] = []

    @strands.tool(name="lookup")
    async def lookup(city: str) -> str:
        """Look up a city."""
        calls.append(city)
        try:
            if city == "Paris":
                await first_attempt_released.wait()
        except asyncio.CancelledError:
            cancelled.append(city)
            raise
        return f"sunny in {city}"

    model = GatedModel(
        [
            tool_use_message("lookup", "t1", {"city": "Paris"}),
            tool_use_message("lookup", "t2", {"city": "Rome"}),
            end_message(),
        ],
        asyncio.Event(),
        0.05,
    )
    agent = Agent(model=model, tools=[lookup], tool_executor=ConcurrentToolExecutor(eager_tools=["lookup"]))
    attempts: list[int] = []

    def retry_once(event: AfterModelCallEvent) -> None:
        attempts.append(event.attempt_count)
        if len(attempts) == 1:
            event.retry = True

    agent.hooks.add_callback(AfterModelCallEvent, retry_once)

    await agent.invoke_async("weather?")

    assert calls == ["Paris", "Rome"]
    assert cancelled == ["Paris"]
    tru_results = [block["toolResult"] for block in agent.messages[2]["content"]]
    exp_results = [{"toolUseId": "t2", "status": "success", "content": [{"text": "sunny in Rome"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_batch_cancelled_by_hook_drops_the_eager_run(started, lookup_tool):
    model = GatedModel([tool_use_message("lookup", "t1", {"city": "Paris"}), end_message()], started)
    agent = Agent(model=model, tools=[lookup_tool], tool_executor=ConcurrentToolExecutor(eager_tools=["lookup"]))
    agent.hooks.add_callback(BeforeToolsEvent, lambda event: setattr(event, "cancel", "not now"))

    await agent.invoke_async("weather?")

    tru_results = [block["toolResult"] for block in agent.messages[2]["content"]]
    exp_results = [{"toolUseId": "t1", "status": "error", "content": [{"text": "not now"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_eager_tool_error_becomes_an_error_result(started):
    @strands.tool(name="lookup")
    async def lookup(city: str) -> str:
        """Look up a city."""
        started.set()
        raise RuntimeError("no network")

    model = GatedModel([tool_use_message("lookup", "t1", {"city": "Paris"}), end_message()], started)
    agent = Agent(model=model, tools=[lookup], tool_executor=ConcurrentToolExecutor(eager_tools=["lookup"]))

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [True]
    tru_results = [block["toolResult"] for block in agent.messages[2]["content"]]
    exp_results = [{"toolUseId": "t1", "status": "error", "content": [{"text": "Error: RuntimeError - no network"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_checkpointing_agent_starts_no_eager_runs(started, lookup_tool):
    model = GatedModel([tool_use_message("lookup", "t1", {"city": "Paris"}), end_message()], started, 0.05)
    agent = Agent(model=model, tools=[lookup_tool], tool_executor=ConcurrentToolExecutor(eager_tools=["lookup"]))
    agent._checkpointing = True

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [False]


@pytest.mark.asyncio
async def test_starter_claims_only_unchanged_calls(alist):
    started_calls: list[str] = []
    cancelled: list[str] = []

    async def start(tool_use, tool_results):
        started_calls.append(tool_use["toolUseId"])
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(tool_use["toolUseId"])
            raise
        yield ToolResultEvent({"toolUseId": tool_use["toolUseId"], "status": "success", "content": []})

    starter = _EagerToolStarter(frozenset({"lookup"}), start)
    for chunk in [
        {"messageStart": {"role": "assistant"}},
        *tool_use_chunks("lookup", "same", {"city": "Paris"}),
        *tool_use_chunks("lookup", "changed", {"city": "Rome"}),
        *tool_use_chunks("lookup", "dropped", {"city": "Oslo"}),
    ]:
        starter.observe(chunk)
    await asyncio.sleep(0)

    tru_claimed = starter.claim(
        [
            {"toolUseId": "same", "name": "lookup", "input": {"city": "Paris"}},
            {"toolUseId": "changed", "name": "lookup", "input": {"city": "Milan"}},
        ]
    )
    await asyncio.sleep(0)

    assert started_calls == ["same", "changed", "dropped"]
    assert list(tru_claimed) == ["same"]
    assert cancelled == ["changed", "dropped"]
    tru_claimed["same"].cancel()


@pytest.mark.asyncio
async def test_starter_with_no_tool_names_starts_nothing():
    start = unittest.mock.Mock()
    starter = _EagerToolStarter(frozenset(), start)

    for chunk in tool_use_chunks("lookup", "t1", {}):
        starter.observe(chunk)

    start.assert_not_called()
    assert starter.claim([{"toolUseId": "t1", "name": "lookup", "input": {}}]) == {}


@pytest.mark.asyncio
async def test_new_message_cancels_runs_from_the_previous_attempt():
    cancelled: list[str] = []

    async def start(tool_use, tool_results):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(tool_use["toolUseId"])
            raise
        yield ToolResultEvent({"toolUseId": tool_use["toolUseId"], "status": "success", "content": []})

    with _EagerToolStarter(frozenset({"lookup"}), start) as starter:
        for chunk in tool_use_chunks("lookup", "t1", {}):
            starter.observe(chunk)
        await asyncio.sleep(0)
        starter.observe({"messageStart": {"role": "assistant"}})
        await asyncio.sleep(0)

        assert cancelled == ["t1"]
        assert starter.claim([{"toolUseId": "t1", "name": "lookup", "input": {}}]) == {}


def test_eager_tools_rejects_a_single_string():
    with pytest.raises(TypeError):
        ConcurrentToolExecutor(eager_tools="lookup")
