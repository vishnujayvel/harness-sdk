import asyncio
import json
import unittest.mock
from typing import Any

import pytest

import strands
from strands import Agent
from strands.event_loop._eager_tools import _EagerToolStarter
from strands.hooks import AfterModelCallEvent, AfterToolCallEvent, BeforeToolCallEvent, BeforeToolsEvent
from strands.interrupt import _InterruptState
from strands.tools.executors import ConcurrentToolExecutor
from strands.types._events import ModelStreamChunkEvent, ToolResultEvent
from strands.types.exceptions import MaxTokensReachedException
from tests.fixtures.mocked_model_provider import MockedModelProvider

# Loop ticks the model yields before ending a tool-use message: enough for an eager run to reach its tool body.
GATE_TICKS = 200


class GatedModel(MockedModelProvider):
    """Before ending a tool-use message, yields control until ``started`` is set, recording whether it was."""

    def __init__(self, responses: list[Any], started: asyncio.Event, stop_reason: str = "tool_use") -> None:
        super().__init__(responses)
        self.started = started
        self.stop_reason = stop_reason
        self.on_gate = lambda: None
        self.started_before_message_stop: list[bool] = []

    async def stream(self, *args: Any, **kwargs: Any):
        events = list(self.map_agent_message_to_events(self.agent_responses[self.index]))
        self.index += 1
        for event in events:
            if "messageStop" in event and event["messageStop"]["stopReason"] == "tool_use":
                await self._gate()
                event = {"messageStop": {"stopReason": self.stop_reason}}
            yield event

    async def _gate(self) -> None:
        for _ in range(GATE_TICKS):
            if self.started.is_set():
                break
            await asyncio.sleep(0)
        self.started_before_message_stop.append(self.started.is_set())
        self.on_gate()


class Lookup:
    """A ``lookup`` tool that records its calls and can block until released."""

    def __init__(self, block: bool = False) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        if not block:
            self.release.set()
        self.calls: list[str] = []
        self.cancelled: list[str] = []

        @strands.tool(name="lookup")
        async def lookup(city: str) -> str:
            """Look up a city."""
            self.calls.append(city)
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.append(city)
                raise
            return f"sunny in {city}"

        self.tool = lookup


def tool_use_message(*calls: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"toolUse": {"toolUseId": tool_use_id, "name": name, "input": tool_input}}
            for name, tool_use_id, tool_input in calls
        ],
    }


def end_message() -> dict[str, Any]:
    return {"role": "assistant", "content": [{"text": "done"}]}


def tool_results(agent: Agent) -> list[Any]:
    return [block["toolResult"] for block in agent.messages[2]["content"]]


def make_agent(model: GatedModel, tools: list[Any], eager_tools: list[str]) -> Agent:
    return Agent(
        model=model, tools=tools, tool_executor=ConcurrentToolExecutor(eager_tools=eager_tools), callback_handler=None
    )


def tool_use_chunks(tool_name: str, tool_use_id: str, tool_input: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"contentBlockStart": {"start": {"toolUse": {"name": tool_name, "toolUseId": tool_use_id}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}},
        {"contentBlockStop": {}},
    ]


@pytest.mark.asyncio
async def test_event_loop_cycle_starts_listed_tool_before_message_ends():
    lookup = Lookup()
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started)
    agent = make_agent(model, [lookup.tool], ["lookup"])

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [True]
    assert lookup.calls == ["Paris"]
    tru_results = tool_results(agent)
    exp_results = [{"toolUseId": "t1", "status": "success", "content": [{"text": "sunny in Paris"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_event_loop_cycle_eager_history_matches_default():
    async def run(eager_tools: list[str]) -> tuple[list[Any], list[bool]]:
        lookup = Lookup()
        responses = [
            tool_use_message(("lookup", "t1", {"city": "Paris"}), ("lookup", "t2", {"city": "Rome"})),
            end_message(),
        ]
        model = GatedModel(responses, lookup.started)
        agent = make_agent(model, [lookup.tool], eager_tools)
        await agent.invoke_async("weather?")
        messages = [
            {key: value for key, value in message.items() if key != "tracking_id"} for message in agent.messages
        ]
        return messages, model.started_before_message_stop

    tru_messages, tru_started = await run(["lookup"])
    exp_messages, exp_started = await run([])
    assert tru_messages == exp_messages
    assert (tru_started, exp_started) == ([True], [False])


@pytest.mark.asyncio
async def test_event_loop_cycle_unlisted_tool_waits_for_message():
    lookup = Lookup()
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started)
    agent = make_agent(model, [lookup.tool], ["other"])

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [False]
    assert lookup.calls == ["Paris"]


@pytest.mark.asyncio
async def test_event_loop_cycle_mixed_eager_and_default_tools_keep_order():
    lookup = Lookup()

    @strands.tool(name="other")
    def other() -> str:
        """Another tool."""
        return "other result"

    responses = [
        tool_use_message(("other", "t1", {}), ("lookup", "t2", {"city": "Paris"}), ("other", "t3", {})),
        end_message(),
    ]
    model = GatedModel(responses, lookup.started)
    agent = make_agent(model, [lookup.tool, other], ["lookup"])

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [True]
    tru_ids = [result["toolUseId"] for result in tool_results(agent)]
    exp_ids = ["t1", "t2", "t3"]
    assert tru_ids == exp_ids


@pytest.mark.asyncio
async def test_event_loop_cycle_retry_discards_first_attempt_run():
    lookup = Lookup(block=True)
    responses = [
        tool_use_message(("lookup", "t1", {"city": "Paris"})),
        tool_use_message(("lookup", "t2", {"city": "Rome"})),
        end_message(),
    ]
    model = GatedModel(responses, lookup.started)
    agent = make_agent(model, [lookup.tool], ["lookup"])
    attempts: list[int] = []

    def retry_once(event: AfterModelCallEvent) -> None:
        attempts.append(event.attempt_count)
        if len(attempts) == 1:
            event.retry = True
        else:
            lookup.release.set()

    agent.hooks.add_callback(AfterModelCallEvent, retry_once)

    await agent.invoke_async("weather?")

    assert lookup.calls == ["Paris", "Rome"]
    assert lookup.cancelled == ["Paris"]
    tru_results = tool_results(agent)
    exp_results = [{"toolUseId": "t2", "status": "success", "content": [{"text": "sunny in Rome"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_event_loop_cycle_before_tools_cancel_discards_run():
    lookup = Lookup(block=True)
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started)
    agent = make_agent(model, [lookup.tool], ["lookup"])
    after_tool_calls: list[AfterToolCallEvent] = []
    agent.hooks.add_callback(BeforeToolsEvent, lambda event: setattr(event, "cancel", "not now"))
    agent.hooks.add_callback(AfterToolCallEvent, after_tool_calls.append)

    await agent.invoke_async("weather?")

    assert lookup.calls == ["Paris"]
    assert lookup.cancelled == ["Paris"]
    assert after_tool_calls == []
    tru_results = tool_results(agent)
    exp_results = [{"toolUseId": "t1", "status": "error", "content": [{"text": "not now"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_event_loop_cycle_discarded_run_forgets_its_interrupts():
    lookup = Lookup()
    interrupted = asyncio.Event()
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], interrupted)
    agent = make_agent(model, [lookup.tool], ["lookup"])

    def ask_first(event: BeforeToolCallEvent) -> None:
        interrupted.set()
        event.interrupt("approve")

    agent.hooks.add_callback(BeforeToolCallEvent, ask_first)
    agent.hooks.add_callback(BeforeToolsEvent, lambda event: setattr(event, "cancel", "not now"))

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [True]
    assert agent._interrupt_state.interrupts == {}
    assert lookup.calls == []


@pytest.mark.asyncio
async def test_event_loop_cycle_tool_error_becomes_error_result():
    started = asyncio.Event()

    @strands.tool(name="lookup")
    async def lookup(city: str) -> str:
        """Look up a city."""
        started.set()
        raise RuntimeError("no network")

    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], started)
    agent = make_agent(model, [lookup], ["lookup"])

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [True]
    tru_results = tool_results(agent)
    exp_results = [{"toolUseId": "t1", "status": "error", "content": [{"text": "Error: RuntimeError - no network"}]}]
    assert tru_results == exp_results


@pytest.mark.asyncio
async def test_event_loop_cycle_agent_cancel_mid_stream_discards_run():
    lookup = Lookup(block=True)
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started)
    agent = make_agent(model, [lookup.tool], ["lookup"])
    model.on_gate = agent.cancel

    result = await agent.invoke_async("weather?")

    assert result.stop_reason == "cancelled"
    assert lookup.calls == ["Paris"]
    assert lookup.cancelled == ["Paris"]


@pytest.mark.asyncio
async def test_event_loop_cycle_max_tokens_discards_run():
    lookup = Lookup(block=True)
    model = GatedModel(
        [tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started, stop_reason="max_tokens"
    )
    agent = make_agent(model, [lookup.tool], ["lookup"])

    with pytest.raises(MaxTokensReachedException):
        await agent.invoke_async("weather?")

    assert lookup.cancelled == ["Paris"]


@pytest.mark.asyncio
async def test_event_loop_cycle_closed_stream_cancels_run():
    lookup = Lookup(block=True)
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started)
    agent = make_agent(model, [lookup.tool], ["lookup"])

    stream = agent.stream_async("weather?")
    async for _event in stream:
        if lookup.started.is_set():
            break
    await stream.aclose()
    for _ in range(GATE_TICKS):
        await asyncio.sleep(0)

    assert lookup.cancelled == ["Paris"]


@pytest.mark.asyncio
async def test_event_loop_cycle_checkpointing_agent_starts_no_eager_runs():
    lookup = Lookup()
    model = GatedModel([tool_use_message(("lookup", "t1", {"city": "Paris"})), end_message()], lookup.started)
    agent = make_agent(model, [lookup.tool], ["lookup"])
    agent._checkpointing = True

    await agent.invoke_async("weather?")

    assert model.started_before_message_stop == [False]


def cancellable_start(started_ids: list[str], cancelled_ids: list[str]):
    async def start(tool_use, tool_results):
        started_ids.append(tool_use["toolUseId"])
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled_ids.append(tool_use["toolUseId"])
            raise
        yield ToolResultEvent({"toolUseId": tool_use["toolUseId"], "status": "success", "content": []})

    return start


@pytest.mark.asyncio
async def test_claim_returns_only_unchanged_calls():
    started_ids: list[str] = []
    cancelled_ids: list[str] = []
    starter = _EagerToolStarter(frozenset({"lookup"}), cancellable_start(started_ids, cancelled_ids), _InterruptState())
    for chunk in [
        {"messageStart": {"role": "assistant"}},
        *tool_use_chunks("lookup", "same", {"city": "Paris"}),
        *tool_use_chunks("lookup", "changed", {"city": "Rome"}),
        *tool_use_chunks("lookup", "dropped", {"city": "Oslo"}),
    ]:
        starter.observe(ModelStreamChunkEvent(chunk))
    await asyncio.sleep(0)

    tru_claimed = await starter.claim(
        [
            {"toolUseId": "same", "name": "lookup", "input": {"city": "Paris"}},
            {"toolUseId": "changed", "name": "lookup", "input": {"city": "Milan"}},
        ]
    )

    assert started_ids == ["same", "changed", "dropped"]
    assert list(tru_claimed) == ["same"]
    assert cancelled_ids == ["changed", "dropped"]
    await tru_claimed["same"].discard(_InterruptState())


@pytest.mark.asyncio
async def test_observe_with_no_tool_names_starts_nothing():
    start = unittest.mock.Mock()
    starter = _EagerToolStarter(frozenset(), start, _InterruptState())

    for chunk in tool_use_chunks("lookup", "t1", {}):
        starter.observe(ModelStreamChunkEvent(chunk))

    start.assert_not_called()
    assert await starter.claim([{"toolUseId": "t1", "name": "lookup", "input": {}}]) == {}


@pytest.mark.asyncio
async def test_observe_skips_input_that_does_not_parse():
    start = unittest.mock.Mock()
    starter = _EagerToolStarter(frozenset({"lookup"}), start, _InterruptState())

    for chunk in [
        {"contentBlockStart": {"start": {"toolUse": {"name": "lookup", "toolUseId": "t1"}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"city": '}}}},
        {"contentBlockStop": {}},
    ]:
        starter.observe(ModelStreamChunkEvent(chunk))

    start.assert_not_called()


@pytest.mark.asyncio
async def test_observe_new_message_cancels_previous_attempt_runs():
    started_ids: list[str] = []
    cancelled_ids: list[str] = []
    starter = _EagerToolStarter(frozenset({"lookup"}), cancellable_start(started_ids, cancelled_ids), _InterruptState())

    with starter:
        for chunk in tool_use_chunks("lookup", "t1", {}):
            starter.observe(ModelStreamChunkEvent(chunk))
        await asyncio.sleep(0)
        starter.observe(ModelStreamChunkEvent({"messageStart": {"role": "assistant"}}))
        tru_claimed = await starter.claim([{"toolUseId": "t1", "name": "lookup", "input": {}}])

    assert tru_claimed == {}
    assert cancelled_ids == ["t1"]
