from strands.types._invocation_state import _without_tool_executor_keys


def test_without_tool_executor_keys_keeps_other_keys_and_leaves_the_input_unchanged():
    invocation_state = {"user_id": "u1", "agent": "agent", "request_state": {}, "messages": [], "tool_config": {}}

    tru_result = (_without_tool_executor_keys(invocation_state), invocation_state)
    exp_result = (
        {"user_id": "u1", "agent": "agent", "request_state": {}},
        {"user_id": "u1", "agent": "agent", "request_state": {}, "messages": [], "tool_config": {}},
    )
    assert tru_result == exp_result


def test_without_tool_executor_keys_drops_a_caller_key_with_an_executor_key_name():
    """The tool executor overwrites these names at the first tool call, so a caller's own value is dropped too."""
    tru_result = _without_tool_executor_keys({"model": "caller-hint", "system_prompt": "caller"})
    exp_result = {}
    assert tru_result == exp_result
