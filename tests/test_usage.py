from marl_agent_lab.tracing import summarise_usage


def test_usage_aggregation_handles_roles_missing_fields_and_failed_attempts():
    events = [
        {"event": "api_call", "role": "planner", "usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 115,
            "prompt_tokens_details": {"cached_tokens": 60},
            "completion_tokens_details": {"reasoning_tokens": 5}, "cost_in_usd_ticks": 42}},
        {"event": "api_call", "role": "user_simulator", "usage": {
            "prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}},
        {"event": "api_error", "role": "planner"},
    ]
    result = summarise_usage(events)
    total = result["total"]
    assert total["metrics"]["total_tokens"] == {"observed_sum": 138, "reported_calls": 2, "missing_calls": 0}
    assert total["metrics"]["cached_prompt_tokens"] == {"observed_sum": 60, "reported_calls": 1, "missing_calls": 1}
    assert total["failed_attempts"] == 1 and not total["complete"]
    assert result["team"]["metrics"]["total_tokens"]["observed_sum"] == 115
    assert result["by_role"]["user_simulator"]["metrics"]["reasoning_tokens"]["observed_sum"] is None


def test_empty_usage_is_unknown():
    result = summarise_usage([{"event": "api_call", "role": "executor", "usage": None}])
    assert result["total"]["metrics"]["total_tokens"]["observed_sum"] is None
    assert result["total"]["metrics"]["total_tokens"]["missing_calls"] == 1
    assert not result["total"]["complete"]
