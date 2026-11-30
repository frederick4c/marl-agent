import json

import pytest
from openai import NOT_GIVEN
from openai.types.chat import ChatCompletion

from marl_agent_lab import smoke
from marl_agent_lab.team import TeamStopped


def answer(content=None, tool=None):
    message = {"role": "assistant", "content": content}
    if tool:
        message["tool_calls"] = [{"id": "call-hyphen-1", "type": "function",
                                  "function": {"name": tool, "arguments": "{}"}}]
    return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 1,
                                          "model": "fake", "choices": [{"index": 0,
                                          "finish_reason": "tool_calls" if tool else "stop", "message": message}]})


def plan(decision="act"):
    return json.dumps({"decision": decision, "goal": "Check cellular service",
                       "constraints": [], "intended_outcome": "Know the service status",
                       "final_response": "Cellular service is on" if decision == "finish" else None})


def review(approved):
    return json.dumps({"approved": approved, "issues": [] if approved else ["Need care"],
                       "suggested_corrections": [] if approved else ["Check status first"]})


class ScriptedLLM:
    script = []
    instances = []

    def __init__(self, *args, **kwargs):
        self.calls = []
        self.script = list(type(self).script)
        self.instances.append(self)

    def complete(self, role, messages, tools, *, response_schema=None):
        self.calls.append((role, messages, tools, response_schema))
        expected, result = self.script.pop(0)
        assert role == expected
        if role in ("planner", "verifier"):
            assert tools is NOT_GIVEN
            assert response_schema is not None
            assert response_schema["additionalProperties"] is False
        return result

    def close(self):
        pass


def setup(monkeypatch, script):
    ScriptedLLM.script = script
    ScriptedLLM.instances = []
    monkeypatch.setattr(smoke, "GrokClient", ScriptedLLM)


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_team_runs_real_scenario_and_passes_observation_to_planner(tmp_path, monkeypatch):
    setup(monkeypatch, [("planner", answer(plan())), ("verifier", answer(review(False))),
                        ("planner", answer(plan())), ("verifier", answer(review(True))),
                        ("executor", answer(tool="get_cellular_service_status")),
                        ("planner", answer(plan("finish"))), ("user_simulator", answer(tool="end_conversation"))])
    run_dir, score = smoke.run("dummy", "fake", tmp_path, team=True)
    assert score == 1
    calls = ScriptedLLM.instances[0].calls
    assert [c[0] for c in calls] == ["planner", "verifier", "planner", "verifier", "executor", "planner", "user_simulator"]
    assert "Check status first" in calls[2][1][1]["content"]
    assert "true" in calls[5][1][1]["content"].lower()
    assert calls[0][1][0] == calls[2][1][0] == calls[5][1][0]
    for index in (0, 2, 5):
        tools = json.loads(calls[index][1][1]["content"])["available_tools"]
        assert [item["name"] for item in tools] == ["get_cellular_service_status"]
        assert set(tools[0]) == {"name", "description", "parameters"}
    assert calls[4][2] is not NOT_GIVEN
    assert not ScriptedLLM.instances[0].script
    trace = events(run_dir / "events.jsonl")
    assert any(e["event"] == "executor_action" for e in trace)
    assert trace[-1]["status"] == "evaluated"


def test_rejection_limit_never_executes(tmp_path, monkeypatch):
    setup(monkeypatch, [(role, answer(plan() if role == "planner" else review(False)))
                        for role in ["planner", "verifier"] * 3])
    with pytest.raises(TeamStopped, match="two revisions"):
        smoke.run("dummy", "fake", tmp_path, team=True)
    trace = events(next(tmp_path.glob("*/events.jsonl")))
    assert [e["reason"] for e in trace if e["event"] == "team_stopped"] == ["revision_limit"]
    assert not any(e["event"] in ("executor_action", "evaluation") for e in trace)


def test_action_limit_stops_before_next_execution(tmp_path, monkeypatch):
    setup(monkeypatch, [("planner", answer(plan())), ("verifier", answer(review(True))),
                        ("executor", answer(tool="get_cellular_service_status")),
                        ("planner", answer(plan()))])
    with pytest.raises(TeamStopped, match="action limit"):
        smoke.run("dummy", "fake", tmp_path, team=True, max_actions=1)
    assert len([c for c in ScriptedLLM.instances[0].calls if c[0] == "executor"]) == 1


def test_invalid_plan_retries_then_stops(tmp_path, monkeypatch):
    setup(monkeypatch, [("planner", answer('{"decision": "act"}')),
                        ("planner", answer('{"decision": "act"}'))])
    with pytest.raises(TeamStopped, match="schema validation"):
        smoke.run("dummy", "fake", tmp_path, team=True)
    trace = events(next(tmp_path.glob("*/events.jsonl")))
    assert len([e for e in trace if e["event"] == "invalid_contract"]) == 2
    assert not any(e["event"] == "executor_action" for e in trace)


def test_parallel_tool_calls_cannot_exceed_remaining_budget(tmp_path, monkeypatch):
    response = answer(tool="get_cellular_service_status")
    other = answer(tool="get_cellular_service_status")
    other.choices[0].message.tool_calls[0].id = "call-other"
    response.choices[0].message.tool_calls.extend(other.choices[0].message.tool_calls)
    setup(monkeypatch, [("planner", answer(plan())), ("verifier", answer(review(True))),
                        ("executor", response)])
    with pytest.raises(TeamStopped, match="exceed the action limit"):
        smoke.run("dummy", "fake", tmp_path, team=True, max_actions=1)
    trace = events(next(tmp_path.glob("*/events.jsonl")))
    assert not any(e["event"] == "executor_action" for e in trace)


def test_invalid_contract_can_be_repaired(tmp_path, monkeypatch):
    setup(monkeypatch, [("planner", answer("not JSON")), ("planner", answer(plan("finish"))),
                        ("user_simulator", answer(tool="end_conversation"))])
    run_dir, score = smoke.run("dummy", "fake", tmp_path, team=True)
    trace = events(run_dir / "events.jsonl")
    assert len([e for e in trace if e["event"] == "invalid_contract"]) == 1
    assert trace[-1]["status"] == "evaluated"
    assert score < 1


def test_planner_is_informed_about_executor_capability(tmp_path, monkeypatch):
    setup(monkeypatch, [("planner", answer(plan("finish"))),
                        ("user_simulator", answer(tool="end_conversation"))])
    smoke.run("dummy", "fake", tmp_path, team=True)
    planner_call = ScriptedLLM.instances[0].calls[0]
    assert "available_tools list" in planner_call[1][0]["content"]
    planner_payload = json.loads(planner_call[1][1]["content"])
    assert planner_payload["available_tools"] == [{"name": "get_cellular_service_status", "description": "Request cellular service status", "parameters": {"type": "object", "properties": {}, "required": []}}]
    assert "end_conversation" not in str(planner_payload["available_tools"])
    assert planner_call[3]["properties"]["decision"]["enum"] == ["act", "finish"]
