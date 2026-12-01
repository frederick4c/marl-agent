import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError
from openai.types.chat import ChatCompletion
from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.scenarios.single_tool_call_scenarios import named_single_tool_call_scenarios

from marl_agent_lab.llm import GrokClient
from marl_agent_lab import smoke
from marl_agent_lab.tracing import JsonlTrace


def completion(content=None, name=None, arguments="{}", call_id="call_1"):
    message = {"role": "assistant", "content": content}
    if name:
        message["tool_calls"] = [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]
    return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 1,
                                          "model": "fake", "choices": [{"index": 0, "finish_reason": "tool_calls" if name else "stop", "message": message}],
                                          "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})


def test_client_retry_and_parameters():
    events, calls = [], []
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise APIConnectionError(request=httpx.Request("POST", "https://example.test"))
        return completion("ok")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm = GrokClient("secret", "model", lambda event, **kw: events.append((event, kw)),
                     temperature=0.2, client=client, sleep=lambda _: None)
    assert llm.complete("agent", [], []) .choices[0].message.content == "ok"
    assert calls[0]["model"] == "model" and calls[0]["temperature"] == 0.2
    assert [e[0] for e in events] == ["api_error", "api_call"]
    assert events[0][1]["retrying"] is True
    assert events[1][1]["usage"]["total_tokens"] == 7


def test_retry_limit():
    events = []
    def fail(**kwargs):
        raise APIConnectionError(request=httpx.Request("POST", "https://example.test"))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
    llm = GrokClient("secret", "model", lambda event, **kw: events.append(kw), attempts=2, client=client, sleep=lambda _: None)
    with pytest.raises(APIConnectionError):
        llm.complete("agent", [], [])
    assert [e["retrying"] for e in events] == [True, False]


def test_trace_redacts_secret(tmp_path):
    trace = JsonlTrace(tmp_path / "events.jsonl", "secret-value")
    trace.emit("test", message="contains secret-value", nested=[{"key": "secret-value"}])
    result = json.loads(trace.path.read_text())
    assert result["message"] == "contains [REDACTED]"
    assert result["nested"][0]["key"] == "[REDACTED]"


def test_offline_real_scenario_and_evaluation(tmp_path, monkeypatch):
    class FakeGrok:
        def __init__(self, *args, **kwargs):
            self.calls = 0
        def complete(self, role, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return completion(name="get_cellular_service_status", call_id="call-72bf-1")
            if self.calls == 2:
                calls = [m for m in messages if m.get("tool_calls")]
                results = [m for m in messages if m.get("role") == "tool"]
                assert calls[-1]["tool_calls"][0]["id"] == "call-72bf-1"
                assert results[-1]["tool_call_id"] == "call-72bf-1"
                assert "True" in results[-1]["content"]
                return completion(content="Cellular service is on")
            return completion(name="end_conversation", call_id="call-d083-0")
        def close(self):
            pass
    monkeypatch.setattr(smoke, "GrokClient", FakeGrok)
    run_dir, similarity = smoke.run("dummy", "fake-model", tmp_path)
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert similarity == 1
    assert next(e for e in events if e["event"] == "evaluation")["similarity"] == similarity
    assert any("get_cellular_service_status" in str(e.get("tool_trace")) for e in events if e["event"] == "message")
    assert events[-1]["status"] == "evaluated"


def test_scenario_initial_state_is_preserved(tmp_path, monkeypatch):
    scenario = named_single_tool_call_scenarios(ToolBackend.DEFAULT)["get_cellular"]
    before = scenario.starting_context.get_database(DatabaseNamespace.SANDBOX, get_all_history_snapshots=True).height
    from tool_sandbox.roles.execution_environment import ExecutionEnvironment
    from marl_agent_lab.toolsandbox_adapter import GrokAgent, GrokUser
    class Fake:
        calls = 0
        def complete(self, role, messages, tools):
            self.calls += 1
            return [completion(name="get_cellular_service_status"), completion(content="Cellular service is on"), completion(name="end_conversation", call_id="call_2")][self.calls - 1]
    fake = Fake()
    scenario.play_and_evaluate({RoleType.AGENT: GrokAgent(fake), RoleType.USER: GrokUser(fake), RoleType.EXECUTION_ENVIRONMENT: ExecutionEnvironment()}, tmp_path, "get_cellular")
    assert scenario.starting_context.get_database(DatabaseNamespace.SANDBOX, get_all_history_snapshots=True).height == before


def test_invalid_tool_call_is_reported_as_failure(tmp_path, monkeypatch):
    class FakeGrok:
        def __init__(self, *args, **kwargs):
            pass
        def complete(self, role, messages, tools):
            return completion(name="not_an_allowed_tool")
        def close(self):
            pass
    monkeypatch.setattr(smoke, "GrokClient", FakeGrok)
    with pytest.raises(KeyError):
        smoke.run("dummy", "fake-model", tmp_path)
    trace = next(tmp_path.glob("*/events.jsonl"))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert events[-1]["status"] == "failed"
    assert not any(e["event"] == "evaluation" for e in events)


def test_multiple_tool_ids_round_trip_without_collisions():
    from marl_agent_lab.toolsandbox_adapter import GrokAgent

    class Fake:
        def __init__(self):
            self.calls = 0
        def complete(self, role, messages, tools):
            self.calls += 1
            if self.calls == 1:
                response = completion(name="first", call_id="call-a-b")
                second = completion(name="second", call_id="call-a_b")
                response.choices[0].message.tool_calls.extend(second.choices[0].message.tool_calls)
                return response
            assert [call["id"] for call in messages[0]["tool_calls"]] == ["call-a-b", "call-a_b"]
            assert [message["tool_call_id"] for message in messages[1:]] == ["call-a-b", "call-a_b"]
            return completion(content="done")

    agent = GrokAgent(Fake())
    response = agent.model_inference([], [])
    ids = [call.id for call in response.choices[0].message.tool_calls]
    assert len(set(ids)) == 2 and all(call_id.isidentifier() for call_id in ids)
    messages = [{"role": "assistant", "tool_calls": [{"id": call_id} for call_id in ids]},
                *[{"role": "tool", "tool_call_id": call_id} for call_id in ids]]
    agent.model_inference(messages, [])
    assert messages[0]["tool_calls"][0]["id"] == ids[0]


def test_structured_schema_reaches_xai_request():
    from openai import NOT_GIVEN, OpenAI
    from marl_agent_lab.schemas import Plan

    requests = []
    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=completion(content="{}").model_dump(), request=request)

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    client = OpenAI(api_key="dummy", base_url="https://api.x.ai/v1", http_client=http_client, max_retries=0)
    llm = GrokClient("dummy", "fake", lambda *args, **kwargs: None, client=client, cache_key="run-123")
    llm.complete("planner", [{"role": "user", "content": "test"}], NOT_GIVEN,
                 response_schema=Plan.model_json_schema())
    output_format = requests[0]["response_format"]
    assert output_format["type"] == "json_schema"
    assert output_format["json_schema"]["strict"] is True
    assert output_format["json_schema"]["schema"] == Plan.model_json_schema()
    llm.complete("planner", [{"role": "user", "content": "next"}], NOT_GIVEN,
                 response_schema=Plan.model_json_schema())
    llm.complete("executor", [{"role": "user", "content": "test"}], NOT_GIVEN)
    assert [request["prompt_cache_key"] for request in requests] == ["run-123:planner", "run-123:planner", "run-123:executor"]
    assert "response_format" not in requests[2]
    llm.close()


def test_reasoning_effort_is_passed_through_api_extra_body():
    requests = []
    def create(**kwargs):
        requests.append(kwargs)
        return completion("ok")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None)
    llm = GrokClient("secret", "grok-4.7", lambda *args, **kwargs: None,
                     reasoning_effort="low", client=client)
    llm.complete("designer", [], [])
    assert requests[0]["extra_body"]["reasoning_effort"] == "low"
