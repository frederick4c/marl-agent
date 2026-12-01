import json
from types import SimpleNamespace

import pytest
from openai import NOT_GIVEN
from tool_sandbox.common.execution_context import get_current_context
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.scenarios.single_tool_call_scenarios import named_single_tool_call_scenarios

from marl_agent_lab.designer_context import environment_context, training_diagnostics
from scripts.legacy.optimise_prompts import OptimisationConfig, PromptDesigner, aggregate
from scripts.legacy import optimise_prompts as module


def training_trace(tmp_path):
    events = [
        {"event": "run_start", "scenario": "get_cellular"},
        {"event": "message", "sender": "USER", "recipient": "AGENT", "content": "Check cellular service", "visible_to": ["AGENT", "USER"]},
        {"event": "message", "sender": "EXECUTION_ENVIRONMENT", "recipient": "AGENT", "content": "True"},
        {"event": "message", "sender": "SYSTEM", "recipient": "USER", "content": "PRIVATE_SIMULATOR"},
        {"event": "message", "sender": "USER", "recipient": "AGENT", "content": "PRIVATE_EXAMPLE", "visible_to": ["USER"]},
        {"event": "evaluation", "reference_answer": "HIDDEN_EVALUATOR"},
        {"event": "api_call", "response": "PRIVATE_RAW_RESPONSE"},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (tmp_path / "usage.json").write_text(json.dumps({"by_role": {"planner": {"successful_calls": 1}}}))
    return {"scenario": "get_cellular", "repeat": 0, "status": "evaluated", "similarity": 1.,
            "passed": True, "reward": -.01, "usable": True, "run_dir": str(tmp_path)}


def test_full_training_tool_context_and_context_restoration():
    scenario = named_single_tool_call_scenarios(ToolBackend.DEFAULT)["get_cellular"]
    before = get_current_context()
    context = environment_context(OptimisationConfig(designer_model="fake"), {"get_cellular": scenario})
    assert get_current_context() is before
    assert list(context["training_scenarios"]) == ["get_cellular"]
    tool = next(t for t in context["tools"] if t["name"] == "get_cellular_service_status")
    assert tool["description"] and tool["parameters"]["type"] == "object"
    assert "end_conversation" not in [t["name"] for t in context["tools"]]
    assert "Plan" in context["schemas"] and "VerifierInput" in context["schemas"]
    assert context["limits"]["planner_verifier_revisions"] == 2


def test_diagnostics_only_expose_training_agent_visible_context(tmp_path):
    row = training_trace(tmp_path)
    result = training_diagnostics([row], {"get_cellular"})
    serialised = json.dumps(result)
    assert "Check cellular service" in serialised and "True" in serialised
    for secret in ("PRIVATE_SIMULATOR", "PRIVATE_EXAMPLE", "HIDDEN_EVALUATOR", "PRIVATE_RAW_RESPONSE"):
        assert secret not in serialised
    assert result[0]["usage"]["by_role"]["planner"]["successful_calls"] == 1
    with pytest.raises(ValueError, match="training scenarios"):
        training_diagnostics([{**row, "scenario": "validation_question"}], {"get_cellular"})
    with pytest.raises(ValueError, match="trace scenario"):
        training_diagnostics([{**row, "scenario": "other_training"}], {"other_training"})


def test_designer_request_contains_saved_environment_and_training_only(tmp_path, monkeypatch):
    trace_dir = tmp_path / "rollout"
    trace_dir.mkdir()
    row = training_trace(trace_dir)
    captured = []
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass
        def complete(self, role, messages, tools, **kwargs):
            captured.append(messages)
            assert tools is NOT_GIVEN and kwargs["response_schema"]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "candidates": [{"prompt": "A general strategy", "rationale": "Reduce redundant calls"}]})))])
        def close(self):
            pass
    monkeypatch.setattr(module, "GrokClient", FakeClient)
    scenario = named_single_tool_call_scenarios(ToolBackend.DEFAULT)["get_cellular"]
    designer = PromptDesigner("dummy", OptimisationConfig(designer_model="fake", candidates=1), {"get_cellular": scenario})
    directory = tmp_path / "designer"
    designer(directory, "planner", {"planner": "plan", "verifier": "review", "executor": "act"}, aggregate([row]), {})
    payload = json.loads(captured[0][1]["content"])
    assert payload == json.loads((directory / "input.json").read_text())
    assert payload["environment"]["tools"] and payload["environment"]["schemas"]
    assert "validation" not in payload and "test" not in payload
    assert list(payload["environment"]["training_scenarios"]) == ["get_cellular"]
    assert (directory / "instruction.txt").read_text() == captured[0][0]["content"]
