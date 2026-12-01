import json

import pytest

from marl_agent_lab import llm, pilot
from marl_agent_lab.experiment_files import snapshot, write_json
from marl_agent_lab.pilot_checkpoints import recover_spend, save_task
from test_pilot import BASELINE, Designer, outcome
from test_team import answer


def trace(directory, events):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_resume_meter_keeps_known_cost_and_failed_attempts(tmp_path):
    trace(tmp_path / "round_001" / "designer_propose", [
        {"event": "api_error"},  # older runs did not record a start event
        {"event": "api_request_start"},  # process stopped during a request
    ])
    trace(tmp_path / "round_001" / "screen" / "candidate_1" / "run", [
        {"event": "api_request_start"},
        {"event": "api_call", "usage": {"cost_in_usd_ticks": 30}},
    ])
    spend = pilot.Spend(40)
    spend.resume(tmp_path)
    spend.stage = "designer"
    spend.check()  # explicit resume permits earlier unknowns
    assert spend.report()["search_ticks"] == 30
    assert spend.report()["stages"]["designer"]["unknown"] == 2
    assert not spend.report()["complete"]
    spend.observe("api_error", None)
    with pytest.raises(pilot.BudgetStop, match="unknown"):
        spend.check()
    capped = pilot.Spend(30)
    capped.resume(tmp_path)
    with pytest.raises(pilot.BudgetStop, match="budget reached"):
        capped.check()


def test_resume_only_runs_missing_or_interrupted_rollouts(tmp_path, monkeypatch):
    root = tmp_path / "pilot"
    directory = root / "round_001" / "confirmation" / "incumbent"
    snapshot(directory, BASELINE)
    log = directory / "tasks.jsonl"
    save_task(log, {**outcome("a"), "run_dir": str(directory / "old_a")})
    save_task(log, {**outcome("b"), "run_dir": str(directory / "partial_b"), "error_type": "BudgetStop"})
    completed = []
    evaluate = pilot.PilotRollouts("secret", pilot.PilotConfig(team_model="fake"), {}, pilot.Spend(1000),
                                  resume_directory=root)

    def run_one(path, task, repeat):
        completed.append(task)
        row = {**outcome(task, repeat), "run_dir": str(path / f"new_{task}")}
        save_task(path / "tasks.jsonl", row)
        return row

    monkeypatch.setattr(evaluate, "run_one", run_one)
    args = (directory.parent, "confirmation", {"incumbent": BASELINE}, ["a", "b", "c"], 1, 68)
    rows = evaluate(*args)["incumbent"]
    assert completed == ["b", "c"]
    assert [row["scenario"] for row in rows] == ["a", "b", "c"]
    assert rows[0]["run_dir"] == str(directory / "old_a")
    assert evaluate(*args) == {"incumbent": rows}
    assert completed == ["b", "c"]
    assert len(log.read_text().splitlines()) == 4  # keep the partial attempt


def test_designer_restarts_timeout_then_reuses_saved_reply(tmp_path, monkeypatch):
    directory = tmp_path / "round_001" / "designer_propose"
    trace(directory, [{"event": "api_error", "error_type": "APITimeoutError"}])
    payload = {"stage": "nominate"}
    write_json(directory / "input.json", payload)
    calls = []

    class FakeDesignerClient:
        def __init__(self, key, model, emit, *, read_timeout, attempts, before_request, **kwargs):
            assert read_timeout == 300
            assert attempts == 1
            self.emit, self.check = emit, before_request

        def complete(self, *args, **kwargs):
            self.check()
            calls.append(args[0])
            self.emit("api_call", usage={"cost_in_usd_ticks": 20})
            return answer('{"candidate": null, "rationale": "keep the baseline"}')

        def close(self):
            pass

    monkeypatch.setattr(pilot, "GrokClient", FakeDesignerClient)
    spend = pilot.Spend(1000)
    spend.resume(tmp_path)
    designer = pilot.PilotDesigner("secret", pilot.PilotConfig(team_model="fake"), {}, spend)
    assert designer(directory, payload, pilot.Nomination, lambda _: None).candidate is None
    assert designer(directory, payload, pilot.Nomination, lambda _: None).candidate is None
    assert calls == ["designer"]
    assert len(list(directory.glob("attempt_*"))) == 1
    assert '"APITimeoutError"' in (directory / "events.jsonl").read_text()
    recorded = pilot.Spend(1000)
    recover_spend(tmp_path, recorded)
    assert recorded.report()["total_ticks"] == 20
    assert not recorded.report()["complete"]


def test_resume_reads_accepted_round_and_preserves_original_reference(tmp_path):
    cfg = pilot.PilotConfig(team_model="fake", rounds=2)
    first = tmp_path / "round_001"
    accepted = {**BASELINE, "planner": "saved edit"}
    snapshot(first / "accepted", accepted)
    snapshot(tmp_path / "final", BASELINE)
    write_json(first / "decision.json", {"round": 1, "confirmed": True, "reason": "confirmed"})
    stages = []

    def evaluate(path, stage, variants, tasks, repeats, seed):
        stages.append(path)
        cost = {"incumbent": 100, "finalist": 90}
        if path.name == "screen_incumbent":
            assert variants["incumbent"] == accepted
        return {label: [outcome(name, r, cost=cost.get(label, 100)) for name in tasks for r in range(repeats)]
                for label in variants}

    pilot.search(tmp_path, cfg, "shared", BASELINE, [["a"], ["b"]], ["validate"],
                 evaluate, Designer(), None, resume=True)
    assert not any(first in path.parents for path in stages)
    assert pilot.read_prompts(tmp_path / "final") == {**accepted, "executor": "edited-1"}
    assert len(list(tmp_path.glob("final_previous_*"))) == 1


def test_client_read_timeout_keeps_other_timeouts_and_disables_sdk_retry(monkeypatch):
    seen = []

    def openai(*, http_client, max_retries, **kwargs):
        seen.append((http_client.timeout, max_retries))
        return http_client

    monkeypatch.setattr(llm, "OpenAI", openai)
    client = llm.GrokClient("secret", "fake", lambda *a, **k: None)
    designer = llm.GrokClient("secret", "fake", lambda *a, **k: None, read_timeout=300)
    try:
        assert [(timeout.read, timeout.connect, retries) for timeout, retries in seen] == [
            (60, 60, 0), (300, 60, 0),
        ]
    finally:
        client.close()
        designer.close()
