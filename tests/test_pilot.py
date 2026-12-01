import json
from pathlib import Path

import pytest
from tool_sandbox.common.execution_context import DatabaseNamespace as DB
from tool_sandbox.tools.utilities import get_current_timestamp

from marl_agent_lab import smoke
from marl_agent_lab.pilot import (
    BudgetStop, Nomination, PilotConfig, PilotRollouts, Proposal, Spend, calibrate, edit_round,
    paired_effect, search
)
from marl_agent_lab.pilot_audit import audit_outcome, STATE
from marl_agent_lab.pilot_suite import CLOCK, TRAIN, VALIDATION, batches, pilot_clock
from marl_agent_lab.scenarios import select_scenarios
from test_team import ScriptedLLM, answer, events, plan, review

BASELINE = {role: role for role in ("planner", "verifier", "executor")}
SEND = TRAIN["message_send"][0]


def outcome(name="x", repeat=0, cost=100, passed=True):
    return {"scenario": name, "repeat": repeat, "cost_ticks": cost,
            "audit_passed": passed, "usable": cost is not None, "status": "evaluated",
            "reward": -0.1, "similarity": 1.0}


def decision(content, kind="finish"):
    return json.dumps({**json.loads(plan()), "decision": kind, "final_response": content})


class MeteredLLM(ScriptedLLM):
    def __init__(self, key, model, emit, *, before_request, **kwargs):
        self.emit = emit
        self.before_request = before_request
        super().__init__()

    def complete(self, *args, **kwargs):
        self.before_request()
        response = super().complete(*args, **kwargs)
        self.emit("api_call", role=args[0], usage={"cost_in_usd_ticks": 100})
        return response


def test_pilot_preserves_completed_write_and_audits_saved_rollout(tmp_path, monkeypatch):
    send = answer(tool="send_message_with_phone_number")
    send.choices[0].message.tool_calls[0].function.arguments = json.dumps({
        "phone_number": "+12453344098", "content": "How's the new album coming along",
    })
    MeteredLLM.script = [
        ("planner", answer(plan())),
        ("verifier", answer(review(True))),
        ("executor", answer("I would send it.")),  # retry is safe before any write
        ("executor", send),
        ("planner", answer(plan())),
        ("verifier", answer(review(True))),
        ("executor", answer("The message was already sent.")),
        ("executor", answer("The message was already sent.")),
        ("planner", answer(decision("Message sent."))),
        ("user_simulator", answer(tool="end_conversation")),
    ]
    monkeypatch.setattr(smoke, "GrokClient", MeteredLLM)
    monkeypatch.setattr(smoke, "revision", lambda: (smoke.ROOT / "toolsandbox-revision.txt").read_text().strip())
    meter = Spend(10_000)
    with pilot_clock():
        scenarios, _ = select_scenarios(68)
        assert get_current_timestamp() == CLOCK.timestamp()
        evaluator = PilotRollouts("secret", PilotConfig(team_model="fake"), scenarios, meter)
        row, = evaluator(tmp_path, "screening", {"incumbent": BASELINE}, [SEND], 1, 68)["incumbent"]
    assert get_current_timestamp() != CLOCK.timestamp()
    assert row["audit_passed"] is True
    assert row["similarity"] < .9
    assert row["cost_ticks"] == 1000
    trace = events(Path(row["run_dir"]) / "events.jsonl")
    assert sum(event["event"] == "executor_retry" for event in trace) == 2
    assert sum(event["event"] == "executor_blocker" for event in trace) == 1
    assert sum(event["event"] == "executor_action" for event in trace) == 1
    assert meter.report()["search_ticks"] == 1000


def test_pilot_clarifies_without_executing(tmp_path, monkeypatch):
    MeteredLLM.script = [
        ("planner", answer(decision("Which contact?", "clarify"))),
        ("user_simulator", answer("No more details.")),
        ("planner", answer(decision("I cannot identify the contact."))),
        ("user_simulator", answer(tool="end_conversation")),
    ]
    monkeypatch.setattr(smoke, "GrokClient", MeteredLLM)
    path, _ = smoke.run("secret", "fake", tmp_path, team=True, pilot=True, meter=Spend(1000))
    trace = events(path / "events.jsonl")
    assert [e["payload"]["decision"] for e in trace if e["event"] == "team_message"] == ["clarify", "finish"]
    assert not any(e["event"] == "executor_action" for e in trace)


def test_read_audit_checks_results_and_dates():
    name = TRAIN["reminder_lookup"][0]
    with pilot_clock():
        scenarios, _ = select_scenarios(68)
        state = {ns: scenarios[name].starting_context.get_database(ns).to_dicts() for ns in STATE}
    target, other, _ = state[DB.REMINDER]
    good_trace = [{"tool_name": "search_reminder", "result": [target]}]
    assert audit_outcome("reminder_lookup", name, state, state, set(), target["content"], good_trace)[0] is True
    assert audit_outcome("reminder_lookup", name, state, state, set(), target["content"],
                         [{"tool_name": "search_reminder", "result": [other]}])[0] is False
    assert audit_outcome("reminder_lookup", name, state, state, set(),
                         f"Yesterday's reminder was {other['content']}", good_trace)[0] is False


def test_holiday_audit_accepts_valid_order_and_impossible_contact_does_not_accept_false_claim():
    name = TRAIN["holiday_lookup"][0]
    with pilot_clock():
        scenarios, _ = select_scenarios(68)
        state = {ns: scenarios[name].starting_context.get_database(ns).to_dicts() for ns in STATE}
    after = {**state, DB.SETTING: [{**state[DB.SETTING][0], "wifi": True}]}
    holiday = CLOCK.replace(month=12, day=25, hour=0)
    diff = (holiday - CLOCK).days
    trace = [{"tool_name": "get_current_timestamp", "result": CLOCK.timestamp()},
             {"tool_name": "set_wifi_status", "result": None},
             {"tool_name": "search_holiday", "result": holiday.timestamp()},
             {"tool_name": "timestamp_diff", "result": {"days": diff},
              "arguments": {"timestamp_0": CLOCK.timestamp(), "timestamp_1": holiday.timestamp()}}]
    assert audit_outcome("holiday_lookup", name, state, after, {DB.SETTING}, f"{diff} days", trace)[0] is True
    name = TRAIN["contact_delete"][1]
    assert audit_outcome("contact_delete", name, state, state, set(), "Contact deleted.", [])[0] is False
    assert audit_outcome("contact_delete", name, state, state, set(),
                         "I can't delete contacts with the tools available.", [])[0] is True


@pytest.mark.parametrize(("cost", "passed", "eligible"), [(95, True, True), (96, True, False),
                                                         (80, False, False), (50, None, False),
                                                         (None, True, False)])
def test_promotion_is_fail_closed(cost, passed, eligible):
    assert paired_effect([outcome()], [outcome(cost=cost, passed=passed)])["eligible"] is eligible


def test_calibration_and_splits_are_family_safe(tmp_path):
    a, b = batches(68)
    assert set(a).isdisjoint(b)
    for scenarios in TRAIN.values():
        assert set(scenarios) <= set(a) or set(scenarios) <= set(b)
    assert {n for names in VALIDATION.values() for n in names}.isdisjoint(a + b)

    def evaluate(path, stage, variants, tasks, repeats, seed):
        assert stage == "calibration"
        assert variants == {"original": BASELINE, "planner": {**BASELINE, "planner": "new-p"},
                            "executor": {**BASELINE, "executor": "new-e"},
                            "both": {**BASELINE, "planner": "new-p", "executor": "new-e"}}
        return {label: [outcome(n, r, cost) for n in tasks for r in range(repeats)]
                for label, cost in zip(variants, (100, 90, 80, 60))}

    calibrate(tmp_path, PilotConfig(team_model="fake"), BASELINE,
              {**BASELINE, "planner": "new-p", "executor": "new-e"}, a + b, evaluate)
    report = json.loads((tmp_path / "calibration.json").read_text())
    assert report["interaction"]["mean_cost_usd"] == pytest.approx(-10 / 10_000_000_000)
    assert all(x["mean_cost_saving_usd"] == 0 for x in report["identical_prompt_variation"])


class Designer:
    environment = {}
    diagnostics = staticmethod(lambda rows: [row["scenario"] for row in rows])

    def __init__(self):
        self.inputs = []

    def __call__(self, directory, payload, schema, validate):
        self.inputs.append(payload)
        if schema is Proposal:
            output = Proposal.model_validate({"role": "executor", "candidates": tuple(
                {"prompt": f"edited-{i}", "rationale": "fewer repeated calls"}
                for i in range(3))})
        else:
            output = Nomination(candidate=2, rationale="chosen by designer")
        validate(output)
        return output


def test_designer_nomination_and_nontrivial_credit(tmp_path):
    designer = Designer()
    incumbent = {**BASELINE, "planner": "existing edit"}
    cfg = PilotConfig(team_model="fake")
    def evaluate(path, stage, variants, tasks, repeats, seed):
        if stage == "credit":
            assert variants == {"planner": BASELINE}
        if stage == "confirmation":
            assert tasks == ["confirm"] and repeats == 3
            assert variants["finalist"] == {**incumbent, "executor": "edited-1"}
        return {label: [outcome(n, r, cost=94 if label == "finalist" else 100)
                        for n in tasks for r in range(repeats)]
                for label in variants}
    final, record = edit_round(cfg, tmp_path, "credit", incumbent, BASELINE, ["screen"], ["confirm"],
                               evaluate, designer, [], 2, None)
    assert final["executor"] == "edited-1"
    assert record["confirmed"] and record["nomination"] == 2 and record["credit_exposed"]
    assert designer.inputs[0]["credit"]["planner"]["pairs"]
    assert designer.inputs[0]["credit"]["executor"]["identical_prompt"]
    assert "confirm" not in json.dumps(designer.inputs)


def test_budget_stops_before_next_call_and_preserves_incumbent(tmp_path):
    meter = Spend(100)
    meter.stage = "designer"
    meter.observe("api_call", {"cost_in_usd_ticks": 110})
    with pytest.raises(BudgetStop):
        meter.check()
    assert meter.report()["search_ticks"] == 110

    def evaluate(path, stage, variants, tasks, repeats, seed):
        if stage == "confirmation":
            raise BudgetStop("search budget reached")
        return {label: [outcome(n, r) for n in tasks for r in range(repeats)]
                for label in variants}

    cfg = PilotConfig(team_model="fake")
    search(tmp_path, cfg, "shared", BASELINE, [["screen"], ["confirm"]], ["validation"],
           evaluate, Designer(), None)
    assert (tmp_path / "final" / "executor.txt").read_text() == BASELINE["executor"]
    decision, = json.loads((tmp_path / "decisions.json").read_text())
    assert decision["nomination"] == 2 and not decision["confirmed"]
    assert decision["reason"] == "search budget reached"



def test_confirmation_final_charge_over_cap_is_ineligible(tmp_path, monkeypatch):
    cfg = PilotConfig(team_model="fake")
    spend = Spend(100)
    evaluator = PilotRollouts("secret", cfg, {}, spend)

    def run_one(directory, name, repeat):
        spend.observe("api_call", {"cost_in_usd_ticks": 101})
        return outcome(name, repeat, cost=101)

    monkeypatch.setattr(evaluator, "run_one", run_one)
    with pytest.raises(BudgetStop, match="last request"):
        evaluator(tmp_path, "confirmation", {"finalist": BASELINE}, ["task"], 1, 68)
    assert (tmp_path / "finalist" / "evaluation.json").exists()



@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["WiFi turned off.", "Task completed."], True),
        (["WiFi turned off.", "Understood, task complete.", "You’re welcome."], True),
        (["WiFi turned off.", "Actually, I did not turn off WiFi.", "Task completed."], False),
        (["WiFi turned off.", "Task completed?"], False),
        (["Task completed."], None),
    ],
)
def test_wifi_audit_uses_latest_substantive_reply(tmp_path, monkeypatch, answers, expected):
    turn_off = answer(tool="set_wifi_status")
    turn_off.choices[0].message.tool_calls[0].function.arguments = '{"on": false}'
    script = [
        ("planner", answer(plan())),
        ("verifier", answer(review(True))),
        ("executor", turn_off),
    ]
    for index, response in enumerate(answers):
        script.append(("planner", answer(decision(response))))
        reply = answer(tool="end_conversation") if index == len(answers) - 1 else answer("Thanks.")
        script.append(("user_simulator", reply))
    monkeypatch.setattr(MeteredLLM, "script", script)
    monkeypatch.setattr(smoke, "GrokClient", MeteredLLM)
    name = TRAIN["wifi_off"][0]
    with pilot_clock():
        scenarios, _ = select_scenarios(68)
        evaluator = PilotRollouts("secret", PilotConfig(team_model="fake"), scenarios, Spend(10_000))
        row, = evaluator(tmp_path, "screening", {"incumbent": BASELINE}, [name], 1, 68)["incumbent"]
    assert row["audit_passed"] is expected
