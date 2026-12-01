import json
from pathlib import Path

import pytest

from scripts.legacy.optimise_prompts import (Candidate, OptimisationConfig, ROLES, aggregate,
                                     counterfactual_credit, optimise, RolloutEvaluator)
from marl_agent_lab.reward import task_reward
from scripts.legacy import optimise_prompts as module
from marl_agent_lab.team import TeamStopped


def usage(ticks=100_000_000, errors=0, missing=0):
    return {"total": {"failed_attempts": errors, "metrics": {
        "cost_in_usd_ticks": {"observed_sum": ticks, "missing_calls": missing}}}}


@pytest.mark.parametrize("status,score,passed", [("evaluated", .9, False), ("evaluated", .9001, True),
    ("failed", 1., False), ("incomplete", 1., False)])
def test_reward_boundary_and_failure_cost(status, score, passed):
    value = task_reward(status, score, usage(), failure_penalty_usd=.03)
    assert value["passed"] == passed
    assert value["cost_usd"] == .01
    assert value["reward"] == (-.01 if passed else -.04)


@pytest.mark.parametrize("u", [usage(None), usage(errors=1), usage(missing=1)])
def test_unknown_cost_is_not_selectable(u):
    assert task_reward("evaluated", 1., u)["reward"] is None


def evaluation(tasks, reward):
    return aggregate([{"scenario": t, "repeat": 0, "status": "evaluated", "similarity": 1.,
                       "passed": True, "usable": True, "reward": reward} for t in tasks])


def test_credit_is_paired():
    assert counterfactual_credit(evaluation(["a"], -.01), evaluation(["a"], -.03))["mean"] == pytest.approx(.02)
    with pytest.raises(ValueError, match="pairs"):
        counterfactual_credit(evaluation(["a"], 0), evaluation(["b"], 0))


@pytest.mark.parametrize("mode", ["shared", "counterfactual"])
def test_offline_search_substitution_acceptance_and_validation(tmp_path, mode):
    initial = {r: r for r in ROLES}
    calls = []
    def evaluate(path, prompts, tasks):
        calls.append((path.name, dict(prompts), list(tasks)))
        # No acceptance in round two; candidate two is cheaper in all other rounds.
        reward = -.02
        if path.name == "candidate_002" and path.parent.name != "round_002":
            reward = -.01
        return evaluation(tasks, reward)
    def designer(path, role, prompts, current, credits):
        assert all(r["scenario"] == "training" for r in current["rows"])
        assert bool(credits) == (mode == "counterfactual")
        return [Candidate(prompt="candidate1", rationale="one"), Candidate(prompt="candidate2", rationale="two")]
    cfg = OptimisationConfig(designer_model="fake", mode=mode, rounds=4, candidates=2, validate_every=3)
    directory = tmp_path / mode
    final = optimise(cfg, directory, initial, ["training"], ["validation"], evaluate, designer)
    decisions = json.loads((directory / "decisions.json").read_text())
    assert [d["accepted_candidate"] for d in decisions] == [2, None, 2, 2]
    assert sum(name == "validation" for name, _, _ in calls) == 1
    assert calls[0][0] == "validation_initial" and calls[-1][0] == "validation_final"
    assert (directory / "final" / "hashes.json").exists()
    assert {r: (directory / "reference" / f"{r}.txt").read_text() for r in ROLES} == initial
    for i, (name, prompts, tasks) in enumerate(calls):
        if name.startswith("reference_"):
            role = name.removeprefix("reference_")
            current_prompts = next(p for n, p, _ in reversed(calls[:i]) if n == "current")
            assert prompts == {**current_prompts, role: initial[role]}
    assert any(n.startswith("reference_") for n, _, _ in calls) == (mode == "counterfactual")


def test_rollout_failures_still_have_reward_and_fresh_instances(tmp_path, monkeypatch):
    scenario = {"state": []}
    instances = []
    def fake_run(key, model, output, **kwargs):
        inst = kwargs["scenario_instance"]
        assert inst["state"] == []
        inst["state"].append(1)
        instances.append(inst)
        path = output / kwargs["run_id"]
        path.mkdir()
        (path / "usage.json").write_text(json.dumps(usage()))
        raise TeamStopped("executor_no_tool_call")
    monkeypatch.setattr(module, "run", fake_run)
    cfg = OptimisationConfig(designer_model="fake", repeats=2)
    result = RolloutEvaluator("dummy", cfg, {"a": scenario})(tmp_path / "eval", {r: r for r in ROLES}, ["a"])
    assert result["usable"] and result["mean_reward"] == -.06
    assert result["pass_rate"] == 0
    assert scenario["state"] == [] and instances[0] is not instances[1]


def test_experiment_expenditure_includes_designer_and_validation(tmp_path):
    events = [("round_001/current/run", 10), ("round_001/designer", 20), ("validation_final/run", 30)]
    for folder, ticks in events:
        directory = tmp_path / folder
        directory.mkdir(parents=True)
        event = {"event": "api_call", "role": "planner", "usage": {"cost_in_usd_ticks": ticks}}
        (directory / "events.jsonl").write_text(json.dumps(event) + "\n")
    result = module.expenditure(tmp_path)
    assert result["all"]["observed_cost_usd"] == 60 / 10_000_000_000
    assert result["designer"]["observed_cost_usd"] == 20 / 10_000_000_000
    assert result["all"]["cost_complete"]


def test_incomplete_candidate_cannot_win(tmp_path):
    def evaluate(path, prompts, tasks):
        result = evaluation(tasks, -.01)
        if path.name.startswith("candidate"):
            result["usable"] = False
            result["mean_reward"] = None
        return result
    cfg = OptimisationConfig(designer_model="fake", mode="shared", rounds=1, candidates=1)
    initial = {r: r for r in ROLES}
    final = optimise(cfg, tmp_path / "search", initial, ["train"], ["validation"], evaluate,
                     lambda *args: [Candidate(prompt="new", rationale="cheaper")])
    assert final == initial


def test_config_defaults_designer_to_grok47_low():
    cfg = OptimisationConfig(designer_model="grok-4.7")
    assert cfg.designer_reasoning_effort == "low"
