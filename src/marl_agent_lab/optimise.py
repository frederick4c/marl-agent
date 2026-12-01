"""Explicit coordinate search over prompt sets with optional counterfactual credit."""
import argparse
import copy
import hashlib
import json
import os
import random
import statistics
import uuid
from pathlib import Path
from typing import Literal, Optional, Tuple

from dotenv import load_dotenv
from openai import NOT_GIVEN
from pydantic import Field, ValidationError

from .llm import GrokClient
from .designer_context import environment_context, training_diagnostics
from .reward import task_reward
from .schemas import Contract
from .scenarios import select_scenarios
from .smoke import ROOT, run, revision, IncompleteRunError
from .splits import load_splits
from .team import TeamStopped, PROMPT_DIRECTORY
from .tracing import JsonlTrace, summarise_usage

ROLES = ("planner", "verifier", "executor")


class OptimisationConfig(Contract):
    designer_model: str = Field(min_length=1)
    designer_reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "low"
    team_model: Optional[str] = None
    mode: Literal["counterfactual", "shared"] = "counterfactual"
    seed: int = 68
    train_count: int = Field(default=10, ge=1)
    repeats: int = Field(default=1, ge=1)
    rounds: int = Field(default=5, ge=1)
    candidates: int = Field(default=3, ge=1)
    validate_every: int = Field(default=3, ge=1)
    max_actions: int = Field(default=8, ge=1)
    attempts: int = Field(default=1, ge=1)
    pass_threshold: float = Field(default=0.9, ge=0, le=1, allow_inf_nan=False)
    failure_penalty_usd: float = Field(default=0.05, ge=0, allow_inf_nan=False)


class Candidate(Contract):
    rationale: str = Field(min_length=1, max_length=1000)
    prompt: str = Field(min_length=1, max_length=20000)


class Proposals(Contract):
    candidates: Tuple[Candidate, ...]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def snapshot(directory, prompts):
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for role in ROLES:
        (directory / f"{role}.txt").write_text(prompts[role], encoding="utf-8")
        hashes[role] = hashlib.sha256(prompts[role].encode()).hexdigest()
    write_json(directory / "hashes.json", hashes)
    return hashes


def aggregate(rows):
    usable = bool(rows) and all(row["usable"] for row in rows)
    return {"usable": usable, "mean_reward": statistics.mean(r["reward"] for r in rows) if usable else None,
            "pass_rate": statistics.mean(r["passed"] for r in rows) if rows else None,
            "mean_similarity": statistics.mean(r["similarity"] if r["status"] == "evaluated" else 0
                                               for r in rows) if rows else None,
            "rows": rows}


def counterfactual_credit(current, reference):
    a, b = current["rows"], reference["rows"]
    if [(r["scenario"], r["repeat"]) for r in a] != [(r["scenario"], r["repeat"]) for r in b]:
        raise ValueError("counterfactual task/repeat pairs do not match")
    if not current["usable"] or not reference["usable"]:
        raise ValueError("counterfactual cost is incomplete")
    differences = [x["reward"] - y["reward"] for x, y in zip(a, b)]
    return {"mean": statistics.mean(differences), "differences": differences}


class RolloutEvaluator:
    def __init__(self, key, config, scenarios):
        self.key, self.config, self.scenarios = key, config, scenarios

    def __call__(self, directory, prompts, tasks):
        cfg = self.config
        snapshot(directory, prompts)
        rows = []
        for name in tasks:
            for repeat in range(cfg.repeats):
                run_id = uuid.uuid4().hex
                run_dir = directory / run_id
                status, similarity, error = "evaluated", None, None
                try:
                    _, similarity = run(self.key, cfg.team_model, directory, team=True,
                                        scenario_name=name, scenario_instance=copy.deepcopy(self.scenarios[name]),
                                        max_actions=cfg.max_actions, attempts=cfg.attempts,
                                        run_id=run_id, prompt_directory=directory)
                except (TeamStopped, IncompleteRunError) as exc:
                    status = "incomplete" if isinstance(exc, IncompleteRunError) else "failed"
                    error = type(exc).__name__
                # Transport/setup failures abort the experiment rather than silently
                # selecting a prompt with unknown billing or broken infrastructure.
                usage = json.loads((run_dir / "usage.json").read_text())
                row = {"scenario": name, "repeat": repeat, "status": status, "similarity": similarity,
                       "error_type": error, "run_dir": str(run_dir),
                       **task_reward(status, similarity, usage, pass_threshold=cfg.pass_threshold,
                                     failure_penalty_usd=cfg.failure_penalty_usd)}
                rows.append(row)
                with (directory / "tasks.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
        result = aggregate(rows)
        write_json(directory / "evaluation.json", result)
        return result


class PromptDesigner:
    def __init__(self, key, config, training_scenarios):
        self.key, self.config = key, config
        self.training_scenarios = dict(training_scenarios)
        self.environment = environment_context(config, self.training_scenarios)

    def __call__(self, directory, role, prompts, current, credit):
        diagnostics = training_diagnostics(current["rows"], self.training_scenarios)
        directory.mkdir(parents=True)
        payload = {"role": role, "prompts": prompts, "environment": self.environment,
                   "training": diagnostics, "credit": credit,
                   "training_summary": {key: current[key] for key in
                                        ("usable", "mean_reward", "pass_rate", "mean_similarity")},
                   "reward": {"formula": "-cost_usd - failure_penalty_usd * failed",
                              "cost_scope": "all rollout calls, including user simulator; designer calls are overhead",
                              "pass_threshold_strictly_greater_than": self.config.pass_threshold,
                              "failure_penalty_usd": self.config.failure_penalty_usd},
                   "candidate_count": self.config.candidates}
        instruction = (ROOT / "prompts" / "designer.txt").read_text(encoding="utf-8")
        write_json(directory / "input.json", payload)
        (directory / "instruction.txt").write_text(instruction, encoding="utf-8")
        trace = JsonlTrace(directory / "events.jsonl", self.key)
        client = GrokClient(self.key, self.config.designer_model, trace.emit,
                            reasoning_effort=self.config.designer_reasoning_effort,
                            attempts=self.config.attempts)
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(payload)}]
        try:
            for attempt in range(2):
                response = client.complete("designer", messages, NOT_GIVEN,
                                           response_schema=Proposals.model_json_schema())
                content = response.choices[0].message.content or ""
                try:
                    proposals = Proposals.model_validate_json(content)
                    if len(proposals.candidates) != self.config.candidates or any(
                            not c.prompt.strip() for c in proposals.candidates):
                        raise ValueError("return exactly the requested number of nonempty prompts")
                    write_json(directory / "proposals.json", proposals.model_dump(mode="json"))
                    return proposals.candidates
                except (ValueError, ValidationError):
                    if attempt:
                        raise
                    messages += [{"role": "assistant", "content": content},
                                 {"role": "user", "content": "Return valid JSON with exactly the requested candidate count and nonempty prompts."}]
        finally:
            trace.write_usage_summary()
            client.close()


def optimise(config, directory, initial, train, validation, evaluate, design):
    """Search driver. Inject evaluators/designers for offline experiments and tests."""
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", config.model_dump(mode="json"))
    write_json(directory / "tasks.json", {"train": train, "validation": validation})
    reference = dict(initial)
    snapshot(directory / "reference", reference)
    accepted = dict(initial)
    accepted_count = 0
    decisions = []
    status = {"status": "running"}
    write_json(directory / "status.json", status)
    try:
        evaluate(directory / "validation_initial", accepted, validation)
        for step in range(config.rounds):
            round_dir = directory / f"round_{step + 1:03}"
            round_dir.mkdir()
            print(f"Round {step + 1}/{config.rounds}: evaluating current team", flush=True)
            current = evaluate(round_dir / "current", accepted, train)
            if not current["usable"]:
                raise ValueError("current-team cost is incomplete; cannot select candidates")
            credits = {}
            if config.mode == "counterfactual":
                for role in ROLES:
                    replaced = {**accepted, role: reference[role]}
                    cf = evaluate(round_dir / f"reference_{role}", replaced, train)
                    credits[role] = counterfactual_credit(current, cf)
                role = min(ROLES, key=lambda r: credits[r]["mean"])
            else:
                role = ROLES[step % len(ROLES)]
            write_json(round_dir / "credit.json", credits)
            print(f"Round {step + 1}: proposing changes to {role}", flush=True)
            candidates = design(round_dir / "designer", role, accepted, current, credits)
            best_reward, best_prompts, best_index = current["mean_reward"], accepted, None
            results = []
            for index, candidate in enumerate(candidates):
                prompts = {**accepted, role: candidate.prompt}
                result = evaluate(round_dir / f"candidate_{index + 1:03}", prompts, train)
                results.append({"index": index + 1, "rationale": candidate.rationale,
                                "usable": result["usable"], "mean_reward": result["mean_reward"]})
                if result["usable"] and result["mean_reward"] > best_reward:
                    best_reward, best_prompts, best_index = result["mean_reward"], prompts, index + 1
            accepted = dict(best_prompts)
            if best_index is not None:
                accepted_count += 1
            decision = {"round": step + 1, "role": role, "credits": credits, "candidates": results,
                        "accepted_candidate": best_index, "accepted_changes": accepted_count,
                        "previous_reward": current["mean_reward"], "selected_reward": best_reward}
            write_json(round_dir / "decision.json", decision)
            decisions.append(decision)
            snapshot(round_dir / "accepted", accepted)
            print(f"Round {step + 1}: accepted candidate {best_index}; reward {best_reward:.6f}", flush=True)
            if best_index is not None and accepted_count % config.validate_every == 0:
                evaluate(round_dir / "validation", accepted, validation)
        evaluate(directory / "validation_final", accepted, validation)
        status = {"status": "complete"}
    except BaseException as exc:
        status = {"status": "stopped", "error_type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json(directory / "status.json", status)
        snapshot(directory / "final", accepted)
        write_json(directory / "decisions.json", decisions)
    return accepted


def expenditure(directory):
    groups = {"training": [], "validation": [], "designer": []}
    for path in directory.rglob("events.jsonl"):
        group = "designer" if path.parent.name == "designer" else (
            "validation" if any(part.startswith("validation") for part in path.relative_to(directory).parts) else "training")
        groups[group].extend(json.loads(line) for line in path.read_text().splitlines())
    summaries = {name: summarise_usage(events) for name, events in groups.items()}
    summaries["all"] = summarise_usage([event for events in groups.values() for event in events])
    for summary in summaries.values():
        cost = summary["total"]["metrics"]["cost_in_usd_ticks"]
        ticks = cost["observed_sum"]
        summary["observed_cost_usd"] = ticks / 10_000_000_000 if ticks is not None else None
        summary["cost_complete"] = cost["missing_calls"] == 0 and summary["total"]["failed_attempts"] == 0
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "optimisation.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    config = OptimisationConfig.model_validate_json(args.config.read_text())
    if config.designer_model == "SET_DESIGNER_MODEL":
        parser.error("set designer_model to the desired Grok model in the configuration")
    model = config.team_model or os.getenv("XAI_MODEL")
    key = os.getenv("XAI_API_KEY")
    if not key or not model:
        parser.error("set XAI_API_KEY and a team model in XAI_MODEL or configuration")
    config = config.model_copy(update={"team_model": model})
    scenarios, candidates = select_scenarios(config.seed)
    splits = load_splits(ROOT / "data", candidates)
    if config.train_count > len(splits["train"]):
        parser.error("train_count exceeds the stored training split")
    train = random.Random(config.seed).sample(sorted(splits["train"]), config.train_count)
    directory = args.output / ("optimisation_" + uuid.uuid4().hex)
    initial = {role: (PROMPT_DIRECTORY / f"{role}.txt").read_text() for role in ROLES}
    print(f"Experiment: {directory}", flush=True)
    try:
        optimise(config, directory, initial, train, splits["validation"],
                 RolloutEvaluator(key, config, scenarios), PromptDesigner(key, config, {name: scenarios[name] for name in train}))
    finally:
        if directory.exists():
            write_json(directory / "expenditure.json", expenditure(directory))
            write_json(directory / "benchmark.json", {"toolsandbox_commit": revision()})
