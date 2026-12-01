"""Calibrate and run the audited cooperative prompt search."""
import argparse
import json
import os
import random
import statistics
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, Optional, Tuple
from uuid import uuid4

from dotenv import load_dotenv
from openai import APIError, NOT_GIVEN
from pydantic import Field
from tool_sandbox.common.execution_context import ExecutionContext

from .designer_context import environment_context, training_diagnostics
from .llm import GrokClient
from .experiment_files import ROLES, snapshot, write_json
from .pilot_audit import audit
from .pilot_suite import CLOCK, TRAIN, VALIDATION, batches, pilot_clock
from .reward import TICKS_PER_USD, task_reward
from .scenarios import select_scenarios
from .schemas import Candidate, Contract, PilotPlan
from .smoke import IncompleteRunError, ROOT, revision, run
from .team import PROMPT_DIRECTORY, TOOL_RULES, TeamStopped
from .tracing import JsonlTrace

PROTOCOL = "audited-prompt-pilot-v1"


class PilotConfig(Contract):
    team_model: str
    designer_model: str = "grok-4.7"
    designer_reasoning_effort: Literal["low"] = "low"
    seed: int = 68
    rounds: int = Field(default=3, ge=1, le=3)
    max_actions: Literal[8] = 8
    attempts: Literal[1] = 1


class Proposal(Contract):
    role: Literal["planner", "verifier", "executor"]
    candidates: Tuple[Candidate, ...] = Field(min_length=3, max_length=3)


class Nomination(Contract):
    candidate: Optional[Literal[1, 2, 3]]
    rationale: str = Field(min_length=1, max_length=1000)


class BudgetStop(RuntimeError):
    """Stop scheduling calls when known spend reaches the cap or billing is unknown."""


class Spend:
    def __init__(self, limit_ticks):
        self.limit_ticks = limit_ticks
        self.stage = ""
        self.rows = defaultdict(lambda: {"ticks": 0, "calls": 0, "unknown": 0})

    def check(self):
        search = [row for stage, row in self.rows.items() if stage != "validation"]
        active = self.rows[self.stage]
        if self.stage == "validation":
            if active["unknown"]:
                raise BudgetStop("validation billing is unknown")
            return
        if any(row["unknown"] for row in search):
            raise BudgetStop("search billing is unknown")
        if sum(row["ticks"] for row in search) >= self.limit_ticks:
            raise BudgetStop("search budget reached")

    def observe(self, event, usage):
        if event not in ("api_call", "api_error"):
            return
        row = self.rows[self.stage]
        row["calls"] += 1
        ticks = (usage or {}).get("cost_in_usd_ticks") if event == "api_call" else None
        if type(ticks) is int and ticks >= 0:
            row["ticks"] += ticks
        else:
            row["unknown"] += 1

    def report(self):
        stages = {stage: {**row, "cost_usd": row["ticks"] / TICKS_PER_USD}
                  for stage, row in self.rows.items()}
        training = [row for stage, row in self.rows.items() if stage != "validation"]
        return {"stages": stages, "budget_ticks": self.limit_ticks,
                "search_ticks": sum(row["ticks"] for row in training),
                "total_ticks": sum(row["ticks"] for row in self.rows.values()),
                "complete": not any(row["unknown"] for row in self.rows.values())}


def read_prompts(directory):
    return {role: (directory / f"{role}.txt").read_text(encoding="utf-8") for role in ROLES}


def summary(rows):
    known_cost = all(type(row["cost_ticks"]) is int and row["usable"] for row in rows)
    known_audit = all(type(row["audit_passed"]) is bool for row in rows)
    return {"n": len(rows), "usable": bool(rows) and known_cost and known_audit,
            "mean_cost_usd": (statistics.mean(row["cost_ticks"] for row in rows) / TICKS_PER_USD
                              if rows and known_cost else None),
            "audit_pass_rate": statistics.mean(row["audit_passed"] for row in rows)
                               if rows and known_audit else None,
            "mean_official_similarity": statistics.mean(row["similarity"] or 0 for row in rows) if rows else None,
            "mean_legacy_reward": statistics.mean(row["reward"] for row in rows)
                                  if rows and known_cost else None}


def paired_effect(incumbent, challenger):
    def index(rows):
        mapping = {(r["scenario"], r["repeat"]): r for r in rows}
        if len(mapping) != len(rows):
            raise ValueError("duplicate scenario/repeat in paired comparison")
        return mapping

    a, b = index(incumbent), index(challenger)
    if a.keys() != b.keys():
        raise ValueError("paired scenarios and repeats must match")
    if not summary(incumbent)["usable"] or not summary(challenger)["usable"]:
        return {"eligible": False, "reason": "incomplete_cost_or_audit"}
    differences = []
    for (name, repeat), original in a.items():
        edited = b[name, repeat]
        differences.append({"scenario": name, "repeat": repeat,
                            "saved_ticks": original["cost_ticks"] - edited["cost_ticks"],
                            "pass_change": int(edited["audit_passed"]) - int(original["audit_passed"])})
    saved = sum(d["saved_ticks"] for d in differences)
    baseline = sum(row["cost_ticks"] for row in incumbent)
    pass_change = sum(d["pass_change"] for d in differences)
    cost_ok = baseline > 0 and 20 * saved >= baseline
    reason = "confirmed" if cost_ok and pass_change >= 0 else (
        "audited_pass_loss" if pass_change < 0 else "cost_saving_below_5_percent")
    return {"eligible": cost_ok and pass_change >= 0, "reason": reason,
            "mean_cost_saving_usd": (saved / len(differences)) / TICKS_PER_USD,
            "cost_saving_fraction": saved / baseline if baseline else None,
            "pass_rate_change": pass_change / len(differences), "pairs": differences}


class PilotRollouts:
    def __init__(self, key, config, scenarios, spend):
        self.key, self.config, self.scenarios, self.spend = key, config, scenarios, spend

    def run_one(self, directory, name, repeat):
        run_id = uuid4().hex
        run_dir = directory / run_id
        status, reason, similarity = "evaluated", None, None
        scenario = self.scenarios[name]
        interrupted = None
        try:
            _, similarity = run(self.key, self.config.team_model, directory, team=True,
                                max_actions=self.config.max_actions, attempts=self.config.attempts,
                                scenario_name=name, scenario_instance=scenario, run_id=run_id,
                                prompt_directory=directory, pilot=True, meter=self.spend)
        except (IncompleteRunError, TeamStopped, BudgetStop, APIError) as exc:
            status = "incomplete" if isinstance(exc, IncompleteRunError) else "failed"
            reason = type(exc).__name__
            if isinstance(exc, BudgetStop):
                interrupted = exc
        usage = json.loads((run_dir / "usage.json").read_text(encoding="utf-8"))
        if status == "evaluated":
            path = run_dir / "trajectories" / name / "execution_context.json"
            ending = ExecutionContext.from_dict(json.loads(path.read_text(encoding="utf-8")))
            audit_passed, audit_reason = audit(name, scenario.starting_context, ending)
        else:
            audit_passed, audit_reason = False, reason
        row = {"scenario": name, "repeat": repeat, "run_dir": str(run_dir), "status": status,
               "similarity": similarity, "error_type": reason,
               "audit_passed": audit_passed, "audit_reason": audit_reason,
               **task_reward(status, similarity, usage)}
        with (directory / "tasks.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        if interrupted:
            raise interrupted
        return row

    def __call__(self, root, stage, variants, tasks, repeats, seed):
        self.spend.stage = stage
        for label, prompts in variants.items():
            snapshot(root / label, prompts)
        results = {label: [] for label in variants}
        rng = random.Random(seed)
        for repeat in range(repeats):
            for name in tasks:
                labels = list(variants)
                rng.shuffle(labels)
                for label in labels:
                    self.spend.check()
                    results[label].append(self.run_one(root / label, name, repeat))
        for label, rows in results.items():
            write_json(root / label / "evaluation.json", {**summary(rows), "rows": rows})
        if stage != "validation" and self.spend.report()["search_ticks"] > self.spend.limit_ticks:
            raise BudgetStop("last request exceeded the search budget")
        return results


class PilotDesigner:
    def __init__(self, key, config, scenarios, spend):
        self.key, self.config, self.spend = key, config, spend
        self.training_scenarios = scenarios
        self.environment = environment_context(config, scenarios)
        self.environment["schemas"]["Plan"] = PilotPlan.model_json_schema()
        self.environment["contract_rules"] = [
            "Clarify and finish require nonblank final_response. Act requires null final_response.",
            "An approved act with no tool call gets one retry and at most one replan.",
        ]
        self.environment["roles"]["planner"] = (
            "Chooses act for a tool subgoal, clarify for a question, and finish for an answer."
        )
        self.environment["roles"]["executor"] = (
            "Selects and invokes tools for approved actions. A missing tool call gets one retry."
        )
        self.environment["tool_rules"] = {t["name"]: TOOL_RULES[t["name"]] for t in self.environment["tools"]
                                         if t["name"] in TOOL_RULES}

    def diagnostics(self, rows):
        return training_diagnostics(rows, self.training_scenarios, chronological=True)

    def __call__(self, directory, payload, contract, validate):
        self.spend.stage = "designer"
        directory.mkdir(parents=True)
        trace = JsonlTrace(directory / "events.jsonl", self.key)

        def emit(event, **fields):
            trace.emit(event, **fields)
            self.spend.observe(event, fields.get("usage"))

        instruction = (PROMPT_DIRECTORY / "pilot_designer.txt").read_text(encoding="utf-8")
        write_json(directory / "input.json", payload)
        (directory / "instruction.txt").write_text(instruction, encoding="utf-8")
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        client = GrokClient(self.key, self.config.designer_model, emit, attempts=1,
                            reasoning_effort=self.config.designer_reasoning_effort,
                            before_request=self.spend.check)
        try:
            for _ in range(2):
                response = client.complete("designer", messages, NOT_GIVEN,
                                           response_schema=contract.model_json_schema())
                content = response.choices[0].message.content or ""
                try:
                    output = contract.model_validate_json(content)
                    validate(output)
                except ValueError as exc:
                    emit("designer_invalid", reason=str(exc))
                    messages.extend([{"role": "assistant", "content": content},
                                     {"role": "user", "content": "Correct the response: " + str(exc)}])
                else:
                    write_json(directory / "output.json", output.model_dump(mode="json"))
                    return output
            return None
        finally:
            trace.write_usage_summary()
            client.close()


def validate_proposal(proposal, incumbent):
    variants = [candidate.prompt.strip() for candidate in proposal.candidates]
    if "" in variants or incumbent[proposal.role].strip() in variants or len(set(variants)) != 3:
        raise ValueError("Supply three distinct nonblank replacements different from the incumbent.")


def edit_round(config, directory, mode, incumbent, baseline, screen, confirm, evaluate, design, history,
               number, calibration):
    seed = config.seed + number
    current = evaluate(directory / "screen_incumbent", "screening", {"incumbent": incumbent}, screen, 1, seed)["incumbent"]
    record = {"round": number, "role": None, "nomination": None, "confirmed": False, "credit_exposed": False}
    if not summary(current)["usable"]:
        return incumbent, {**record, "reason": "screen_incumbent_ineligible"}

    credit = {}
    if mode == "credit":
        swaps = {role: {**incumbent, role: baseline[role]} for role in ROLES
                 if incumbent[role] != baseline[role]}
        if swaps:
            swapped = evaluate(directory / "credit", "credit", swaps, screen, 1, seed)
            for role, rows in swapped.items():
                effect = paired_effect(rows, current)
                credit[role] = {key: value for key, value in effect.items() if key != "eligible" and key != "reason"}
                if not credit[role]:
                    credit[role] = {"unavailable": effect["reason"]}
        for role in ROLES:
            if role not in swaps:
                credit[role] = {"mean_cost_saving_usd": 0, "pass_rate_change": 0, "identical_prompt": True}
        record["credit_exposed"] = any("pairs" in x for x in credit.values())
        write_json(directory / "credit.json", credit)

    payload = {"stage": "propose", "prompts": incumbent, "environment": design.environment,
               "training": design.diagnostics(current), "prior_decisions": history}
    if mode == "credit":
        payload.update(credit=credit, calibration_variation=calibration)
    proposal = design(directory / "designer_propose", payload, Proposal,
                      lambda value: validate_proposal(value, incumbent))
    if proposal is None:
        return incumbent, {**record, "reason": "invalid_proposal"}
    role = proposal.role
    record["role"] = role
    variants = {f"candidate_{i}": {**incumbent, role: c.prompt.strip()}
                for i, c in enumerate(proposal.candidates, 1)}
    screening = evaluate(directory / "screen", "screening", variants, screen, 1, seed)
    screen_results = {label: summary(rows) for label, rows in {"incumbent": current, **screening}.items()}
    record["screening"] = screen_results

    def validate_nomination(value):
        if value.candidate is not None and not screen_results[f"candidate_{value.candidate}"]["usable"]:
            raise ValueError("Nominate a candidate with complete cost and audited results, or retain the incumbent.")

    choice = design(directory / "designer_nominate",
                    {"stage": "nominate", "role": role, "proposals": proposal.model_dump(mode="json"),
                     "screening": screen_results},
                    Nomination, validate_nomination)
    if choice is None or choice.candidate is None:
        return incumbent, {**record, "reason": "designer_kept_incumbent" if choice else "invalid_nomination"}
    record["nomination"] = choice.candidate
    write_json(directory / "nomination.json", record)
    finalist = variants[f"candidate_{choice.candidate}"]
    confirmed = evaluate(directory / "confirmation", "confirmation",
                         {"incumbent": incumbent, "finalist": finalist}, confirm, 3, seed)
    comparison = paired_effect(confirmed["incumbent"], confirmed["finalist"])
    write_json(directory / "confirmation.json", comparison)
    record.update({"confirmed": comparison["eligible"], "reason": comparison["reason"],
                   "confirmation": {k: v for k, v in comparison.items() if k != "pairs"}})
    return finalist if comparison["eligible"] else incumbent, record


def calibrate(directory, config, baseline, archived, train, evaluate):
    if archived["verifier"] != baseline["verifier"]:
        raise ValueError("saved Verifier prompts differ; a fixed Verifier is required")
    variants = {"original": baseline, "planner": {**baseline, "planner": archived["planner"]},
                "executor": {**baseline, "executor": archived["executor"]}, "both": archived}
    rows = evaluate(directory / "calibration", "calibration", variants, train, 3, config.seed)
    scores = {label: summary(result) for label, result in rows.items()}
    variation = []
    for first, second in ((0, 1), (0, 2), (1, 2)):
        a = [{**r, "repeat": 0} for r in rows["original"] if r["repeat"] == first]
        b = [{**r, "repeat": 0} for r in rows["original"] if r["repeat"] == second]
        effect = paired_effect(a, b)
        variation.append({k: v for k, v in effect.items() if k not in ("eligible", "reason", "pairs")})
    interaction = {}
    if all(value["usable"] for value in scores.values()):
        for metric in ("mean_cost_usd", "audit_pass_rate"):
            interaction[metric] = (scores["both"][metric] - scores["planner"][metric]
                                   - scores["executor"][metric] + scores["original"][metric])
    write_json(directory / "calibration.json",
               {"scores": scores, "planner": paired_effect(rows["original"], rows["planner"]),
                "executor": paired_effect(rows["original"], rows["executor"]),
                "interaction": interaction, "identical_prompt_variation": variation})


def search(directory, config, mode, baseline, training, validation, evaluate, design, calibration):
    incumbent = baseline
    history = []
    promotions = 0
    validated = None
    try:
        initial = evaluate(directory / "validation_initial", "validation", {"original": baseline},
                           validation, 3, config.seed)["original"]
        for index in range(config.rounds):
            round_dir = directory / f"round_{index + 1:03}"
            round_dir.mkdir()
            try:
                incumbent, decision = edit_round(config, round_dir, mode, incumbent, baseline,
                                                 training[index % 2], training[(index + 1) % 2],
                                                 evaluate, design, history, index + 1, calibration)
            except BudgetStop as exc:
                nomination = round_dir / "nomination.json"
                decision = json.loads(nomination.read_text()) if nomination.exists() else {"round": index + 1}
                decision.update(confirmed=False, reason=str(exc))
                history.append(decision)
                write_json(round_dir / "decision.json", decision)
                break
            history.append(decision)
            write_json(round_dir / "decision.json", decision)
            snapshot(round_dir / "accepted", incumbent)
            print(f"Round {index + 1}: {decision['reason']}", flush=True)
            promotions += int(decision["confirmed"])
            if decision["confirmed"]:
                validated = None
                if promotions % 3 == 0:
                    validated = evaluate(round_dir / "validation", "validation", {"incumbent": incumbent},
                                         validation, 3, config.seed)["incumbent"]
        if validated is None:
            validated = evaluate(directory / "validation_final", "validation", {"incumbent": incumbent},
                                 validation, 3, config.seed)["incumbent"]
        comparison = paired_effect(initial, validated)
        write_json(directory / "validation_comparison.json",
                   {**{k: v for k, v in comparison.items() if k not in ("eligible", "reason")},
                    "original": summary(initial), "final": summary(validated)})
    finally:
        snapshot(directory / "final", incumbent)
        write_json(directory / "decisions.json", history)
        delivered = [p for p in directory.glob("round_*/designer_propose/events.jsonl")
                     if any(json.loads(line).get("event") == "api_call" for line in p.read_text().splitlines())]
        write_json(directory / "summary.json",
                   {"promotions": promotions,
                    "credit_exposed": any(
                        any("pairs" in details for details in
                            json.loads((p.parent / "input.json").read_text()).get("credit", {}).values())
                        for p in delivered),
                    "rounds_recorded": len(history)})


def positive_budget(value):
    try:
        ticks = Decimal(value) * TICKS_PER_USD
        if ticks.is_finite() and ticks > 0 and ticks == ticks.to_integral_value():
            return int(ticks)
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("budget must be positive USD with at most ten decimal places")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "search"))
    parser.add_argument("--reference", type=Path, default=PROMPT_DIRECTORY)
    parser.add_argument("--archived-final", type=Path)
    parser.add_argument("--calibration-report", type=Path)
    parser.add_argument("--mode", choices=("shared", "credit"), default="shared")
    parser.add_argument("--budget-usd", type=positive_budget)
    parser.add_argument("--team-model")
    parser.add_argument("--designer-model", default="grok-4.7")
    parser.add_argument("--seed", type=int, default=68)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    training = batches(args.seed)
    train = [name for batch in training for name in batch]
    validation = [name for names in VALIDATION.values() for name in names]
    installed = revision()
    if installed != (ROOT / "toolsandbox-revision.txt").read_text(encoding="utf-8").strip():
        parser.error("ToolSandbox checkout does not match toolsandbox-revision.txt")
    with pilot_clock():
        scenarios, candidates = select_scenarios(args.seed)
        if set(train + validation) - set(candidates):
            parser.error("a pilot scenario is missing from the eligible ToolSandbox pool")
        manifest = {"protocol": PROTOCOL, "benchmark": installed, "clock": CLOCK.isoformat(),
                    "time_zone": "UTC", "training_families": TRAIN, "validation_families": VALIDATION,
                    "screening_batches": training}
        if args.dry_run:
            print(json.dumps(manifest, indent=2))
            return
        if args.budget_usd is None:
            parser.error("pass --budget-usd for live runs")
        if args.command == "calibrate" and args.archived_final is None:
            parser.error("calibrate requires --archived-final")
        load_dotenv(ROOT / ".env")
        model = args.team_model or os.getenv("XAI_MODEL")
        key = os.getenv("XAI_API_KEY")
        if not model or not key:
            parser.error("set XAI_API_KEY and either XAI_MODEL or --team-model")
        cfg = PilotConfig(team_model=model, designer_model=args.designer_model,
                          seed=args.seed, rounds=args.rounds)
        baseline = read_prompts(args.reference)
        archived = read_prompts(args.archived_final) if args.command == "calibrate" else None
        calibration = (json.loads(args.calibration_report.read_text())["identical_prompt_variation"]
                       if args.calibration_report else None)
        directory = args.output / f"prompt_pilot_{uuid4().hex}"
        directory.mkdir(parents=True)
        snapshot(directory / "reference", baseline)
        write_json(directory / "manifest.json",
                   {**manifest, "config": cfg.model_dump(mode="json"), "command": args.command,
                    "mode": args.mode, "search_budget_ticks": args.budget_usd,
                    "calibration_variation": calibration})
        print(f"Experiment: {directory}", flush=True)
        spend = Spend(args.budget_usd)
        evaluate = PilotRollouts(key, cfg, scenarios, spend)
        status = {"status": "complete"}
        try:
            if args.command == "calibrate":
                calibrate(directory, cfg, baseline, archived, train, evaluate)
            else:
                design = PilotDesigner(key, cfg, {name: scenarios[name] for name in train}, spend)
                search(directory, cfg, args.mode, baseline, training, validation, evaluate, design, calibration)
                if spend.report()["search_ticks"] >= spend.limit_ticks or not spend.report()["complete"]:
                    status = {"status": "stopped", "reason": "budget_or_unknown_billing"}
        except BaseException as exc:
            status = {"status": "stopped", "error_type": type(exc).__name__}
            raise
        finally:
            write_json(directory / "status.json", status)
            write_json(directory / "expenditure.json", spend.report())
