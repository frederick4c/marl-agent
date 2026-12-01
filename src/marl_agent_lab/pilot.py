"""Calibrate and run the audited cooperative prompt search."""
import argparse
import hashlib
import json
import os
import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone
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
from .experiment_files import ROLES, snapshot, write_json, write_text
from .pilot_audit import audit
from .pilot_checkpoints import lock, read_jsonl, recover_spend, remap_saved_path, save_task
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
    designer_timeout: int = Field(default=300, gt=0)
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
        self.prior_unknown = {}

    def resume(self, directory):
        recover_spend(directory, self)
        self.prior_unknown = {stage: row["unknown"] for stage, row in self.rows.items()}

    def unknown_since_start(self, stage):
        return self.rows[stage]["unknown"] > self.prior_unknown.get(stage, 0)

    def check(self):
        search = [row for stage, row in self.rows.items() if stage != "validation"]
        if self.stage == "validation":
            if self.unknown_since_start("validation"):
                raise BudgetStop("validation billing is unknown")
            return
        if any(self.unknown_since_start(stage) for stage in self.rows if stage != "validation"):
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
    def __init__(self, key, config, scenarios, spend, *, resume_directory=None):
        self.key, self.config, self.scenarios, self.spend = key, config, scenarios, spend
        self.resume_directory = resume_directory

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
        save_task(directory / "tasks.jsonl", row)
        if interrupted:
            raise interrupted
        return row

    def __call__(self, root, stage, variants, tasks, repeats, seed):
        self.spend.stage = stage
        saved = {}
        expected = {(name, repeat) for repeat in range(repeats) for name in tasks}
        for label, prompts in variants.items():
            directory = root / label
            snapshot(directory, prompts, reuse=self.resume_directory is not None)
            rows = read_jsonl(directory / "tasks.jsonl") if self.resume_directory else []
            saved[label] = {}
            for row in rows:
                key = (row["scenario"], row["repeat"])
                if key not in expected:
                    raise ValueError(f"checkpoint has an unexpected task or repeat: {directory}")
                if row["usable"] and row.get("error_type") != "BudgetStop":
                    row["run_dir"] = str(remap_saved_path(row["run_dir"], self.resume_directory))
                    saved[label][key] = row
        results = {label: [] for label in variants}
        rng = random.Random(seed)
        for repeat in range(repeats):
            for name in tasks:
                labels = list(variants)
                rng.shuffle(labels)
                for label in labels:
                    row = saved[label].get((name, repeat))
                    if row is None:
                        self.spend.check()
                        row = self.run_one(root / label, name, repeat)
                    else:
                        print(f"Reuse {stage}/{label}: {name} (repeat {repeat + 1})", flush=True)
                    results[label].append(row)
        for label, rows in results.items():
            write_json(root / label / "evaluation.json", {**summary(rows), "rows": rows})
        if self.spend.unknown_since_start(stage):
            raise BudgetStop(f"{stage} billing is unknown")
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
        directory.mkdir(parents=True, exist_ok=True)
        output_path = directory / "output.json"
        input_path = directory / "input.json"
        if input_path.exists():
            saved = json.loads(input_path.read_text(encoding="utf-8"))
            if saved != json.loads(json.dumps(payload)):
                raise ValueError(f"checkpoint designer input differs: {input_path}")
        else:
            write_json(input_path, payload)
        if output_path.exists():
            output = contract.model_validate_json(output_path.read_text(encoding="utf-8"))
            validate(output)
            print(f"Reuse {directory.name}: saved designer output", flush=True)
            return output
        # Keep the original request log when explicitly retrying an interrupted stage.
        attempt = directory
        if (directory / "events.jsonl").exists():
            attempt = directory / f"attempt_{uuid4().hex}"
            attempt.mkdir()
        trace = JsonlTrace(attempt / "events.jsonl", self.key)

        def emit(event, **fields):
            trace.emit(event, **fields)
            self.spend.observe(event, fields.get("usage"))

        instruction_path = directory / "instruction.txt"
        if instruction_path.exists():
            instruction = instruction_path.read_text(encoding="utf-8")
        else:
            instruction = (PROMPT_DIRECTORY / "pilot_designer.txt").read_text(encoding="utf-8")
            write_text(instruction_path, instruction)
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        client = GrokClient(self.key, self.config.designer_model, emit, attempts=1,
                            reasoning_effort=self.config.designer_reasoning_effort,
                            before_request=self.spend.check, read_timeout=self.config.designer_timeout)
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
                    write_json(output_path, output.model_dump(mode="json"))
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


def search(directory, config, mode, baseline, training, validation, evaluate, design, calibration, *, resume=False):
    incumbent = baseline
    history = []
    promotions = 0
    validated = None
    stop_reason = None
    try:
        initial = evaluate(directory / "validation_initial", "validation", {"original": baseline},
                           validation, 3, config.seed)["original"]
        for index in range(config.rounds):
            round_dir = directory / f"round_{index + 1:03}"
            round_dir.mkdir(exist_ok=resume)
            decision_path = round_dir / "decision.json"
            accepted = round_dir / "accepted"
            # The decision is the commit marker. Budget stops record a decision
            # without an accepted snapshot and are replayed on resume.
            if resume and decision_path.exists() and (accepted / "hashes.json").exists():
                decision = json.loads(decision_path.read_text(encoding="utf-8"))
                incumbent = read_prompts(accepted)
                print(f"Reuse round {index + 1}: {decision['reason']}", flush=True)
            else:
                try:
                    incumbent, decision = edit_round(config, round_dir, mode, incumbent, baseline,
                                                     training[index % 2], training[(index + 1) % 2],
                                                     evaluate, design, history, index + 1, calibration)
                except BudgetStop as exc:
                    nomination = round_dir / "nomination.json"
                    decision = (json.loads(nomination.read_text(encoding="utf-8")) if nomination.exists()
                                else {"round": index + 1})
                    stop_reason = str(exc)
                    decision.update(confirmed=False, reason=stop_reason)
                    history.append(decision)
                    write_json(decision_path, decision)
                    break
                snapshot(accepted, incumbent, reuse=resume)
                write_json(decision_path, decision)
                print(f"Round {index + 1}: {decision['reason']}", flush=True)
            history.append(decision)
            promotions += int(decision["confirmed"])
            if decision["confirmed"]:
                validated = None
                if promotions % 3 == 0:
                    validated = evaluate(round_dir / "validation", "validation", {"incumbent": incumbent},
                                         validation, 3, config.seed)["incumbent"]
        if validated is None:
            final_eval = directory / "validation_final"
            if resume and any(
                (path := final_eval / "incumbent" / f"{role}.txt").exists()
                and path.read_text(encoding="utf-8") != incumbent[role] for role in ROLES
            ):
                suffix = hashlib.sha256(json.dumps(incumbent, sort_keys=True).encode()).hexdigest()[:12]
                final_eval = directory / f"validation_final_{suffix}"
            validated = evaluate(final_eval, "validation", {"incumbent": incumbent},
                                 validation, 3, config.seed)["incumbent"]
        comparison = paired_effect(initial, validated)
        write_json(directory / "validation_comparison.json",
                   {**{k: v for k, v in comparison.items() if k not in ("eligible", "reason")},
                    "original": summary(initial), "final": summary(validated)})
    finally:
        final = directory / "final"
        if resume and final.exists() and (
            not (final / "hashes.json").exists() or read_prompts(final) != incumbent
        ):
            final.rename(directory / f"final_previous_{uuid4().hex}")
        snapshot(final, incumbent, reuse=resume)
        write_json(directory / "decisions.json", history)
        write_json(directory / "summary.json",
                   {"promotions": promotions,
                    "credit_exposed": any(d.get("credit_exposed", False) for d in history),
                    "rounds_recorded": len(history)})
    return stop_reason


def positive_budget(value):
    try:
        ticks = Decimal(value) * TICKS_PER_USD
        if ticks.is_finite() and ticks > 0 and ticks == ticks.to_integral_value():
            return int(ticks)
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("budget must be positive USD with at most ten decimal places")


def positive_seconds(value):
    seconds = int(value)
    if seconds < 1:
        raise argparse.ArgumentTypeError("timeout must be a positive number of seconds")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "search"))
    parser.add_argument("--resume", type=Path, help="continue a stopped search in its existing results directory")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--archived-final", type=Path)
    parser.add_argument("--calibration-report", type=Path)
    parser.add_argument("--mode", choices=("shared", "credit"))
    parser.add_argument("--budget-usd", type=positive_budget, help="total observed search budget, including earlier spend on resume")
    parser.add_argument("--team-model")
    parser.add_argument("--designer-model")
    parser.add_argument("--designer-timeout", type=positive_seconds, help="designer read timeout in seconds (default: 300)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    installed = revision()
    if installed != (ROOT / "toolsandbox-revision.txt").read_text(encoding="utf-8").strip():
        parser.error("ToolSandbox checkout does not match toolsandbox-revision.txt")
    load_dotenv(ROOT / ".env")
    if args.resume:
        if args.command != "search":
            parser.error("--resume only supports search")
        if any(getattr(args, option) is not None for option in (
            "reference", "archived_final", "calibration_report", "mode", "team_model", "designer_model",
            "seed", "rounds", "output",
        )):
            parser.error("--resume uses the saved experiment settings. Only budget and designer timeout can change.")
        directory = args.resume.resolve()
        if not (directory / "manifest.json").is_file():
            parser.error(f"no pilot manifest in {directory}")
        if args.dry_run:
            resume_search(parser, args, installed, directory)
        else:
            with lock(directory):
                resume_search(parser, args, installed, directory)
        return

    seed = args.seed if args.seed is not None else 68
    with pilot_clock():
        scenarios, manifest = describe_suite(parser, installed, seed)
        if args.dry_run:
            print(json.dumps(manifest, indent=2))
            return
        if args.budget_usd is None:
            parser.error("pass --budget-usd for live runs")
        if args.command == "calibrate" and args.archived_final is None:
            parser.error("calibrate requires --archived-final")
        model = args.team_model or os.getenv("XAI_MODEL")
        key = os.getenv("XAI_API_KEY")
        if not model or not key:
            parser.error("set XAI_API_KEY and either XAI_MODEL or --team-model")
        cfg = PilotConfig(team_model=model, designer_model=args.designer_model or "grok-4.7",
                          designer_timeout=args.designer_timeout or 300, seed=seed, rounds=args.rounds or 3)
        baseline = read_prompts(args.reference or PROMPT_DIRECTORY)
        archived = read_prompts(args.archived_final) if args.command == "calibrate" else None
        calibration = (json.loads(args.calibration_report.read_text())["identical_prompt_variation"]
                       if args.calibration_report else None)
        directory = ((args.output or ROOT / "results") / f"prompt_pilot_{uuid4().hex}").resolve()
        directory.mkdir(parents=True)
        with lock(directory):
            snapshot(directory / "reference", baseline)
            manifest.update(config=cfg.model_dump(mode="json"), command=args.command, mode=args.mode or "shared",
                            search_budget_ticks=args.budget_usd, calibration_variation=calibration)
            write_json(directory / "manifest.json", manifest)
            execute(parser, directory, manifest, cfg, key, scenarios, baseline, archived, Spend(args.budget_usd))


def describe_suite(parser, installed, seed):
    training = batches(seed)
    names = [name for batch in training for name in batch]
    names.extend(name for tasks in VALIDATION.values() for name in tasks)
    scenarios, candidates = select_scenarios(seed)
    if set(names) - set(candidates):
        parser.error("a pilot scenario is missing from the eligible ToolSandbox pool")
    return scenarios, {"protocol": PROTOCOL, "benchmark": installed, "clock": CLOCK.isoformat(),
                       "time_zone": "UTC", "training_families": TRAIN, "validation_families": VALIDATION,
                       "screening_batches": training}


def resume_search(parser, args, installed, directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    status_path = directory / "status.json"
    if manifest.get("command") != "search":
        parser.error("only search experiments can be resumed")
    if status_path.exists() and json.loads(status_path.read_text(encoding="utf-8"))["status"] == "complete":
        parser.error("this search experiment is already complete")
    previous = json.loads((directory / "resume_settings.json").read_text(encoding="utf-8")) if (
        directory / "resume_settings.json").exists() else {}
    cfg = PilotConfig.model_validate(manifest["config"])
    budget = args.budget_usd or previous.get("budget_ticks", manifest["search_budget_ticks"])
    cfg = cfg.model_copy(update={"designer_timeout": args.designer_timeout
                                or previous.get("designer_timeout", cfg.designer_timeout)})
    with pilot_clock():
        scenarios, current = describe_suite(parser, installed, cfg.seed)
        if any(manifest.get(k) != v for k, v in json.loads(json.dumps(current)).items()):
            parser.error("saved protocol, benchmark or tasks differ from the current pilot")
        spend = Spend(budget)
        spend.resume(directory)
        if args.dry_run:
            print(json.dumps({"resume": str(directory), **spend.report(),
                              "designer_timeout": cfg.designer_timeout}, indent=2))
            return
        key = os.getenv("XAI_API_KEY")
        if not key:
            parser.error("set XAI_API_KEY to resume a live run")
        if spend.report()["search_ticks"] >= budget:
            parser.error("observed search spend has reached the cap. Raise the total budget with --budget-usd.")
        write_json(directory / "resume_settings.json",
                   {"budget_ticks": budget, "designer_timeout": cfg.designer_timeout,
                    "resumed_at": datetime.now(timezone.utc).isoformat()})
        unknown = sum(row["unknown"] for row in spend.rows.values())
        if unknown:
            print(f"Resuming with {unknown} earlier request(s) of unknown cost. Budget covers observed spend.", flush=True)
        baseline = read_prompts(directory / "reference")
        execute(parser, directory, manifest, cfg, key, scenarios, baseline, None, spend, resume=True)


def execute(parser, directory, manifest, cfg, key, scenarios, baseline, archived, spend, *, resume=False):
    training = manifest["screening_batches"]
    train = [name for batch in training for name in batch]
    validation = [name for names in VALIDATION.values() for name in names]
    print(f"{'Resuming' if resume else 'Experiment'}: {directory}", flush=True)
    evaluate = PilotRollouts(key, cfg, scenarios, spend, resume_directory=directory if resume else None)
    status = {"status": "running"}
    write_json(directory / "status.json", status)
    failure = None
    try:
        if manifest["command"] == "calibrate":
            calibrate(directory, cfg, baseline, archived, train, evaluate)
            reason = None
        else:
            design = PilotDesigner(key, cfg, {name: scenarios[name] for name in train}, spend)
            reason = search(directory, cfg, manifest["mode"], baseline, training, validation,
                            evaluate, design, manifest["calibration_variation"], resume=resume)
        status = {"status": "stopped", "reason": reason} if reason else {"status": "complete"}
    except BaseException as exc:
        status = {"status": "stopped", "error_type": type(exc).__name__}
        if not isinstance(exc, (APIError, BudgetStop, KeyboardInterrupt)):
            raise
        failure = exc
    finally:
        # Reconcile with trace events, including a call interrupted before it returned.
        recorded = Spend(spend.limit_ticks)
        recover_spend(directory, recorded)
        write_json(directory / "expenditure.json", recorded.report())
        write_json(directory / "status.json", status)
    if failure:
        message = f"{type(failure).__name__}: {failure}\nSaved experiment: {directory}\n"
        if manifest["command"] == "search":
            message += f"Resume with: python scripts/prompt_pilot.py search --resume {directory}\n"
        parser.exit(130 if isinstance(failure, KeyboardInterrupt) else 1, message)
