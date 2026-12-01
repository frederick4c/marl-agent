"""Run and record one official ToolSandbox scenario."""
import argparse
import os
import subprocess
import uuid
from pathlib import Path

from dotenv import load_dotenv
from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType, get_current_context
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.roles.execution_environment import ExecutionEnvironment
from tool_sandbox.scenarios.single_tool_call_scenarios import named_single_tool_call_scenarios

from .llm import GrokClient
from .toolsandbox_adapter import GrokAgent, GrokUser
from .tracing import JsonlTrace
from .team import TeamAgent, PROMPT_DIRECTORY

ROOT = Path(__file__).resolve().parents[2]


class IncompleteRunError(RuntimeError):
    """The benchmark reached its limit before the conversation ended."""


def revision():
    return subprocess.check_output(["git", "-C", str(ROOT / "vendor/ToolSandbox"), "rev-parse", "HEAD"], text=True).strip()


def record_trajectory(trace, context):
    rows = context.get_database(DatabaseNamespace.SANDBOX, get_all_history_snapshots=True,
                                drop_sandbox_message_index=False).to_dicts()
    for row in rows:
        # The user simulator's private few-shot examples are not part of the rollout.
        if row.get("visible_to") == [RoleType.USER]:
            continue
        trace.emit("message", **row)


def run(key, model, output, *, temperature=None, max_tokens=None, attempts=3,
        team=False, max_actions=5, scenario_name="get_cellular", scenario_instance=None, run_id=None,
        prompt_directory=PROMPT_DIRECTORY, pilot=False, meter=None):
    run_id = run_id or uuid.uuid4().hex
    run_dir = Path(output) / run_id
    trace = JsonlTrace(run_dir / "events.jsonl", key)
    benchmark_revision = revision()
    expected_revision = (ROOT / "toolsandbox-revision.txt").read_text(encoding="utf-8").strip()
    if benchmark_revision != expected_revision:
        raise RuntimeError("ToolSandbox checkout does not match toolsandbox-revision.txt")
    trace.emit("run_start", run_id=run_id, scenario=scenario_name, model=model,
               toolsandbox_commit=benchmark_revision, temperature=temperature, max_tokens=max_tokens,
               max_attempts=attempts, team=team, max_actions=max_actions if team else None)
    llm = None
    scenario = None
    roles = {}
    try:
        def emit_api(event, **fields):
            trace.emit(event, **fields)
            meter.observe(event, fields.get("usage"))

        llm = GrokClient(key, model, emit_api if meter else trace.emit, temperature=temperature, max_tokens=max_tokens, attempts=attempts, cache_key=run_id,
                         **({"before_request": meter.check} if meter else {}))
        scenario = scenario_instance if scenario_instance is not None else named_single_tool_call_scenarios(ToolBackend.DEFAULT)[scenario_name]
        agent = TeamAgent(llm, trace.emit, max_actions=max_actions, prompt_directory=prompt_directory,
                          **({"pilot": True} if pilot else {})) if team else GrokAgent(llm)
        roles = {RoleType.AGENT: agent, RoleType.USER: GrokUser(llm),
                 RoleType.EXECUTION_ENVIRONMENT: ExecutionEnvironment()}
        result = scenario.play_and_evaluate(roles=roles, output_directory=run_dir, scenario_name=scenario_name)
        record_trajectory(trace, result.ending_context)
        score = result.evaluation_result
        trace.emit("evaluation", similarity=score.similarity, milestone_similarity=score.milestone_similarity,
                   minefield_similarity=score.minefield_similarity, milestone_mapping=dict(score.milestone_mapping),
                   minefield_mapping=dict(score.minefield_mapping), turn_count=score.turn_count)
        rows = result.ending_context.get_database(DatabaseNamespace.SANDBOX, drop_sandbox_message_index=False)
        completed = not rows["conversation_active"][-1]
        trace.emit("run_end", status="evaluated" if completed else "incomplete")
        if not completed:
            raise IncompleteRunError("Scenario reached its message limit without ending; see the recorded evaluation")
        return run_dir, score.similarity
    except Exception as exc:
        # play_and_evaluate sets the current context before processing the scenario.
        if not isinstance(exc, IncompleteRunError) and scenario is not None and (run_dir / "trajectories" / scenario_name / "execution_context.json").exists():
            try:
                record_trajectory(trace, get_current_context())
            except Exception as trace_error:
                trace.emit("trace_error", error_type=type(trace_error).__name__)
        if not isinstance(exc, IncompleteRunError):
            trace.emit("run_end", status="failed", error_type=type(exc).__name__)
        raise
    finally:
        trace.write_usage_summary()
        for role in roles.values():
            role.teardown()
        if llm is not None:
            llm.close()


def main():
    parser = argparse.ArgumentParser(description="Run the official get_cellular ToolSandbox scenario with Grok")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--team", action="store_true", help="use the Planner–Verifier–Executor team")
    parser.add_argument("--max-actions", type=int, default=5, help="maximum executor tool calls in team mode")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    key, model = os.getenv("XAI_API_KEY"), os.getenv("XAI_MODEL")
    if not key or not model:
        parser.error("set XAI_API_KEY and XAI_MODEL in the environment or .env")
    directory, score = run(key, model, args.output, temperature=args.temperature,
                           max_tokens=args.max_tokens, attempts=args.attempts, team=args.team,
                           max_actions=args.max_actions)
    print(f"Official similarity: {score}; run files: {directory}")
