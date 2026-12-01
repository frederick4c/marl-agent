"""Build designer inputs from explicitly permitted training scenarios and traces."""
import json
from pathlib import Path

from tool_sandbox.common.execution_context import new_context
from tool_sandbox.common.tool_conversion import convert_to_openai_tools

from .schemas import Plan, Review, PlannerInput, VerifierInput
from .team import MAX_REVISIONS, SCHEMA_ATTEMPTS
from .toolsandbox_adapter import GrokAgent


def environment_context(config, training_scenarios):
    tools = {}
    tasks = {}
    for name, scenario in sorted(training_scenarios.items()):
        with new_context(scenario.starting_context):
            definitions = convert_to_openai_tools(GrokAgent.get_available_tools())
        for tool in definitions:
            function = tool["function"]
            tool_name = function["name"]
            if tool_name in tools and tools[tool_name] != function:
                raise ValueError(f"conflicting training tool definition: {tool_name}")
            tools[tool_name] = function
        tasks[name] = {"available_tools": sorted(t["function"]["name"] for t in definitions),
                       "max_messages": scenario.max_messages}
    return {
        "team_model": config.team_model,
        "cycle": "Planner -> Verifier (up to two revisions) -> Executor -> environment feedback -> Planner",
        "roles": {
            "planner": "Receives user messages, task instructions, tool observations and tool definitions. Proposes goals, constraints and intended outcomes. A finish decision sends an answer or clarification to the user without a Verifier call.",
            "verifier": "Receives proposed plan, task instructions, user messages, observations and tool definitions. Approves or requests revision before execution. There is no post-execution verification in the same cycle.",
            "executor": "Receives approved plan, conversation and native tool definitions. Selects tools and constructs arguments; an approved action requires at least one native tool call. Text without a tool call stops the run."},
        "limits": {"executor_tool_calls": config.max_actions, "planner_verifier_revisions": MAX_REVISIONS,
                   "structured_output_attempts": SCHEMA_ATTEMPTS, "api_attempts": config.attempts,
                   "fallback": "Stop on exhausted revisions, invalid contracts or execution limits. Parallel tool calls each consume one action."},
        "schemas": {schema.__name__: schema.model_json_schema()
                    for schema in (Plan, Review, PlannerInput, VerifierInput)},
        "contract_rules": ["Plan goals and intended outcomes must contain non-whitespace text.",
                           "A finish decision requires nonempty final_response; an act decision requires null final_response."],
        "training_scenarios": tasks,
        "tools": [tools[name] for name in sorted(tools)],
    }


def training_diagnostics(rows, allowed_scenarios, *, chronological=False):
    diagnostics = []
    for row in rows:
        if row["scenario"] not in allowed_scenarios:
            raise ValueError("designer diagnostics must belong to the selected training scenarios")
        events = [json.loads(line) for line in (Path(row["run_dir"]) / "events.jsonl").read_text().splitlines()]
        starts = [e for e in events if e.get("event") == "run_start"]
        if len(starts) != 1 or starts[0].get("scenario") != row["scenario"]:
            raise ValueError("training trace scenario does not match its diagnostic row")
        trajectory = []
        ordered = []
        anchor = -1
        for event in events:
            kind = event.get("event")
            if kind == "message":
                sender, recipient = event.get("sender"), event.get("recipient")
                visible = event.get("visible_to")
                if recipient != "AGENT" and sender != "AGENT":
                    continue
                if visible is not None and "AGENT" not in visible:
                    continue
                entry = {k: event.get(k) for k in
                         ("sender", "recipient", "content", "openai_function_name", "tool_call_exception")}
                trajectory.append(entry)
                ordered.append((event.get("sandbox_message_index", 0), 0, entry))
            elif kind in ("team_message", "team_stopped", "invalid_contract", "executor_action",
                          "executor_retry", "executor_blocker"):
                entry = {k: v for k, v in event.items() if k != "timestamp"}
                trajectory.append(entry)
                anchor = event.get("after_message_index", anchor)
                ordered.append((anchor, 1, entry))
        if chronological:
            trajectory = [entry for _, _, entry in sorted(ordered, key=lambda item: item[:2])]
        usage = json.loads((Path(row["run_dir"]) / "usage.json").read_text())
        diagnostics.append({k: row.get(k) for k in ("scenario", "repeat", "status", "similarity", "passed",
                                                  "reward", "cost_usd", "failure_penalty_usd", "error_type")})
        diagnostics[-1].update({"trajectory": trajectory, "usage": usage})
        if chronological:
            diagnostics[-1].update({key: row.get(key) for key in ("audit_passed", "audit_reason")})
    return diagnostics
