"""Fixed Planner–Verifier–Executor team behind ToolSandbox's agent role."""
import hashlib
import json
from pathlib import Path
from typing import Optional

from openai import NOT_GIVEN
from pydantic import ValidationError
from tool_sandbox.common.execution_context import RoleType
from tool_sandbox.common.message_conversion import Message
from tool_sandbox.common.tool_conversion import convert_to_openai_tools

from .schemas import Observation, Plan, PlannerInput, Review, ToolCapability, VerifierInput
from .toolsandbox_adapter import GrokAgent

PROMPT_DIRECTORY = Path(__file__).resolve().parents[2] / "prompts"
MAX_REVISIONS = 2
SCHEMA_ATTEMPTS = 2


class TeamStopped(RuntimeError):
    """The team cannot safely continue the current scenario."""


class TeamAgent(GrokAgent):
    grok_role = "executor"

    def __init__(self, llm, emit, *, max_actions=5, prompt_directory=PROMPT_DIRECTORY):
        super().__init__(llm)
        if max_actions < 1:
            raise ValueError("max_actions must be at least one")
        self.emit = emit
        self.max_actions = max_actions
        self.action_count = 0
        self.prompts = {role: (prompt_directory / f"{role}.txt").read_text(encoding="utf-8")
                        for role in ("planner", "verifier", "executor")}
        self.approved_plan = None
        self.emit("team_setup", max_actions=max_actions, max_revisions=MAX_REVISIONS,
                  prompt_sha256={role: hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                                 for role, prompt in self.prompts.items()})

    def _structured(self, role, schema, payload):
        system = self.prompts[role] + "\nRespond concisely using the required JSON schema."
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        for attempt in range(1, SCHEMA_ATTEMPTS + 1):
            response = self.llm.complete(role, messages, NOT_GIVEN, response_schema=schema.model_json_schema())
            content = response.choices[0].message.content
            try:
                result = schema.model_validate_json(content or "")
            except (ValidationError, ValueError) as exc:
                self.emit("invalid_contract", role=role, attempt=attempt,
                          error_type=type(exc).__name__, content=content)
                if attempt == SCHEMA_ATTEMPTS:
                    raise TeamStopped(f"{role} failed schema validation") from exc
                messages += [{"role": "assistant", "content": content or ""},
                             {"role": "user", "content": "Return a valid JSON object matching the schema."}]
            else:
                self.emit("team_message", role=role, payload=result.model_dump(mode="json"))
                return result
        raise AssertionError("unreachable")

    def respond(self, ending_index: Optional[int] = None):
        messages = self.get_messages(ending_index=ending_index)
        self.messages_validation(messages)
        messages = self.filter_messages(messages)
        if messages[-1].sender == RoleType.SYSTEM:
            return
        # Filter to agent-visible messages; never expose benchmark evaluation data.
        observations = [Observation(tool_name=m.openai_function_name, result=m.content,
                                    error=m.tool_call_exception, tool_trace=tuple(m.tool_trace or ()))
                        for m in messages if m.sender == RoleType.EXECUTION_ENVIRONMENT]
        task_messages = [m.content for m in messages if m.sender == RoleType.USER]
        instructions = [m.content for m in messages if m.sender == RoleType.SYSTEM]
        tool_definitions = convert_to_openai_tools(self.get_available_tools())
        available_tools = tuple(ToolCapability(name=tool["function"]["name"],
                                                description=tool["function"]["description"],
                                                parameters=tool["function"]["parameters"])
                                for tool in sorted(tool_definitions, key=lambda item: item["function"]["name"]))
        payload = {"task_instructions": tuple(instructions), "user_messages": tuple(task_messages),
                   "observations": tuple(observations)}
        if observations:
            self.emit("observations", payload=[o.model_dump(mode="json") for o in observations])
        feedback = None
        for revision in range(MAX_REVISIONS + 1):
            planner_input = PlannerInput(available_tools=available_tools, **payload, feedback=feedback)
            plan = self._structured("planner", Plan, planner_input.model_dump(mode="json"))
            if plan.decision == "finish":
                self.add_messages([Message(sender=RoleType.AGENT, recipient=RoleType.USER,
                                           content=plan.final_response)])
                return
            if self.action_count >= self.max_actions:
                self.emit("team_stopped", reason="action_limit", limit=self.max_actions)
                raise TeamStopped("execution action limit reached")
            verifier_input = VerifierInput(available_tools=available_tools, **payload, plan=plan)
            review = self._structured("verifier", Review, verifier_input.model_dump(mode="json"))
            if review.approved:
                self.approved_plan = plan
                try:
                    super().respond(ending_index=ending_index)
                finally:
                    self.approved_plan = None
                return
            feedback = review
        self.emit("team_stopped", reason="revision_limit", revisions=MAX_REVISIONS)
        raise TeamStopped("plan rejected after two revisions; no tool was executed")

    def model_inference(self, openai_messages, openai_tools):
        if self.approved_plan is None:
            raise TeamStopped("executor requires an approved plan")
        executor_instruction = (self.prompts["executor"] + "\nYou have the full tool definitions, including descriptions and argument schemas, in the tool list for this request. Use them to select a tool and construct valid arguments. Do not answer the user directly.")
        plan_instruction = "Approved subgoal: " + self.approved_plan.model_dump_json()
        messages = [{"role": "system", "content": executor_instruction},
                    {"role": "system", "content": plan_instruction}, *openai_messages]
        # Reuse the benchmark adapter's tool-call ID translation.
        response = super().model_inference(messages, openai_tools)
        calls = response.choices[0].message.tool_calls or []
        if not calls:
            self.emit("team_stopped", reason="executor_no_tool_call")
            raise TeamStopped("executor did not issue a tool call")
        if self.action_count + len(calls) > self.max_actions:
            self.emit("team_stopped", reason="action_limit", limit=self.max_actions)
            raise TeamStopped("executor tool calls would exceed the action limit")
        self.action_count += len(calls)
        self.emit("executor_action", count=self.action_count,
                  tools=[{"name": call.function.name, "arguments": call.function.arguments} for call in calls])
        return response

    def reset(self):
        super().reset()
        self.action_count = 0
        self.approved_plan = None
