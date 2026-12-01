"""Immutable contracts between the team roles."""
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Plan(Contract):
    decision: Literal["act", "finish"]
    goal: str = Field(min_length=1, max_length=500, description="High-level subgoal; leave tool selection and arguments to the Executor.")
    constraints: Tuple[str, ...] = Field(max_length=8, description="Relevant task constraints, stated concisely.")
    intended_outcome: str = Field(min_length=1, max_length=500, description="What the action should establish or accomplish.")
    final_response: Optional[str] = Field(description="Answer or clarification for the user when finishing; otherwise null.")

    @model_validator(mode="after")
    def check_decision(self):
        if not self.goal.strip() or not self.intended_outcome.strip():
            raise ValueError("goal and intended_outcome must be non-empty")
        if self.decision in ("clarify", "finish") and (not self.final_response or not self.final_response.strip()):
            raise ValueError(f"{self.decision} requires a nonblank final_response")
        if self.decision == "act" and self.final_response is not None:
            raise ValueError("act requires a null final_response")
        return self


class PilotPlan(Plan):
    decision: Literal["act", "clarify", "finish"]
    final_response: Optional[str] = Field(
        description="Nonblank question on clarify, nonblank answer on finish, null on act."
    )


class Review(Contract):
    approved: bool
    issues: Tuple[str, ...] = Field(max_length=8, description="Concise reasons for rejecting a plan.")
    suggested_corrections: Tuple[str, ...] = Field(max_length=8, description="Concise feedback for the Planner.")


class Observation(Contract):
    tool_name: Optional[str]
    result: str
    error: Optional[str]
    tool_trace: Tuple[str, ...]


class ToolCapability(Contract):
    name: str
    description: str
    parameters: dict


class PlannerInput(Contract):
    available_tools: Tuple[ToolCapability, ...]
    task_instructions: Tuple[str, ...]
    user_messages: Tuple[str, ...]
    observations: Tuple[Observation, ...]
    feedback: Optional[Review]


class VerifierInput(Contract):
    available_tools: Tuple[ToolCapability, ...]
    task_instructions: Tuple[str, ...]
    user_messages: Tuple[str, ...]
    observations: Tuple[Observation, ...]
    plan: Plan


class Candidate(Contract):
    rationale: str = Field(min_length=1, max_length=1000)
    prompt: str = Field(min_length=1, max_length=20000)
