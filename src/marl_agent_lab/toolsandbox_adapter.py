"""Bridge the benchmark roles to the shared Grok inference client."""
from copy import deepcopy
from uuid import uuid4

from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
from tool_sandbox.roles.openai_api_user import OpenAIAPIUser


class _GrokRole:
    def __init__(self, llm):
        self.llm = llm
        self._tool_ids = {}

    def model_inference(self, openai_messages, openai_tools):
        # ToolSandbox uses call IDs as Python variables. Use unique identifiers
        # inside its context, but send the original IDs back to xAI.
        messages = deepcopy(openai_messages)
        for message in messages:
            for call in message.get("tool_calls", []):
                call["id"] = self._tool_ids.get(call["id"], call["id"])
            if "tool_call_id" in message:
                call_id = message["tool_call_id"]
                message["tool_call_id"] = self._tool_ids.get(call_id, call_id)
        response = self.llm.complete(self.grok_role, messages, openai_tools)
        response = response.model_copy(deep=True)
        for call in response.choices[0].message.tool_calls or []:
            safe_id = "call_" + uuid4().hex
            self._tool_ids[safe_id] = call.id
            call.id = safe_id
        return response

    def reset(self):
        self._tool_ids.clear()


class GrokAgent(_GrokRole, OpenAIAPIAgent):
    grok_role = "agent"


class GrokUser(_GrokRole, OpenAIAPIUser):
    grok_role = "user_simulator"

    def model_inference(self, openai_messages, openai_tools):
        response = super().model_inference(openai_messages, openai_tools)
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        termination_calls = [call for call in tool_calls if call.function.name == "end_conversation"]
        if message.content and message.content.strip() and termination_calls:
            # ToolSandbox's user role drops text whenever a response has tool calls.
            # Deliver the simulator's reply first; it can end the conversation after
            # the agent has had a chance to respond to that information.
            message.tool_calls = [call for call in tool_calls if call.function.name != "end_conversation"] or None
            self.llm.emit("termination_deferred", role=self.grok_role,
                          reason="response_contains_text", deferred_count=len(termination_calls))
        return response
