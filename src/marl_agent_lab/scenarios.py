"""Canonical and augmented local-tool scenario discovery."""
import random
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.common.execution_context import ScenarioCategories
from tool_sandbox.scenarios import named_scenarios
from tool_sandbox.scenarios.single_tool_call_scenarios import named_single_tool_call_scenarios
from tool_sandbox.scenarios.multiple_tool_call_scenarios import named_multiple_tool_call_scenarios
from tool_sandbox.scenarios.multiple_user_turn_scenarios import named_multiple_user_turn_scenarios
from tool_sandbox.scenarios.insufficient_information_scenarios import named_insufficient_information_scenarios

# These tools call RapidAPI; this pilot targets the xAI API and local sandbox only.
EXTERNAL_TOOLS = {"search_lat_lon", "search_location_around_lat_lon", "search_stock", "search_weather_around_lat_lon", "convert_currency"}


def select_scenarios(seed, difficult=False):
    if difficult:
        # ToolSandbox shuffles augmented tool lists with the global RNG.
        state = random.getstate()
        try:
            random.seed(seed)
            scenarios = named_scenarios(ToolBackend.DEFAULT)
        finally:
            random.setstate(state)
        required = {ScenarioCategories.MULTIPLE_TOOL_CALL,
                    ScenarioCategories.MULTIPLE_USER_TURN,
                    ScenarioCategories.TEN_DISTRACTION_TOOLS}
        scenarios = {name: scenario for name, scenario in scenarios.items()
                     if name.endswith("_10_distraction_tools")
                     and required.issubset(scenario.categories)}
    else:
        scenarios = {}
        for factory in (named_single_tool_call_scenarios, named_multiple_tool_call_scenarios,
                        named_multiple_user_turn_scenarios, named_insufficient_information_scenarios):
            group = factory(ToolBackend.DEFAULT)
            if set(group) & set(scenarios):
                raise ValueError("duplicate scenario names")
            scenarios.update(group)
    candidates = sorted(name for name, scenario in scenarios.items()
                        if scenario.starting_context.tool_allow_list is not None
                        and not EXTERNAL_TOOLS.intersection(scenario.starting_context.tool_allow_list))
    return scenarios, candidates

