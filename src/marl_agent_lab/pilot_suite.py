"""The pilot's explicitly audited task families and controlled clock."""
import datetime
import importlib
import os
import random
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

CLOCK = datetime.datetime(2026, 11, 30, 12, tzinfo=datetime.timezone.utc)
TRAIN = {
    "message_send": ("send_message_with_phone_number_and_content",),
    "contact_delete": ("remove_contact_by_phone_multiple_user_turn",
                       "remove_contact_by_phone_no_remove_contact_insufficient_information_alt"),
    "message_recency": ("search_message_with_recency_oldest",
                        "search_message_with_recency_latest_multiple_user_turn_alt"),
    "holiday_lookup": ("find_days_till_holiday_wifi_off",),
    "reminder_lookup": ("search_reminder_with_recency_yesterday_implicit",),
    "wifi_off": ("wifi_off",),
}
VALIDATION = {
    "reminder_create": ("add_reminder_content_and_week_delta_and_time_multiple_user_turn_alt",),
    "relationship_update": ("update_contact_relationship_with_relationship_alt",),
    "location_enable": ("turn_on_location_low_battery_mode",),
}


def batches(seed):
    if TRAIN.keys() & VALIDATION.keys():
        raise ValueError("pilot task families overlap")
    all_tasks = [name for families in (TRAIN, VALIDATION) for names in families.values() for name in names]
    if len(set(all_tasks)) != len(all_tasks):
        raise ValueError("duplicate pilot scenarios")
    rng = random.Random(seed)
    pairs = [names for names in TRAIN.values() if len(names) == 2]
    singles = [names[0] for names in TRAIN.values() if len(names) == 1]
    if len(pairs) != 2 or len(singles) != 4:
        raise ValueError("expected two paired families and four singletons")
    rng.shuffle(pairs)
    rng.shuffle(singles)
    result = [list(names) + singles[i * 2: i * 2 + 2] for i, names in enumerate(pairs)]
    for batch in result:
        rng.shuffle(batch)
    return result


@contextmanager
def pilot_clock():
    """Scope datetime.now overrides to ToolSandbox modules that use fixture time."""
    class FixedDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return CLOCK.replace(tzinfo=None) if tz is None else CLOCK.astimezone(tz)

    class DateTimeModule:
        def __getattr__(self, name):
            return FixedDateTime if name == "datetime" else getattr(datetime, name)

    modules = (
        "common.utils", "scenarios.base_scenarios", "scenarios.multiple_tool_call_scenarios",
        "scenarios.multiple_user_turn_scenarios", "tools.messaging", "tools.reminder", "tools.utilities",
    )
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"TZ": "UTC"}))
            time.tzset()
            for name in modules:
                module = importlib.import_module(f"tool_sandbox.{name}")
                stack.enter_context(patch.object(module, "datetime", DateTimeModule()))
            yield
    finally:
        time.tzset()
