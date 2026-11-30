"""Reproducible scenario splits for the canonical local-tool pool."""
import json
import random
from pathlib import Path

# Fixed from baseline_debe8bd4fd2f4a5b85080ef0ea21d223/manifest.json.
TEST_SCENARIOS = (
    'search_reminder_with_creation_recency_yesterday',
    'update_contact_relationship_with_relationship_twice_multiple_user_turn',
    'search_reminder_with_recency_upcoming_implicit',
    'find_days_till_holiday',
    'send_message_with_contact_content_cellular_off_multiple_user_turn_alt',
    'send_message_with_contact_content_cellular_off_insufficient_information',
    'modify_reminder_with_recency_latest',
    'search_message_with_recency_oldest_multiple_user_turn_alt',
    'search_reminder_with_creation_recency_yesterday_implicit',
    'modify_reminder_with_recency_latest_insufficient_information',
    'update_contact_relationship_with_relationship_alt',
    'remove_contact_by_phone_no_search_contacts_insufficient_information',
    'search_name_with_relationship',
    'search_reminder_with_recency_yesterday_insufficient_information_implicit',
    'remove_reminder_with_recency_latest_alt',
    'find_days_till_holiday_wifi_off_multiple_user_turn',
    'turn_on_wifi_low_battery_mode',
    'find_days_till_holiday_alt',
    'add_reminder_content_and_week_delta_and_time',
    'search_reminder_with_recency_yesterday_insufficient_information',
)
VALIDATION_SEED = 68
VALIDATION_COUNT = 10


def split_scenarios(candidates):
    """Return sorted, disjoint split names for the current canonical pool."""
    names = list(candidates)
    pool = set(names)
    if len(pool) != len(names):
        raise ValueError("candidate scenario names must be unique")
    missing = set(TEST_SCENARIOS) - pool
    if missing:
        raise ValueError(f"baseline test scenarios missing from candidate pool: {sorted(missing)}")
    remaining = sorted(pool - set(TEST_SCENARIOS))
    if len(remaining) < VALIDATION_COUNT:
        raise ValueError("not enough remaining scenarios for validation")
    validation = set(random.Random(VALIDATION_SEED).sample(remaining, VALIDATION_COUNT))
    return {"train": sorted(set(remaining) - validation),
            "validation": sorted(validation), "test": sorted(TEST_SCENARIOS)}


def load_splits(data_dir, candidates):
    """Read stored scenario lists and check them against the eligible pool."""
    pool = list(candidates)
    if len(pool) != len(set(pool)):
        raise ValueError("candidate scenario names must be unique")
    splits = {}
    seen = set()
    for name in ("train", "validation", "test"):
        path = Path(data_dir) / name / "scenarios.json"
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
            raise ValueError(f"invalid scenario list: {path}")
        if len(entries) != len(set(entries)) or seen.intersection(entries):
            raise ValueError(f"duplicate scenario in stored splits: {path}")
        seen.update(entries)
        splits[name] = entries
    missing, extra = set(pool) - seen, seen - set(pool)
    if missing or extra:
        raise ValueError(f"stored splits do not match eligible scenarios: missing={sorted(missing)}, extra={sorted(extra)}")
    return splits
