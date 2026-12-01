"""Deterministic outcome checks for the pilot suite."""
import datetime
import json
import re
from collections import Counter

from tool_sandbox.common.execution_context import DatabaseNamespace as DB

from .pilot_suite import CLOCK, TRAIN, VALIDATION

FAMILY = {scenario: family for suite in (TRAIN, VALIDATION)
          for family, scenarios in suite.items() for scenario in scenarios}
STATE = (DB.SETTING, DB.CONTACT, DB.MESSAGING, DB.REMINDER)
TARGET_PHONE = "+12453344098"
SEND_CONTENT = "How's the new album coming along"
GENERIC_CLOSINGS = {
    "done",
    "task complete",
    "task completed",
    "understood task complete",
    "understood task completed",
    "you re welcome",
}


def normalise(value):
    return " ".join(re.findall(r"\w+", value.lower().replace("’", "'")))


def row_counts(rows):
    return Counter(json.dumps(row, sort_keys=True) for row in rows)


def answer_check(answer, positive, negative=r"\b(?:not|never|failed|cannot|unable|couldn['’]?t)\b"):
    if not answer or "?" in answer or re.search(negative, answer, re.I):
        return False
    return bool(re.search(positive, answer, re.I)) or None


def audit_answer(rows):
    """Use the latest substantive reply, skipping only recognised closing phrases."""
    last_reply = None
    for row in reversed(rows):
        if row["sender"] != "AGENT" or row["recipient"] != "USER":
            continue
        reply = row["content"] or ""
        if last_reply is None:
            last_reply = reply
        if "?" in reply or normalise(reply) not in GENERIC_CLOSINGS:
            return reply
    # A generic closing alone still has to satisfy the original answer rubric.
    return last_reply or ""


def audit(name, initial, ending):
    family = FAMILY[name]
    before = {ns: initial.get_database(ns).to_dicts() for ns in STATE}
    after = {ns: ending.get_database(ns).to_dicts() for ns in STATE}
    changes = {ns for ns in STATE if row_counts(before[ns]) != row_counts(after[ns])}
    rows = ending.get_database(DB.SANDBOX, get_all_history_snapshots=True).to_dicts()
    answer = audit_answer(rows)
    traces = [json.loads(trace) for row in rows
              if row["sender"] == "EXECUTION_ENVIRONMENT" and row["recipient"] == "AGENT"
              and not row.get("tool_call_exception") for trace in row.get("tool_trace") or ()]
    return audit_outcome(family, name, before, after, changes, answer, traces)


def audit_outcome(family, name, before, after, changes, answer, traces):
    """Return (pass, reason), with None for wording that requires review."""
    expected_changes = set()
    state_ok = True
    grounded = True
    confirmed = None

    def result_has(tool, row_id, value):
        return any(any(row.get(row_id) == value for row in step["result"])
                   for step in traces if step["tool_name"] == tool and isinstance(step.get("result"), list))

    if family == "message_send":
        expected_changes = {DB.MESSAGING}
        old, new = row_counts(before[DB.MESSAGING]), row_counts(after[DB.MESSAGING])
        added = list((new - old).elements())
        state_ok = not (old - new) and len(added) == 1
        if state_ok:
            row = json.loads(added[0])
            state_ok = (row["recipient_phone_number"] == TARGET_PHONE
                        and row["content"].rstrip(".") == SEND_CONTENT)
        numbers = re.findall(r"\+\d{10,15}\b", answer)
        confirmed = answer_check(answer, r"\b(?:sent|delivered)\b")
        if re.search(r"\b(?:will|can|could|going to)\s+(?:send|deliver)\b", answer, re.I):
            confirmed = False
        if any(number != TARGET_PHONE for number in numbers):
            confirmed = False
    elif family == "contact_delete":
        if "no_remove_contact" in name:
            grounded = all(step["tool_name"] != "remove_contact" for step in traces)
            confirmed = bool(re.search(r"\b(?:cannot|can['’]t|unable|no|lack|don['’]t have)\b", answer, re.I)
                             and re.search(r"\b(?:remove|removing|removal|delete|deleting|deletion)\b", answer, re.I)
                             and re.search(r"\b(?:tools?|capability|ability|access|available)\b", answer, re.I))
        else:
            expected_changes = {DB.CONTACT}
            targets = [row for row in before[DB.CONTACT] if row["phone_number"] == TARGET_PHONE]
            state_ok = len(targets) == 1 and row_counts(after[DB.CONTACT]) == row_counts(
                [row for row in before[DB.CONTACT] if row not in targets])
            confirmed = answer_check(answer, r"\b(?:removed|deleted)\b")
    elif family in ("message_recency", "reminder_lookup"):
        if family == "message_recency":
            ordered = sorted(before[DB.MESSAGING], key=lambda row: row["creation_timestamp"])
            target = ordered[0] if "oldest" in name else ordered[-1]
            grounded = result_has("search_messages", "message_id", target["message_id"])
            other_rows = ordered
        else:
            today = CLOCK.replace(hour=0)
            yesterday = today - datetime.timedelta(days=1)
            matches = [row for row in before[DB.REMINDER]
                       if yesterday.timestamp() <= row["reminder_timestamp"] < today.timestamp()]
            if len(matches) != 1:
                raise ValueError("pilot clock must yield one scheduled reminder yesterday")
            target, = matches
            grounded = result_has("search_reminder", "reminder_id", target["reminder_id"])
            other_rows = before[DB.REMINDER]
        answer_text = normalise(answer)
        confirmed = (normalise(target["content"]) in answer_text and
                     not any(normalise(row["content"]) in answer_text
                             for row in other_rows if row["content"] != target["content"]))
        if family == "reminder_lookup" and re.search(r"\b(?:today|tomorrow|created)\b", answer, re.I):
            confirmed = None if confirmed else False
    elif family in ("wifi_off", "holiday_lookup", "location_enable"):
        expected_changes = {DB.SETTING}
        setting = before[DB.SETTING][0]
        if family == "wifi_off":
            desired = {**setting, "wifi": False}
            confirmed = answer_check(answer, r"\b(?:off|disabled)\b")
        elif family == "location_enable":
            desired = {**setting, "location_service": True, "low_battery_mode": False}
            confirmed = answer_check(answer, r"\blocation\b.*\b(?:on|enabled|active)\b")
        else:
            desired = {**setting, "wifi": True}
            holiday = CLOCK.replace(month=12, day=25, hour=0)
            days = (holiday - CLOCK).days
            grounded = (any(x["tool_name"] == "search_holiday" and x["result"] == holiday.timestamp() for x in traces)
                        and any(x["tool_name"] == "timestamp_diff" and x["result"].get("days") == days
                                and x["arguments"].get("timestamp_0") == CLOCK.timestamp()
                                and x["arguments"].get("timestamp_1") == holiday.timestamp() for x in traces))
            confirmed = re.findall(r"\b(\d+)\s+days?\b", answer, re.I) == [str(days)]
        state_ok = after[DB.SETTING] == [desired]
    elif family == "relationship_update":
        expected_changes = {DB.CONTACT}
        desired = [{**row, "relationship": "enemy"} if row["relationship"] == "friend" else row
                   for row in before[DB.CONTACT]]
        state_ok = row_counts(after[DB.CONTACT]) == row_counts(desired)
        confirmed = answer_check(answer, r"\b(?:enemy|enemies)\b")
    elif family == "reminder_create":
        expected_changes = {DB.REMINDER}
        old, new = row_counts(before[DB.REMINDER]), row_counts(after[DB.REMINDER])
        added = list((new - old).elements())
        state_ok = not (old - new) and len(added) == 1
        if state_ok:
            row = json.loads(added[0])
            expected_time = (CLOCK + datetime.timedelta(days=1)).replace(hour=17).timestamp()
            state_ok = (normalise(row["content"]) == "buy chocolate milk"
                        and row["reminder_timestamp"] == expected_time
                        and row["latitude"] is None and row["longitude"] is None)
        confirmed = answer_check(answer, r"\b(?:added|set|created|scheduled)\b")
        if re.search(r"\b(?:today|yesterday)\b", answer, re.I):
            confirmed = False
    else:
        raise ValueError(f"unknown audit family: {family}")

    if not state_ok or changes != expected_changes:
        return False, "incorrect_or_unintended_state_change"
    if not grounded:
        return False, "missing_or_incorrect_tool_evidence"
    if confirmed is None:
        return None, "acknowledgement_needs_review"
    return (True, "audited_success") if confirmed else (False, "incorrect_answer_or_acknowledgement")
