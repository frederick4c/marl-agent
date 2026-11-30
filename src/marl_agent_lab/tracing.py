"""Append structured events while keeping configured credentials out of logs."""
import json
from datetime import datetime, timezone
from pathlib import Path


# Fields are summed independently: cached and reasoning tokens are components,
# not additional tokens to add to the provider's total.
USAGE_FIELDS = {
    "prompt_tokens": ("prompt_tokens",),
    "cached_prompt_tokens": ("prompt_tokens_details", "cached_tokens"),
    "completion_tokens": ("completion_tokens",),
    "reasoning_tokens": ("completion_tokens_details", "reasoning_tokens"),
    "total_tokens": ("total_tokens",),
    "cost_in_usd_ticks": ("cost_in_usd_ticks",),
}


def summarise_usage(events):
    """Aggregate observed usage without treating missing values as zero."""
    groups = {"total": [] , "team": []}
    roles = {}
    for event in events:
        if event.get("event") not in ("api_call", "api_error"):
            continue
        role = event.get("role", "unknown")
        groups["total"].append(event)
        if role != "user_simulator":
            groups["team"].append(event)
        roles.setdefault(role, []).append(event)

    def summarise(items):
        calls = [e for e in items if e.get("event") == "api_call"]
        errors = len(items) - len(calls)
        metrics = {}
        for name, path in USAGE_FIELDS.items():
            values = []
            for event in calls:
                value = event.get("usage")
                for key in path:
                    value = value.get(key) if isinstance(value, dict) else None
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values.append(value)
            metrics[name] = {"observed_sum": sum(values) if values else None,
                             "reported_calls": len(values),
                             "missing_calls": len(calls) - len(values)}
        return {"successful_calls": len(calls), "failed_attempts": errors,
                "complete": errors == 0 and all(v["missing_calls"] == 0 for v in metrics.values()),
                "metrics": metrics}

    return {"total": summarise(groups["total"]), "team": summarise(groups["team"]),
            "by_role": {role: summarise(items) for role, items in sorted(roles.items())}}


class JsonlTrace:
    def __init__(self, path: Path, secret: str):
        self.path, self.secret = path, secret
        self.usage_events = []
        path.parent.mkdir(parents=True, exist_ok=True)

    def _redact(self, value):
        if isinstance(value, str):
            return value.replace(self.secret, "[REDACTED]") if self.secret else value
        if isinstance(value, list):
            return [self._redact(v) for v in value]
        if isinstance(value, dict):
            return {k: self._redact(v) for k, v in value.items()}
        return value

    def emit(self, event, **fields):
        record = self._redact({"event": event, "timestamp": datetime.now(timezone.utc).isoformat(), **fields})
        if event in ("api_call", "api_error"):
            self.usage_events.append({key: record.get(key) for key in ("event", "role", "usage")})
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def write_usage_summary(self):
        summary = summarise_usage(self.usage_events)
        (self.path.parent / "usage.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
