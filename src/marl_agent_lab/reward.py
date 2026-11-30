"""Cost-first reward; retain official similarity separately."""
from decimal import Decimal

TICKS_PER_USD = 10_000_000_000


def task_reward(status, similarity, usage, *, pass_threshold=0.9, failure_penalty_usd=0.05):
    total = (usage or {}).get("total", {})
    metric = total.get("metrics", {}).get("cost_in_usd_ticks", {})
    ticks = metric.get("observed_sum")
    known = (isinstance(ticks, int) and not isinstance(ticks, bool) and ticks >= 0
             and metric.get("missing_calls") == 0 and total.get("failed_attempts") == 0)
    passed = status == "evaluated" and similarity is not None and similarity > pass_threshold
    penalty = Decimal(str(failure_penalty_usd)) if not passed else Decimal(0)
    cost = Decimal(ticks) / TICKS_PER_USD if known else None
    return {"passed": passed, "cost_ticks": ticks, "cost_usd": float(cost) if known else None,
            "failure_penalty_usd": float(penalty), "usable": known,
            "reward": float(-cost - penalty) if known else None}
