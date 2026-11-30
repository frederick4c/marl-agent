#!/usr/bin/env python3
"""Run a reproducible sample of canonical, local-tool scenarios."""
import argparse
import json
import os
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from marl_agent_lab.smoke import ROOT, run, revision
from marl_agent_lab.tracing import summarise_usage
from marl_agent_lab.splits import load_splits

from marl_agent_lab.scenarios import select_scenarios, EXTERNAL_TOOLS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--split", choices=("train", "validation", "test"), help="use a fixed canonical scenario split")
    parser.add_argument("--difficult", action="store_true", help="select multi-tool, multi-turn scenarios with ten distractors")
    parser.add_argument("--seed", type=int, default=68)
    parser.add_argument("--max-actions", type=int, default=5)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    key, model = os.getenv("XAI_API_KEY"), os.getenv("XAI_MODEL")
    if not key or not model:
        parser.error("set XAI_API_KEY and XAI_MODEL")
    if args.split and args.difficult:
        parser.error("--split applies to canonical scenarios and cannot be combined with --difficult")
    scenarios, candidates = select_scenarios(args.seed, args.difficult)
    if args.split:
        candidates = load_splits(ROOT / "data", candidates)[args.split]
    count = args.count if args.count is not None else (len(candidates) if args.split else 20)
    if count < 1 or count > len(candidates):
        parser.error(f"count must be between 1 and {len(candidates)}")
    selected = random.Random(args.seed).sample(candidates, count)
    batch_dir = args.output / ("baseline_" + uuid.uuid4().hex)
    batch_dir.mkdir(parents=True)
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
                "selection": "sorted canonical scenarios with no RapidAPI tools; Python random.sample",
                "candidate_count": len(candidates), "selected": selected, "model": model,
                "toolsandbox_commit": revision(), "max_actions": args.max_actions, "attempts": args.attempts}
    if args.split:
        manifest.update({"split": args.split, "split_source": f"data/{args.split}/scenarios.json",
                         "selection": "fixed canonical split; Python random.sample"})
    if args.difficult:
        manifest.update({"selection": "multi-tool, multi-user-turn, ten distractors; no RapidAPI tools; Python random.sample",
                         "mode": "difficult", "category_filters": ["multiple_tool_call", "multiple_user_turn"],
                         "distractor_count": 10,
                         "selected_tool_lists": {name: scenarios[name].starting_context.tool_allow_list
                                                 for name in selected}})
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary_path = batch_dir / "summary.jsonl"
    print(f"Batch: {batch_dir}; selected {len(selected)} of {len(candidates)} scenarios", flush=True)
    batch_events = []
    missing_traces = 0
    for index, name in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {name}", flush=True)
        run_id = uuid.uuid4().hex
        run_dir = batch_dir / run_id
        try:
            run_dir, score = run(key, model, batch_dir, team=True, max_actions=args.max_actions,
                                 attempts=args.attempts, scenario_name=name, scenario_instance=scenarios[name], run_id=run_id)
            outcome = {"scenario": name, "status": "evaluated", "similarity": score, "run_dir": str(run_dir)}
        except Exception as exc:
            outcome = {"scenario": name, "status": "failed", "error_type": type(exc).__name__, "run_dir": str(run_dir)}
        usage_path = run_dir / "usage.json"
        outcome["usage"] = json.loads(usage_path.read_text()) if usage_path.exists() else None
        with summary_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(outcome) + "\n")
        events_path = run_dir / "events.jsonl"
        if events_path.exists():
            with events_path.open(encoding="utf-8") as stream:
                batch_events.extend(event for event in (json.loads(line) for line in stream)
                                    if event.get("event") in ("api_call", "api_error"))
        else:
            missing_traces += 1
        batch_usage = summarise_usage(batch_events)
        batch_usage.update({"attempted_runs": index, "missing_traces": missing_traces})
        (batch_dir / "usage.json").write_text(json.dumps(batch_usage, indent=2) + "\n")
        print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
