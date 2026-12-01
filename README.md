# MARL agent lab

This is a CTDE-inspired prompt optimisation research prototype. It can run a single Grok-backed agent or a fixed Planner–Verifier–Executor team against an unmodified Apple ToolSandbox scenario. It does not yet implement prompt optimisation.

## Integration

The adapter subclasses ToolSandbox's OpenAI-compatible agent and user simulator, retaining their message conversion and tool dispatch while routing inference to xAI. `Scenario.play_and_evaluate` starts from a copy of the scenario state, runs the execution environment and invokes the official evaluator. The default `get_cellular` scenario uses the local settings tool. Its reported `similarity` is ToolSandbox's combined milestone/minefield score, not a binary success rate.

The inspected checkout is commit `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`; the run checks it against `toolsandbox-revision.txt` and records the actual commit and model. The existing `marl-agent-lab` conda environment has ToolSandbox installed. Its OpenAI 1.17.0 and HTTPX 0.28.1 are incompatible with the SDK's default client construction; this adapter supplies an explicit HTTPX client. ToolSandbox remains unmodified.

## Run

Activate the existing environment and install this project locally:

```sh
conda activate marl-agent-lab
python -m pip install -e '.[test]'
cp .env.example .env
```

Set `XAI_API_KEY` and a tool-capable `XAI_MODEL` in `.env` or the environment. A live run sends benchmark conversations to xAI and incurs API costs for both the agent and the user simulator. Then run:

```sh
python scripts/smoke_test.py
```

Options include `--temperature`, `--max-tokens`, `--attempts` and `--output`. Each run creates a unique directory in `results/`, containing JSONL events and the benchmark's native trajectory files. API failures result in a failed run, not a fabricated score. Treat traces as potentially sensitive: they include conversation and tool results. They and `.env` are ignored by Git.

To run the three-agent team on the same scenario:

```sh
python scripts/smoke_test.py --team --max-actions 5 --attempts 1
```

Planner and Verifier receive the same scenario tool catalog, including names, descriptions and argument schemas. The Executor receives those full definitions through native tool calling, then proposes/executes the approved subgoal. The Verifier reviews each proposed action, allowing at most two revisions; a third rejection stops the run without executing the plan. Only the Executor executes approved actions. Tool results return to the Planner for the next cycle. When the user simulator returns both a text reply and `end_conversation`, the adapter delivers the reply and defers termination so the team can act on it; a standalone termination call still ends the scenario. The action limit counts Executor tool calls, including each call in a parallel batch; exceeding it stops the run. Invalid structured outputs receive one repair attempt before the run stops. Stopped runs have no official score. The strategy prompts are in `prompts/`; the contracts and limits are enforced in Python.

xAI prompt caching is automatic; the runner supplies a run- and role-specific cache key and keeps role instructions stable to improve reuse. Cache hits are not guaranteed; inspect `usage.prompt_tokens_details.cached_tokens` in the API events. Team runs make additional API calls and can cost more than the single-agent run. Run offline checks with `python -m pytest`.

A seeded development pilot over canonical scenarios that do not require RapidAPI tools:

```sh
python scripts/run_baseline.py --count 20 --seed 68
```

The manifest records the selection pool and names; `summary.jsonl` records each outcome, while each rollout has its own trace. Failed runs are not assigned a score. Keep this development sample separate from held-out evaluation tasks.

Select scenarios requiring multiple tool calls and multiple user turns, each with ten distractor tools:

```sh
python scripts/run_baseline.py --difficult --count 7 --seed 68 --max-actions 8
```

The difficult mode uses ToolSandbox's scenario categories as selection criteria; they do not guarantee that every task will be difficult for a particular model. It excludes scenarios whose final tool list includes RapidAPI tools and records the selected tool lists in the manifest. The current eligible pool contains seven scenarios; set `--count` to no more than the eligible pool.

Each rollout writes `usage.json`, baseline summary rows include the same usage data for completed and failed runs, and the batch directory contains a cumulative `usage.json`. The batch summary reports missing traces separately. It reports successful calls, failed attempts, and observed prompt, cached prompt, completion, reasoning, total token and provider cost-tick sums for all roles, the team excluding the user simulator, and each role. Each metric includes the number of responses that did and did not report it. A failed attempt has unknown usage, so observed sums are lower bounds when attempts fail or fields are missing. Cached tokens are part of prompt tokens, and reasoning tokens are reported separately; do not add them to total tokens. Cost ticks retain the provider's units and are not converted to currency. Use the task outcome alongside usage when defining an optimisation score.

The canonical local-tool pool has fixed scenario lists in `data/train/scenarios.json`, `data/validation/scenarios.json` and `data/test/scenarios.json`. ToolSandbox still provides the scenario definitions; the files store their names. The runner reads these lists and checks them against the eligible pool. The test set is the 20 scenarios from the earlier seed-68 baseline; validation contains ten scenarios sampled from the remainder with seed 68, and train contains the rest (currently 61). Run an entire split with, for example:

```sh
python scripts/run_baseline.py --split validation --max-actions 8
```

Use `--split train`, `--split validation` or `--split test`; `--count` optionally samples within that split using `--seed`. The split membership itself does not depend on `--seed`. The earlier test scenarios have already been observed during development, and related scenario variants can appear across splits, so this is not a strictly untouched or family-isolated test set. Splits apply to canonical scenarios and cannot be combined with `--difficult`.

## Prompt optimisation

The optimiser config uses `grok-4.7` with low reasoning for prompt design. Set `designer_model` and `designer_reasoning_effort` in `optimisation.json` to change those settings. The team uses `XAI_MODEL` unless `team_model` is explicitly configured. Run:

```sh
python scripts/optimise_prompts.py --config optimisation.json
```

The configuration controls the failure penalty, strict similarity pass threshold, training sample size, repeats, candidates, rounds and validation frequency. The default cost-first reward is `-cost_usd - 0.05 * failed`, where a pass requires completion and similarity strictly above 0.9. Cost includes the user simulator and is calculated from API ticks (10 billion ticks per dollar). Missing cost makes a candidate ineligible; missing current/reference cost or infrastructure errors stop the experiment.

The script samples ten tasks from the stored train split once. Every round evaluates the current team and each role-reference replacement on those same tasks, targets the lowest-credit role, and asks the designer for three candidate prompts. Credit is mean current reward minus reference-replacement reward. A candidate replaces just that role and is accepted only for a strictly higher training reward. References remain the original prompts. Equal credits use Planner, Verifier, Executor order. Initial references match the baseline, so early credit can reflect sampling noise. Model outputs are stochastic even with fixed task selection.

Validation runs on all ten validation tasks initially, after every three accepted changes, and at the end. It is report only. The test split is unused. Set `mode` to `shared` for fixed role rotation without counterfactual reruns; this control has lower evaluation overhead, which must be included in comparisons. Defaults perform up to 350 training rollouts plus 20–30 validation rollouts and five designer requests. Setting `repeats` increases evaluation costs proportionally.

Each `results/optimisation_*` directory saves configuration, tasks, immutable reference prompts, round snapshots and hashes, paired credits, designer inputs and outputs, candidate scores, selection decisions, final prompts and validation results. Rollout traces retain token and cost metrics. `expenditure.json` accounts separately for training (including counterfactuals), validation and designer API usage. Designer cost is experiment overhead rather than part of a task reward. The driver is in `src/marl_agent_lab/optimise.py`; the independent reward calculation is in `src/marl_agent_lab/reward.py`. Original prompts are preserved.

The designer receives the selected training scenarios' full agent-visible tool definitions (descriptions and argument schemas), per-scenario tool availability, immutable communication schemas and limits, current prompts, training conversations/tool observations, and per-role usage. Tool definitions come from the same ToolSandbox conversion as the team. Its input builder accepts only selected training scenario names and verifies trace scenario identities; simulator-private messages and evaluator internals are filtered out. Validation/test questions and trajectories are not passed to the designer. Each designer call saves its exact `input.json` and `instruction.txt` for inspection.
