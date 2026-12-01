# MARL agent lab

This lab studies whether counterfactual feedback helps a Grok team solve Apple ToolSandbox tasks at lower API cost. The Planner proposes actions, the Verifier reviews them, and the Executor calls tools. Training changes their strategy prompts. The models, tools and execution rules are fixed within an experiment.

## Set up

Use the `marl-agent-lab` environment with ToolSandbox installed at the revision in [toolsandbox-revision.txt](toolsandbox-revision.txt). Install the local package from the repo root.

```sh
conda activate marl-agent-lab
python -m pip install -e '.[test]'
```

Set `XAI_API_KEY` and `XAI_MODEL` in `.env` or your shell for live runs. Live calls send benchmark conversations to xAI and incur charges. Use `python -m pytest` for offline tests.

## Prompt pilot

Preview the task batches, then try a single round with a search budget in US dollars.

```sh
python scripts/prompt_pilot.py search --dry-run
python scripts/prompt_pilot.py search --mode shared --rounds 1 --budget-usd 2
```

The designer picks one role, writes three candidate prompts and nominates a finalist after screening. The evaluator compares the finalist with the current prompts on a separate training batch. It adopts the edit only if the mean API cost per attempt falls by **at least 5%** and the audited pass rate stays at least as high. The audit checks the task outcome using state, tool results and the agent’s reply. Official ToolSandbox similarity is also recorded.

The pilot uses eight training tasks and three validation tasks from separate families. Validation measures how the resulting prompts behave and stays out of prompt design. The search cap covers training rollouts and designer calls. Validation is billed separately, and the last request can put spending over the cap.

Resume a stopped search in the same results directory. Completed work is reused, and prior observed spend counts towards the same budget. A timed-out request may still be billed, so earlier unknown charges remain visible. The designer’s default read timeout is 300 seconds. Use `--designer-timeout` to adjust it.

```sh
python scripts/prompt_pilot.py search --resume results/prompt_pilot_RUN_ID
```

Use `--mode credit` to give the designer feedback from reruns that restore one changed prompt to its original version while keeping the other prompts fixed. Use `calibrate` to measure rollout variation and compare saved Planner and Executor edits.

```sh
python scripts/prompt_pilot.py calibrate --archived-final path/to/saved/final --budget-usd 3
```

Pass the resulting `calibration.json` to a credit search with `--calibration-report`. See [the pilot protocol](CONTEXT.md#pilot-protocol) for experiment design and sources.

## Smoke test and official baseline

```sh
python scripts/smoke_test.py
python scripts/smoke_test.py --team --max-actions 8 --attempts 1
python scripts/run_baseline.py --split test --seed 68 --max-actions 8 --attempts 1
```

The smoke test runs one cellular settings task. The official baseline runs the 20 scenarios in the stored test split and reports ToolSandbox similarity. Use `--split train` or `--split validation` for the other [stored splits](data/). Some related variants cross those splits. The [legacy optimiser](scripts/legacy/optimise_prompts.py) reproduces the earlier training workflow using its [local config](scripts/legacy/optimisation.json).

## Read the results

Live runs print their output path under `results/`. In a pilot run, start with `status.json`, `decisions.json`, `validation_comparison.json` and `expenditure.json`. In an official baseline, start with `summary.jsonl` and `usage.json`. Each rollout has an `events.jsonl` trace with the calls and messages needed to diagnose a failure.
