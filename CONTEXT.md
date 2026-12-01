# Project context

## Research question

Does counterfactual credit help a prompt designer reduce API cost at comparable task reliability? The Planner, Verifier and Executor cooperate on a common team outcome. The optimiser changes one strategy prompt at a time. The agents keep their local observations, contracts and permissions during execution. This is black-box prompt search with centralised evaluation.

## Pilot protocol

Use [the pilot CLI](scripts/prompt_pilot.py) to calibrate saved prompts or run a shared-reward or credit-guided search. Run with `--dry-run` to inspect the selected cases first. The CLI is the source for defaults and arguments. For the original training protocol, use the [legacy optimiser](scripts/legacy/optimise_prompts.py) and its [config](scripts/legacy/optimisation.json).

- **Runtime.** The pilot gives the Planner distinct act, clarify and finish decisions. The Verifier approves actions before execution. A missing Executor tool call gets one retry and, if still blocked, one replan. Recovery adds no automatic repeat of a successful write. Tool descriptions include runtime preconditions because the JSON schema alone does not capture requirements such as search filters. The pilot fixes the ToolSandbox clock and time zone so relative-date comparisons share the same starting conditions.
- **Audit.** [The pilot suite](src/marl_agent_lab/pilot_suite.py) groups variants by task family. [Deterministic audits](src/marl_agent_lab/pilot_audit.py) check state changes, grounded answers and explained refusals. ToolSandbox similarity and the original failure-penalty reward remain in rollout records for comparison. Unrecognised wording is flagged for review where the audit supports that distinction. An incomplete audit or unknown billing prevents promotion.
- **Search.** Both arms start from the original prompts. The designer selects a role, proposes edits and nominates a finalist using training evidence. The evaluator measures fresh paired trials and confirms the finalist only when mean attempt cost drops at least 5% with no observed audited pass loss. The separate confirmation batch reduces selection on rollout noise. Validation is report only and its questions, traces and scores stay out of the designer payload.
- **Credit.** The credit arm gives the designer paired differences in cost and audited success when one changed role's prompt is restored to the original. The other roles retain their current prompts, and the episode runs from the same initial state. Identical prompts have zero substitution effect. Deliberate repeats of the original prompts measure noise. The shared arm uses the same confirmation rule and receives the same kind of team and trajectory evidence.
- **Cost.** The objective includes all calls in each rollout, including the user simulator. Search spend includes screening, confirmation, credit and designer calls. The CLI checks observed spend before each request, which can overshoot by the final in-flight charge. Validation has a fixed rollout count and is accounted for separately. The experiment directory records prompt versions, paired results, audit reasons and expenditure.

## Why the protocol changed

The November 30 experiment accepted three prompt edits, but initial and final validation each passed 8/10 and total API cost rose from $0.2152 to $0.2561. The two validation evaluations of the same final prompt set passed 7/10 and 8/10. Ten of fifteen counterfactual batches used identical prompt sets and cost $1.58. The direct-send scenario achieved the intended database write on all 35 training rollouts, while every official score fell below the 0.9 threshold. The audit separates this wording effect from errors such as using today's bounds to answer a request about yesterday.

Local evidence is in the archived optimisation run under results/optimisation_5e7685324ac24152859d66507f64dea7. Read decisions.json for role selections and prompt changes, round_001/candidate_001/evaluation.json for the send example, validation_initial/evaluation.json and validation_final/evaluation.json for the paired task results, and expenditure.json for API costs. Results are local and ignored by Git.

This pilot checks feasibility, cost and rollout variation. Use untouched task families and repeated searches to make a generalisation claim or compare the two arms at comparable training spend.

## Sources

- [Apple ToolSandbox](https://github.com/apple/ToolSandbox) supplies tasks, tools, state and official evaluation. The repository pins its revision in [toolsandbox-revision.txt](toolsandbox-revision.txt).
- [Foerster et al., Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926) motivates isolating one agent's contribution. This project substitutes a strategy prompt and reruns the full trajectory.
- [Wolpert and Tumer, Optimal Payoff Functions for Members of Collectives](https://www.eecs.harvard.edu/cs286r/courses/spring06/papers/wolptumer_optimalPay01.pdf) motivates keeping individual feedback aligned with the team outcome.
- [xAI cost tracking](https://docs.x.ai/developers/cost-tracking) defines billed request cost as integer ticks at ten billion ticks per US dollar. Use recorded ticks for cost decisions.
