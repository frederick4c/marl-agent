# Project context

## Research objective

Investigate whether centralised counterfactual agent-level credit assignment improves prompt optimisation for decentralised, tool-using LLM teams over shared team reward alone. Agent policies are fixed-weight LLMs conditioned on mutable system prompts. This is CTDE-inspired black-box optimisation, not gradient-based MARL or model fine-tuning.

Apple ToolSandbox supplies the benchmark; all agents use a configurable Grok model via the xAI API. Inspect the installed ToolSandbox source and environment before relying on its interfaces. Prefer an external adapter and preserve the benchmark's scenarios, tools, transitions and official evaluation. Record the ToolSandbox commit and model identifier for reproducibility.

## Current scope

The requested first implementation covers Phase 1 and Phase 2 only. Before editing implementation files, inspect the repository, ToolSandbox integration points and Python environment; then summarise the proposed integration approach. Find a simple real scenario and how its official score is produced.

Build a minimal Grok-backed single-agent smoke test that runs actual ToolSandbox tools, produces a final answer, invokes the official evaluator and records the result and trajectory as JSONL. Deliver a short architecture and compatibility explanation, a Grok adapter, a runnable script, a README with run instructions, and a brief outline of the next multi-agent step. Report exact blockers and a verification command if credentials, dependencies or services prevent a real run; never fabricate success or scores.

The brief says ToolSandbox has already been cloned and installed. Verify the actual checkout and environment rather than repeating setup or treating that claim as confirmed.

## Experimental design

The later fixed baseline has a Planner, Executor and Verifier. Only the Executor may perform state-changing tool calls. The Verifier reviews plans before execution and checks outcomes; bounded iterations permit revisions. Execution agents see only role-appropriate observations, never hidden benchmark answers or evaluation metadata. The central evaluator may inspect the full trajectory.

Keep role and tool permissions, communication schemas, evaluator rules and execution limits fixed outside mutable strategy prompts. Validate structured inter-agent messages in Python, log invalid outputs and bound retries. The optimiser changes one agent's strategy prompt at a time, not these contracts.

After the fixed baseline works, implement prompt versioning and shared-reward coordinate-wise optimisation before counterfactual credit. Evaluate candidates on the same development tasks with other prompts fixed, and retain a candidate only when it improves the selection metric. The pilot proposes three candidates per update and five rounds; make budgets configurable.

Counterfactual credit compares the current team reward with a full rerun from the same initial scenario state, replacing only one agent's prompt with its fixed, role-competent reference prompt. Keep other prompts unchanged; use paired runs and controlled randomness where possible. Do not remove the agent or reuse the original episode's environment state. Treat a single reward difference as noisy. A textual critic provides diagnostic feedback, not ground truth, and should also be available to relevant controls.

Compare fixed baseline, shared-reward optimisation and counterfactual-credit-guided optimisation under the same model, roles, schemas, permissions and benchmark tasks, with comparable optimisation and evaluation budgets. Keep held-out tasks isolated from prompt mutation and selection. The proposed pilot uses approximately 10 development and 20 held-out tasks; it is an engineering pilot, not a definitive statistical result. Track full rollouts and API expenditure.

## Integration and evidence

Configure the xAI credential and model through `XAI_API_KEY` and `XAI_MODEL`. The reusable agent interface needs system and user messages, native tool calls and responses, configurable model parameters, token usage where available, and recorded API failures and retries. Keep credentials out of code and logs.

Use the official ToolSandbox task success score as the primary metric. Record scenario and prompt versions, score, available official milestone scores, tool calls and responses, agent messages, usage, latency, errors, execution steps and estimated cost when pricing is configured. Do not invent milestone scores or substitute LLM judgement for official evaluation.

Keep the prototype lightweight and use existing ToolSandbox utilities where appropriate. Test prompt loading, schema validation, tool dispatch and errors, resets, reward extraction and, when implemented, counterfactual prompt replacement. Keep secrets and generated experiment data out of Git.
