# Robot-Agent — Development Instructions

## Project
LLM-driven robot agent using typed skills and a backend-independent robot execution interface.

## Session Startup
- Read this file and `claude-progress.md`.
- Inspect `feature_list.json`.
- Review git status and recent commits.
- Run baseline verification before modifying code; report existing failures.
- Identify the current task, scope, and acceptance criteria before proceeding.

## Working Rules

### Think Before Coding
- Inspect relevant interfaces, implementations, and tests before making changes.
- State assumptions and material uncertainties before nontrivial work.
- If multiple approaches exist, prefer the simplest one and explain significant tradeoffs.
- Ask for clarification only when ambiguity materially affects correctness, safety, architecture, or scope. Otherwise, proceed with a reasonable, stated assumption.
- Push back when a requested approach adds unnecessary complexity.

### Simplicity First
- Work on one feature at a time.
- Implement the minimum code needed to satisfy the requirements.
- Reuse existing interfaces and conventions; avoid speculative features, unnecessary configuration, new dependencies, and single-use abstractions.
- Do not add defensive handling for impossible conditions, but preserve all necessary safety and interface validation.
- Do not hardcode solutions to pass specific tests.

### Surgical Changes
- Change only files and lines directly related to the task.
- Preserve existing behavior unless explicitly changed.
- Do not refactor, reformat, or clean up unrelated code.
- Match the existing code style.
- Remove imports or code made obsolete by your own changes; report unrelated issues separately.
- Preserve existing user changes and unrelated untracked files.
- Review the diff before reporting completion.

### Goal-Driven Execution
- Define concrete, verifiable acceptance criteria before nontrivial implementation.
- Use a brief plan linking each meaningful change to its verification.
- For bug fixes, reproduce the failure before fixing it when practical.
- Run focused tests first, then relevant regression tests.
- Do not weaken tests or change success criteria to claim completion.
- If verification fails, diagnose and correct within the approved scope.
- Only mark a feature complete with recorded evidence.

### Execution Discipline
- Prefer one coherent implementation and review cycle; split tasks only when justified by dependencies, safety, or substantial verification benefits.
- Do not repeatedly request approval for routine decisions within the agreed scope.
- Ask for approval before major architectural changes or changes to safety contracts.
- Respect frozen evaluation protocols, model-call budgets, and simulator-run limits.
- Do not run unapproved model evaluations or extra experimental trials to improve results.
- Do not commit unless requested or explicitly authorized.

## Robotics Invariants
- Controller completion is not proof of task success.
- Report failures, state discrepancies, and uncertain outcomes explicitly.
- Never bypass safety checks or execution limits.
- Validate state freshness before physical actions.
- Preserve backend compatibility and existing skill contracts unless explicitly changed.
- Distinguish predicted state, observed state, and simulator ground truth.
- Do not expose privileged simulator state to the agent in partial-observation experiments unless explicitly allowed by the evaluation protocol.

## Verification
- Run relevant unit tests.
- Run mock-backend integration tests.
- Run simulator tests when available and within the approved scope.
- Report actual commands, results, skipped tests, and limitations.
- Do not claim tests passed unless they were executed.
- Preserve experimental configurations, traces, and reproducibility information.
- Distinguish observed results from interpretations and generalization claims.
- Only mark a feature complete with recorded evidence.

## Session Handoff
- Summarize changes and important design decisions concisely.
- Record verification commands and outcomes.
- Document remaining failures, limitations, and blockers.
- Update `claude-progress.md` and `feature_list.json` when relevant.
- Report working-tree status and any unrelated changes left untouched.