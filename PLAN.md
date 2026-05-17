# ClaimLens-MA Development Plan

This repository implements the plan described in `ClaimLens-MA_PLAN.md`.

The delivered MVP includes:

- LangGraph state graph with conditional routing
- Eight role-specific nodes: decomposer, query planner, evidence scout, source critic, prover, challenger, judge, reporter
- Mock evidence mode for API-free demos
- Optional Tavily / DuckDuckGo / Wikipedia search backends
- Claim verification environment with evidence budget and reward-like quality signals
- Markdown report, evidence ledger, and execution trace outputs
- Focused tests for mock end-to-end execution

Future enhancements:

- Human-in-the-loop review for low-confidence cases
- Better web evidence extraction and citation validation
- Parallel per-claim evidence collection
- Dataset-level evaluation with gold labels
