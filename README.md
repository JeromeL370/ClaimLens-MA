# ClaimLens-MA

ClaimLens-MA is a LangChain + LangGraph multi-agent system for evidence-grounded claim verification.

Given a claim, the system asks an LLM to identify the logical subclaims and evidence questions needed to judge whether the original claim is correct. It then plans searches, collects evidence, scores source quality, runs support-vs-challenge debate agents, judges verdicts, and writes a traceable Markdown report.

## Quick Start

```bash
conda activate claimlens-ma
cp .env.example .env
python src/main.py "LangGraph is designed for stateful, long-running agent workflows." --search-backend mock
```

Mock mode is the default and requires no API key. To use the LLM-based logical claim preprocessing, configure `.env` and add `--use-llm`.

```bash
python src/main.py "Python is commonly used in data science and automation." --use-llm
```

## Outputs

Each run writes:

- `outputs/reports/claim_verification_report.md`
- `outputs/evidence_ledgers/evidence_ledger.json`
- `outputs/traces/execution_trace.json`

Timestamped copies are also saved for repeat experiments.

## Architecture

```text
START
  -> Claim Decomposer
  -> Query Planner
  -> Evidence Scout
  -> Source Critic
  -> Prover
  -> Challenger
  -> Verdict Judge
  -> conditional router
      -> more evidence: Query Planner
      -> high conflict: Prover
      -> ready: Report Composer
  -> END
```

The Claim Decomposer is intended to produce a verification plan, not a grammar-based sentence split. Each subclaim can include why it matters, the question to verify, the evidence needed, and what would disconfirm it.

## Verdict Labels

- `SUPPORTED`: reliable evidence mostly supports the claim
- `REFUTED`: reliable evidence contradicts the claim
- `MIXED`: evidence supports some parts and challenges others
- `INSUFFICIENT_EVIDENCE`: evidence is not enough for a confident judgment

## Suggested Tests

```bash
python src/main.py --help
python src/main.py "LangGraph is designed for stateful, long-running agent workflows." --search-backend mock
python src/main.py "Solar panels can generate electricity without sunlight at night." --search-backend mock
python -m pytest tests
```
