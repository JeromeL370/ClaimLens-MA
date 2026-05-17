# ClaimLens-MA

**ClaimLens-MA** is a LangChain + LangGraph based multi-agent system for evidence-grounded claim verification.

Instead of building a generic research report writer, this project focuses on a more agentic and valuable task: given a complex statement, the system decomposes it into atomic claims, searches for evidence, evaluates source credibility, runs a support-vs-challenge debate, and produces a traceable verification report.

## 1. Project Goal

The goal is to build a multi-agent claim verification system that can answer:

> Is this statement supported by reliable evidence, contradicted by evidence, mixed, or still uncertain?

The system outputs:

- atomic claim decomposition
- evidence ledger
- source credibility analysis
- supporting arguments
- challenging arguments
- final verdict
- confidence score
- execution trace

## 2. Why This Topic?

The previous idea, a research report writing assistant, is useful but relatively common. Its workflow is mostly linear: plan, research, write, and review.

Claim verification is a better fit for a multi-agent course project because it naturally requires:

- role specialization
- evidence-grounded reasoning
- conflict-aware debate
- conditional routing
- iterative evidence collection
- transparent final decision making

This makes the project more suitable for demonstrating the architectural value of multi-agent systems.

## 3. Core Idea

ClaimLens-MA uses multiple specialized agents:

| Agent | Role |
|---|---|
| Claim Decomposer | Breaks a complex statement into verifiable atomic claims |
| Query Planner | Generates search queries for each atomic claim |
| Evidence Scout | Collects candidate evidence using search tools or mock data |
| Source Critic | Scores source authority, relevance, freshness, and evidence direction |
| Prover | Builds arguments that support the claim |
| Challenger | Finds counter-evidence, uncertainty, and weak reasoning |
| Verdict Judge | Produces the final label and confidence score |
| Report Composer | Writes the final Markdown verification report |

The system is not a simple chain. It uses LangGraph conditional edges to decide whether to collect more evidence, continue debate, or finalize the report.

## 4. System Architecture

```text
User Claim
   ↓
Claim Decomposer
   ↓
Query Planner
   ↓
Evidence Scout
   ↓
Source Critic
   ↓
Prover
   ↓
Challenger
   ↓
Verdict Judge
   ↓
Conditional Router
   ├── insufficient evidence → Query Planner
   ├── high conflict → Prover / Challenger
   └── ready → Report Composer
   ↓
Final Report
```

## 5. Technical Stack

- `LangChain`: LLM, messages, prompts, tools, search wrappers
- `LangGraph`: state graph, nodes, edges, conditional routing, loop control
- `langchain-openai`: OpenAI-compatible chat model interface
- `langchain-community`: Wikipedia and DuckDuckGo tools
- `langchain-tavily`: optional Tavily search backend
- `python-dotenv`: environment variable management
- `pydantic` / `TypedDict`: structured state definition

## 6. Repository Structure

```text
ClaimLens-MA/
├── README.md
├── PLAN.md
├── requirements.txt
├── .env.example
├── src/
│   ├── main.py
│   ├── config.py
│   ├── llm.py
│   ├── state.py
│   ├── graph.py
│   ├── agents.py
│   ├── prompts.py
│   ├── evaluation.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── search_tools.py
│   │   ├── evidence_tools.py
│   │   └── file_tools.py
│   └── env/
│       ├── __init__.py
│       └── claim_env.py
├── outputs/
│   ├── reports/
│   ├── evidence_ledgers/
│   └── traces/
├── examples/
│   ├── sample_claims.txt
│   └── mock_evidence.json
└── docs/
    └── demo_notes.md
```

## 7. Installation

```bash
git clone <your-repo-url>
cd ClaimLens-MA

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## 8. Environment Setup

Create a `.env` file based on `.env.example`.

```bash
cp .env.example .env
```

Example configuration:

```env
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

SEARCH_BACKEND=mock
TAVILY_API_KEY=your-tavily-api-key

MAX_ITERATIONS=2
EVIDENCE_BUDGET=6
CONFIDENCE_THRESHOLD=0.72
```

If no search API is available, set:

```env
SEARCH_BACKEND=mock
```

This allows the whole workflow to run with local mock evidence.

## 9. Usage

Run the system with a claim:

```bash
python src/main.py "LangGraph is designed for stateful, long-running agent workflows."
```

Run with mock search:

```bash
python src/main.py "Python is commonly used in data science and automation." --search-backend mock
```

Run with web search:

```bash
python src/main.py "LangGraph supports stateful multi-agent workflows." --search-backend tavily
```

## 10. Output

The system generates three types of outputs:

```text
outputs/
├── reports/
│   └── claim_verification_report.md
├── evidence_ledgers/
│   └── evidence_ledger.json
└── traces/
    └── execution_trace.json
```

### Final Report Format

```markdown
# Claim Verification Report

## 1. Input Claim

## 2. Final Verdict
- Verdict:
- Confidence:
- Need More Evidence:

## 3. Atomic Claim Results

## 4. Evidence Ledger

## 5. Supporting Arguments

## 6. Challenging Arguments

## 7. Remaining Uncertainty

## 8. Execution Trace
```

## 11. Verdict Labels

| Label | Meaning |
|---|---|
| `SUPPORTED` | The claim is mostly supported by reliable evidence |
| `REFUTED` | The claim is contradicted by reliable evidence |
| `MIXED` | Some parts are supported while others are disputed |
| `INSUFFICIENT_EVIDENCE` | Evidence is not enough to make a confident judgment |

## 12. LangGraph State

The central shared state is `VerificationState`.

```python
class VerificationState(TypedDict):
    messages: list
    raw_claim: str
    atomic_claims: list[dict]
    search_queries: list[dict]
    evidence_pool: list[dict]
    evidence_scores: list[dict]
    support_arguments: list[dict]
    challenge_arguments: list[dict]
    verdicts: list[dict]
    final_report: str
    need_more_evidence: bool
    conflict_score: float
    confidence: float
    iteration: int
    max_iterations: int
    trace: list[str]
```

## 13. LangGraph Workflow

The workflow is implemented with `StateGraph`.

```python
builder.add_edge(START, "decompose_claim")
builder.add_edge("decompose_claim", "plan_queries")
builder.add_edge("plan_queries", "collect_evidence")
builder.add_edge("collect_evidence", "score_sources")
builder.add_edge("score_sources", "debate_support")
builder.add_edge("debate_support", "debate_challenge")
builder.add_edge("debate_challenge", "judge_verdict")

builder.add_conditional_edges(
    "judge_verdict",
    route_after_judge,
    {
        "plan_queries": "plan_queries",
        "debate_support": "debate_support",
        "compose_report": "compose_report",
    },
)

builder.add_edge("compose_report", END)
```

## 14. Demo Claims

Recommended claims for testing:

```text
LangGraph is designed for stateful, long-running agent workflows.
Wikipedia is always more reliable than official documentation for technical tools.
Solar panels can generate electricity without sunlight at night.
Python is commonly used in data science, web development, and automation.
Multi-agent systems are useful when tasks require specialized roles and conditional coordination.
```

## 15. Evaluation

The project can be evaluated from three perspectives.

### Functional Evaluation

- Can the system decompose complex claims?
- Can it retrieve or load evidence?
- Can it produce a final verdict?
- Can it save the report, evidence ledger, and trace?

### Multi-Agent Evaluation

- Are the agent roles clearly separated?
- Does the graph include conditional routing?
- Does the system perform at least one evidence-revision loop?
- Does the debate use evidence instead of unsupported opinions?

### Output Quality Evaluation

- Is the final verdict supported by evidence?
- Is uncertainty clearly stated?
- Is confidence consistent with evidence strength?
- Are source IDs connected to final claims?

## 16. Development Roadmap

1. Build the project skeleton and `.env` configuration.
2. Implement LLM initialization and mock evidence search.
3. Define `VerificationState`.
4. Implement all agent nodes.
5. Build the LangGraph workflow.
6. Add conditional routing and evidence loops.
7. Save reports, evidence ledgers, and traces.
8. Run at least three end-to-end demos.
9. Write demo notes for the course report.

## 17. Minimal Viable Product

The MVP is complete when:

- A user can input one claim from the command line.
- The system runs through claim decomposition, evidence search, source scoring, debate, judging, and reporting.
- The system uses LangChain tools and LangGraph workflow orchestration.
- At least one conditional edge is used.
- At least one loop for additional evidence is supported.
- The final report is saved as Markdown.
- The evidence ledger and execution trace are saved.
