from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from src.agents import (
    challenger_node,
    collect_evidence_node,
    decompose_claim_node,
    judge_node,
    plan_queries_node,
    prover_node,
    report_node,
    score_sources_node,
)
from src.config import Settings
from src.state import VerificationState


def route_after_challenger(state: VerificationState) -> str:
    can_collect_more = int(state.get("used_budget", 0)) < int(state.get("evidence_budget", 6))
    can_challenge_search = int(state.get("challenge_search_round", 0)) <= int(state.get("max_challenge_search_rounds", 1))
    if state.get("need_challenge_evidence") and can_collect_more and can_challenge_search:
        return "collect_evidence"
    return "judge_verdict"


def route_after_judge(state: VerificationState) -> str:
    can_collect_more = int(state.get("used_budget", 0)) < int(state.get("evidence_budget", 6))
    if (
        state.get("need_more_evidence")
        and can_collect_more
        and int(state.get("iteration", 0)) < int(state.get("max_iterations", 2))
    ):
        return "plan_queries"
    if (
        float(state.get("conflict_score", 0.0)) > float(state.get("conflict_threshold", 0.6))
        and int(state.get("debate_round", 0)) < int(state.get("max_debate_rounds", 2))
    ):
        return "debate_support"
    return "compose_report"


def build_graph():
    builder = StateGraph(VerificationState)

    builder.add_node("decompose_claim", decompose_claim_node)
    builder.add_node("plan_queries", plan_queries_node)
    builder.add_node("collect_evidence", collect_evidence_node)
    builder.add_node("score_sources", score_sources_node)
    builder.add_node("debate_support", prover_node)
    builder.add_node("debate_challenge", challenger_node)
    builder.add_node("judge_verdict", judge_node)
    builder.add_node("compose_report", report_node)

    builder.add_edge(START, "decompose_claim")
    builder.add_edge("decompose_claim", "plan_queries")
    builder.add_edge("plan_queries", "collect_evidence")
    builder.add_edge("collect_evidence", "score_sources")
    builder.add_edge("score_sources", "debate_support")
    builder.add_edge("debate_support", "debate_challenge")
    builder.add_conditional_edges(
        "debate_challenge",
        route_after_challenger,
        {
            "collect_evidence": "collect_evidence",
            "judge_verdict": "judge_verdict",
        },
    )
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
    return builder.compile()


def initial_state(claim: str, settings: Settings) -> VerificationState:
    return {
        "messages": [HumanMessage(content=claim)],
        "raw_claim": claim,
        "atomic_claims": [],
        "search_queries": [],
        "evidence_pool": [],
        "evidence_scores": [],
        "support_arguments": [],
        "challenge_arguments": [],
        "challenge_search_round": 0,
        "max_challenge_search_rounds": 1,
        "need_challenge_evidence": False,
        "verdicts": [],
        "overall_verdict": "INSUFFICIENT_EVIDENCE",
        "final_report": "",
        "artifact_paths": {},
        "need_more_evidence": False,
        "conflict_score": 0.0,
        "confidence": 0.0,
        "iteration": 0,
        "max_iterations": settings.max_iterations,
        "debate_round": 0,
        "max_debate_rounds": settings.max_debate_rounds,
        "evidence_budget": settings.evidence_budget,
        "used_budget": 0,
        "confidence_threshold": settings.confidence_threshold,
        "conflict_threshold": settings.conflict_threshold,
        "search_backend": settings.search_backend,
        "output_dir": str(settings.output_dir),
        "use_llm": settings.use_llm,
        "llm_provider": settings.llm_provider,
        "llm_temperature": settings.llm_temperature,
        "env_state": {},
        "trace": [],
    }


def run_verification(claim: str, settings: Settings, recursion_limit: int = 30) -> dict[str, Any]:
    app = build_graph()
    return app.invoke(initial_state(claim, settings), config={"recursion_limit": recursion_limit})
