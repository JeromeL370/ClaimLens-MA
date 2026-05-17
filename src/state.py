from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage


class VerificationState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], operator.add]
    raw_claim: str
    atomic_claims: list[dict[str, Any]]
    search_queries: list[dict[str, Any]]
    evidence_pool: list[dict[str, Any]]
    evidence_scores: list[dict[str, Any]]
    support_arguments: list[dict[str, Any]]
    challenge_arguments: list[dict[str, Any]]
    challenge_search_round: int
    max_challenge_search_rounds: int
    need_challenge_evidence: bool
    verdicts: list[dict[str, Any]]
    overall_verdict: str
    final_report: str
    artifact_paths: dict[str, str]
    need_more_evidence: bool
    conflict_score: float
    confidence: float
    iteration: int
    max_iterations: int
    debate_round: int
    max_debate_rounds: int
    evidence_budget: int
    used_budget: int
    confidence_threshold: float
    conflict_threshold: float
    search_backend: str
    output_dir: str
    use_llm: bool
    llm_provider: str
    llm_temperature: float
    env_state: dict[str, Any]
    trace: Annotated[list[str], operator.add]
