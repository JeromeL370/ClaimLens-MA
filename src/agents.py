from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.env.claim_env import ClaimVerificationEnv
from src.llm import get_llm, is_llm_configured
from src.prompts import (
    CHALLENGER_PROMPT,
    DECOMPOSE_PROMPT,
    PROVER_PROMPT,
    QUERY_PROMPT,
    REPORT_COMPOSER_PROMPT,
    SOURCE_CRITIC_PROMPT,
    VERDICT_JUDGE_PROMPT,
)
from src.state import VerificationState
from src.tools.evidence_tools import group_scores_by_claim, score_evidence, tokenize
from src.tools.file_tools import save_outputs
from src.tools.search_tools import search_evidence


def _trace(node: str, detail: str) -> list[str]:
    return [f"{node}: {detail}"]


def _load_env(state: VerificationState) -> ClaimVerificationEnv:
    env = ClaimVerificationEnv(
        evidence_budget=int(state.get("evidence_budget", 6)),
        max_iterations=int(state.get("max_iterations", 2)),
    )
    env.used_budget = int(state.get("used_budget", 0))
    env.claims = list(state.get("atomic_claims", []))
    env.evidence = list(state.get("evidence_pool", []))
    env.reward = float(state.get("env_state", {}).get("reward", 0.0))
    env.actions = list(state.get("env_state", {}).get("actions", []))
    env.done = bool(state.get("env_state", {}).get("done", False))
    return env


def _json_from_response(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        text = match.group(0)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _invoke_llm_json(state: VerificationState, system_prompt: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not _should_use_llm(state):
        return None
    llm = get_llm(state.get("llm_provider"), float(state.get("llm_temperature", 0.2)))
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
        ]
    )
    return _json_from_response(response.content)


def _claim_ids(state: VerificationState) -> set[str]:
    return {str(claim.get("id")) for claim in state.get("atomic_claims", [])}


def _evidence_ids(state: VerificationState) -> set[str]:
    return {str(item.get("evidence_id")) for item in state.get("evidence_scores", [])}


def _clean_evidence_ids(ids: Any, valid_ids: set[str]) -> list[str]:
    if not isinstance(ids, list):
        return []
    cleaned = [str(item) for item in ids if str(item) in valid_ids]
    return list(dict.fromkeys(cleaned))


def _as_float(value: Any, default: float = 0.0, low: float = 0.0, high: float = 1.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = default
    return max(low, min(high, numeric))


def _should_use_llm(state: VerificationState) -> bool:
    return bool(state.get("use_llm")) and is_llm_configured(state.get("llm_provider"))


def _fallback_verification_subclaims(raw_claim: str) -> list[dict[str, Any]]:
    if (
        "生成式AI" in raw_claim
        and "代码审查" in raw_claim
        and "安全漏洞" in raw_claim
        and "技术债务" in raw_claim
    ):
        return [
            {
                "claim": "生成式AI工具能够显著提升程序员的开发效率",
                "type": "comparative",
                "priority": "high",
                "evidence_need": "关于生成式AI编程工具对开发效率影响的实验、调查或行业数据",
                "why_needed": "原命题的正向部分依赖于AI工具是否真的提升开发效率",
                "verification_question": "生成式AI编程工具是否显著提升程序员开发效率？",
                "possible_disconfirming_evidence": "显示效率提升不显著、只在部分任务成立或存在生产率下降的研究",
            },
            {
                "claim": "生成式AI工具在缺少人工代码审查时可能增加安全漏洞风险",
                "type": "causal",
                "priority": "high",
                "evidence_need": "关于AI生成代码漏洞率、人审缓解效果或安全审计结果的证据",
                "why_needed": "原命题的风险判断依赖于缺少人工审查是否会放大安全问题",
                "verification_question": "缺少人工代码审查时，AI生成代码是否更容易引入安全漏洞？",
                "possible_disconfirming_evidence": "显示AI生成代码漏洞率不高、自动安全工具足以缓解或人审无显著影响的证据",
            },
            {
                "claim": "生成式AI工具在缺少人工代码审查时可能增加技术债务风险",
                "type": "causal",
                "priority": "medium",
                "evidence_need": "关于AI生成代码可维护性、重复代码、架构质量或技术债务的研究",
                "why_needed": "原命题的长期维护风险依赖于AI代码是否会造成技术债务",
                "verification_question": "缺少人工代码审查时，AI生成代码是否更容易增加技术债务？",
                "possible_disconfirming_evidence": "显示AI工具改善可维护性、减少技术债务或风险主要来自使用方式而非工具本身的证据",
            },
        ]
    lowered = raw_claim.lower()
    if (
        "ai coding assistant" in lowered
        and "human code review" in lowered
        and "security" in lowered
        and ("technical debt" in lowered or "tech debt" in lowered)
    ):
        return [
            {
                "claim": "AI coding assistants can significantly improve software developer productivity",
                "type": "comparative",
                "priority": "high",
                "evidence_need": "empirical studies, controlled experiments, or credible surveys on AI coding assistant productivity",
                "why_needed": "The positive side of the original claim depends on whether productivity gains are real and meaningful.",
                "verification_question": "Do AI coding assistants significantly improve software developer productivity?",
                "possible_disconfirming_evidence": "studies showing small, inconsistent, task-limited, or negative productivity effects",
            },
            {
                "claim": "AI coding assistants may increase security vulnerability risk when generated code lacks human code review",
                "type": "causal",
                "priority": "high",
                "evidence_need": "evidence on vulnerability rates in AI-generated code and the mitigating effect of human code review",
                "why_needed": "The risk side of the original claim depends on whether missing review increases security exposure.",
                "verification_question": "Does AI-generated code without human review increase security vulnerability risk?",
                "possible_disconfirming_evidence": "evidence that generated code is not more vulnerable, or that automated checks mitigate the risk without human review",
            },
            {
                "claim": "AI coding assistants may increase technical debt risk when generated code lacks human code review",
                "type": "causal",
                "priority": "medium",
                "evidence_need": "evidence on maintainability, code quality, duplication, architecture, or technical debt in AI-generated code",
                "why_needed": "The original claim's maintainability risk depends on whether AI-assisted code creates longer-term debt.",
                "verification_question": "Does AI-generated code without human review increase technical debt risk?",
                "possible_disconfirming_evidence": "evidence that AI assistance improves maintainability or that technical debt depends mainly on workflow practices",
            },
        ]
    return [
        {
            "claim": raw_claim.strip(),
            "type": "general_fact",
            "priority": "high",
            "evidence_need": "direct evidence from reliable sources that supports or refutes the whole claim",
            "why_needed": "LLM decomposition is unavailable, so the system conservatively verifies the original claim as stated.",
            "verification_question": f"Is the following claim correct: {raw_claim.strip()}",
            "possible_disconfirming_evidence": "reliable evidence that contradicts the claim or shows important boundary conditions",
        }
    ]


def _repair_claim_context(raw_claim: str, claim_text: str) -> str:
    raw_lower = raw_claim.lower()
    claim_lower = claim_text.lower()

    raw_mentions_genai = any(marker in raw_lower for marker in ("生成式ai", "ai工具", "ai coding", "ai-generated", "coding assistants"))
    claim_mentions_genai = any(marker in claim_lower for marker in ("生成式ai", "ai工具", "ai ", "ai-", "人工智能", "coding assistant", "ai-generated"))

    if raw_mentions_genai and not claim_mentions_genai:
        if "代码审查" in claim_text and "安全" in claim_text:
            return "生成式AI工具在缺少人工代码审查时可能增加安全漏洞风险"
        if "代码审查" in claim_text and "技术债务" in claim_text:
            return "生成式AI工具在缺少人工代码审查时可能增加技术债务风险"
        if "human code review" in claim_lower and "security" in claim_lower:
            return "AI coding assistants may increase security vulnerability risk when generated code lacks human code review"
        if "human code review" in claim_lower and ("technical debt" in claim_lower or "tech debt" in claim_lower):
            return "AI coding assistants may increase technical debt risk when generated code lacks human code review"

    return claim_text


def _normalize_atomic_claims(raw_claims: list[dict[str, Any]], raw_claim: str = "") -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_claims, start=1):
        claim_text = str(item.get("claim") or item.get("text") or "").strip()
        if not claim_text:
            continue
        claim_text = _repair_claim_context(raw_claim, claim_text)
        normalized_item = {
            "id": f"C{idx}",
            "claim": claim_text.rstrip("."),
            "type": str(item.get("type") or item.get("claim_type") or "general_fact"),
            "priority": str(item.get("priority") or ("high" if idx == 1 else "medium")),
            "evidence_need": str(item.get("evidence_need") or "reliable evidence"),
        }
        for optional_key in (
            "why_needed",
            "verification_question",
            "possible_disconfirming_evidence",
            "acceptance_criteria",
        ):
            value = item.get(optional_key)
            if value:
                normalized_item[optional_key] = str(value)
        normalized.append(normalized_item)
    return normalized


def _normalize_claim_id(value: Any, valid_ids: set[str], fallback: str) -> str:
    text = str(value or "").strip()
    if text in valid_ids:
        return text
    if text.isdigit() and f"C{text}" in valid_ids:
        return f"C{text}"
    return fallback


def _domain_search_query(claim_text: str) -> str | None:
    lowered = claim_text.lower()
    if any(marker in lowered for marker in ("生成式ai", "ai工具", "coding assistant", "ai coding", "ai-generated")):
        if any(marker in lowered for marker in ("开发效率", "生产力", "productivity", "developer performance")):
            return "generative AI coding assistants developer productivity empirical study"
        if any(marker in lowered for marker in ("安全漏洞", "漏洞", "security vulnerability", "vulnerabilities")):
            return "AI generated code without human code review security vulnerabilities risk"
        if any(marker in lowered for marker in ("技术债务", "technical debt", "tech debt")):
            return "AI generated code human code review technical debt maintainability risk"
    return None


def _challenge_search_query(claim_text: str) -> str:
    lowered = claim_text.lower()
    if any(marker in lowered for marker in ("productivity", "developer performance", "开发效率", "生产力")):
        return "AI coding assistants developer productivity limitations no significant improvement empirical study"
    if any(marker in lowered for marker in ("security", "vulnerabilit", "安全漏洞", "漏洞")):
        return "AI generated code security vulnerabilities human review mitigation limitations study"
    if any(marker in lowered for marker in ("technical debt", "tech debt", "maintainability", "技术债务")):
        return "AI generated code technical debt maintainability mitigation empirical evidence limitations"
    return f"{claim_text} limitations counter evidence"


def decompose_claim_node(state: VerificationState) -> dict[str, Any]:
    raw_claim = state["raw_claim"].strip()
    atomic_claims: list[dict[str, Any]] = []
    trace_notes: list[str] = []

    if _should_use_llm(state):
        try:
            llm = get_llm(state.get("llm_provider"), float(state.get("llm_temperature", 0.2)))
            response = llm.invoke(
                [
                    SystemMessage(content=DECOMPOSE_PROMPT),
                    HumanMessage(content=json.dumps({"original_claim": raw_claim}, ensure_ascii=False, indent=2)),
                ]
            )
            parsed = _json_from_response(response.content)
            if parsed and isinstance(parsed.get("atomic_claims"), list):
                atomic_claims = _normalize_atomic_claims(parsed["atomic_claims"], raw_claim)
        except Exception as exc:
            trace_notes.append(f"LLM logical decomposition failed, used conservative fallback ({type(exc).__name__})")
    else:
        trace_notes.append("LLM logical decomposition unavailable; used conservative fallback")

    if not atomic_claims:
        atomic_claims = _fallback_verification_subclaims(raw_claim)

    atomic_claims = _normalize_atomic_claims(atomic_claims, raw_claim)

    env = _load_env(state)
    env_state, _, _, _ = env.step("DECOMPOSE_CLAIM", atomic_claims)
    return {
        "atomic_claims": atomic_claims,
        "messages": [AIMessage(content=f"Identified {len(atomic_claims)} verification subclaim(s).")],
        "env_state": env_state,
        "trace": _trace("Claim Decomposer", f"created {len(atomic_claims)} logical verification subclaim(s)") + trace_notes,
    }


def plan_queries_node(state: VerificationState) -> dict[str, Any]:
    iteration = int(state.get("iteration", 0)) + 1
    atomic_claims = state.get("atomic_claims", [])
    queries: list[dict[str, Any]] = []
    trace_notes: list[str] = []

    if _should_use_llm(state):
        try:
            llm = get_llm(state.get("llm_provider"), float(state.get("llm_temperature", 0.2)))
            response = llm.invoke(
                [
                    SystemMessage(content=QUERY_PROMPT),
                    HumanMessage(content=json.dumps({"iteration": iteration, "atomic_claims": atomic_claims}, ensure_ascii=False)),
                ]
            )
            parsed = _json_from_response(response.content)
            if parsed and isinstance(parsed.get("queries"), list):
                queries = parsed["queries"]
        except Exception as exc:
            trace_notes.append(f"LLM query planning failed, used rule fallback ({type(exc).__name__})")

    if not queries:
        for claim in atomic_claims:
            claim_text = claim["claim"]
            preferred = "official" if any(w in claim_text.lower() for w in ("langgraph", "python", "documentation")) else "reliable reference"
            base_query = f"{claim.get('verification_question') or claim_text} evidence"
            if iteration > 1:
                base_query = f"{claim.get('verification_question') or claim_text} counter evidence limitations"
            queries.append(
                {
                    "claim_id": claim["id"],
                    "query": base_query,
                    "preferred_source_type": preferred,
                    "intent": "find supporting and challenging evidence",
                    "expected_evidence": claim.get("evidence_need", "reliable evidence"),
                    "iteration": iteration,
                }
            )

    valid_ids = {claim["id"] for claim in atomic_claims}
    fallback_by_index = [claim["id"] for claim in atomic_claims] or ["C1"]
    normalized_queries: list[dict[str, Any]] = []
    for idx, query in enumerate(queries, start=1):
        fallback = fallback_by_index[min(idx - 1, len(fallback_by_index) - 1)]
        claim_id = _normalize_claim_id(query.get("claim_id"), valid_ids, fallback)
        query_text = str(query.get("query") or query.get("search_query") or "").strip()
        if not query_text:
            claim_text = next((claim["claim"] for claim in atomic_claims if claim["id"] == claim_id), "")
            verification_question = next((claim.get("verification_question", "") for claim in atomic_claims if claim["id"] == claim_id), "")
            query_text = f"{verification_question or claim_text} evidence"
        claim = next((claim for claim in atomic_claims if claim["id"] == claim_id), {})
        claim_text = str(claim.get("claim", ""))
        domain_query = _domain_search_query(claim_text)
        if domain_query:
            query_text = domain_query
        normalized_queries.append(
            {
                "claim_id": claim_id,
                "query": query_text,
                "preferred_source_type": query.get("preferred_source_type", "reliable reference"),
                "intent": query.get("intent", "find supporting and challenging evidence"),
                "expected_evidence": query.get("expected_evidence", claim.get("evidence_need", "reliable evidence")),
                "iteration": iteration,
            }
        )

    return {
        "search_queries": normalized_queries,
        "iteration": iteration,
        "trace": _trace("Query Planner", f"planned {len(normalized_queries)} querie(s) for iteration {iteration}") + trace_notes,
    }


def collect_evidence_node(state: VerificationState) -> dict[str, Any]:
    backend = state.get("search_backend", "mock")
    budget = int(state.get("evidence_budget", 6))
    used = int(state.get("used_budget", 0))
    remaining = max(budget - used, 0)
    per_query = 2 if remaining > len(state.get("search_queries", [])) else 1
    collected: list[dict[str, Any]] = list(state.get("evidence_pool", []))
    new_items: list[dict[str, Any]] = []

    if remaining > 0:
        for query in state.get("search_queries", []):
            if len(new_items) >= remaining:
                break
            results = search_evidence(
                query=query["query"],
                claim_id=query["claim_id"],
                backend=backend,
                max_results=min(per_query, remaining - len(new_items)),
            )
            for item in results:
                item["query"] = query["query"]
                item["expected_evidence"] = query.get("expected_evidence", "")
                item["search_intent"] = query.get("intent", "")
            new_items.extend(results)

    def evidence_key(item: dict[str, Any]) -> tuple[str, str]:
        locator = (item.get("url") or item.get("title") or item.get("summary") or "").strip().lower()
        return (str(item.get("claim_id", "")), locator)

    seen_keys = {evidence_key(item) for item in collected}
    unique_new_items: list[dict[str, Any]] = []
    for item in new_items:
        key = evidence_key(item)
        if not key[1] or key in seen_keys:
            continue
        seen_keys.add(key)
        unique_new_items.append(item)
        collected.append(item)

    per_claim_counts: defaultdict[str, int] = defaultdict(int)
    renumbered: list[dict[str, Any]] = []
    for item in collected[:budget]:
        claim_id = str(item.get("claim_id", "C1"))
        per_claim_counts[claim_id] += 1
        renumbered.append({**item, "id": f"{claim_id}-E{per_claim_counts[claim_id]}"})

    env = _load_env(state)
    env_state, _, _, info = env.step("SEARCH_EVIDENCE", unique_new_items)
    accepted = int(info.get("accepted", len(unique_new_items)))
    return {
        "evidence_pool": renumbered,
        "used_budget": min(used + accepted, budget),
        "env_state": env_state,
        "trace": _trace("Evidence Scout", f"collected {accepted} new evidence item(s) via {backend}"),
    }


def score_sources_node(state: VerificationState) -> dict[str, Any]:
    claims_by_id = {claim["id"]: claim for claim in state.get("atomic_claims", [])}
    scores: list[dict[str, Any]] = []
    for item in state.get("evidence_pool", []):
        claim = claims_by_id.get(item.get("claim_id")) or next(iter(claims_by_id.values()), {"id": item.get("claim_id"), "claim": ""})
        scores.append(score_evidence(item, claim))

    trace_notes: list[str] = []
    try:
        parsed = _invoke_llm_json(
            state,
            SOURCE_CRITIC_PROMPT,
            {
                "atomic_claims": state.get("atomic_claims", []),
                "rule_scored_evidence": scores,
            },
        )
        reviews = parsed.get("evidence_reviews", []) if parsed else []
        if isinstance(reviews, list):
            reviews_by_id = {str(item.get("evidence_id")): item for item in reviews if isinstance(item, dict)}
            for score in scores:
                review = reviews_by_id.get(str(score.get("evidence_id")))
                if not review:
                    continue
                direction = str(review.get("direction", "")).lower()
                if direction in {"support", "refute", "mixed", "neutral"}:
                    score["direction"] = direction
                score["directness"] = round(_as_float(review.get("directness"), default=score.get("relevance", 0.0)), 3)
                rationale = str(review.get("rationale", "")).strip()
                if rationale:
                    score["rationale"] = rationale
            if reviews_by_id:
                trace_notes.append(f"Source Critic LLM reviewed {len(reviews_by_id)} evidence item(s)")
    except Exception as exc:
        trace_notes.append(f"Source Critic LLM failed, used rule scores ({type(exc).__name__})")

    scores.sort(key=lambda item: (item.get("claim_id", ""), -item.get("credibility", 0), -item.get("relevance", 0)))
    env = _load_env(state)
    env_state, _, _, _ = env.step("SCORE_EVIDENCE", scores)
    return {
        "evidence_scores": scores,
        "env_state": env_state,
        "trace": _trace("Source Critic", f"scored {len(scores)} evidence item(s)") + trace_notes,
    }


def prover_node(state: VerificationState) -> dict[str, Any]:
    grouped = group_scores_by_claim(state.get("evidence_scores", []))
    arguments: list[dict[str, Any]] = []
    trace_notes: list[str] = []
    valid_claim_ids = _claim_ids(state)
    valid_evidence_ids = _evidence_ids(state)

    try:
        parsed = _invoke_llm_json(
            state,
            PROVER_PROMPT,
            {
                "atomic_claims": state.get("atomic_claims", []),
                "evidence_scores": state.get("evidence_scores", []),
            },
        )
        llm_arguments = parsed.get("support_arguments", []) if parsed else []
        if isinstance(llm_arguments, list):
            for item in llm_arguments:
                if not isinstance(item, dict):
                    continue
                claim_id = str(item.get("claim_id", ""))
                if claim_id not in valid_claim_ids:
                    continue
                evidence_ids = _clean_evidence_ids(item.get("evidence_ids", []), valid_evidence_ids)
                argument = str(item.get("argument", "")).strip()
                if not argument:
                    continue
                claim_text = next((claim["claim"] for claim in state.get("atomic_claims", []) if claim["id"] == claim_id), "")
                arguments.append(
                    {
                        "claim_id": claim_id,
                        "claim": claim_text,
                        "argument": argument,
                        "evidence_ids": evidence_ids,
                        "strength": round(_as_float(item.get("strength"), default=0.5), 3),
                        "remaining_uncertainty": str(item.get("remaining_uncertainty", "")).strip()
                        or "The support depends on evidence quality and directness.",
                    }
                )
            if arguments:
                trace_notes.append(f"Prover LLM generated {len(arguments)} argument(s)")
    except Exception as exc:
        trace_notes.append(f"Prover LLM failed, used rule fallback ({type(exc).__name__})")

    existing_claim_ids = {item["claim_id"] for item in arguments}
    for claim in state.get("atomic_claims", []):
        if claim["id"] in existing_claim_ids:
            continue
        claim_scores = grouped.get(claim["id"], [])
        support = [s for s in claim_scores if s["direction"] in {"support", "mixed"} and s["credibility"] >= 0.35]
        evidence_ids = [s["evidence_id"] for s in support[:3]]
        if evidence_ids:
            snippets = "; ".join(f"{s['evidence_id']}: {s.get('summary', '')[:120]}" for s in support[:2])
            argument = (
                f"The available evidence supports this claim. {snippets}. "
                "The claim should still be read with the scope and source quality of these items in mind."
            )
        else:
            argument = "No strong supporting evidence was found; the claim should not be treated as established."
        arguments.append(
            {
                "claim_id": claim["id"],
                "claim": claim["claim"],
                "argument": argument,
                "evidence_ids": evidence_ids,
                "strength": round(sum(s["credibility"] for s in support[:3]) / max(len(support[:3]), 1), 3) if support else 0.0,
                "remaining_uncertainty": "Support depends on the quality and directness of the cited evidence.",
            }
        )

    return {
        "support_arguments": arguments,
        "trace": _trace("Prover", f"built {len(arguments)} support argument(s)") + trace_notes,
    }


def challenger_node(state: VerificationState) -> dict[str, Any]:
    grouped = group_scores_by_claim(state.get("evidence_scores", []))
    challenges: list[dict[str, Any]] = []
    challenge_queries: list[dict[str, Any]] = []
    trace_notes: list[str] = []
    valid_claim_ids = _claim_ids(state)
    valid_evidence_ids = _evidence_ids(state)
    can_request_challenge_search = (
        int(state.get("challenge_search_round", 0)) < int(state.get("max_challenge_search_rounds", 1))
        and int(state.get("used_budget", 0)) < int(state.get("evidence_budget", 6))
    )

    try:
        parsed = _invoke_llm_json(
            state,
            CHALLENGER_PROMPT,
            {
                "atomic_claims": state.get("atomic_claims", []),
                "evidence_scores": state.get("evidence_scores", []),
                "support_arguments": state.get("support_arguments", []),
                "can_request_more_evidence": can_request_challenge_search,
            },
        )
        llm_challenges = parsed.get("challenge_arguments", []) if parsed else []
        if isinstance(llm_challenges, list):
            for item in llm_challenges:
                if not isinstance(item, dict):
                    continue
                claim_id = str(item.get("claim_id", ""))
                if claim_id not in valid_claim_ids:
                    continue
                counter_argument = str(item.get("counter_argument", "")).strip()
                if not counter_argument:
                    continue
                weak_points = item.get("weak_points", [])
                if isinstance(weak_points, str):
                    weak_points = [weak_points]
                if not isinstance(weak_points, list):
                    weak_points = []
                claim_text = next((claim["claim"] for claim in state.get("atomic_claims", []) if claim["id"] == claim_id), "")
                challenges.append(
                    {
                        "claim_id": claim_id,
                        "claim": claim_text,
                        "counter_argument": counter_argument,
                        "evidence_ids": _clean_evidence_ids(item.get("evidence_ids", []), valid_evidence_ids),
                        "weak_points": [str(point).strip() for point in weak_points if str(point).strip()]
                        or ["Check evidence scope, directness, and missing counter-evidence."],
                        "requests_more_evidence": bool(item.get("requests_more_evidence", False)),
                    }
                )
        llm_queries = parsed.get("challenge_queries", []) if parsed else []
        if can_request_challenge_search and isinstance(llm_queries, list):
            for item in llm_queries:
                if not isinstance(item, dict):
                    continue
                claim_id = str(item.get("claim_id", ""))
                if claim_id not in valid_claim_ids:
                    continue
                query = str(item.get("query", "")).strip()
                if not query:
                    continue
                challenge_queries.append(
                    {
                        "claim_id": claim_id,
                        "query": query,
                        "preferred_source_type": item.get("preferred_source_type", "empirical study or credible critique"),
                        "intent": "challenge: find limitations, boundary conditions, mitigation, or counter-evidence",
                        "expected_evidence": item.get("expected_evidence", "evidence that limits, qualifies, or challenges the claim"),
                        "iteration": int(state.get("iteration", 1)),
                    }
                )
        if challenges:
            trace_notes.append(f"Challenger LLM generated {len(challenges)} challenge argument(s)")
    except Exception as exc:
        trace_notes.append(f"Challenger LLM failed, used rule fallback ({type(exc).__name__})")

    existing_claim_ids = {item["claim_id"] for item in challenges}
    for claim in state.get("atomic_claims", []):
        if claim["id"] in existing_claim_ids:
            continue
        claim_scores = grouped.get(claim["id"], [])
        refuting = [s for s in claim_scores if s["direction"] == "refute"]
        limiting = [s for s in claim_scores if s["direction"] == "mixed"]
        neutral = [s for s in claim_scores if s["direction"] == "neutral"]
        cited = [s["evidence_id"] for s in (refuting + limiting)[:3]]
        missing = []
        if len(claim_scores) < 2:
            missing.append("More independent sources are needed.")
        if not refuting:
            missing.append("No direct counter-evidence was found; test boundary conditions.")
        if can_request_challenge_search and not refuting and not limiting:
            challenge_queries.append(
                {
                    "claim_id": claim["id"],
                    "query": _challenge_search_query(claim["claim"]),
                    "preferred_source_type": "empirical study or credible critique",
                    "intent": "challenge: find limitations, boundary conditions, mitigation, or counter-evidence",
                    "expected_evidence": "evidence that limits, qualifies, or challenges the claim",
                    "iteration": int(state.get("iteration", 1)),
                }
            )
        if refuting:
            challenge = f"Evidence {', '.join([s['evidence_id'] for s in refuting[:3]])} directly challenges the claim."
        elif limiting:
            challenge = f"Evidence {', '.join([s['evidence_id'] for s in limiting[:3]])} supports the claim with important limitations."
        elif neutral:
            challenge = "Available evidence is related but does not directly settle the claim."
        else:
            challenge = "The main challenge is evidence scarcity rather than direct contradiction."
        challenges.append(
            {
                "claim_id": claim["id"],
                "claim": claim["claim"],
                "counter_argument": challenge,
                "evidence_ids": cited,
                "weak_points": missing or ["Check whether the claim overgeneralizes beyond the evidence."],
                "requests_more_evidence": bool(missing),
            }
        )

    env = _load_env(state)
    env_state, _, _, _ = env.step("DEBATE", {"support": state.get("support_arguments", []), "challenge": challenges})
    should_search = bool(challenge_queries)
    return {
        "challenge_arguments": challenges,
        "debate_round": int(state.get("debate_round", 0)) + 1,
        "search_queries": challenge_queries or state.get("search_queries", []),
        "need_challenge_evidence": should_search,
        "challenge_search_round": int(state.get("challenge_search_round", 0)) + (1 if should_search else 0),
        "env_state": env_state,
        "trace": _trace(
            "Challenger",
            f"built {len(challenges)} challenge argument(s); requested {len(challenge_queries)} challenge search(es)",
        )
        + trace_notes,
    }


def judge_node(state: VerificationState) -> dict[str, Any]:
    grouped = group_scores_by_claim(state.get("evidence_scores", []))
    verdicts: list[dict[str, Any]] = []
    conflict_values: list[float] = []
    trace_notes: list[str] = []

    for claim in state.get("atomic_claims", []):
        scores = grouped.get(claim["id"], [])
        support_score = sum(s["credibility"] * s["relevance"] for s in scores if s["direction"] == "support")
        support_score += sum(s["credibility"] * s["relevance"] * 0.55 for s in scores if s["direction"] == "mixed")
        refute_score = sum(s["credibility"] * s["relevance"] for s in scores if s["direction"] == "refute")
        refute_score += sum(s["credibility"] * s["relevance"] * 0.45 for s in scores if s["direction"] == "mixed")
        neutral_count = sum(1 for s in scores if s["direction"] == "neutral")
        support_count = sum(1 for s in scores if s["direction"] == "support")
        mixed_count = sum(1 for s in scores if s["direction"] == "mixed")
        refute_count = sum(1 for s in scores if s["direction"] == "refute")
        total = support_score + refute_score + 0.15 * neutral_count
        conflict = min(support_score, refute_score) / max(max(support_score, refute_score), 0.01)
        conflict_values.append(conflict)

        if total < 0.20 or len(scores) == 0:
            label = "INSUFFICIENT_EVIDENCE"
            confidence = 0.28
        elif refute_count and support_count and conflict >= 0.35:
            label = "MIXED"
            confidence = min(0.78, 0.44 + total * 0.55)
        elif mixed_count and not refute_count:
            label = "MIXED"
            confidence = min(0.76, 0.45 + total * 0.55)
        elif support_score >= refute_score * 1.35 and support_score >= 0.15:
            label = "SUPPORTED"
            confidence = min(0.92, 0.52 + support_score - conflict * 0.2)
        elif refute_score >= support_score * 1.35 and refute_score >= 0.15:
            label = "REFUTED"
            confidence = min(0.90, 0.50 + refute_score - conflict * 0.2)
        else:
            label = "MIXED"
            confidence = min(0.78, 0.42 + total * 0.5)

        verdicts.append(
            {
                "claim_id": claim["id"],
                "claim": claim["claim"],
                "verdict": label,
                "confidence": round(max(min(confidence, 0.95), 0.15), 3),
                "support_score": round(support_score, 3),
                "refute_score": round(refute_score, 3),
                "evidence_ids": [s["evidence_id"] for s in scores[:4]],
            }
        )

    labels = [v["verdict"] for v in verdicts]
    counts = Counter(labels)
    if not verdicts or counts["INSUFFICIENT_EVIDENCE"] == len(verdicts):
        overall = "INSUFFICIENT_EVIDENCE"
    elif counts["REFUTED"] and counts["SUPPORTED"]:
        overall = "MIXED"
    elif counts["REFUTED"] >= max(counts["SUPPORTED"], counts["MIXED"], counts["INSUFFICIENT_EVIDENCE"]):
        overall = "REFUTED"
    elif counts["MIXED"] or counts["INSUFFICIENT_EVIDENCE"]:
        overall = "MIXED"
    else:
        overall = "SUPPORTED"

    avg_confidence = sum(v["confidence"] for v in verdicts) / max(len(verdicts), 1)
    conflict_score = sum(conflict_values) / max(len(conflict_values), 1)

    try:
        parsed = _invoke_llm_json(
            state,
            VERDICT_JUDGE_PROMPT,
            {
                "atomic_claims": state.get("atomic_claims", []),
                "evidence_scores": state.get("evidence_scores", []),
                "support_arguments": state.get("support_arguments", []),
                "challenge_arguments": state.get("challenge_arguments", []),
                "rule_verdicts": verdicts,
                "rule_overall_verdict": overall,
                "rule_confidence": round(avg_confidence, 3),
                "rule_conflict_score": round(conflict_score, 3),
            },
        )
        llm_verdicts = parsed.get("verdicts", []) if parsed else []
        valid_claim_ids = _claim_ids(state)
        valid_evidence_ids = _evidence_ids(state)
        valid_labels = {"SUPPORTED", "REFUTED", "MIXED", "INSUFFICIENT_EVIDENCE"}
        normalized_verdicts: list[dict[str, Any]] = []
        if isinstance(llm_verdicts, list):
            for item in llm_verdicts:
                if not isinstance(item, dict):
                    continue
                claim_id = str(item.get("claim_id", ""))
                label = str(item.get("verdict", "")).upper()
                if claim_id not in valid_claim_ids or label not in valid_labels:
                    continue
                claim_text = next((claim["claim"] for claim in state.get("atomic_claims", []) if claim["id"] == claim_id), "")
                normalized_verdicts.append(
                    {
                        "claim_id": claim_id,
                        "claim": claim_text,
                        "verdict": label,
                        "confidence": round(_as_float(item.get("confidence"), default=0.5), 3),
                        "support_score": round(_as_float(item.get("support_score"), default=0.0), 3),
                        "refute_score": round(_as_float(item.get("refute_score"), default=0.0), 3),
                        "evidence_ids": _clean_evidence_ids(item.get("evidence_ids", []), valid_evidence_ids),
                        "rationale": str(item.get("rationale", "")).strip(),
                    }
                )
        if len(normalized_verdicts) == len(state.get("atomic_claims", [])) and normalized_verdicts:
            verdicts = normalized_verdicts
            labels = [v["verdict"] for v in verdicts]
            counts = Counter(labels)
            llm_overall = str(parsed.get("overall_verdict", "")).upper() if parsed else ""
            if llm_overall in valid_labels:
                overall = llm_overall
            elif not verdicts or counts["INSUFFICIENT_EVIDENCE"] == len(verdicts):
                overall = "INSUFFICIENT_EVIDENCE"
            elif counts["REFUTED"] and counts["SUPPORTED"]:
                overall = "MIXED"
            elif counts["REFUTED"] >= max(counts["SUPPORTED"], counts["MIXED"], counts["INSUFFICIENT_EVIDENCE"]):
                overall = "REFUTED"
            elif counts["MIXED"] or counts["INSUFFICIENT_EVIDENCE"]:
                overall = "MIXED"
            else:
                overall = "SUPPORTED"
            avg_confidence = _as_float(parsed.get("confidence"), default=sum(v["confidence"] for v in verdicts) / len(verdicts)) if parsed else avg_confidence
            conflict_score = _as_float(parsed.get("conflict_score"), default=conflict_score) if parsed else conflict_score
            trace_notes.append("Verdict Judge LLM produced final verdicts")
    except Exception as exc:
        trace_notes.append(f"Verdict Judge LLM failed, used rule verdicts ({type(exc).__name__})")

    threshold = float(state.get("confidence_threshold", 0.72))
    llm_need_more = parsed.get("need_more_evidence") if "parsed" in locals() and parsed else None
    need_more = bool(llm_need_more) if isinstance(llm_need_more, bool) else avg_confidence < threshold
    can_collect_more = int(state.get("used_budget", 0)) < int(state.get("evidence_budget", 6))
    can_iterate_more = int(state.get("iteration", 0)) < int(state.get("max_iterations", 2))

    env = _load_env(state)
    if need_more and can_collect_more and can_iterate_more:
        env_state, _, _, _ = env.step("REQUEST_MORE_EVIDENCE", verdicts)
    else:
        env_state, _, _, _ = env.step(
            "FINALIZE_VERDICT",
            {"confidence": avg_confidence, "need_more_evidence": need_more},
        )

    return {
        "verdicts": verdicts,
        "overall_verdict": overall,
        "confidence": round(avg_confidence, 3),
        "conflict_score": round(conflict_score, 3),
        "need_more_evidence": need_more,
        "env_state": env_state,
        "trace": _trace("Verdict Judge", f"overall={overall}, confidence={avg_confidence:.2f}, conflict={conflict_score:.2f}")
        + trace_notes,
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        cleaned = [str(cell).replace("\n", " ").replace("|", "/") for cell in row]
        lines.append("| " + " | ".join(cleaned) + " |")
    return "\n".join(lines)


def report_node(state: VerificationState) -> dict[str, Any]:
    plan_rows = [
        [
            item.get("id", ""),
            item.get("claim", ""),
            item.get("verification_question", item.get("claim", "")),
            item.get("why_needed", ""),
            item.get("evidence_need", ""),
        ]
        for item in state.get("atomic_claims", [])
    ]
    evidence_rows = [
        [
            item["evidence_id"],
            item.get("source_title", ""),
            item.get("direction", ""),
            item.get("credibility", ""),
            item.get("relevance", ""),
            item.get("directness", ""),
            item.get("summary", "")[:140],
        ]
        for item in state.get("evidence_scores", [])
    ]
    verdict_rows = [
        [
            item["claim_id"],
            item["claim"],
            item["verdict"],
            item["confidence"],
            ", ".join(item.get("evidence_ids", [])),
        ]
        for item in state.get("verdicts", [])
    ]
    verdict_rationales = "\n".join(
        f"- **{item['claim_id']}**: {item.get('rationale', 'No judge rationale recorded.')}"
        for item in state.get("verdicts", [])
        if item.get("rationale")
    )
    support_lines = "\n".join(
        f"- **{item['claim_id']}**: {item['argument']} Evidence: {', '.join(item['evidence_ids']) or 'none'}"
        for item in state.get("support_arguments", [])
    )
    challenge_lines = "\n".join(
        f"- **{item['claim_id']}**: {item['counter_argument']} Weak points: {'; '.join(item['weak_points'])}"
        for item in state.get("challenge_arguments", [])
    )
    uncertainty = "\n".join(
        f"- **{item['claim_id']}**: confidence={item['confidence']}, support_score={item['support_score']}, refute_score={item['refute_score']}"
        for item in state.get("verdicts", [])
        if item["confidence"] < float(state.get("confidence_threshold", 0.72)) or item["verdict"] in {"MIXED", "INSUFFICIENT_EVIDENCE"}
    ) or "- No major remaining uncertainty was detected by the rule-based judge."

    report = f"""# Claim Verification Report

## 1. Input Claim

{state.get("raw_claim", "")}

## 2. Final Verdict

- Verdict: **{state.get("overall_verdict", "INSUFFICIENT_EVIDENCE")}**
- Confidence: **{state.get("confidence", 0):.3f}**
- Need More Evidence: **{state.get("need_more_evidence", False)}**
- Conflict Score: **{state.get("conflict_score", 0):.3f}**
- Main Search Iterations: **{state.get("iteration", 0)}**
- Challenge Search Rounds: **{state.get("challenge_search_round", 0)}**
- Evidence Budget Used: **{state.get("used_budget", 0)} / {state.get("evidence_budget", 0)}**

## 3. Logical Verification Plan

{_md_table(["ID", "Subclaim", "Verification Question", "Why Needed", "Evidence Need"], plan_rows)}

## 4. Atomic Claim Results

{_md_table(["ID", "Atomic Claim", "Verdict", "Confidence", "Key Evidence"], verdict_rows)}

## 5. Verdict Rationales

{verdict_rationales or "- No separate judge rationales were recorded."}

## 6. Evidence Ledger

{_md_table(["Evidence ID", "Source", "Direction", "Credibility", "Relevance", "Directness", "Summary"], evidence_rows)}

## 7. Supporting Arguments

{support_lines or "- No supporting arguments were produced."}

## 8. Challenging Arguments

{challenge_lines or "- No challenging arguments were produced."}

## 9. Remaining Uncertainty

{uncertainty}

## 10. Environment State

```json
{json.dumps(state.get("env_state", {}), ensure_ascii=False, indent=2)}
```

## 11. Execution Trace

{chr(10).join(f"- {item}" for item in state.get("trace", []))}
"""

    trace_notes: list[str] = []
    if _should_use_llm(state):
        try:
            llm = get_llm(state.get("llm_provider"), float(state.get("llm_temperature", 0.2)))
            response = llm.invoke(
                [
                    SystemMessage(content=REPORT_COMPOSER_PROMPT),
                    HumanMessage(content=report),
                ]
            )
            candidate = str(response.content).strip()
            required_sections = [
                "# Claim Verification Report",
                "## 1. Input Claim",
                "## 2. Final Verdict",
                "## 3. Logical Verification Plan",
                "## 4. Atomic Claim Results",
                "Evidence Ledger",
                "Supporting Arguments",
                "Challenging Arguments",
                "Execution Trace",
            ]
            if all(section in candidate for section in required_sections):
                report = candidate
                trace_notes.append("Report Composer LLM rewrote the final report")
            else:
                trace_notes.append("Report Composer LLM output missed required sections; used structured draft")
        except Exception as exc:
            trace_notes.append(f"Report Composer LLM failed, used structured draft ({type(exc).__name__})")

    output_dir = Path(state.get("output_dir", "outputs"))
    final_trace = _trace("Report Composer", f"saved report to {output_dir / 'reports' / 'claim_verification_report.md'}") + trace_notes
    full_trace = list(state.get("trace", [])) + final_trace
    if "## 10. Execution Trace" in report:
        before_trace, _, _ = report.partition("## 10. Execution Trace")
        report = before_trace.rstrip() + "\n\n## 10. Execution Trace\n\n" + "\n".join(f"- {item}" for item in full_trace) + "\n"

    metadata = {
        "raw_claim": state.get("raw_claim"),
        "overall_verdict": state.get("overall_verdict"),
        "confidence": state.get("confidence"),
        "search_backend": state.get("search_backend"),
        "main_search_iterations": state.get("iteration", 0),
        "challenge_search_rounds": state.get("challenge_search_round", 0),
        "used_budget": state.get("used_budget", 0),
        "evidence_budget": state.get("evidence_budget", 0),
    }
    paths = save_outputs(state.get("output_dir", "outputs"), report, state.get("evidence_scores", []), full_trace, metadata)
    return {
        "final_report": report,
        "artifact_paths": paths,
        "trace": final_trace,
    }
