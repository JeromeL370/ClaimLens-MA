from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable


SUPPORT_WORDS = {
    "supports",
    "support",
    "designed",
    "stateful",
    "long-running",
    "commonly",
    "used",
    "specialized",
    "coordination",
    "official",
    "automation",
    "improve",
    "improves",
    "improved",
    "increase",
    "increases",
    "boost",
    "boosts",
    "found",
    "shows",
    "shown",
    "evidence",
    "risk",
    "risks",
    "vulnerabilities",
    "vulnerability",
    "over-reliance",
    "reliance",
}
REFUTE_WORDS = {
    "not",
    "cannot",
    "doesnt",
    "doesn't",
    "do",
    "without",
    "night",
    "always",
    "contradict",
    "refute",
    "false",
    "unreliable",
}

LOW_VALUE_PHRASES = {
    "not found",
    "page not found",
    "404",
    "access denied",
    "blocked",
    "no results found",
    "unable to retrieve",
}

NEGATING_PHRASES = {
    "does not",
    "do not",
    "did not",
    "cannot",
    "can't",
    "no evidence",
    "not always",
    "little evidence",
    "insufficient evidence",
}

LIMITATION_PHRASES = {
    "however",
    "only",
    "limited",
    "limitation",
    "limitations",
    "not significant",
    "statistically significant only",
    "requires human review",
    "requires human rework",
    "without sacrificing",
    "overstated",
    "mixed results",
    "depends on",
    "mitigate",
    "mitigation",
    "how to fix",
    "reduce",
    "reduced",
    "drop in technical debt",
}


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z][a-zA-Z0-9+-]*", text.lower()))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def jaccard(a: str, b: str) -> float:
    left = tokenize(a)
    right = tokenize(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def source_authority(source_type: str, url: str = "") -> float:
    source_type = (source_type or "").lower()
    url = (url or "").lower()
    if source_type in {"official", "academic"} or any(x in url for x in (".edu", ".gov", "docs.")):
        return 0.92
    if any(
        domain in url
        for domain in (
            "nature.com",
            "sciencedirect.com",
            "bis.org",
            "acm.org",
            "ieee.org",
            "springer.com",
            "arxiv.org",
        )
    ):
        return 0.88
    if any(domain in url for domain in ("gartner.com", "mckinsey.com", "github.blog", "openai.com", "anthropic.com")):
        return 0.74
    if any(domain in url for domain in ("linkedin.com", "reddit.com")):
        return 0.38
    if source_type in {"encyclopedia", "standards"}:
        return 0.82
    if source_type in {"news", "technical_blog"}:
        return 0.68
    if source_type == "mock":
        return 0.70
    return 0.55


def _contains_any(text: str, phrases: Iterable[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def _infer_direction_from_chinese_claim(evidence_text: str, claim_text: str) -> str | None:
    """Bridge common Chinese course-demo claims to English web evidence.

    The search backend often returns English summaries for Chinese claims. Token
    overlap is then near zero, so we need a small semantic bridge for the
    project domain instead of pretending the evidence is neutral.
    """

    claim = claim_text.lower()
    text = evidence_text.lower()

    productivity_claim = _contains_any(claim, ("效率", "生产力", "开发效率")) and _contains_any(
        claim, ("提升", "提高", "改善", "增加", "显著")
    )
    productivity_evidence = _contains_any(
        text,
        (
            "productivity",
            "code output",
            "developer performance",
            "labour productivity",
            "labor productivity",
        ),
    )
    productivity_support = _contains_any(
        text,
        (
            "increase",
            "increased",
            "improve",
            "improved",
            "boost",
            "gains",
            "more than",
            "%",
        ),
    )
    productivity_limit = _contains_any(
        text,
        (
            "only",
            "however",
            "statistically significant only",
            "requires human rework",
            "without sacrificing code quality",
        ),
    )
    if productivity_claim and productivity_evidence and productivity_support:
        return "mixed" if productivity_limit else "support"

    security_review_claim = _contains_any(claim, ("代码审查", "code review")) and _contains_any(
        claim, ("安全漏洞", "漏洞", "安全风险")
    )
    security_ai_claim = _contains_any(claim, ("生成式ai", "ai工具", "ai code", "ai-generated", "automatic code")) and _contains_any(
        claim, ("安全漏洞", "漏洞", "安全风险")
    )
    ai_code_evidence = _contains_any(
        text,
        (
            "ai-generated code",
            "automatic code generation",
            "generative ai",
            "ai code",
            "ai coding",
            "code generation",
        ),
    )
    security_risk_evidence = _contains_any(
        text,
        (
            "cybersecurity risks",
            "security risks",
            "vulnerabilities",
            "vulnerability",
            "insecure",
            "security controls",
            "adversarial manipulation",
            "code injection",
        ),
    )
    without_review_evidence = _contains_any(
        text,
        (
            "without review",
            "without code review",
            "accepting ai-generated code without review",
            "lack of",
            "missing security controls",
        ),
    )
    if security_ai_claim and ai_code_evidence and security_risk_evidence:
        return "support"
    if security_review_claim and without_review_evidence and security_risk_evidence:
        return "support"

    security_review_evidence = _contains_any(text, ("secure code review", "code review", "code reviews")) and _contains_any(
        text, ("vulnerabilities", "vulnerability", "weaknesses", "security", "insecure")
    )
    review_prevents_risk = _contains_any(
        text,
        (
            "identify vulnerabilities",
            "identify weaknesses",
            "uncover weaknesses",
            "prevent application security vulnerabilities",
            "before they reach production",
            "secure-by-design",
            "safeguard",
        ),
    )
    review_limitation = _contains_any(
        text,
        (
            "ain't enough",
            "not enough",
            "miss the basics",
            "slow",
            "error-prone",
            "don't scale",
            "wrong places",
        ),
    )
    if security_review_claim and security_review_evidence:
        if review_prevents_risk and review_limitation:
            return "mixed"
        if review_prevents_risk:
            return "support"
        if review_limitation:
            return "mixed"

    debt_review_claim = _contains_any(claim, ("代码审查", "code review")) and _contains_any(
        claim, ("技术债务", "tech debt", "technical debt")
    )
    debt_ai_claim = _contains_any(claim, ("生成式ai", "ai工具", "ai-generated", "ai coding")) and _contains_any(
        claim, ("技术债务", "tech debt", "technical debt")
    )
    debt_ai_evidence = _contains_any(text, ("ai-generated code", "ai coding", "ai coding tools", "ai doesn't introduce new debt", "ai generated")) and _contains_any(
        text, ("technical debt", "tech debt", "maintainability", "quality")
    )
    if debt_ai_claim and debt_ai_evidence:
        return "mixed" if _contains_any(text, ("doesn't introduce new debt", "amplifies existing")) else "support"

    debt_review_evidence = _contains_any(text, ("technical debt", "tech debt")) and _contains_any(
        text, ("code review", "code reviews", "reviewing", "reviews")
    )
    debt_support = _contains_any(
        text,
        (
            "detect technical debt",
            "manage technical debt",
            "reduction through reviews",
            "prevents",
            "prevent",
            "contributing to technical debt",
            "help detect",
            "regular code reviews",
        ),
    )
    if debt_review_claim and debt_review_evidence and debt_support:
        return "support"

    return None


def _infer_direction_from_ai_coding_claim(evidence_text: str, claim_text: str, intent: str = "") -> str | None:
    claim = claim_text.lower()
    text = evidence_text.lower()
    intent = intent.lower()

    ai_claim = _contains_any(claim, ("ai coding", "ai-generated", "ai generated", "coding assistants", "generative ai"))
    if not ai_claim:
        return None

    has_limit = _contains_any(text, LIMITATION_PHRASES)
    challenge_intent = _contains_any(intent, ("challenge", "counter", "limitation", "boundary"))

    productivity_claim = _contains_any(claim, ("productivity", "developer performance", "development speed"))
    productivity_evidence = _contains_any(text, ("productivity", "developer performance", "code output", "development productivity"))
    productivity_gain = _contains_any(text, ("boost", "improve", "increase", "increased", "gains", "faster", "%"))
    if productivity_claim and productivity_evidence:
        if has_limit or challenge_intent and _contains_any(text, ("not", "limited", "mixed", "only")):
            return "mixed"
        if productivity_gain:
            return "support"

    security_claim = _contains_any(claim, ("security", "vulnerabilit", "insecure"))
    security_evidence = _contains_any(text, ("security", "cybersecurity", "vulnerabilit", "insecure", "code injection", "missing controls"))
    ai_code_evidence = _contains_any(text, ("ai-generated code", "ai generated code", "ai coding", "code generation", "coding assistants"))
    review_evidence = _contains_any(text, ("human review", "code review", "without review", "reviewed"))
    if security_claim and security_evidence and (ai_code_evidence or review_evidence):
        if has_limit and _contains_any(text, ("mitigate", "reduce", "review", "how to fix")):
            return "mixed"
        return "support"

    debt_claim = _contains_any(claim, ("technical debt", "tech debt", "maintainability", "maintainable"))
    debt_evidence = _contains_any(text, ("technical debt", "tech debt", "maintainability", "maintainable", "hard to maintain", "quality"))
    if debt_claim and debt_evidence and (ai_code_evidence or review_evidence):
        if _contains_any(text, ("drop in technical debt", "how to fix", "mitigate", "doesn't introduce new debt", "amplifies existing")):
            return "mixed"
        return "support"

    return None


def infer_direction(evidence: dict[str, Any], claim_text: str) -> str:
    explicit = (evidence.get("direction") or "").lower()
    if explicit in {"support", "refute", "mixed"}:
        return explicit

    text = f"{evidence.get('title', '')} {evidence.get('summary', '')}".lower()
    if is_low_value_evidence(evidence):
        return "neutral"

    chinese_direction = _infer_direction_from_chinese_claim(text, claim_text)
    if chinese_direction:
        return chinese_direction

    ai_coding_direction = _infer_direction_from_ai_coding_claim(text, claim_text, evidence.get("search_intent", ""))
    if ai_coding_direction:
        return ai_coding_direction

    context = f"{claim_text} {evidence.get('query', '')} {evidence.get('expected_evidence', '')}".strip()
    claim_lower = context.lower()
    claim_tokens = tokenize(context)
    evidence_tokens = tokenize(text)
    content_overlap = len(claim_tokens & evidence_tokens)
    relevance = max(jaccard(text, claim_text), jaccard(text, context))
    support_hits = len(evidence_tokens & SUPPORT_WORDS)
    negates = any(phrase in text for phrase in NEGATING_PHRASES)

    if "always" in claim_lower and any(phrase in text for phrase in ("not always", "varies", "not necessarily")):
        return "refute"
    if "without sunlight" in claim_lower and any(phrase in text for phrase in ("do not generate", "does not generate", "requires sunlight", "requires incident light")):
        return "refute"
    if negates and content_overlap >= 2:
        return "refute"
    if _contains_any(evidence.get("search_intent", "").lower(), ("challenge", "counter", "limitation")) and _contains_any(text, LIMITATION_PHRASES):
        return "mixed"

    claim_markers = {
        token
        for token in claim_tokens
        if token not in {"the", "a", "an", "and", "or", "but", "they", "also", "with", "of", "to", "in", "on", "for"}
    }
    marker_overlap = len(claim_markers & evidence_tokens)
    if marker_overlap >= 2 and (support_hits or relevance >= 0.08):
        return "support"
    return "neutral"


def is_low_value_evidence(evidence: dict[str, Any]) -> bool:
    text = f"{evidence.get('title', '')} {evidence.get('summary', '')}".strip().lower()
    if len(text) < 30:
        return True
    return any(phrase in text for phrase in LOW_VALUE_PHRASES)


def score_evidence(evidence: dict[str, Any], claim: dict[str, Any]) -> dict[str, Any]:
    claim_text = claim.get("claim", "")
    title_summary = f"{evidence.get('title', '')} {evidence.get('summary', '')}"
    context = f"{claim_text} {evidence.get('query', '')} {evidence.get('expected_evidence', '')}".strip()
    relevance = max(
        jaccard(claim_text, title_summary),
        jaccard(context, title_summary),
        0.2 if claim.get("id") == evidence.get("claim_id") else 0.0,
    )
    authority = source_authority(evidence.get("source_type", ""), evidence.get("url", ""))
    direction = infer_direction(evidence, claim_text)
    if is_low_value_evidence(evidence):
        relevance = min(relevance, 0.05)
        authority = min(authority, 0.25)
    specificity = clamp(0.35 + min(len(tokenize(title_summary)), 45) / 70)
    recency = float(evidence.get("recency", 0.72))
    credibility = clamp((authority * 0.45) + (relevance * 0.25) + (specificity * 0.2) + (recency * 0.1))

    return {
        "evidence_id": evidence["id"],
        "claim_id": evidence.get("claim_id", claim.get("id")),
        "source_title": evidence.get("title", "Untitled"),
        "url": evidence.get("url", ""),
        "source": evidence.get("source", ""),
        "source_type": evidence.get("source_type", ""),
        "summary": evidence.get("summary", ""),
        "direction": direction,
        "source_authority": round(authority, 3),
        "relevance": round(clamp(relevance), 3),
        "recency": round(clamp(recency), 3),
        "specificity": round(specificity, 3),
        "credibility": round(credibility, 3),
    }


def deduplicate_evidence(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        key = ((item.get("url") or "").strip().lower(), (item.get("title") or "").strip().lower())
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def group_scores_by_claim(scores: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for score in scores:
        grouped[score.get("claim_id", "")].append(score)
    return grouped
