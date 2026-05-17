from __future__ import annotations

from typing import Any


def evaluate_run(result: dict[str, Any]) -> dict[str, Any]:
    evidence = result.get("evidence_scores", [])
    verdicts = result.get("verdicts", [])
    support_args = result.get("support_arguments", [])
    challenge_args = result.get("challenge_arguments", [])

    coverage = 0.0
    if verdicts:
        covered = {item.get("claim_id") for item in evidence}
        coverage = len({item["claim_id"] for item in verdicts} & covered) / len(verdicts)

    cited_support = sum(1 for item in support_args if item.get("evidence_ids"))
    cited_challenge = sum(1 for item in challenge_args if item.get("evidence_ids") or item.get("weak_points"))

    return {
        "claim_count": len(verdicts),
        "evidence_count": len(evidence),
        "evidence_coverage": round(coverage, 3),
        "support_arguments_with_citations": cited_support,
        "challenge_arguments_with_citations": cited_challenge,
        "overall_confidence": result.get("confidence", 0),
        "overall_verdict": result.get("overall_verdict", "INSUFFICIENT_EVIDENCE"),
    }
