from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ClaimVerificationEnv:
    evidence_budget: int = 6
    max_iterations: int = 2
    used_budget: int = 0
    claims: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    reward: float = 0.0
    actions: list[str] = field(default_factory=list)

    def reset(self) -> dict[str, Any]:
        self.used_budget = 0
        self.claims = []
        self.evidence = []
        self.done = False
        self.reward = 0.0
        self.actions = []
        return self.observe()

    def observe(self) -> dict[str, Any]:
        coverage = 0.0
        if self.claims:
            covered = {ev.get("claim_id") for ev in self.evidence}
            coverage = len({claim["id"] for claim in self.claims} & covered) / len(self.claims)
        return {
            "evidence_budget": self.evidence_budget,
            "used_budget": self.used_budget,
            "remaining_budget": max(self.evidence_budget - self.used_budget, 0),
            "claim_count": len(self.claims),
            "evidence_count": len(self.evidence),
            "coverage": round(coverage, 3),
            "done": self.done,
            "reward": round(self.reward, 3),
            "actions": list(self.actions),
        }

    def step(self, action: str, payload: Any | None = None) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        action = action.upper()
        self.actions.append(action)
        reward_delta = 0.0
        info: dict[str, Any] = {"action": action}

        if action == "DECOMPOSE_CLAIM":
            self.claims = list(payload or [])
            reward_delta = 0.2 if self.claims else -0.5
        elif action == "SEARCH_EVIDENCE":
            new_items = list(payload or [])
            allowed = max(self.evidence_budget - self.used_budget, 0)
            accepted = new_items[:allowed]
            self.evidence.extend(accepted)
            self.used_budget += len(accepted)
            reward_delta = min(len(accepted) * 0.15, 0.6)
            if new_items and not accepted:
                reward_delta -= 0.5
            info["accepted"] = len(accepted)
        elif action == "SCORE_EVIDENCE":
            scores = list(payload or [])
            authority_bonus = sum(1 for item in scores if item.get("source_authority", 0) >= 0.8) * 0.1
            reward_delta = min(authority_bonus, 0.5)
        elif action == "DEBATE":
            reward_delta = 0.3
        elif action == "REQUEST_MORE_EVIDENCE":
            reward_delta = -0.1 if self.used_budget >= self.evidence_budget else 0.1
        elif action == "FINALIZE_VERDICT":
            verdict = payload or {}
            confidence = float(verdict.get("confidence", 0))
            need_more = bool(verdict.get("need_more_evidence", False))
            reward_delta = confidence if not need_more else -0.3
            self.done = True
        else:
            reward_delta = -0.2
            info["message"] = f"Unknown action: {action}"

        self.reward += reward_delta
        return self.observe(), reward_delta, self.done, info
