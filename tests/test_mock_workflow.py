from src.config import load_settings
from src.agents import decompose_claim_node
from src.graph import run_verification


def test_mock_workflow_produces_report(tmp_path):
    settings = load_settings(
        search_backend="mock",
        output_dir=tmp_path,
        use_llm=False,
        evidence_budget=4,
        max_iterations=2,
    )
    result = run_verification("LangGraph is designed for stateful, long-running agent workflows.", settings)

    assert result["final_report"].startswith("# Claim Verification Report")
    assert result["evidence_scores"]
    assert result["verdicts"]
    assert result["artifact_paths"]["report"]


def test_mock_refuted_claim(tmp_path):
    settings = load_settings(search_backend="mock", output_dir=tmp_path, use_llm=False, evidence_budget=4)
    result = run_verification("Solar panels can generate electricity without sunlight at night.", settings)

    assert result["overall_verdict"] in {"REFUTED", "MIXED"}
    assert result["confidence"] > 0


def test_decomposer_preserves_llm_verification_metadata(monkeypatch, tmp_path):
    class FakeResponse:
        content = """
        {
          "atomic_claims": [
            {
              "id": "C1",
              "claim": "The policy caused a measurable decrease in emissions",
              "type": "causal",
              "priority": "high",
              "evidence_need": "before/after emissions data with controls",
              "why_needed": "The whole claim depends on a causal link, not just correlation.",
              "verification_question": "Did emissions decrease because of the policy?",
              "possible_disconfirming_evidence": "emissions fell before the policy or due to unrelated market changes"
            }
          ]
        }
        """

    class FakeLLM:
        def invoke(self, _messages):
            return FakeResponse()

    monkeypatch.setattr("src.agents.is_llm_configured", lambda _provider=None: True)
    monkeypatch.setattr("src.agents.get_llm", lambda *_args, **_kwargs: FakeLLM())

    settings = load_settings(output_dir=tmp_path, use_llm=True)
    state = {
        "raw_claim": "The policy reduced emissions.",
        "use_llm": settings.use_llm,
        "llm_provider": settings.llm_provider,
        "llm_temperature": settings.llm_temperature,
        "evidence_budget": settings.evidence_budget,
        "max_iterations": settings.max_iterations,
        "atomic_claims": [],
        "evidence_pool": [],
        "env_state": {},
    }

    result = decompose_claim_node(state)

    assert result["atomic_claims"][0]["claim"] == "The policy caused a measurable decrease in emissions"
    assert result["atomic_claims"][0]["why_needed"].startswith("The whole claim depends")
    assert result["atomic_claims"][0]["verification_question"] == "Did emissions decrease because of the policy?"


def test_decomposer_fallback_does_not_syntax_split_conjunctions(tmp_path):
    settings = load_settings(output_dir=tmp_path, use_llm=False)
    state = {
        "raw_claim": "Python is used in data science and automation.",
        "use_llm": settings.use_llm,
        "llm_provider": settings.llm_provider,
        "llm_temperature": settings.llm_temperature,
        "evidence_budget": settings.evidence_budget,
        "max_iterations": settings.max_iterations,
        "atomic_claims": [],
        "evidence_pool": [],
        "env_state": {},
    }

    result = decompose_claim_node(state)

    assert len(result["atomic_claims"]) == 1
    assert result["atomic_claims"][0]["claim"] == "Python is used in data science and automation"
    assert "conservatively verifies the original claim" in result["atomic_claims"][0]["why_needed"]
