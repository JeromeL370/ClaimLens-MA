from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.tools.evidence_tools import deduplicate_evidence, is_low_value_evidence, jaccard, tokenize


MOCK_PATH = PROJECT_ROOT / "examples" / "mock_evidence.json"


def load_mock_evidence(path: Path = MOCK_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def mock_evidence_search(query: str, claim_id: str, max_results: int = 3) -> list[dict[str, Any]]:
    query_tokens = tokenize(query)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for item in load_mock_evidence():
        haystack = " ".join(
            str(item.get(key, ""))
            for key in ("title", "summary", "keywords", "source", "source_type")
        )
        overlap = len(query_tokens & tokenize(haystack)) / max(len(query_tokens), 1)
        score = max(overlap, jaccard(query, haystack))
        if score >= 0.22:
            evidence = dict(item)
            evidence["claim_id"] = claim_id
            candidates.append((score, evidence))

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in candidates[:max_results]]


def tavily_search(query: str, claim_id: str, max_results: int = 3) -> list[dict[str, Any]]:
    from langchain_tavily import TavilySearch

    tool = TavilySearch(max_results=max_results, topic="general")
    raw = tool.invoke({"query": query})
    results = raw.get("results", raw) if isinstance(raw, dict) else raw
    evidence: list[dict[str, Any]] = []
    for idx, item in enumerate(results if isinstance(results, list) else []):
        evidence.append(
            {
                "id": f"W{idx + 1}",
                "claim_id": claim_id,
                "title": item.get("title", "Web result"),
                "url": item.get("url", ""),
                "summary": item.get("content", item.get("snippet", "")),
                "source": item.get("url", "web"),
                "source_type": "web",
                "recency": 0.75,
            }
        )
    return [item for item in evidence if not is_low_value_evidence(item)]


def duckduckgo_search(query: str, claim_id: str, max_results: int = 3) -> list[dict[str, Any]]:
    try:
        from langchain_community.tools import DuckDuckGoSearchResults

        tool = DuckDuckGoSearchResults(num_results=max_results, output_format="list")
        raw = tool.invoke(query)
    except Exception:
        raw = []

    evidence: list[dict[str, Any]] = []
    for idx, item in enumerate(raw if isinstance(raw, list) else []):
        evidence.append(
            {
                "id": f"D{idx + 1}",
                "claim_id": claim_id,
                "title": item.get("title", "DuckDuckGo result"),
                "url": item.get("link", item.get("url", "")),
                "summary": item.get("snippet", ""),
                "source": item.get("link", "DuckDuckGo"),
                "source_type": "web",
                "recency": 0.70,
            }
        )
    return [item for item in evidence if not is_low_value_evidence(item)]


def wikipedia_search(query: str, claim_id: str, max_results: int = 1) -> list[dict[str, Any]]:
    try:
        from langchain_community.utilities import WikipediaAPIWrapper

        wiki = WikipediaAPIWrapper(top_k_results=max_results, doc_content_chars_max=700)
        text = wiki.run(query)
    except Exception:
        text = ""
    if not text:
        return []
    return [
        {
            "id": "WP1",
            "claim_id": claim_id,
            "title": f"Wikipedia: {query}",
            "url": "https://wikipedia.org",
            "summary": text[:700],
            "source": "Wikipedia",
            "source_type": "encyclopedia",
            "recency": 0.65,
        }
    ]


def search_evidence(
    query: str,
    claim_id: str,
    backend: str = "mock",
    max_results: int = 3,
) -> list[dict[str, Any]]:
    backend = (backend or "mock").lower()
    if backend == "mock":
        results = mock_evidence_search(query, claim_id, max_results=max_results)
    elif backend == "tavily":
        try:
            results = tavily_search(query, claim_id, max_results=max_results)
        except Exception:
            results = mock_evidence_search(query, claim_id, max_results=max_results)
    elif backend in {"duckduckgo", "ddg"}:
        results = duckduckgo_search(query, claim_id, max_results=max_results)
    elif backend == "wikipedia":
        results = wikipedia_search(query, claim_id, max_results=max_results)
    else:
        results = mock_evidence_search(query, claim_id, max_results=max_results)
    return deduplicate_evidence(results)
