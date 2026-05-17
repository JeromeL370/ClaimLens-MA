from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "deepseek"
    llm_temperature: float = 0.2
    search_backend: str = "mock"
    max_iterations: int = 2
    max_debate_rounds: int = 2
    evidence_budget: int = 6
    confidence_threshold: float = 0.72
    conflict_threshold: float = 0.60
    output_dir: Path = PROJECT_ROOT / "outputs"
    use_llm: bool = False


def _bool_env(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def load_settings(**overrides: Any) -> Settings:
    """Load .env-backed settings, with explicit keyword overrides."""

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    load_dotenv(override=False)

    settings = Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "deepseek").lower(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        search_backend=os.getenv("SEARCH_BACKEND", "mock").lower(),
        max_iterations=int(os.getenv("MAX_ITERATIONS", "2")),
        max_debate_rounds=int(os.getenv("MAX_DEBATE_ROUNDS", "2")),
        evidence_budget=int(os.getenv("EVIDENCE_BUDGET", "6")),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.72")),
        conflict_threshold=float(os.getenv("CONFLICT_THRESHOLD", "0.60")),
        output_dir=Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "outputs"))),
        use_llm=_bool_env(os.getenv("USE_LLM"), default=False),
    )

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    if "output_dir" in clean_overrides:
        clean_overrides["output_dir"] = Path(clean_overrides["output_dir"])
    return Settings(**{**settings.__dict__, **clean_overrides})


def ensure_output_dirs(output_dir: Path) -> None:
    for child in ("reports", "evidence_ledgers", "traces"):
        (output_dir / child).mkdir(parents=True, exist_ok=True)
