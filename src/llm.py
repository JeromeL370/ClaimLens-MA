from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv


PROVIDER_ENV = {
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "gpt-4o-mini"),
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL", "deepseek-chat"),
    "qwen": ("QWEN_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL", "qwen-plus"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL", "claude-sonnet-4-5"),
    "google": ("GOOGLE_API_KEY", "GOOGLE_BASE_URL", "GOOGLE_MODEL", "gemini-2.0-flash"),
    "ollama": (None, "OLLAMA_BASE_URL", "OLLAMA_MODEL", "llama3"),
}


def _looks_placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(marker in lowered for marker in ("your-", "sk-your", "xxx", "replace_me", "demo"))


def is_llm_configured(provider: str | None = None) -> bool:
    provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
    if provider == "ollama":
        return True
    key_var = PROVIDER_ENV.get(provider, PROVIDER_ENV["openai"])[0]
    if not key_var:
        return True
    api_key = (os.getenv(key_var, "") or "").strip()
    return bool(api_key) and not _looks_placeholder(api_key)


def get_llm(provider: str | None = None, temperature: float | None = None) -> Any:
    """Create a LangChain chat model using OpenAI-compatible provider settings."""

    load_dotenv(override=False)
    provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2")) if temperature is None else temperature

    if provider not in PROVIDER_ENV:
        raise ValueError(f"Unsupported LLM_PROVIDER={provider}. Choose one of {sorted(PROVIDER_ENV)}")

    key_var, base_var, model_var, default_model = PROVIDER_ENV[provider]

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv(model_var, default_model),
            base_url=os.getenv(base_var, "http://localhost:11434"),
            temperature=temperature,
        )

    api_key = (os.getenv(key_var or "", "") or "").strip()
    if not api_key or _looks_placeholder(api_key):
        raise ValueError(f"Please configure a real {key_var} before using --use-llm.")

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv(model_var, default_model),
        api_key=api_key,
        base_url=os.getenv(base_var) or None,
        temperature=temperature,
        request_timeout=60,
    )
