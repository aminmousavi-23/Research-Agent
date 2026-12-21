"""Load CLI settings without mutating the process environment."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import SecretStr

from .infrastructure.llm.ollama import DEFAULT_OLLAMA_HOST, DEFAULT_OLLAMA_MODEL
from .infrastructure.llm.openai_compatible import DEFAULT_OPENAI_BASE_URL


@dataclass(frozen=True)
class Settings:
    provider: Literal["local", "openai_compatible"]
    model: str
    base_url: str
    api_key: SecretStr | None = None
    wikipedia_user_agent: str | None = None

    @classmethod
    def load(
        cls,
        env_file: Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        model_override: str | None = None,
        ollama_host_override: str | None = None,
    ) -> "Settings":
        path = env_file if env_file is not None else Path.cwd() / ".env"
        try:
            with path.open(encoding="utf-8-sig") as stream:
                values = dotenv_values(stream=stream, interpolate=False)
        except FileNotFoundError:
            if env_file is not None:
                raise ValueError("The specified --env-file does not exist.") from None
            values = {}
        except (OSError, UnicodeError):
            raise ValueError("Could not read the environment file. Check its path and UTF-8 encoding.") from None
        values.update(os.environ if environ is None else environ)

        def get(name: str) -> str:
            return (values.get(name) or "").strip()

        provider = get("LLM_PROVIDER") or "local"
        user_agent = get("WIKIPEDIA_USER_AGENT") or None
        model = model_override if model_override is not None else get("LLM_MODEL")
        if provider == "local":
            host = ollama_host_override if ollama_host_override is not None else (
                get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
            )
            return cls("local", model or get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
                       host, wikipedia_user_agent=user_agent)
        if provider != "openai_compatible":
            raise ValueError("LLM_PROVIDER must be local or openai_compatible.")
        if ollama_host_override is not None:
            raise ValueError("--ollama-host only applies to LLM_PROVIDER=local.")
        if not model.strip():
            raise ValueError("Set LLM_MODEL to a tool-capable model for the OpenAI-compatible API.")
        api_key = get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY for the OpenAI-compatible API.")
        return cls("openai_compatible", model, get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL,
                   SecretStr(api_key), user_agent)
