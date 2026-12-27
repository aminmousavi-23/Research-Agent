from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    provider: Literal["local", "openai_compatible"] = "local"
    model: str = "llama3.2:3b"
    base_url: str = "http://127.0.0.1:11434"
    api_key: SecretStr | None = None
    model_timeout_seconds: float = Field(default=120, gt=0)
    wikipedia_language: str = "en"
    wikipedia_user_agent: str = "research_agent/0.2 (Wikipedia article research)"

    @field_validator("model")
    @classmethod
    def model_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Model name cannot be blank.")
        return value.strip()

    @field_validator("model_timeout_seconds")
    @classmethod
    def timeout_is_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("LLM_TIMEOUT_SECONDS must be finite.")
        return value

    @model_validator(mode="after")
    def endpoint_is_safe(self) -> Settings:
        try:
            url = httpx.URL(self.base_url)
        except (httpx.InvalidURL, ValueError):
            raise ValueError("Provider base URL is invalid.") from None
        normalized = str(url)
        if (
            not url.host
            or url.userinfo
            or "?" in normalized
            or "#" in normalized
            or url.scheme not in {"http", "https"}
        ):
            raise ValueError(
                "Provider URL must be absolute HTTP(S) without credentials, query, or fragment."
            )
        if self.provider == "openai_compatible" and not (
            url.scheme == "https"
            or (url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"})
        ):
            raise ValueError("OpenAI-compatible endpoints require HTTPS except on loopback.")
        return self

    @classmethod
    def load(
        cls,
        env_file: Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        model_override: str | None = None,
        ollama_host_override: str | None = None,
    ) -> Settings:
        values: dict[str, str] = {}
        if environ is None or env_file is not None:
            path = env_file if env_file is not None else Path.cwd() / ".env"
            try:
                with path.open(encoding="utf-8-sig") as stream:
                    values = {
                        k: v
                        for k, v in dotenv_values(stream=stream, interpolate=False).items()
                        if v is not None
                    }
            except FileNotFoundError:
                if env_file is not None:
                    raise ValueError("The specified environment file does not exist.") from None
            except (OSError, UnicodeError):
                raise ValueError("Could not read the environment file.") from None
        values.update(os.environ if environ is None else environ)
        provider = values.get("LLM_PROVIDER", "").strip() or "local"
        configured_model = values.get("LLM_MODEL", "").strip()
        model = model_override or configured_model
        if provider == "local":
            model = model or values.get("OLLAMA_MODEL", "").strip() or "llama3.2:3b"
        base_url = (
            (
                ollama_host_override
                or values.get("OLLAMA_HOST", "").strip()
                or "http://127.0.0.1:11434"
            )
            if provider == "local"
            else (values.get("OPENAI_BASE_URL", "").strip() or "https://api.openai.com/v1")
        )
        if provider not in {"local", "openai_compatible"}:
            raise ValueError("LLM_PROVIDER must be local or openai_compatible.")
        if provider == "openai_compatible" and ollama_host_override is not None:
            raise ValueError("--ollama-host only applies to the local provider.")
        if provider == "openai_compatible" and not model:
            raise ValueError("Set LLM_MODEL to a tool-capable OpenAI-compatible model.")
        key = values.get("OPENAI_API_KEY", "").strip()
        if provider == "openai_compatible" and not key:
            raise ValueError("Set OPENAI_API_KEY for the OpenAI-compatible provider.")
        if provider == "openai_compatible" and any(not 33 <= ord(char) <= 126 for char in key):
            raise ValueError("OPENAI_API_KEY must be a printable bearer token without whitespace.")
        return cls(
            provider=cast(Literal["local", "openai_compatible"], provider),
            model=model,
            base_url=base_url,
            api_key=SecretStr(key) if key else None,
            model_timeout_seconds=float(values.get("LLM_TIMEOUT_SECONDS", "120")),
            wikipedia_language=values.get("WIKIPEDIA_LANGUAGE", "").strip() or "en",
            wikipedia_user_agent=values.get("WIKIPEDIA_USER_AGENT", "").strip()
            or "research_agent/0.2 (Wikipedia article research)",
        )
