import pytest
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from research_agent.config import Settings
from research_agent.infrastructure.llm import build_chat_model


def test_local_settings_defaults_and_cli_overrides() -> None:
    settings = Settings.load(
        environ={}, model_override="qwen2.5:7b", ollama_host_override="http://127.0.0.1:11435"
    )
    assert settings.provider == "local"
    assert settings.model == "qwen2.5:7b"
    assert settings.base_url.endswith("11435")


def test_openai_compatible_requires_secret_and_keeps_secret_redacted() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.load(environ={"LLM_PROVIDER": "openai_compatible", "LLM_MODEL": "model"})
    with pytest.raises(ValueError, match="LLM_MODEL"):
        Settings.load(
            environ={"LLM_PROVIDER": "openai_compatible", "OPENAI_API_KEY": "test-secret"}
        )
    settings = Settings.load(
        environ={
            "LLM_PROVIDER": "openai_compatible",
            "LLM_MODEL": "model",
            "OPENAI_API_KEY": "test-secret",
        }
    )
    assert settings.api_key is not None
    assert "test-secret" not in repr(settings)


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings.load(environ={"LLM_PROVIDER": "unknown"})


def test_local_provider_factory_uses_langchain_chat_ollama() -> None:
    model = build_chat_model(Settings.load(environ={}))
    assert isinstance(model, ChatOllama)


def test_compatible_provider_factory_uses_langchain_chat_openai() -> None:
    settings = Settings(
        provider="openai_compatible",
        model="tool-capable-model",
        base_url="https://api.example.org/v1",
        api_key=SecretStr("offline-test-token"),
    )
    model = build_chat_model(settings)
    assert isinstance(model, ChatOpenAI)
    assert model.max_retries == 0


def test_remote_openai_provider_rejects_cleartext_and_credentials() -> None:
    for endpoint, message in (
        ("http://research.example/v1", "HTTPS"),
        ("https://user:pass@example.org/v1", "Provider URL"),
    ):
        with pytest.raises(ValueError, match=message):
            Settings.load(
                environ={
                    "LLM_PROVIDER": "openai_compatible",
                    "LLM_MODEL": "m",
                    "OPENAI_API_KEY": "safe-token",
                    "OPENAI_BASE_URL": endpoint,
                }
            )
