from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from research_agent.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Construct the configured LangChain provider adapter."""
    if settings.provider == "local":
        return ChatOllama(
            model=settings.model,
            base_url=settings.base_url,
            temperature=0,
            async_client_kwargs={"timeout": settings.model_timeout_seconds},
        )
    if settings.api_key is None:
        raise ValueError("OPENAI_API_KEY is required for the OpenAI-compatible provider.")
    return ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.model,
        temperature=0,
        timeout=settings.model_timeout_seconds,
        max_retries=0,
        use_responses_api=False,
    )
