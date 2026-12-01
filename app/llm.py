"""The chat model used for routing and answering."""

from langchain_openai import ChatOpenAI

from app.config import settings


def get_chat_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,  # pydantic-settings doesn't put .env into os.environ
        reasoning_effort="none",  # gpt-6-luna "thinks" by default; we don't need it here
        timeout=30,
        max_retries=2,
    )
