"""All settings in one place, read from environment variables or the .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore": without it, any key in .env that isn't a field below is an error.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required (no default): the app refuses to start if these are missing.
    openai_api_key: str
    openrouter_api_key: str
    database_url: str

    # Optional, with sensible defaults.
    chroma_path: str = "chroma_data"
    chat_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    rerank_model: str = "nvidia/nemotron-3.5-rerank-8b:free"
    rerank_threshold: float = 0.3


settings = Settings()
