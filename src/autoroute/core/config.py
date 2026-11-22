from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for AutoRoute AI Gateway."""

    # Gateway API Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # Local SLM (Ollama)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LOCAL_MODEL: str = "qwen2.5-coder:1.5b"
    LOCAL_TIMEOUT_SECONDS: float = 30.0

    # Cloud LLM (OpenAI)
    OPENAI_API_KEY: str = ""
    CLOUD_MODEL: str = "gpt-4o-mini"
    CLOUD_TIMEOUT_SECONDS: float = 30.0

    # Routing Strategy
    ROUTING_STRATEGY: Literal["always_cloud", "always_local", "random", "heuristic", "adaptive"] = "adaptive"
    ROUTER_PROBABILITY_THRESHOLD: float = 0.50

    # Code Validation & Sandboxing
    SANDBOX_TIMEOUT_SECONDS: float = 3.0
    SANDBOX_MAX_MEMORY_MB: int = 256
    USE_DOCKER_SANDBOX: bool = False
    DOCKER_IMAGE: str = "python:3.12-slim"

    # Semantic Caching
    ENABLE_SEMANTIC_CACHE: bool = True
    CACHE_SIMILARITY_THRESHOLD: float = 0.88  # 88% Cosine Similarity match
    CACHE_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CACHE_DB_PATH: str = "data/semantic_cache.db"
    
    # Cloud LLM (Any OpenAI-Compatible Provider: OpenAI, OpenRouter, Groq, Gemini, etc.)
    CLOUD_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_API_KEY: str = ""
    CLOUD_MODEL: str = "gpt-4o-mini"
    CLOUD_TIMEOUT_SECONDS: float = 30.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
