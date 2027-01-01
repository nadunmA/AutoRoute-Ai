from pathlib import Path
from typing import Any, Dict, Literal, Tuple, Type
import yaml
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Loads nested settings from autoroute.yaml if present."""

    def __init__(self, settings_cls: Type[BaseSettings], yaml_path: str = "autoroute.yaml"):
        super().__init__(settings_cls)
        self.yaml_path = Path(yaml_path)

    def get_field_value(self, field: FieldInfo, field_name: str) -> Tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> Dict[str, Any]:
        if not self.yaml_path.exists():
            return {}
        try:
            raw = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8")) or {}
        except Exception:
            return {}

        mapped: Dict[str, Any] = {}
        gateway = raw.get("gateway", {}) or {}
        local = raw.get("local", {}) or {}
        cloud = raw.get("cloud", {}) or {}
        routing = raw.get("routing", {}) or {}
        cache = raw.get("semantic_cache", {}) or {}

        mapping = {
            "HOST": gateway.get("host"),
            "PORT": gateway.get("port"),
            "DEBUG": gateway.get("debug"),
            "OLLAMA_BASE_URL": local.get("ollama_base_url"),
            "LOCAL_MODEL": local.get("model"),
            "LOCAL_TIMEOUT_SECONDS": local.get("timeout_seconds"),
            "CLOUD_BASE_URL": cloud.get("base_url"),
            "CLOUD_MODEL": cloud.get("model"),
            "CLOUD_TIMEOUT_SECONDS": cloud.get("timeout_seconds"),
            "ENABLE_MOCK_CLOUD": cloud.get("enable_mock_fallback"),
            "ROUTING_STRATEGY": routing.get("strategy"),
            "ROUTER_PROBABILITY_THRESHOLD": routing.get("probability_threshold"),
            "ENABLE_SHADOW_AUDIT": routing.get("enable_shadow_audit"),
            "SHADOW_AUDIT_RATE": routing.get("shadow_audit_rate"),
            "ENABLE_SEMANTIC_CACHE": cache.get("enabled"),
            "CACHE_SIMILARITY_THRESHOLD": cache.get("similarity_threshold"),
            "CACHE_EMBEDDING_MODEL": cache.get("embedding_model"),
            "CACHE_DB_PATH": cache.get("db_path"),
        }
        return {k: v for k, v in mapping.items() if v is not None}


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
    LOCAL_MAX_CONCURRENT: int = 4

    # Cloud LLM (Any OpenAI-Compatible Provider: OpenAI, OpenRouter, Groq, Gemini, etc.)
    CLOUD_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_API_KEY: str = ""
    CLOUD_MODEL: str = "gpt-4o-mini"
    CLOUD_TIMEOUT_SECONDS: float = 30.0
    ENABLE_MOCK_CLOUD: bool = False

    # Routing Strategy
    ROUTING_STRATEGY: Literal["always_cloud", "always_local", "random", "heuristic", "adaptive"] = "adaptive"
    ROUTER_PROBABILITY_THRESHOLD: float = 0.65

    # Code Validation & Sandboxing
    SANDBOX_TIMEOUT_SECONDS: float = 3.0
    SANDBOX_MAX_MEMORY_MB: int = 256
    USE_DOCKER_SANDBOX: bool = False
    DOCKER_IMAGE: str = "python:3.12-slim"

    # Semantic Caching
    ENABLE_SEMANTIC_CACHE: bool = True
    CACHE_SIMILARITY_THRESHOLD: float = 0.88
    CACHE_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CACHE_DB_PATH: str = "data/semantic_cache.db"

    # Adaptive Self-Learning Brain (Online SGD + Bandit + Failure Memory)
    ENABLE_ONLINE_LEARNING: bool = True
    CANARY_EXPLORATION_RATE: float = 0.10
    FAILURE_SIMILARITY_THRESHOLD: float = 0.85

    # Async Shadow Auditing (Over-Escalation Detection)
    ENABLE_SHADOW_AUDIT: bool = True
    SHADOW_AUDIT_RATE: float = 0.10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: init > env > .env > autoroute.yaml > defaults
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


settings = Settings()