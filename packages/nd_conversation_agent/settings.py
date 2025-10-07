from typing import Optional
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings using Pydantic BaseSettings"""

    # Gemini APIs
    gemini_api_key: str = Field(..., env="GEMINI_API_KEY")
    gemini_checker_api_key: Optional[str] = Field(None, env="GEMINI_CHECKER_API_KEY")
    gemini_model: str = Field("gemini-pro", env="GEMINI_MODEL")
    gemini_temperature: float = Field(0.7, env="GEMINI_TEMPERATURE")

    # OpenWeatherMap API
    openweather_api_key: str = Field(..., env="OPENWEATHER_API_KEY")

    # LangSmith
    langsmith_api_key: str = Field(..., env="LANGSMITH_API_KEY")
    langsmith_project: str = Field("nd-ai-agent", env="LANGSMITH_PROJECT")
    langsmith_tracing: bool = Field(False, env="LANGSMITH_TRACING")
    langsmith_endpoint: str = Field(
        "https://api.smith.langchain.com", env="LANGSMITH_ENDPOINT"
    )

    # Vector Store
    vector_store_path: str = Field("./data/vector_store", env="VECTOR_STORE_PATH")
    embedding_model: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL"
    )

    # Hugging Face API token
    hf_api_token: Optional[str] = Field(None, env="HF_API_TOKEN")

    # Application
    debug: bool = Field(False, env="DEBUG")
    log_level: str = Field("INFO", env="LOG_LEVEL")

    class Config:
        env_file = Path(__file__).resolve().parent.parent.parent / ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
