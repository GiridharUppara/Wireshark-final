"""
config.py — Environment-based configuration for the health AI backend.

Priority: environment variables > .env file > defaults.
"""

import os
import logging
from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_env_path = Path(__file__).parent.parent.parent / ".env"


class Settings(BaseSettings):
    # App
    app_title: str = "AI Health Demo"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    allowed_origins: list[str] = ["*"]

    # Azure OpenAI (optional — agentic workflow degrades gracefully without it)
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4o"
    azure_openai_api_version: str = "2024-12-01-preview"

    # ML
    model_path: str = str(Path(__file__).parent.parent / "artifacts" / "model.pkl")
    max_image_bytes: int = 10 * 1024 * 1024  # 10 MB

    model_config = SettingsConfigDict(
        env_file=str(_env_path),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def llm_ok(self) -> bool:
        return bool(
            self.azure_openai_endpoint
            and self.azure_openai_api_key
            and "YOUR" not in self.azure_openai_endpoint
        )


@lru_cache()
def get_settings() -> Settings:
    s = Settings()
    logging.basicConfig(
        level=getattr(logging, s.log_level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    return s
