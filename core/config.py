"""
core/config.py
─────────────────────────────────────────────────────────────────────────────
Centralized configuration via pydantic-settings.
Reads from .env file automatically.
"""

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    # ── LLM ───────────────────────────────────────────────────────────────────
    gemini_api_key: str = Field(..., env="GEMINI_API_KEY")
    llm_model: str = Field(default="gemini-2.0-flash", env="LLM_MODEL")

    # ── Pipeline ──────────────────────────────────────────────────────────────
    max_papers: int = Field(default=5, env="MAX_PAPERS")
    max_iterations: int = Field(default=2, env="MAX_ITERATIONS")

    # ── Paths ─────────────────────────────────────────────────────────────────
    reports_dir: str = "outputs/reports"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Singleton settings instance — import this everywhere
settings = Settings()
