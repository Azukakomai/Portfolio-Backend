from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_ROOT / "data"


def _split_origins(value: str | None) -> tuple[str, ...]:
    if not value:
        return ("http://localhost:3000", "http://127.0.0.1:3000")
    origins = [origin.strip().rstrip("/") for origin in value.split(",")]
    return tuple(origin for origin in origins if origin)


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    )
    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: _split_origins(os.getenv("ALLOWED_ORIGINS"))
    )
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    top_k: int = 4
    rrf_k: int = 60
    max_message_chars: int = 1000
    max_history_messages: int = 8
    # Worst case after history slicing and assistant-turn trimming: 8 * 1000.
    max_request_chars: int = 8000
    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60


settings = Settings()
