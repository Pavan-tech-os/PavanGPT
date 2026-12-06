"""Backend settings, read from environment variables (see .env.example). No secrets in code."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    return str(_env(name, str(default))).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # --- model files -----------------------------------------------------------------
    model_dir: Path = PROJECT_ROOT / "ai_model" / "checkpoints"
    checkpoint_name: str = "best.pt"
    tokenizer_name: str = "tokenizer.json"
    model_url: Optional[str] = None       # optional: download weights at startup
    tokenizer_url: Optional[str] = None
    hf_token: Optional[str] = field(default=None, repr=False)  # for private Hugging Face repos
    device: str = "auto"
    # --- provider: "local" = your own trained model, "gemini" = Google Gemini API ------
    provider: str = "local"
    gemini_api_key: Optional[str] = field(default=None, repr=False)  # secret: env var only
    gemini_model: str = "gemini-2.5-flash"  # check Google AI Studio for current model names
    gemini_system_prompt: str = "You are PavanGPT, a helpful, concise assistant."
    # --- web ---------------------------------------------------------------------------
    allowed_origins: List[str] = field(default_factory=lambda: ["http://localhost:5173"])
    trust_proxy: bool = False             # use X-Forwarded-For for rate limiting (true behind HF/Vercel)
    # --- limits ------------------------------------------------------------------------
    max_input_chars: int = 2000
    max_new_tokens_limit: int = 512
    rate_limit_per_minute: int = 30
    request_timeout_seconds: float = 60.0  # max generation time per request
    queue_timeout_seconds: float = 30.0    # max wait for the model when others are generating
    session_ttl_seconds: int = 3600
    max_sessions: int = 1000
    max_history_turns: int = 40
    # --- generation defaults -----------------------------------------------------------
    default_temperature: float = 0.8
    default_top_k: int = 40
    default_top_p: float = 0.95
    default_max_new_tokens: int = 128
    default_repetition_penalty: float = 1.1

    @classmethod
    def from_env(cls) -> "Settings":
        origins = [o.strip().rstrip("/") for o in _env("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
        return cls(
            model_dir=Path(_env("MODEL_DIR", str(cls.model_dir))),
            checkpoint_name=_env("CHECKPOINT_NAME", "best.pt"),
            tokenizer_name=_env("TOKENIZER_NAME", "tokenizer.json"),
            model_url=_env("MODEL_URL"),
            tokenizer_url=_env("TOKENIZER_URL"),
            hf_token=_env("HF_TOKEN"),
            device=_env("DEVICE", "auto"),
            provider=_env("PROVIDER", "local").strip().lower(),
            gemini_api_key=_env("GEMINI_API_KEY"),
            gemini_model=_env("GEMINI_MODEL", "gemini-2.5-flash"),
            gemini_system_prompt=_env("GEMINI_SYSTEM_PROMPT", "You are PavanGPT, a helpful, concise assistant."),
            allowed_origins=origins,
            trust_proxy=_env_bool("TRUST_PROXY", False),
            max_input_chars=int(_env("MAX_INPUT_CHARS", "2000")),
            max_new_tokens_limit=int(_env("MAX_NEW_TOKENS_LIMIT", "512")),
            rate_limit_per_minute=int(_env("RATE_LIMIT_PER_MINUTE", "30")),
            request_timeout_seconds=float(_env("REQUEST_TIMEOUT_SECONDS", "60")),
            queue_timeout_seconds=float(_env("QUEUE_TIMEOUT_SECONDS", "30")),
            session_ttl_seconds=int(_env("SESSION_TTL_SECONDS", "3600")),
            max_sessions=int(_env("MAX_SESSIONS", "1000")),
        )
