import os
from dataclasses import dataclass, field
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

@dataclass
class Settings:
    """Settings class to manage configuration parameters loaded from environment variables."""
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "./evalops.db"))
    default_model: str = field(default_factory=lambda: os.getenv("DEFAULT_MODEL", "llama3.2:latest"))
    judge_model: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "llama3.2:latest"))
    # A task passes when its judge score is >= this value (and all deterministic checks pass).
    judge_threshold: float = field(default_factory=lambda: float(os.getenv("JUDGE_THRESHOLD", "0.7")))
    # A task regresses when (current score - baseline score) <= -regression_threshold.
    regression_threshold: float = field(default_factory=lambda: float(os.getenv("REGRESSION_THRESHOLD", "0.1")))
    # Reproducibility / resource limits for local inference.
    temperature: float = field(default_factory=lambda: float(os.getenv("EVAL_TEMPERATURE", "0.0")))
    seed: int = field(default_factory=lambda: int(os.getenv("EVAL_SEED", "42")))
    max_output_tokens: int = field(default_factory=lambda: int(os.getenv("EVAL_MAX_OUTPUT_TOKENS", "512")))
    judge_max_output_tokens: int = field(default_factory=lambda: int(os.getenv("JUDGE_MAX_OUTPUT_TOKENS", "300")))
    # 1 = sequential (default). Local Ollama serialises requests anyway; >1 only inflates latency.
    eval_concurrency: int = field(default_factory=lambda: max(1, int(os.getenv("EVAL_CONCURRENCY", "1"))))
    ollama_timeout_s: float = field(default_factory=lambda: float(os.getenv("OLLAMA_TIMEOUT", "120")))
    ollama_max_retries: int = field(default_factory=lambda: int(os.getenv("OLLAMA_MAX_RETRIES", "1")))
    judge_max_attempts: int = field(default_factory=lambda: max(1, int(os.getenv("JUDGE_MAX_ATTEMPTS", "2"))))

# Singleton instance
_settings_instance: Optional[Settings] = None

def get_settings() -> Settings:
    """
    Get the singleton instance of the Settings class.
    
    Returns:
        Settings: Configured settings instance.
    """
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance

def reset_settings() -> None:
    """
    Reset the singleton settings instance.
    Useful for testing to avoid state leakage.
    """
    global _settings_instance
    _settings_instance = None

