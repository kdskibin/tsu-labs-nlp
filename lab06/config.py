import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_ENV_FILE = Path(__file__).with_name(".env")
load_dotenv(_ENV_FILE)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


@dataclass(frozen=True)
class Config:
    base_url: str
    api_key: str
    model: str
    temperature: float
    timeout_seconds: float
    enable_thinking: bool
    max_tool_round_trips: int
    fetch_max_bytes: int
    fetch_max_chars: int


def load_config() -> Config:
    return Config(
        base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/"),
        api_key=os.getenv("OPENAI_API_KEY", "dummy"),
        model=os.getenv("OPENAI_MODEL", "Qwen/Qwen3.5-4B"),
        temperature=_env_float("OPENAI_TEMPERATURE", 0.2),
        timeout_seconds=_env_float("OPENAI_TIMEOUT_SECONDS", 1800.0),
        enable_thinking=_env_bool("ENABLE_THINKING", False),
        max_tool_round_trips=_env_int("MAX_TOOL_ROUND_TRIPS", 100),
        fetch_max_bytes=_env_int("FETCH_MAX_BYTES", 2_000_000),
        fetch_max_chars=_env_int("FETCH_MAX_CHARS", 16_000),
    )
