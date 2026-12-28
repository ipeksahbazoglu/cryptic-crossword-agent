"""Project-wide settings: the one place to change the model, data paths or API key source.

Nothing here does work at import time. Values that depend on the environment are
read through functions, so importing this module never fails and tests can
control the environment with monkeypatch.
"""

import os
from pathlib import Path

# Groq free tier. gpt-oss-120b was the only candidate that solved our probe clue
# and supports tool calls and strict JSON-schema output.
MODEL = "openai/gpt-oss-120b"
# Used when Groq's free quota runs out. Google changes its free models and their limits
# often: https://aistudio.google.com shows yours.
GEMINI_MODEL = "gemini-4-hydrogen"

DATA_DIR_ENV_VAR = "CRYPTIC_AGENT_DATA_DIR"
API_KEY_ENV_VAR = "GROQ_API_KEY"
GEMINI_KEY_ENV_VAR = "GEMINI_API_KEY"
KEY_ENV_VARS = {"groq": API_KEY_ENV_VAR, "gemini": GEMINI_KEY_ENV_VAR}
MODELS_ENV_VAR = "CRYPTIC_AGENT_MODELS"
DATABASE_URL_ENV_VAR = "CRYPTIC_AGENT_DATABASE_URL"


class MissingAPIKeyError(RuntimeError):
    """Raised when a command needs the LLM API key and none is configured."""


class ModelsSettingError(RuntimeError):
    """Raised when CRYPTIC_AGENT_MODELS can't be read."""


def data_dir() -> Path:
    """Root directory for scraped posts, the lexicon and evaluation runs (default: ./data)."""
    return Path(os.environ.get(DATA_DIR_ENV_VAR, "data"))


def raw_dir() -> Path:
    """Where the scraper writes raw posts, one .jsonl file per category."""
    return data_dir() / "raw"


def lexicon_dir() -> Path:
    """Downloaded reference data (word lists, thesauri), see lexicon/sources.py."""
    return data_dir() / "lexicon"


def database_url() -> str:
    """The tutor's Postgres database (default: cryptic_tutor on this machine)."""
    return os.environ.get(DATABASE_URL_ENV_VAR) or "postgresql:///cryptic_tutor"


def models() -> list[tuple[str, str]]:
    """(provider, model) pairs in the order to use them.

    CRYPTIC_AGENT_MODELS overrides the default, as "groq:openai/gpt-oss-120b,gemini:...".
    Naming one model pins it, which is how to compare models fairly.
    """
    text = os.environ.get(MODELS_ENV_VAR) or f"groq:{MODEL},gemini:{GEMINI_MODEL}"
    pairs = [tuple(part.strip().split(":", 1)) for part in text.split(",") if part.strip()]
    if not pairs or any(len(p) != 2 or p[0] not in KEY_ENV_VARS or not p[1] for p in pairs):
        raise ModelsSettingError(
            f"{MODELS_ENV_VAR}={text!r} should list models as provider:model, separated by "
            f"commas. Providers: {', '.join(KEY_ENV_VARS)}."
        )
    return [(provider, model) for provider, model in pairs]


def get_api_key(name: str = API_KEY_ENV_VAR) -> str:
    """Return an API key (Groq's unless named), failing with a clear message if it is missing.

    Only commands that call the API should call this, so `scrape` and `--help`
    work without a key.
    """
    key = os.environ.get(name)
    if not key:
        raise MissingAPIKeyError(
            f"{name} is not set. Add it to your environment or to a .env file (see .env.example)."
        )
    return key
