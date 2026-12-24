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

DATA_DIR_ENV_VAR = "CRYPTIC_AGENT_DATA_DIR"
API_KEY_ENV_VAR = "GROQ_API_KEY"
DATABASE_URL_ENV_VAR = "CRYPTIC_AGENT_DATABASE_URL"


class MissingAPIKeyError(RuntimeError):
    """Raised when a command needs the LLM API key and none is configured."""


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


def get_api_key() -> str:
    """Return the Groq API key, failing with a clear message if it is missing.

    Only commands that call the API should call this, so `scrape` and `--help`
    work without a key.
    """
    key = os.environ.get(API_KEY_ENV_VAR)
    if not key:
        raise MissingAPIKeyError(
            f"{API_KEY_ENV_VAR} is not set. Add it to your environment or to a .env file "
            "(see .env.example)."
        )
    return key
