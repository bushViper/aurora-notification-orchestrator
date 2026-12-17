"""
Shared utilities for Project Aurora.
====================================
Centralizes logging, schema/type parsing, CSV discovery, API key checks,
time-zone mappings, and notification template quality validation so every
pipeline stage shares a single source of truth.
"""

from __future__ import annotations

import csv
import logging
import os
import re
from typing import Any, Iterable

# ── Canonical Time Zone / Window Mappings ─────────────────────────────────────
WINDOW_TO_ZONE: dict[str, int] = {
    "early_morning": 1,
    "mid_morning": 2,
    "afternoon": 3,
    "late_afternoon": 4,
    "evening": 5,
    "night": 6,
}
ZONE_TO_WINDOW: dict[int, str] = {v: k for k, v in WINDOW_TO_ZONE.items()}
ALL_ZONES: list[int] = [1, 2, 3, 4, 5, 6]
ZONE_TIME_MAP: dict[int, tuple[int, int]] = {
    1: (6, 9),
    2: (9, 12),
    3: (12, 15),
    4: (15, 18),
    5: (18, 21),
    6: (21, 24),
}

# ── Excluded substrings when auto-detecting raw behavioral CSVs ───────────────
_EXCLUDED_CSV_KEYWORDS = (
    "segment",
    "goal",
    "schedule",
    "template",
    "theme",
    "timing",
    "experiment",
    "delta",
    "notification",
    "rl_",
    "learning",
)

# ── Template Quality Constants ────────────────────────────────────────────────
MAX_TITLE_CHARS = 40
MAX_BODY_CHARS = 90
ALLOWED_PLACEHOLDERS = frozenset({
    "coins_balance",
    "streak_current",
    "exercises_completed_7d",
    "sessions_last_7d",
})
_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a clean, idempotent logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def find_behavioral_csv(search_dir: str = ".") -> str:
    """Auto-detect the raw user behavioral CSV in ``search_dir``."""
    try:
        entries = sorted(os.listdir(search_dir))
    except OSError:
        return "user_behavioral_data.csv"

    candidates = [
        f
        for f in entries
        if f.endswith(".csv")
        and "user" in f.lower()
        and not any(kw in f.lower() for kw in _EXCLUDED_CSV_KEYWORDS)
    ]
    if candidates:
        return os.path.join(search_dir, candidates[0]) if search_dir != "." else candidates[0]
    return os.path.join(search_dir, "user_behavioral_data.csv") if search_dir != "." else "user_behavioral_data.csv"


def parse_bool(value: Any, default: bool = False) -> bool:
    """Safely coerce strings, ints, floats, and bools to ``bool``."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return default
        return bool(int(value))
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "t"):
        return True
    if text in ("false", "0", "no", "n", "f", ""):
        return False
    return default


def safe_float(val: Any, default: float = 0.0) -> float:
    """Convert ``val`` to float, returning ``default`` on failure or NaN."""
    try:
        out = float(val)
        return default if out != out else out
    except (TypeError, ValueError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    """Convert ``val`` to int via float, returning ``default`` on failure."""
    try:
        out = float(val)
        if out != out:  # NaN
            return default
        return int(out)
    except (TypeError, ValueError):
        return default


def require_env_key(env_var: str, hint: str = "") -> str:
    """Return environment variable value or raise a clear ``EnvironmentError``."""
    val = (os.getenv(env_var) or "").strip()
    if not val:
        extra = f" {hint}" if hint else ""
        raise EnvironmentError(
            f"Missing required environment variable '{env_var}'. "
            f"Set it in your environment or .env file.{extra}"
        )
    return val


def read_csv_dicts(path: str) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts, returning ``[]`` if missing."""
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_required_columns(
    actual_columns: Iterable[str],
    required_columns: Iterable[str],
    context: str = "dataset",
) -> None:
    """Raise a descriptive ``ValueError`` if any required columns are missing."""
    actual_set = set(actual_columns)
    missing = [c for c in required_columns if c not in actual_set]
    if missing:
        raise ValueError(
            f"Schema mismatch in {context}. Missing required columns: {missing}. "
            f"Found columns: {sorted(actual_set)}"
        )


def validate_template_row(template: dict[str, Any]) -> list[str]:
    """
    Validate a bilingual notification template against Aurora quality rules.

    Returns a list of human-readable warning strings (empty if fully compliant).
    """
    warnings: list[str] = []
    required_fields = (
        "theme_used",
        "message_title_en",
        "message_title_hi",
        "message_body_en",
        "message_body_hi",
        "cta_text_en",
        "cta_text_hi",
    )
    for field in required_fields:
        if not str(template.get(field, "") or "").strip():
            warnings.append(f"missing_field:{field}")

    for title_field in ("message_title_en", "message_title_hi"):
        text = str(template.get(title_field, "") or "")
        if len(text) > MAX_TITLE_CHARS:
            warnings.append(f"title_too_long:{title_field}({len(text)}>{MAX_TITLE_CHARS})")

    for body_field in ("message_body_en", "message_body_hi"):
        text = str(template.get(body_field, "") or "")
        if len(text) > MAX_BODY_CHARS:
            warnings.append(f"body_too_long:{body_field}({len(text)}>{MAX_BODY_CHARS})")

    for text_field in ("message_title_en", "message_title_hi", "message_body_en", "message_body_hi"):
        text = str(template.get(text_field, "") or "")
        for ph in _PLACEHOLDER_RE.findall(text):
            if ph not in ALLOWED_PLACEHOLDERS:
                warnings.append(f"unknown_placeholder:{text_field}:{{{ph}}}")

    return warnings
