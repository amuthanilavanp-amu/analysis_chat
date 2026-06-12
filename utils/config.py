"""
InsightForge AI - Application Configuration Module.

Centralizes all application settings, theme configuration, Gemini AI model
initialization, and chart color palettes. All secrets are loaded from
environment variables via python-dotenv.

Author: Joshua Amuthanilavan
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load environment variables from .env at project root
# ---------------------------------------------------------------------------
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

# ---------------------------------------------------------------------------
# Application Identity
# ---------------------------------------------------------------------------
APP_NAME: str = "InsightForge AI"
CREATOR: str = "Joshua Amuthanilavan"
VERSION: str = "1.0.0"
DESCRIPTION: str = (
    "AI-powered data analytics platform that transforms raw data into "
    "actionable insights using advanced machine learning and Google Gemini."
)

# ---------------------------------------------------------------------------
# File Handling Limits
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_MB: int = 500
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
SUPPORTED_FORMATS: List[str] = [".csv", ".xlsx", ".xls", ".sqlite", ".db", ".sql"]

# ---------------------------------------------------------------------------
# Gemini AI Configuration
# ---------------------------------------------------------------------------
GEMINI_MODEL: str = "gemini-2.0-flash"
GEMINI_API_KEY: Optional[str] = os.getenv("GOOGLE_API_KEY")

# Safety / generation defaults
GEMINI_TEMPERATURE: float = 0.3
GEMINI_MAX_OUTPUT_TOKENS: int = 8192


def get_gemini_model():
    """Configure and return a Google Gemini GenerativeModel instance.

    Returns:
        google.generativeai.GenerativeModel: Configured model ready for
        content generation.

    Raises:
        ValueError: If the GOOGLE_API_KEY environment variable is not set.
    """
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise ImportError(
            "google-generativeai package is required. "
            "Install it with: pip install google-generativeai"
        ) from exc

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Please add it to your .env file "
            "or set it as an environment variable."
        )

    genai.configure(api_key=api_key)

    generation_config = genai.types.GenerationConfig(
        temperature=GEMINI_TEMPERATURE,
        max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
    )

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        generation_config=generation_config,
    )
    return model


# ---------------------------------------------------------------------------
# Theme Colors
# ---------------------------------------------------------------------------
THEME_COLORS: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg_primary": "#0E1117",
        "bg_secondary": "#1A1D23",
        "bg_card": "#21252B",
        "text_primary": "#FAFAFA",
        "text_secondary": "#B0B8C1",
        "accent_primary": "#6C63FF",
        "accent_secondary": "#00D2FF",
        "accent_gradient_start": "#6C63FF",
        "accent_gradient_end": "#00D2FF",
        "success": "#00E676",
        "warning": "#FFC107",
        "error": "#FF5252",
        "info": "#448AFF",
        "border": "#2D333B",
        "hover": "#30363D",
    },
    "light": {
        "bg_primary": "#FFFFFF",
        "bg_secondary": "#F5F7FA",
        "bg_card": "#FFFFFF",
        "text_primary": "#1A1D23",
        "text_secondary": "#5A6270",
        "accent_primary": "#6C63FF",
        "accent_secondary": "#00B8D4",
        "accent_gradient_start": "#6C63FF",
        "accent_gradient_end": "#00B8D4",
        "success": "#00C853",
        "warning": "#FF9800",
        "error": "#D32F2F",
        "info": "#1565C0",
        "border": "#E1E4E8",
        "hover": "#F0F2F5",
    },
}

# ---------------------------------------------------------------------------
# Chart Color Palette (Plotly-compatible)
# ---------------------------------------------------------------------------
CHART_COLORS: List[str] = [
    "#6C63FF",  # Primary Purple
    "#00D2FF",  # Cyan
    "#FF6B6B",  # Coral
    "#4ECB71",  # Green
    "#FFD93D",  # Yellow
    "#FF8A5C",  # Orange
    "#A78BFA",  # Lavender
    "#F472B6",  # Pink
    "#34D399",  # Teal
    "#60A5FA",  # Sky Blue
    "#FBBF24",  # Amber
    "#C084FC",  # Violet
    "#FB7185",  # Rose
    "#2DD4BF",  # Emerald
    "#818CF8",  # Indigo
]

# ---------------------------------------------------------------------------
# Database Defaults
# ---------------------------------------------------------------------------
DEFAULT_DB_PORTS: Dict[str, int] = {
    "mysql": 3306,
    "postgresql": 5432,
    "sqlite": 0,
}

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
