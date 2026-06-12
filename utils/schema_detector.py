"""
InsightForge AI - Schema Detection Module.

Automatically classifies column types, identifies the dataset domain using
Gemini AI, detects inter-column relationships, generates business
descriptions, and suggests analytically relevant questions — all dynamically
derived from the data itself.

Author: Joshua Amuthanilavan
"""

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column-type classification
# ---------------------------------------------------------------------------

# Name patterns used as hints during column-type inference
_ID_PATTERNS = re.compile(
    r"(^id$|_id$|^pk$|^key$|^index$|^uuid$|^guid$|^code$|_key$|_pk$|_code$)",
    re.IGNORECASE,
)
_DATE_PATTERNS = re.compile(
    r"(date|time|timestamp|created|updated|modified|year|month|day|dob|"
    r"birth|expir|deadline|start|end|period)",
    re.IGNORECASE,
)
_BOOL_VALUES = {"true", "false", "yes", "no", "y", "n", "1", "0", "t", "f"}


def detect_column_types(df: pd.DataFrame) -> Dict[str, str]:
    """Classify every column into a semantic type using dtype inspection,
    cardinality ratios, and name-pattern heuristics.

    Possible types:
        ``numeric``, ``categorical``, ``datetime``, ``text``, ``boolean``,
        ``id``

    Args:
        df: The input DataFrame.

    Returns:
        A dict mapping column name → detected type string.
    """
    result: Dict[str, str] = {}
    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        dtype = series.dtype
        nunique = series.nunique()
        non_null = series.dropna()

        # ----- Datetime -----
        if pd.api.types.is_datetime64_any_dtype(dtype):
            result[col] = "datetime"
            continue

        # ----- Boolean -----
        if pd.api.types.is_bool_dtype(dtype):
            result[col] = "boolean"
            continue

        # ----- Numeric -----
        if pd.api.types.is_numeric_dtype(dtype):
            # Check for boolean-like (only 0/1)
            unique_vals = set(non_null.unique())
            if unique_vals.issubset({0, 1, 0.0, 1.0}) and len(unique_vals) <= 2:
                result[col] = "boolean"
                continue

            # Check for ID-like integer column
            if _ID_PATTERNS.search(col):
                result[col] = "id"
                continue

            # High-cardinality integer with sequential pattern → id
            if pd.api.types.is_integer_dtype(dtype) and n_rows > 0:
                uniqueness = nunique / n_rows
                if uniqueness > 0.9 and nunique > 20:
                    result[col] = "id"
                    continue

            result[col] = "numeric"
            continue

        # ----- Non-numeric (object / category / string) -----
        str_col = col.lower()

        # Name-based date hint
        if _DATE_PATTERNS.search(str_col):
            try:
                converted = pd.to_datetime(series, errors="coerce")
                if converted.notna().sum() / max(n_rows, 1) > 0.6:
                    result[col] = "datetime"
                    continue
            except (ValueError, TypeError, OverflowError):
                pass

        # Boolean-like strings
        if nunique <= 3 and n_rows > 0:
            lower_vals = {str(v).strip().lower() for v in non_null.unique()}
            if lower_vals.issubset(_BOOL_VALUES):
                result[col] = "boolean"
                continue

        # ID pattern in name
        if _ID_PATTERNS.search(str_col):
            result[col] = "id"
            continue

        # Text vs categorical — based on average string length and cardinality
        if n_rows > 0 and len(non_null) > 0:
            avg_len = non_null.astype(str).str.len().mean()
            uniqueness = nunique / n_rows

            if avg_len > 50 or (uniqueness > 0.8 and avg_len > 20):
                result[col] = "text"
                continue

        result[col] = "categorical"

    return result


# ---------------------------------------------------------------------------
# Dataset-domain identification (Gemini-powered)
# ---------------------------------------------------------------------------


def identify_dataset_type(df: pd.DataFrame, model: Any) -> dict:
    """Use Gemini AI to classify the business domain of the dataset.

    Sends column names, dtypes, and a few sample rows to the model and
    returns a structured result.

    Args:
        df: The input DataFrame.
        model: A ``google.generativeai.GenerativeModel`` instance.

    Returns:
        A dict with keys ``type`` (str), ``confidence`` (float 0-1), and
        ``reasoning`` (str).
    """
    col_info = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        nunique = df[col].nunique()
        sample_vals = df[col].dropna().head(3).tolist()
        col_info.append(
            f"  - {col} (dtype={dtype}, unique={nunique}, "
            f"samples={sample_vals})"
        )

    column_block = "\n".join(col_info)
    sample_rows = df.head(5).to_string(index=False, max_colwidth=40)

    prompt = f"""Analyze this dataset and identify its business domain/type.

COLUMNS:
{column_block}

SAMPLE DATA (first 5 rows):
{sample_rows}

Respond in EXACTLY this format (no markdown, no extra text):
TYPE: <one-phrase domain name, e.g. "E-commerce Sales", "Healthcare Records", "Financial Transactions">
CONFIDENCE: <float between 0.0 and 1.0>
REASONING: <one-sentence explanation>"""

    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        return _parse_dataset_type_response(text)
    except Exception as exc:
        return {
            "type": "General Dataset",
            "confidence": 0.0,
            "reasoning": f"Could not classify dataset: {str(exc)}",
        }


def _parse_dataset_type_response(text: str) -> dict:
    """Parse the structured TYPE / CONFIDENCE / REASONING response."""
    result = {
        "type": "General Dataset",
        "confidence": 0.5,
        "reasoning": "Parsed from AI response.",
    }

    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("TYPE:"):
            result["type"] = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CONFIDENCE:"):
            try:
                result["confidence"] = float(line.split(":", 1)[1].strip())
            except ValueError:
                result["confidence"] = 0.5
        elif line.upper().startswith("REASONING:"):
            result["reasoning"] = line.split(":", 1)[1].strip()

    return result


# ---------------------------------------------------------------------------
# Inter-column relationship detection
# ---------------------------------------------------------------------------


def detect_relationships(df: pd.DataFrame) -> List[dict]:
    """Find potential relationships between columns.

    For numeric pairs: Pearson correlation > 0.7.
    For categorical pairs: Jaccard similarity of value sets > 0.3.

    Args:
        df: The input DataFrame.

    Returns:
        A list of dicts, each with ``col_a``, ``col_b``, ``type``
        (``'correlation'`` or ``'shared_values'``), and ``strength`` (float).
    """
    relationships: List[dict] = []

    # --- Numeric correlations ---
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] >= 2:
        corr_matrix = numeric_df.corr()
        seen = set()
        for col_a in corr_matrix.columns:
            for col_b in corr_matrix.columns:
                if col_a == col_b:
                    continue
                pair = tuple(sorted([col_a, col_b]))
                if pair in seen:
                    continue
                seen.add(pair)

                corr_val = corr_matrix.loc[col_a, col_b]
                if abs(corr_val) > 0.7:
                    relationships.append(
                        {
                            "col_a": col_a,
                            "col_b": col_b,
                            "type": "correlation",
                            "strength": round(float(corr_val), 4),
                        }
                    )

    # --- Categorical shared-value overlap ---
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if len(cat_cols) >= 2:
        seen_cat = set()
        for i, col_a in enumerate(cat_cols):
            set_a = set(df[col_a].dropna().astype(str).unique())
            if not set_a:
                continue
            for col_b in cat_cols[i + 1:]:
                pair = tuple(sorted([col_a, col_b]))
                if pair in seen_cat:
                    continue
                seen_cat.add(pair)

                set_b = set(df[col_b].dropna().astype(str).unique())
                if not set_b:
                    continue

                intersection = len(set_a & set_b)
                union = len(set_a | set_b)
                jaccard = intersection / union if union > 0 else 0

                if jaccard > 0.3:
                    relationships.append(
                        {
                            "col_a": col_a,
                            "col_b": col_b,
                            "type": "shared_values",
                            "strength": round(jaccard, 4),
                        }
                    )

    # Sort by strength descending
    relationships.sort(key=lambda r: abs(r["strength"]), reverse=True)
    return relationships


# ---------------------------------------------------------------------------
# Column summary
# ---------------------------------------------------------------------------


def get_column_summary(df: pd.DataFrame) -> List[dict]:
    """Build a summary dict for every column in the DataFrame.

    Args:
        df: The input DataFrame.

    Returns:
        A list of dicts, one per column, each containing:
        ``name``, ``dtype``, ``nunique``, ``null_count``, ``sample_values``,
        ``is_numeric``, ``is_categorical``, ``is_datetime``, ``is_text``.
    """
    col_types = detect_column_types(df)
    summaries: List[dict] = []

    for col in df.columns:
        series = df[col]
        detected = col_types.get(col, "categorical")
        sample_vals = series.dropna().head(5).tolist()

        summaries.append(
            {
                "name": col,
                "dtype": str(series.dtype),
                "detected_type": detected,
                "nunique": int(series.nunique()),
                "null_count": int(series.isnull().sum()),
                "null_pct": round(series.isnull().sum() / max(len(df), 1) * 100, 2),
                "sample_values": sample_vals,
                "is_numeric": detected == "numeric",
                "is_categorical": detected == "categorical",
                "is_datetime": detected == "datetime",
                "is_text": detected == "text",
                "is_boolean": detected == "boolean",
                "is_id": detected == "id",
            }
        )

    return summaries


# ---------------------------------------------------------------------------
# Gemini-powered descriptions & questions
# ---------------------------------------------------------------------------


def generate_dataset_description(
    df: pd.DataFrame, dataset_type: str, model: Any
) -> str:
    """Use Gemini to generate a concise business description of the dataset.

    Args:
        df: The input DataFrame.
        dataset_type: The domain label returned by ``identify_dataset_type``.
        model: A ``google.generativeai.GenerativeModel`` instance.

    Returns:
        A multi-sentence description string.
    """
    col_summary = get_column_summary(df)
    col_lines = "\n".join(
        f"  - {c['name']} ({c['detected_type']}, {c['nunique']} unique, "
        f"{c['null_pct']}% null)"
        for c in col_summary
    )

    prompt = f"""You are a data analyst.  Write a clear, professional, 3–5 sentence
business description of this dataset.

Dataset domain: {dataset_type}
Rows: {len(df):,}
Columns: {len(df.columns)}

Column details:
{col_lines}

Sample data (first 3 rows):
{df.head(3).to_string(index=False, max_colwidth=40)}

Do NOT use markdown.  Write in plain English paragraphs."""

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:
        return (
            f"This is a {dataset_type} dataset with {len(df):,} rows and "
            f"{len(df.columns)} columns. (Auto-description unavailable: {exc})"
        )


def generate_suggested_questions(
    df: pd.DataFrame, dataset_type: str, model: Any
) -> List[str]:
    """Use Gemini to suggest 5–8 analytically relevant questions.

    Questions are grounded in the actual columns present in the dataset —
    no generic or placeholder questions.

    Args:
        df: The input DataFrame.
        dataset_type: The domain label returned by ``identify_dataset_type``.
        model: A ``google.generativeai.GenerativeModel`` instance.

    Returns:
        A list of question strings.
    """
    col_types = detect_column_types(df)
    col_info = "\n".join(
        f"  - {col} ({ctype})" for col, ctype in col_types.items()
    )

    prompt = f"""You are a data analyst.  Based on the columns below, suggest
5 to 8 specific, actionable analytical questions a business user would ask.

Dataset domain: {dataset_type}
Rows: {len(df):,}

Columns:
{col_info}

Rules:
1. Reference ACTUAL column names from the list above.
2. Mix question types: distributions, trends, comparisons, correlations, outliers.
3. Each question on its own line, prefixed with a number and period (e.g. "1. …").
4. No markdown, no bullet points, no extra explanation."""

    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        questions = _parse_numbered_list(text)
        return questions[:8] if questions else _fallback_questions(df)
    except Exception:
        return _fallback_questions(df)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_numbered_list(text: str) -> List[str]:
    """Extract numbered items (``1. …``) from free text."""
    lines = text.strip().splitlines()
    items: List[str] = []
    for line in lines:
        stripped = line.strip()
        match = re.match(r"^\d+[\.\)]\s*(.+)", stripped)
        if match:
            items.append(match.group(1).strip())
    return items


def _fallback_questions(df: pd.DataFrame) -> List[str]:
    """Generate basic fallback questions when the AI is unavailable."""
    questions: List[str] = []
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if numeric_cols:
        questions.append(
            f"What is the distribution of {numeric_cols[0]}?"
        )
    if len(numeric_cols) >= 2:
        questions.append(
            f"Is there a correlation between {numeric_cols[0]} "
            f"and {numeric_cols[1]}?"
        )
    if cat_cols:
        questions.append(
            f"What are the most common values in {cat_cols[0]}?"
        )
    if cat_cols and numeric_cols:
        questions.append(
            f"How does {numeric_cols[0]} vary across different "
            f"{cat_cols[0]} categories?"
        )
    questions.append("Are there any outliers in the numeric columns?")
    questions.append("What is the overall data quality of this dataset?")
    questions.append("Can you show a summary of missing values?")

    return questions
