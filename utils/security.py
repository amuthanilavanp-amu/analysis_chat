"""
InsightForge AI - Security Module.

Provides input validation, file verification, SQL safety checks, and
filename sanitization to protect against common attack vectors including
SQL injection, path traversal, and malicious file uploads.

Author: Joshua Amuthanilavan
"""

import os
import re
from typing import Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_FILE_SIZE: int = 500 * 1024 * 1024  # 500 MB

ALLOWED_EXTENSIONS: set = {".csv", ".xlsx", ".xls", ".sqlite", ".db", ".sql"}

# Magic-byte signatures for quick content-type verification
_MAGIC_BYTES: dict = {
    ".xlsx": [b"PK\x03\x04"],                        # ZIP-based Office
    ".xls": [b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"],  # OLE2 compound
    ".sqlite": [b"SQLite format 3\x00"],
    ".db": [b"SQLite format 3\x00"],
    # CSV and SQL are plain-text; no fixed magic bytes
}

BLOCKED_SQL_KEYWORDS: list = [
    "DROP",
    "DELETE",
    "ALTER",
    "TRUNCATE",
    "UPDATE",
    "INSERT",
    "CREATE",
    "GRANT",
    "REVOKE",
    "EXEC",
    "EXECUTE",
    "MERGE",
    "REPLACE",
    "CALL",
    "RENAME",
    "SHUTDOWN",
]

# Characters considered dangerous in free-text input
_DANGEROUS_PATTERNS: list[re.Pattern] = [
    re.compile(r"<script.*?>.*?</script>", re.IGNORECASE | re.DOTALL),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"on\w+\s*=", re.IGNORECASE),
    re.compile(r"<\s*iframe", re.IGNORECASE),
    re.compile(r"<\s*object", re.IGNORECASE),
    re.compile(r"<\s*embed", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_uploaded_file(file) -> Tuple[bool, str]:
    """Validate an uploaded file for size, extension, and magic bytes.

    Args:
        file: A Streamlit ``UploadedFile`` object (or any file-like object
              with ``.name`` and ``.size`` attributes).

    Returns:
        Tuple of (is_valid, message).  ``is_valid`` is ``True`` when the
        file passes all checks; otherwise ``message`` explains the failure.
    """
    try:
        # --- Filename ---
        if not hasattr(file, "name") or not file.name:
            return False, "The uploaded file has no filename."

        # --- Extension ---
        _, ext = os.path.splitext(file.name)
        ext = ext.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return (
                False,
                f"Unsupported file format '{ext}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            )

        # --- Size ---
        file_size = getattr(file, "size", None)
        if file_size is None:
            # Fallback: seek to end
            current = file.tell()
            file.seek(0, 2)
            file_size = file.tell()
            file.seek(current)

        if file_size > MAX_FILE_SIZE:
            max_mb = MAX_FILE_SIZE // (1024 * 1024)
            actual_mb = round(file_size / (1024 * 1024), 2)
            return (
                False,
                f"File size ({actual_mb} MB) exceeds the {max_mb} MB limit.",
            )

        if file_size == 0:
            return False, "The uploaded file is empty."

        # --- Magic bytes ---
        if ext in _MAGIC_BYTES:
            current_pos = file.tell()
            file.seek(0)
            header = file.read(32)
            file.seek(current_pos)

            if not any(header.startswith(sig) for sig in _MAGIC_BYTES[ext]):
                return (
                    False,
                    f"File content does not match the expected '{ext}' format. "
                    "The file may be corrupted or mis-labelled.",
                )

        return True, "File validation passed."

    except Exception as exc:
        return False, f"Validation error: {str(exc)}"


def sanitize_input(text: str) -> str:
    """Strip dangerous characters and patterns from user-supplied text.

    Targets XSS payloads, script tags, and event-handler injections while
    preserving normal analytical queries.

    Args:
        text: Raw user input string.

    Returns:
        Sanitised string safe for downstream processing.
    """
    if not isinstance(text, str):
        return str(text)

    cleaned = text.strip()

    # Remove dangerous HTML / JS patterns
    for pattern in _DANGEROUS_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    # Strip null bytes
    cleaned = cleaned.replace("\x00", "")

    # Collapse excessive whitespace
    cleaned = re.sub(r"\s{3,}", "  ", cleaned)

    # Length cap (prevent absurdly long inputs)
    max_len = 10_000
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]

    return cleaned


def validate_sql_query(query: str) -> Tuple[bool, str]:
    """Validate that a SQL query is a safe SELECT statement.

    Only ``SELECT`` queries (including CTEs starting with ``WITH``) are
    permitted.  All DDL / DML keywords are blocked.

    Args:
        query: The SQL query string to validate.

    Returns:
        Tuple of (is_valid, message).
    """
    if not query or not query.strip():
        return False, "Query is empty."

    normalized = query.strip()

    # Remove SQL comments
    normalized_check = re.sub(r"--.*$", "", normalized, flags=re.MULTILINE)
    normalized_check = re.sub(r"/\*.*?\*/", "", normalized_check, flags=re.DOTALL)
    normalized_check = normalized_check.strip()

    if not normalized_check:
        return False, "Query contains only comments."

    upper = normalized_check.upper().strip()

    # Must start with SELECT or WITH (CTE)
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        return False, "Only SELECT queries are allowed."

    # Reject multiple statements (semicolons other than trailing)
    statements = [s.strip() for s in normalized_check.split(";") if s.strip()]
    if len(statements) > 1:
        return False, "Multiple SQL statements are not allowed."

    # Check for blocked keywords
    # Use word-boundary matching to avoid false positives (e.g. "UPDATED_AT")
    for keyword in BLOCKED_SQL_KEYWORDS:
        pattern = rf"\b{keyword}\b"
        if re.search(pattern, upper):
            return (
                False,
                f"Query contains blocked keyword '{keyword}'. "
                "Only SELECT queries are permitted.",
            )

    return True, "Query validation passed."


def sanitize_filename(name: str) -> str:
    """Generate a safe filename from user input.

    Removes path separators, special characters, and enforces length limits
    to prevent path-traversal and filesystem issues.

    Args:
        name: The original filename or user-supplied name.

    Returns:
        A sanitised filename safe for use on all major operating systems.
    """
    if not name:
        return "untitled"

    # Take only the basename (prevent path traversal)
    safe = os.path.basename(name)

    # Separate name and extension
    base, ext = os.path.splitext(safe)

    # Replace unsafe characters with underscores
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base)

    # Collapse multiple underscores / spaces
    base = re.sub(r"[_\s]+", "_", base).strip("_. ")

    # Enforce max length (200 chars for name + extension)
    max_base = 200 - len(ext)
    if len(base) > max_base:
        base = base[:max_base]

    if not base:
        base = "untitled"

    return f"{base}{ext}"
