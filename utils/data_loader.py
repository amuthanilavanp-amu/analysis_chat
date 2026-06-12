"""
InsightForge AI - Data Loader Module.

Handles loading data from CSV, Excel, SQLite, and SQL dump files with
automatic encoding detection, delimiter sniffing, dtype optimisation,
and rich metadata extraction.

Author: Joshua Amuthanilavan
"""

import io
import os
import re
import sqlite3
import tempfile
from typing import Dict, List, Optional, Tuple

import chardet
import pandas as pd
import streamlit as st

from .config import MAX_FILE_SIZE_BYTES, SUPPORTED_FORMATS


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading data …")
def load_file(
    uploaded_file,
) -> Tuple[pd.DataFrame, dict]:
    """Detect the file format and dispatch to the appropriate loader.

    Args:
        uploaded_file: A Streamlit ``UploadedFile`` object.

    Returns:
        A tuple of ``(DataFrame, metadata_dict)``.

    Raises:
        ValueError: If the file format is unsupported or the file is empty.
    """
    filename: str = uploaded_file.name
    _, ext = os.path.splitext(filename)
    ext = ext.lower()

    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_FORMATS)}"
        )

    loaders = {
        ".csv": _load_csv_from_upload,
        ".xlsx": _load_excel_from_upload,
        ".xls": _load_excel_from_upload,
        ".sqlite": _load_sqlite_from_upload,
        ".db": _load_sqlite_from_upload,
        ".sql": _load_sql_dump_from_upload,
    }

    loader_fn = loaders[ext]
    df = loader_fn(uploaded_file)

    if df.empty:
        raise ValueError("The loaded data is empty — no rows were found.")

    df = optimize_dtypes(df)
    metadata = get_file_metadata(uploaded_file, df)

    return df, metadata


# ---------------------------------------------------------------------------
# CSV Loader
# ---------------------------------------------------------------------------


def load_csv(file) -> pd.DataFrame:
    """Load a CSV file with automatic encoding detection and delimiter sniffing.

    Args:
        file: A file-like object or path to a CSV file.

    Returns:
        A pandas DataFrame.
    """
    raw_bytes = file.read() if hasattr(file, "read") else open(file, "rb").read()

    # --- Encoding detection ---
    encoding = _detect_encoding(raw_bytes)

    # --- Delimiter sniffing ---
    text_sample = raw_bytes[:10_240].decode(encoding, errors="replace")
    delimiter = _sniff_delimiter(text_sample)

    try:
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding=encoding,
            sep=delimiter,
            on_bad_lines="warn",
            low_memory=False,
        )
    except Exception:
        # Fallback: let pandas figure it out
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding=encoding,
            sep=None,
            engine="python",
            on_bad_lines="skip",
            low_memory=False,
        )

    return df


def _load_csv_from_upload(uploaded_file) -> pd.DataFrame:
    """Wrapper for Streamlit UploadedFile objects."""
    uploaded_file.seek(0)
    return load_csv(uploaded_file)


# ---------------------------------------------------------------------------
# Excel Loader
# ---------------------------------------------------------------------------


def load_excel(file, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """Load an Excel file, supporting multi-sheet workbooks.

    If multiple sheets exist and no *sheet_name* is specified, a Streamlit
    selectbox is rendered so the user can pick the desired sheet.

    Args:
        file: A file-like object or path to an .xlsx / .xls file.
        sheet_name: Optional sheet name to load directly.

    Returns:
        A pandas DataFrame.
    """
    try:
        xls = pd.ExcelFile(file, engine="openpyxl")
    except Exception:
        # Fallback for older .xls format
        file_bytes = file.read() if hasattr(file, "read") else open(file, "rb").read()
        xls = pd.ExcelFile(io.BytesIO(file_bytes))

    sheets: List[str] = xls.sheet_names

    if len(sheets) == 0:
        raise ValueError("The Excel file contains no sheets.")

    if sheet_name and sheet_name in sheets:
        target_sheet = sheet_name
    elif len(sheets) == 1:
        target_sheet = sheets[0]
    else:
        target_sheet = st.selectbox(
            "📄 Select a sheet to load",
            options=sheets,
            index=0,
            key="excel_sheet_selector",
        )

    df = pd.read_excel(xls, sheet_name=target_sheet)
    return df


def _load_excel_from_upload(uploaded_file) -> pd.DataFrame:
    """Wrapper for Streamlit UploadedFile objects."""
    uploaded_file.seek(0)
    return load_excel(uploaded_file)


# ---------------------------------------------------------------------------
# SQLite Loader
# ---------------------------------------------------------------------------


def load_sqlite(file_path: str, table_name: Optional[str] = None) -> pd.DataFrame:
    """Load a table from a SQLite database.

    Lists available tables and lets the user pick one if *table_name* is not
    provided and multiple tables exist.

    Args:
        file_path: Filesystem path to the .sqlite / .db file.
        table_name: Optional table to load directly.

    Returns:
        A pandas DataFrame.
    """
    conn = sqlite3.connect(file_path)
    try:
        tables = _get_sqlite_tables(conn)
        if not tables:
            raise ValueError("No tables found in the SQLite database.")

        if table_name and table_name in tables:
            target = table_name
        elif len(tables) == 1:
            target = tables[0]
        else:
            target = st.selectbox(
                "🗄️ Select a table to load",
                options=tables,
                index=0,
                key="sqlite_table_selector",
            )

        df = pd.read_sql(f'SELECT * FROM "{target}"', conn)
    finally:
        conn.close()

    return df


def _load_sqlite_from_upload(uploaded_file) -> pd.DataFrame:
    """Save UploadedFile to a temp file then load via SQLite."""
    uploaded_file.seek(0)
    raw = uploaded_file.read()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite")
    try:
        tmp.write(raw)
        tmp.close()
        return load_sqlite(tmp.name)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# SQL Dump Loader
# ---------------------------------------------------------------------------


def load_sql_dump(file) -> pd.DataFrame:
    """Parse a SQL dump file and execute it into an in-memory SQLite database.

    Only ``CREATE TABLE`` and ``INSERT`` statements are executed.

    Args:
        file: A file-like object containing SQL statements.

    Returns:
        A pandas DataFrame of the selected table.
    """
    raw_bytes = file.read() if hasattr(file, "read") else open(file, "rb").read()
    encoding = _detect_encoding(raw_bytes)
    sql_text: str = raw_bytes.decode(encoding, errors="replace")

    conn = sqlite3.connect(":memory:")
    try:
        # Execute only CREATE TABLE and INSERT statements
        statements = _extract_safe_statements(sql_text)
        for stmt in statements:
            try:
                conn.execute(stmt)
            except sqlite3.Error:
                continue  # Skip problematic statements
        conn.commit()

        tables = _get_sqlite_tables(conn)
        if not tables:
            raise ValueError(
                "No tables could be created from the SQL dump. "
                "Ensure it contains valid CREATE TABLE and INSERT statements."
            )

        if len(tables) == 1:
            target = tables[0]
        else:
            target = st.selectbox(
                "🗄️ Select a table from the SQL dump",
                options=tables,
                index=0,
                key="sql_dump_table_selector",
            )

        df = pd.read_sql(f'SELECT * FROM "{target}"', conn)
    finally:
        conn.close()

    return df


def _load_sql_dump_from_upload(uploaded_file) -> pd.DataFrame:
    """Wrapper for Streamlit UploadedFile objects."""
    uploaded_file.seek(0)
    return load_sql_dump(uploaded_file)


# ---------------------------------------------------------------------------
# Dtype Optimisation
# ---------------------------------------------------------------------------


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric types and convert low-cardinality objects to category.

    This can significantly reduce memory usage for large datasets.

    Args:
        df: The input DataFrame.

    Returns:
        A DataFrame with optimised dtypes.
    """
    df = df.copy()

    for col in df.columns:
        col_dtype = df[col].dtype

        # --- Numeric downcasting ---
        if pd.api.types.is_integer_dtype(col_dtype):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_float_dtype(col_dtype):
            df[col] = pd.to_numeric(df[col], downcast="float")

        # --- Object → category when cardinality is low ---
        elif col_dtype == object:
            nunique = df[col].nunique()
            total = len(df[col])
            if total > 0 and (nunique / total) < 0.5:
                df[col] = df[col].astype("category")

        # --- Datetime detection ---
        if col_dtype == object:
            try:
                converted = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                if converted.notna().sum() / max(len(converted), 1) > 0.8:
                    df[col] = converted
            except (ValueError, TypeError, OverflowError):
                pass

    return df


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def get_file_metadata(file, df: pd.DataFrame) -> dict:
    """Extract metadata from the uploaded file and loaded DataFrame.

    Args:
        file: The original uploaded file object.
        df: The loaded DataFrame.

    Returns:
        A dictionary with file and data metadata.
    """
    filename: str = getattr(file, "name", "unknown")
    file_size: int = getattr(file, "size", 0)
    _, ext = os.path.splitext(filename)

    memory_usage = df.memory_usage(deep=True).sum()

    return {
        "filename": filename,
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 2) if file_size else 0,
        "format": ext.lower(),
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "memory_usage_mb": round(memory_usage / (1024 * 1024), 2),
        "has_missing_values": bool(df.isnull().any().any()),
        "total_missing": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _detect_encoding(raw_bytes: bytes) -> str:
    """Detect file encoding using chardet, with a UTF-8 fallback."""
    sample = raw_bytes[:100_000]
    result = chardet.detect(sample)
    encoding = result.get("encoding") or "utf-8"
    confidence = result.get("confidence", 0)

    # Low-confidence → fall back to UTF-8
    if confidence < 0.5:
        encoding = "utf-8"

    return encoding


def _sniff_delimiter(text_sample: str) -> str:
    """Guess the CSV delimiter from a text sample."""
    candidates = {
        ",": text_sample.count(","),
        "\t": text_sample.count("\t"),
        ";": text_sample.count(";"),
        "|": text_sample.count("|"),
    }
    best = max(candidates, key=candidates.get)
    return best if candidates[best] > 0 else ","


def _get_sqlite_tables(conn: sqlite3.Connection) -> List[str]:
    """Return a list of user table names in a SQLite connection."""
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    return [row[0] for row in cursor.fetchall()]


def _extract_safe_statements(sql_text: str) -> List[str]:
    """Extract only CREATE TABLE and INSERT statements from raw SQL."""
    safe: List[str] = []

    # Normalise line endings
    sql_text = sql_text.replace("\r\n", "\n").replace("\r", "\n")

    # Split on semicolons (basic statement splitting)
    raw_statements = sql_text.split(";")

    for stmt in raw_statements:
        stripped = stmt.strip()
        if not stripped:
            continue
        upper = stripped.upper()
        if upper.startswith("CREATE TABLE") or upper.startswith("INSERT"):
            safe.append(stripped)

    return safe
