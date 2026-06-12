"""
InsightForge AI – Natural Language → SQL Engine
Converts plain-English questions into validated SQL, executes them
against an in-memory SQLite mirror of the uploaded DataFrame, and
returns structured results with AI-generated explanations.

Creator: Joshua Amuthanilavan
"""

from __future__ import annotations

import re
import sqlite3
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

# ── Internal utilities ───────────────────────────────────────────────
from utils.config import get_gemini_model, CHART_COLORS
from utils.security import sanitize_input, validate_sql_query
from utils.database_connector import create_sqlite_from_df, execute_query

# =====================================================================
# Custom CSS for the SQL explorer panel
# =====================================================================

_SQL_CSS = """
<style>
.sql-panel {
    background: linear-gradient(135deg,
        rgba(30, 41, 59, 0.80) 0%,
        rgba(51, 65, 85, 0.60) 100%);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.sql-schema-box {
    background: rgba(15, 23, 42, 0.60);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 10px;
    padding: 1rem;
    font-family: 'Fira Code', 'Consolas', monospace;
    font-size: 0.82rem;
    color: #a5b4fc;
    white-space: pre-wrap;
    line-height: 1.6;
    margin-bottom: 0.8rem;
}
.sql-history-item {
    background: rgba(30, 41, 59, 0.55);
    border-left: 3px solid #6366f1;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    color: #cbd5e1;
}
</style>
"""


# =====================================================================
# SQLEngine class
# =====================================================================

class SQLEngine:
    """Translates natural language → SQL, executes on in-memory SQLite."""

    # Default table name used in the SQLite mirror
    TABLE_NAME = "dataset"

    def __init__(self, df: pd.DataFrame) -> None:
        """Create an in-memory SQLite database from *df*.

        Parameters
        ----------
        df : pd.DataFrame
            The uploaded (and potentially cleaned) dataset.
        """
        self._df = df
        self._conn: sqlite3.Connection = create_sqlite_from_df(df, self.TABLE_NAME)
        self._model = get_gemini_model()

        # Build schema metadata
        self._columns: List[str] = list(df.columns)
        self._column_types: Dict[str, str] = {
            col: str(df[col].dtype) for col in df.columns
        }
        self._row_count: int = len(df)

        # Sample values per column (up to 5 unique, non-null)
        self._sample_values: Dict[str, List[str]] = {}
        for col in df.columns:
            vals = df[col].dropna().unique()
            samples = [str(v) for v in vals[:5]]
            self._sample_values[col] = samples

    # ─────────────────────────────────────────────────────────────
    # Public helpers
    # ─────────────────────────────────────────────────────────────

    def get_schema_description(self) -> str:
        """Return a human-readable schema description."""
        lines: List[str] = [
            f"Table: {self.TABLE_NAME}",
            f"Rows : {self._row_count:,}",
            "",
            "Columns:",
        ]
        for col in self._columns:
            dtype = self._column_types[col]
            samples = ", ".join(self._sample_values.get(col, []))
            lines.append(f"  • {col}  ({dtype})  — e.g. {samples}")
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────
    # NL → SQL
    # ─────────────────────────────────────────────────────────────

    def natural_language_to_sql(self, question: str) -> str:
        """Convert a natural-language *question* into a SELECT SQL query.

        The generated SQL is validated via ``security.validate_sql_query``
        before being returned.

        Raises
        ------
        ValueError
            If Gemini fails to produce a valid query or validation rejects it.
        """
        schema_text = self.get_schema_description()

        prompt = textwrap.dedent(f"""\
            You are an expert SQL developer.  Given the SQLite table schema
            below, convert the user's question into a single SELECT query.

            RULES:
            - Output ONLY the SQL query – no markdown, no explanation.
            - The table name is "{self.TABLE_NAME}".
            - Use ONLY columns that exist in the schema.
            - Always use double-quoted column names if they contain spaces or special chars.
            - SQLite dialect (no LIMIT ALL, no ILIKE – use LIKE with LOWER()).
            - Never use DROP, DELETE, UPDATE, INSERT, ALTER, CREATE, ATTACH, or PRAGMA.
            - If the question is ambiguous, make a reasonable assumption.

            SCHEMA:
            {schema_text}

            USER QUESTION:
            {question}

            SQL:""")

        try:
            response = self._model.generate_content(prompt)
            raw_sql = response.text.strip()
        except Exception as exc:
            raise ValueError(f"Gemini SQL generation failed: {exc}") from exc

        # Strip markdown code fences if present
        raw_sql = re.sub(r"^```(?:sql)?\s*", "", raw_sql, flags=re.IGNORECASE)
        raw_sql = re.sub(r"\s*```$", "", raw_sql)
        raw_sql = raw_sql.strip().rstrip(";") + ";"

        # Validate
        is_valid, msg = validate_sql_query(raw_sql)
        if not is_valid:
            raise ValueError(f"Generated SQL failed validation: {msg}\nSQL: {raw_sql}")

        return raw_sql

    # ─────────────────────────────────────────────────────────────
    # Execute
    # ─────────────────────────────────────────────────────────────

    def execute_query(self, sql: str) -> Tuple[pd.DataFrame, Optional[str]]:
        """Execute *sql* against the in-memory SQLite database.

        Returns
        -------
        (result_df, error)
            *error* is ``None`` on success; otherwise a string message.
        """
        try:
            result_df = execute_query(self._conn, sql)
            return result_df, None
        except Exception as exc:
            return pd.DataFrame(), str(exc)

    # ─────────────────────────────────────────────────────────────
    # Full pipeline: ask()
    # ─────────────────────────────────────────────────────────────

    def ask(self, question: str) -> Dict[str, Any]:
        """End-to-end pipeline: question → SQL → execute → explain.

        Returns a dict with keys:
            answer, sql, result_df, explanation, error
        """
        result: Dict[str, Any] = {
            "answer": "",
            "sql": None,
            "result_df": pd.DataFrame(),
            "explanation": "",
            "error": None,
        }

        # 1. Generate SQL
        try:
            sql = self.natural_language_to_sql(question)
            result["sql"] = sql
        except ValueError as exc:
            result["error"] = str(exc)
            result["answer"] = "I couldn't generate a valid SQL query for that question."
            return result

        # 2. Execute
        df_out, err = self.execute_query(sql)
        if err:
            result["error"] = err
            result["answer"] = f"The query produced an error: {err}"
            return result

        result["result_df"] = df_out

        # 3. Explain results via Gemini
        preview = df_out.head(30).to_string(index=False)
        explain_prompt = textwrap.dedent(f"""\
            You are a senior data analyst.  The user asked:
            "{question}"

            The following SQL was executed:
            {sql}

            The result (first 30 rows shown):
            {preview}

            Total result rows: {len(df_out)}

            Provide:
            1. A concise **direct answer** to the user's question.
            2. A brief **explanation** of what the query does and what the
               results mean in business terms.

            Use markdown formatting.  Do NOT output the SQL again.""")

        try:
            resp = self._model.generate_content(explain_prompt)
            explanation_text = resp.text.strip()
        except Exception:
            explanation_text = ""

        # Split answer / explanation heuristically
        parts = explanation_text.split("\n", 1)
        result["answer"] = parts[0] if parts else "See the results below."
        result["explanation"] = parts[1].strip() if len(parts) > 1 else ""

        return result


# =====================================================================
# Streamlit UI – SQL Explorer
# =====================================================================

def render_sql_explorer(sql_engine: SQLEngine) -> None:
    """Render an interactive SQL Explorer panel in Streamlit.

    Features
    --------
    * Schema sidebar display.
    * Free-form SQL text area with execute button.
    * Results table with row count.
    * Persistent query history via ``st.session_state``.
    """
    st.markdown(_SQL_CSS, unsafe_allow_html=True)
    st.markdown("### 🗄️ SQL Explorer")

    # ── Schema
    with st.expander("📐 Table Schema", expanded=False):
        schema_text = sql_engine.get_schema_description()
        st.markdown(
            f'<div class="sql-schema-box">{schema_text}</div>',
            unsafe_allow_html=True,
        )

    # ── Query input
    default_sql = st.session_state.get("sql_input", f"SELECT * FROM {sql_engine.TABLE_NAME} LIMIT 10;")
    sql_input = st.text_area(
        "Write your SQL query:",
        value=default_sql,
        height=120,
        key="sql_text_area",
    )

    col_run, col_clear = st.columns([1, 4])
    run_clicked = col_run.button("▶️ Execute", type="primary", use_container_width=True)
    clear_clicked = col_clear.button("🗑️ Clear History", use_container_width=True)

    if clear_clicked:
        st.session_state["sql_history"] = []
        st.rerun()

    if run_clicked and sql_input.strip():
        # Validate first
        is_valid, val_msg = validate_sql_query(sql_input)
        if not is_valid:
            st.error(f"⛔ Validation error: {val_msg}")
        else:
            result_df, err = sql_engine.execute_query(sql_input)
            if err:
                st.error(f"⚠️ Execution error: {err}")
            else:
                st.success(f"✅ Query returned **{len(result_df):,}** rows.")
                st.dataframe(result_df, use_container_width=True)

            # Persist to history
            history: List[Dict[str, Any]] = st.session_state.get("sql_history", [])
            history.insert(0, {
                "sql": sql_input.strip(),
                "rows": len(result_df) if err is None else 0,
                "error": err,
            })
            st.session_state["sql_history"] = history[:50]  # keep last 50

    # ── Query history
    history = st.session_state.get("sql_history", [])
    if history:
        st.markdown("#### 📜 Query History")
        for idx, entry in enumerate(history[:15]):
            status = "✅" if entry["error"] is None else "❌"
            st.markdown(
                f'<div class="sql-history-item">'
                f'  {status} <code>{entry["sql"][:120]}</code> '
                f'  — {entry["rows"]} rows'
                f'</div>',
                unsafe_allow_html=True,
            )
