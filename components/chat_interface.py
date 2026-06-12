"""
InsightForge AI – Conversational Chat Interface
Full-featured AI chat UI that classifies user intent, routes to the
correct engine (SQL, visualisation, insight, general), and displays
rich structured responses with charts, tables, and recommendations.

Creator: Joshua Amuthanilavan
"""

from __future__ import annotations

import json
import textwrap
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

# ── Internal utilities ───────────────────────────────────────────────
from utils.config import get_gemini_model, CHART_COLORS, APP_NAME
from utils.security import sanitize_input
from utils.schema_detector import (
    detect_column_types,
    get_column_summary,
    generate_suggested_questions,
)

# =====================================================================
# CSS – Chat UI styling
# =====================================================================

_CHAT_CSS = """
<style>
/* ── chat container ──────────────────────────────────────────── */
.chat-container {
    max-width: 860px;
    margin: 0 auto;
}

/* ── user bubble ─────────────────────────────────────────────── */
div[data-testid="stChatMessage"][class*="user"] {
    background: linear-gradient(135deg,
        rgba(99, 102, 241, 0.18) 0%,
        rgba(139, 92, 246, 0.12) 100%) !important;
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px 16px 4px 16px;
}

/* ── assistant bubble ────────────────────────────────────────── */
div[data-testid="stChatMessage"][class*="assistant"] {
    background: linear-gradient(135deg,
        rgba(30, 41, 59, 0.70) 0%,
        rgba(51, 65, 85, 0.50) 100%) !important;
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 16px 16px 16px 4px;
}

/* ── response sections ───────────────────────────────────────── */
.response-section {
    margin-top: 0.7rem;
    padding: 0.8rem 1rem;
    border-radius: 10px;
    font-size: 0.92rem;
}
.response-answer {
    background: rgba(99, 102, 241, 0.08);
    border-left: 3px solid #6366f1;
    color: #e2e8f0;
}
.response-sql {
    background: rgba(15, 23, 42, 0.60);
    border-left: 3px solid #22d3ee;
    font-family: 'Fira Code', 'Consolas', monospace;
    font-size: 0.82rem;
    color: #a5b4fc;
    white-space: pre-wrap;
}
.response-explanation {
    background: rgba(16, 185, 129, 0.06);
    border-left: 3px solid #10b981;
    color: #cbd5e1;
}
.response-insight {
    background: rgba(251, 191, 36, 0.06);
    border-left: 3px solid #fbbf24;
    color: #cbd5e1;
}
.response-recommendation {
    background: rgba(236, 72, 153, 0.06);
    border-left: 3px solid #ec4899;
    color: #cbd5e1;
}

/* ── suggested question chips ────────────────────────────────── */
.q-chip {
    display: inline-block;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(99, 102, 241, 0.30);
    border-radius: 20px;
    padding: 0.35rem 1rem;
    margin: 0.25rem 0.3rem;
    font-size: 0.82rem;
    color: #c4b5fd;
    cursor: pointer;
    transition: background 0.2s;
}
.q-chip:hover {
    background: rgba(99, 102, 241, 0.25);
}
</style>
"""


# =====================================================================
# Intent classification
# =====================================================================

_INTENT_LABELS = (
    "sql_query",
    "visualization",
    "insight",
    "general",
    "prediction",
    "report",
)


def classify_intent(
    question: str,
    df: Optional[pd.DataFrame],
    model: Any,
) -> str:
    """Use Gemini to classify the user's question intent.

    Returns one of: sql_query, visualization, insight, general,
    prediction, report.
    """
    if df is None:
        return "general"
    col_summary = get_column_summary(df)

    prompt = textwrap.dedent(f"""\
        You are an intent classifier for a data analysis chatbot.
        Classify the user's question into EXACTLY ONE of these categories:
        {', '.join(_INTENT_LABELS)}

        RULES:
        - "sql_query"       → user wants data retrieval, filtering, aggregation, counts, top-N, comparisons
        - "visualization"   → user explicitly asks for a chart, plot, graph, heatmap, or visual
        - "insight"         → user asks for patterns, trends, anomalies, key findings, or "what stands out"
        - "general"         → greetings, meta-questions about the dataset, column explanations
        - "prediction"      → user asks to forecast, predict, estimate future values
        - "report"          → user asks to generate a report, summary document, executive brief

        AVAILABLE COLUMNS:
        {col_summary}

        USER QUESTION:
        "{question}"

        Reply with ONLY the category label, nothing else.""")

    try:
        resp = model.generate_content(prompt)
        label = resp.text.strip().lower().replace('"', "").replace("'", "")
        # Normalise to a known label
        for valid in _INTENT_LABELS:
            if valid in label:
                return valid
        return "sql_query"  # safe default for data questions
    except Exception:
        return "sql_query"


# =====================================================================
# Response generation
# =====================================================================

def generate_response(
    question: str,
    df: pd.DataFrame,
    sql_engine: Any,
    model: Any,
) -> Dict[str, Any]:
    """Produce a comprehensive structured response.

    Returns dict with keys:
        direct_answer, sql_query, explanation, statistics,
        business_insight, recommendation, confidence, chart_data
    """
    schema_desc = sql_engine.get_schema_description()
    sample_rows = df.head(5).to_string(index=False)

    prompt = textwrap.dedent(f"""\
        You are a senior data analyst answering a business user's question.

        TABLE SCHEMA:
        {schema_desc}

        SAMPLE DATA (first 5 rows):
        {sample_rows}

        QUESTION:
        "{question}"

        Respond in this EXACT JSON format (no markdown fences):
        {{
          "direct_answer": "<concise answer>",
          "explanation": "<detailed explanation of findings>",
          "statistics": {{"<stat_name>": "<value>", ...}},
          "business_insight": "<actionable insight from the data>",
          "recommendation": "<what the user should do next>",
          "confidence": <float 0-1>,
          "chart_suggestion": {{
              "type": "<bar|line|pie|scatter|histogram|heatmap|box|none>",
              "x_column": "<column or null>",
              "y_column": "<column or null>",
              "title": "<chart title>"
          }}
        }}

        RULES:
        - Use ONLY columns that exist in the schema.
        - If you are unsure, set confidence lower and explain uncertainty.
        - statistics should contain 2-5 relevant computed metrics.
        - chart_suggestion.type should be "none" if no chart is appropriate.""")

    default = {
        "direct_answer": "",
        "sql_query": None,
        "explanation": "",
        "statistics": {},
        "business_insight": "",
        "recommendation": "",
        "confidence": 0.5,
        "chart_data": None,
    }

    try:
        resp = model.generate_content(prompt)
        raw = resp.text.strip()
        # Strip possible markdown fences
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw.rsplit("```", 1)[0]
        data = json.loads(raw)
    except Exception:
        data = {}

    default["direct_answer"] = data.get("direct_answer", "I analysed your data. See the details below.")
    default["explanation"] = data.get("explanation", "")
    default["statistics"] = data.get("statistics", {})
    default["business_insight"] = data.get("business_insight", "")
    default["recommendation"] = data.get("recommendation", "")

    conf = data.get("confidence", 0.5)
    try:
        default["confidence"] = float(conf)
    except (ValueError, TypeError):
        default["confidence"] = 0.5

    chart_sug = data.get("chart_suggestion", {})
    if isinstance(chart_sug, dict) and chart_sug.get("type", "none") != "none":
        default["chart_data"] = chart_sug

    return default


# =====================================================================
# Suggested questions renderer
# =====================================================================

def render_suggested_questions(questions: List[str]) -> None:
    """Display clickable suggested-question buttons."""
    if not questions:
        return
    st.markdown("**💬 Try asking:**")
    cols = st.columns(min(len(questions), 3))
    for idx, q in enumerate(questions):
        col_idx = idx % len(cols)
        with cols[col_idx]:
            if st.button(
                q,
                key=f"chat_sq_{idx}",
                use_container_width=True,
            ):
                st.session_state["pending_question"] = q
                st.rerun()


# =====================================================================
# Helper – render a single structured response inside a message
# =====================================================================

def _render_structured_response(resp: Dict[str, Any]) -> None:
    """Render answer, SQL, explanation, insight, recommendation inside
    the current chat message context."""

    # ── Direct answer
    answer = resp.get("direct_answer") or resp.get("answer", "")
    if answer:
        st.markdown(
            f'<div class="response-section response-answer">{answer}</div>',
            unsafe_allow_html=True,
        )

    # ── SQL
    sql = resp.get("sql_query") or resp.get("sql")
    if sql:
        st.markdown("**🗄️ SQL Query**")
        st.code(sql, language="sql")

    # ── Result table
    result_df = resp.get("result_df")
    if result_df is not None and isinstance(result_df, pd.DataFrame) and not result_df.empty:
        st.markdown(f"**📊 Results** ({len(result_df):,} rows)")
        st.dataframe(result_df.head(100), use_container_width=True)

    # ── Explanation
    explanation = resp.get("explanation", "")
    if explanation:
        st.markdown(
            f'<div class="response-section response-explanation">{explanation}</div>',
            unsafe_allow_html=True,
        )

    # ── Statistics
    stats = resp.get("statistics", {})
    if stats:
        stat_cols = st.columns(min(len(stats), 4))
        for idx, (k, v) in enumerate(stats.items()):
            stat_cols[idx % len(stat_cols)].metric(str(k), str(v))

    # ── Business insight
    insight = resp.get("business_insight", "")
    if insight:
        st.markdown(
            f'<div class="response-section response-insight">💡 <strong>Insight:</strong> {insight}</div>',
            unsafe_allow_html=True,
        )

    # ── Recommendation
    rec = resp.get("recommendation", "")
    if rec:
        st.markdown(
            f'<div class="response-section response-recommendation">🎯 <strong>Recommendation:</strong> {rec}</div>',
            unsafe_allow_html=True,
        )

    # ── Confidence badge
    conf = resp.get("confidence")
    if conf is not None:
        try:
            conf_val = float(conf)
            colour = "#4ade80" if conf_val >= 0.75 else "#fbbf24" if conf_val >= 0.5 else "#f87171"
            st.markdown(
                f'<span style="font-size:0.78rem;color:{colour};">Confidence: {conf_val:.0%}</span>',
                unsafe_allow_html=True,
            )
        except (ValueError, TypeError):
            pass

    # ── Chart (rendered by caller if chart_data is present)
    chart = resp.get("chart")
    if chart is not None:
        st.plotly_chart(chart, use_container_width=True)


# =====================================================================
# Main chat interface
# =====================================================================

def render_chat_interface(
    df: pd.DataFrame,
    sql_engine: Any,
    viz_engine_module: Any = None,
    insight_engine_module: Any = None,
) -> None:
    """Render the full conversational AI chat UI.

    Parameters
    ----------
    df : pd.DataFrame
        The active dataset.
    sql_engine : SQLEngine
        Instance of the NL-to-SQL engine.
    viz_engine_module : module, optional
        Module with ``generate_chart(df, chart_data)`` for visualisations.
    insight_engine_module : module, optional
        Module with ``generate_insights(df, model)`` for deep insights.
    """
    st.markdown(_CHAT_CSS, unsafe_allow_html=True)

    model = get_gemini_model()

    # ── Initialise chat history
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # ── Replay history
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                # Re-render structured response
                _render_structured_response(msg)

    # ── Check for a pending question (from suggested-question buttons)
    pending_q: Optional[str] = st.session_state.pop("pending_question", None)

    # ── Chat input
    user_input = st.chat_input(f"Ask {APP_NAME} anything about your data …")
    question = pending_q or user_input

    if question:
        # Sanitise
        question = sanitize_input(question)

        # ── Show user message
        st.session_state["chat_history"].append({
            "role": "user",
            "content": question,
        })
        with st.chat_message("user"):
            st.markdown(question)

        # ── Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking …"):
                response = _handle_question(
                    question=question,
                    df=df,
                    sql_engine=sql_engine,
                    model=model,
                    viz_engine_module=viz_engine_module,
                    insight_engine_module=insight_engine_module,
                )
                _render_structured_response(response)

        # ── Persist assistant message
        # Strip non-serialisable plotly figure before storing
        store_msg = {**response, "role": "assistant"}
        if "chart" in store_msg and store_msg["chart"] is not None:
            store_msg["chart"] = store_msg["chart"]  # keep it; replay renders it
        st.session_state["chat_history"].append(store_msg)


# =====================================================================
# Question router
# =====================================================================

def _handle_question(
    question: str,
    df: pd.DataFrame,
    sql_engine: Any,
    model: Any,
    viz_engine_module: Any,
    insight_engine_module: Any,
) -> Dict[str, Any]:
    """Classify intent, route to the right handler, return response dict."""

    intent = classify_intent(question, df, model)

    # ------- SQL query -------
    if intent == "sql_query":
        result = sql_engine.ask(question)
        # Also generate structured extras
        extras = generate_response(question, df, sql_engine, model)
        result["business_insight"] = extras.get("business_insight", "")
        result["recommendation"] = extras.get("recommendation", "")
        result["statistics"] = extras.get("statistics", {})
        result["confidence"] = extras.get("confidence", 0.7)

        # Auto-chart if chart_data suggested
        chart_data = extras.get("chart_data")
        if chart_data and viz_engine_module is not None:
            try:
                fig = viz_engine_module.generate_chart(df, chart_data)
                result["chart"] = fig
            except Exception:
                pass
        return result

    # ------- Visualization -------
    if intent == "visualization":
        extras = generate_response(question, df, sql_engine, model)
        chart_data = extras.get("chart_data")
        fig = None
        if chart_data and viz_engine_module is not None:
            try:
                fig = viz_engine_module.generate_chart(df, chart_data)
            except Exception:
                pass

        return {
            "direct_answer": extras.get("direct_answer", "Here is the visualisation you requested."),
            "explanation": extras.get("explanation", ""),
            "chart": fig,
            "business_insight": extras.get("business_insight", ""),
            "recommendation": extras.get("recommendation", ""),
            "statistics": extras.get("statistics", {}),
            "confidence": extras.get("confidence", 0.7),
        }

    # ------- Insight -------
    if intent == "insight":
        if insight_engine_module is not None:
            try:
                insights = insight_engine_module.generate_insights(df, model)
                return {
                    "direct_answer": "Here are the key insights I found:",
                    "explanation": insights if isinstance(insights, str) else "\n".join(insights),
                    "business_insight": "",
                    "recommendation": "",
                    "statistics": {},
                    "confidence": 0.8,
                }
            except Exception:
                pass

        # Fallback: use Gemini directly
        return _general_gemini_answer(question, df, model)

    # ------- Prediction -------
    if intent == "prediction":
        return _general_gemini_answer(
            question, df, model,
            extra_instruction=(
                "If a prediction is feasible, describe the approach "
                "and provide an estimated forecast. If not feasible, explain why."
            ),
        )

    # ------- Report -------
    if intent == "report":
        return _general_gemini_answer(
            question, df, model,
            extra_instruction=(
                "Generate a concise executive summary report covering key metrics, "
                "insights, and recommendations based on the data."
            ),
        )

    # ------- General -------
    return _general_gemini_answer(question, df, model)


# =====================================================================
# General Gemini answer (fallback)
# =====================================================================

def _general_gemini_answer(
    question: str,
    df: Optional[pd.DataFrame],
    model: Any,
    extra_instruction: str = "",
) -> Dict[str, Any]:
    """Generate a general-purpose answer via Gemini."""
    if df is not None:
        col_info = get_column_summary(df)
        sample = df.head(5).to_string(index=False)

        prompt = textwrap.dedent(f"""\
            You are {APP_NAME}, a senior autonomous data analyst.
            Answer the user's question about the following dataset.

            COLUMNS:
            {col_info}

            SAMPLE DATA (5 rows):
            {sample}

            QUESTION: "{question}"

            {extra_instruction}

            Respond in clear, well-formatted markdown.
            Base your answer ONLY on the columns and data provided.
            If the question cannot be answered from this data, say so.""")
    else:
        prompt = textwrap.dedent(f"""\
            You are {APP_NAME}, a senior autonomous data analyst chatbot created by Joshua Amuthanilavan.
            Currently, the user has not uploaded or connected any dataset.

            Answer the user's general question, or explain how they can get started by uploading files
            (CSV, Excel, SQLite, SQL dumps) or connecting live MySQL/PostgreSQL databases in the sidebar.
            Outline the capabilities: Q&A chat, natural language to SQL, automatic visualization, 
            dashboard metrics, automated insights, business recommendations, and Auto-ML predictions.

            QUESTION: "{question}"

            Respond in clear, friendly, and well-formatted markdown.""")

    try:
        resp = model.generate_content(prompt)
        text = resp.text.strip()
    except Exception as exc:
        text = f"I encountered an error while generating a response: {exc}"

    return {
        "direct_answer": text,
        "explanation": "",
        "business_insight": "",
        "recommendation": "",
        "statistics": {},
        "confidence": 0.6,
    }

