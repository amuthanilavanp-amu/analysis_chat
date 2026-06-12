"""
InsightForge AI – Dataset Analyzer Component
Provides the complete Dataset Overview page with dynamic metrics,
column profiling, AI-powered dataset identification, business
understanding, and data-quality visualisations.

Creator: Joshua Amuthanilavan
"""

from __future__ import annotations

import sys
import math
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Internal utilities ───────────────────────────────────────────────
from utils.config import (
    APP_NAME,
    CREATOR,
    VERSION,
    get_gemini_model,
    CHART_COLORS,
    THEME_COLORS,
)
from utils.schema_detector import (
    detect_column_types,
    identify_dataset_type,
    get_column_summary,
    generate_suggested_questions,
)
from utils.data_cleaner import get_data_quality_report, detect_outliers

# =====================================================================
# CSS – Glassmorphism metric cards
# =====================================================================

_CARD_CSS = """
<style>
/* ── glassmorphism metric card ────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg,
        rgba(30, 41, 59, 0.80) 0%,
        rgba(51, 65, 85, 0.60) 100%);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 0.8rem;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.12);
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 40px rgba(99, 102, 241, 0.18);
}
.metric-card .metric-label {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 0.35rem;
}
.metric-card .metric-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
}
.metric-card .metric-delta {
    font-size: 0.78rem;
    margin-top: 0.25rem;
}
.metric-card .metric-delta.good { color: #4ade80; }
.metric-card .metric-delta.warn { color: #fbbf24; }
.metric-card .metric-delta.bad  { color: #f87171; }

/* ── section header ──────────────────────────────────────────── */
.section-header {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 1.6rem 0 0.8rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid rgba(99, 102, 241, 0.40);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── identification card ─────────────────────────────────────── */
.id-card {
    background: linear-gradient(135deg,
        rgba(99, 102, 241, 0.15) 0%,
        rgba(139, 92, 246, 0.10) 100%);
    border: 1px solid rgba(139, 92, 246, 0.30);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.id-card .id-type {
    font-size: 1.5rem;
    font-weight: 700;
    color: #c4b5fd;
    margin-bottom: 0.5rem;
}
.id-card .id-reason {
    font-size: 0.92rem;
    color: #cbd5e1;
    line-height: 1.6;
}

/* ── column profile card ─────────────────────────────────────── */
.col-profile {
    background: rgba(30, 41, 59, 0.50);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.5rem;
}
.col-profile .col-name {
    font-weight: 700;
    color: #a5b4fc;
    font-size: 1rem;
}
.col-profile .col-dtype {
    font-size: 0.78rem;
    color: #94a3b8;
    background: rgba(99, 102, 241, 0.15);
    padding: 2px 8px;
    border-radius: 8px;
    display: inline-block;
    margin-left: 0.5rem;
}
.col-profile .col-stat {
    font-size: 0.85rem;
    color: #cbd5e1;
    margin-top: 0.3rem;
}

/* ── business understanding ──────────────────────────────────── */
.biz-card {
    background: linear-gradient(135deg,
        rgba(16, 185, 129, 0.10) 0%,
        rgba(6, 182, 212, 0.08) 100%);
    border: 1px solid rgba(16, 185, 129, 0.25);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    color: #e2e8f0;
    line-height: 1.7;
    font-size: 0.95rem;
}

/* ── greeting card ───────────────────────────────────────────── */
.greeting-card {
    background: linear-gradient(135deg,
        rgba(99, 102, 241, 0.12) 0%,
        rgba(236, 72, 153, 0.08) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
    text-align: center;
}
.greeting-card h3 {
    color: #a5b4fc;
    margin-bottom: 0.4rem;
}
.greeting-card p {
    color: #cbd5e1;
    font-size: 0.95rem;
}
</style>
"""


# =====================================================================
# Helper – HTML metric card
# =====================================================================

def _metric_html(label: str, value: Any, delta: str = "", delta_class: str = "good") -> str:
    """Return HTML for a single glassmorphism metric card."""
    delta_block = ""
    if delta:
        delta_block = f'<div class="metric-delta {delta_class}">{delta}</div>'
    return (
        f'<div class="metric-card">'
        f'  <div class="metric-label">{label}</div>'
        f'  <div class="metric-value">{value}</div>'
        f'  {delta_block}'
        f'</div>'
    )


def _format_bytes(num_bytes: float) -> str:
    """Human-readable byte size."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024:
            return f"{num_bytes:,.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:,.1f} TB"


def _quality_color(score: float) -> str:
    """Return CSS class based on score 0-100."""
    if score >= 80:
        return "good"
    if score >= 50:
        return "warn"
    return "bad"


# =====================================================================
# 1.  Dataset Overview  (metrics grid)
# =====================================================================

def render_dataset_overview(df: pd.DataFrame) -> None:
    """Render a grid of metric cards summarising the dataset.

    All values are dynamically calculated from *df*.
    """
    st.markdown(_CARD_CSS, unsafe_allow_html=True)
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    rows, cols = df.shape
    mem_bytes = df.memory_usage(deep=True).sum()
    mem_str = _format_bytes(mem_bytes)

    total_cells = rows * cols
    missing_cells = int(df.isnull().sum().sum())
    missing_pct = (missing_cells / total_cells * 100) if total_cells else 0.0

    dup_rows = int(df.duplicated().sum())
    dup_pct = (dup_rows / rows * 100) if rows else 0.0

    # ── Completeness: % non-null cells
    completeness = 100.0 - missing_pct

    # ── Data Quality Score (heuristic: completeness – duplicate penalty – dtype-mix penalty)
    dtype_mix_penalty = 0.0
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().head(200)
            if len(sample) > 0:
                num_count = sample.apply(lambda x: isinstance(x, (int, float)) or str(x).replace(".", "", 1).replace("-", "", 1).isdigit()).sum()
                if 0 < num_count < len(sample):
                    dtype_mix_penalty += 5.0

    quality_score = max(0.0, min(100.0, completeness - (dup_pct * 0.5) - dtype_mix_penalty))

    # ── Health Score (weighted: quality 40%, completeness 40%, no-dup 20%)
    no_dup_score = 100.0 - dup_pct
    health_score = 0.40 * quality_score + 0.40 * completeness + 0.20 * no_dup_score
    health_score = max(0.0, min(100.0, health_score))

    # ── Dataset name from session state or filename
    dataset_name = st.session_state.get("dataset_name", "Uploaded Dataset")

    # ── Render 3-column grid x 3 rows
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(_metric_html("Dataset Name", dataset_name), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_html("Total Rows", f"{rows:,}"), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_html("Total Columns", f"{cols:,}"), unsafe_allow_html=True)

    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown(_metric_html("Memory Usage", mem_str), unsafe_allow_html=True)
    with c5:
        st.markdown(
            _metric_html(
                "Missing Values",
                f"{missing_pct:.1f}%",
                delta=f"{missing_cells:,} cells",
                delta_class=_quality_color(completeness),
            ),
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            _metric_html(
                "Duplicate Rows",
                f"{dup_rows:,}",
                delta=f"{dup_pct:.1f}% of total",
                delta_class=_quality_color(no_dup_score),
            ),
            unsafe_allow_html=True,
        )

    c7, c8, c9 = st.columns(3)
    with c7:
        st.markdown(
            _metric_html(
                "Data Quality Score",
                f"{quality_score:.1f}%",
                delta_class=_quality_color(quality_score),
            ),
            unsafe_allow_html=True,
        )
    with c8:
        st.markdown(
            _metric_html(
                "Completeness Score",
                f"{completeness:.1f}%",
                delta_class=_quality_color(completeness),
            ),
            unsafe_allow_html=True,
        )
    with c9:
        st.markdown(
            _metric_html(
                "Health Score",
                f"{health_score:.1f}%",
                delta_class=_quality_color(health_score),
            ),
            unsafe_allow_html=True,
        )


# =====================================================================
# 2.  Dataset Identification (AI-powered)
# =====================================================================

def render_dataset_identification(df: pd.DataFrame, model: Any) -> Dict[str, Any]:
    """Identify dataset domain via schema_detector and display results.

    Returns the identification dict for reuse elsewhere.
    """
    st.markdown('<div class="section-header">🔍 Dataset Identification</div>', unsafe_allow_html=True)

    with st.spinner("Identifying dataset type …"):
        try:
            ds_info: Dict[str, Any] = identify_dataset_type(df, model)
        except Exception as exc:
            st.error(f"Dataset identification failed: {exc}")
            ds_info = {
                "dataset_type": "Unknown",
                "confidence": 0.0,
                "reasoning": "Could not determine dataset type.",
            }

    ds_type = ds_info.get("dataset_type", "Unknown")
    confidence = ds_info.get("confidence", 0.0)
    if isinstance(confidence, str):
        confidence = float(confidence.replace("%", "").strip() or 0)
    reasoning = ds_info.get("reasoning", "")

    # ── Card
    st.markdown(
        f"""
        <div class="id-card">
            <div class="id-type">🏷️ {ds_type}</div>
            <div class="id-reason">{reasoning}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Confidence bar
    st.markdown("**Confidence**")
    st.progress(min(confidence / 100.0, 1.0))
    st.caption(f"{confidence:.0f}%")

    return ds_info


# =====================================================================
# 3.  Column Profiles
# =====================================================================

def render_column_profiles(df: pd.DataFrame) -> None:
    """Render expandable profile cards for every column."""
    st.markdown('<div class="section-header">📋 Column Profiles</div>', unsafe_allow_html=True)

    col_types = detect_column_types(df)

    for col_name in df.columns:
        dtype_str = str(df[col_name].dtype)
        unique_count = int(df[col_name].nunique())
        null_count = int(df[col_name].isnull().sum())
        null_pct = (null_count / len(df) * 100) if len(df) else 0.0
        total = len(df)

        with st.expander(f"📌 {col_name}  —  {dtype_str}", expanded=False):
            # ── Header row
            st.markdown(
                f"""
                <div class="col-profile">
                    <span class="col-name">{col_name}</span>
                    <span class="col-dtype">{dtype_str}</span>
                    <div class="col-stat">
                        Unique: {unique_count:,} &nbsp;|&nbsp;
                        Nulls: {null_count:,} ({null_pct:.1f}%) &nbsp;|&nbsp;
                        Total: {total:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            series = df[col_name].dropna()

            # ── Numeric column stats
            if pd.api.types.is_numeric_dtype(df[col_name]):
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Mean", f"{series.mean():,.2f}" if len(series) else "N/A")
                mc2.metric("Std Dev", f"{series.std():,.2f}" if len(series) else "N/A")
                mc3.metric("Min", f"{series.min():,.2f}" if len(series) else "N/A")
                mc4.metric("Max", f"{series.max():,.2f}" if len(series) else "N/A")

                # Mini histogram
                if len(series) > 1:
                    fig = px.histogram(
                        series,
                        nbins=min(30, max(5, int(math.sqrt(len(series))))),
                        title=f"Distribution of {col_name}",
                        color_discrete_sequence=[CHART_COLORS[0] if CHART_COLORS else "#6366f1"],
                    )
                    fig.update_layout(
                        height=250,
                        margin=dict(l=30, r=30, t=40, b=30),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0",
                        xaxis_title=col_name,
                        yaxis_title="Count",
                    )
                    st.plotly_chart(fig, use_container_width=True)

            # ── Datetime column
            elif pd.api.types.is_datetime64_any_dtype(df[col_name]):
                if len(series):
                    st.write(f"**Range:** {series.min()} → {series.max()}")

            # ── Categorical / object column
            else:
                vc = series.value_counts().head(10)
                if len(vc):
                    st.markdown("**Top Values**")
                    fig = px.bar(
                        x=vc.values,
                        y=vc.index.astype(str),
                        orientation="h",
                        labels={"x": "Count", "y": col_name},
                        title=f"Top values in {col_name}",
                        color_discrete_sequence=[CHART_COLORS[1] if len(CHART_COLORS) > 1 else "#8b5cf6"],
                    )
                    fig.update_layout(
                        height=max(200, len(vc) * 28 + 60),
                        margin=dict(l=30, r=30, t=40, b=30),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0",
                        yaxis=dict(autorange="reversed"),
                    )
                    st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# 4.  Business Understanding (Gemini)
# =====================================================================

def render_business_understanding(df: pd.DataFrame, model: Any) -> None:
    """Use Gemini to explain the dataset's business meaning."""
    st.markdown('<div class="section-header">💡 Business Understanding</div>', unsafe_allow_html=True)

    col_info = get_column_summary(df)
    sample_rows = df.head(5).to_string(index=False)

    prompt = f"""You are a senior data analyst. Analyse the following dataset metadata and sample rows,
then answer concisely (use bullet points and markdown):

1. **What does this dataset represent?**
2. **What questions can be answered from this data?**
3. **What business problems can be solved?**
4. **What decisions can be informed?**

Column information:
{col_info}

Sample rows:
{sample_rows}

Keep each section to 3-5 bullet points. Do NOT invent columns that are not listed."""

    with st.spinner("Generating business understanding …"):
        try:
            response = model.generate_content(prompt)
            text = response.text
        except Exception as exc:
            text = f"_Could not generate business understanding: {exc}_"

    st.markdown(f'<div class="biz-card">{""}</div>', unsafe_allow_html=True)
    st.markdown(text, unsafe_allow_html=False)


# =====================================================================
# 5.  AI Greeting + Suggested Questions
# =====================================================================

def render_ai_greeting(
    df: pd.DataFrame,
    dataset_type: Dict[str, Any],
    model: Any,
) -> None:
    """Display a friendly AI greeting and suggested questions."""
    ds_label = dataset_type.get("dataset_type", "your dataset")

    st.markdown(
        f"""
        <div class="greeting-card">
            <h3>✅ Dataset Analysis Complete</h3>
            <p>I've analysed your <strong>{ds_label}</strong>.
            I understand its structure, quality, and content.<br>
            <strong>I'm ready to answer questions about your data.</strong><br>
            What would you like to know?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Dynamic suggested questions
    try:
        questions: List[str] = generate_suggested_questions(df, model)
    except Exception:
        questions = []

    if questions:
        st.markdown("**💬 Suggested Questions:**")
        cols = st.columns(min(len(questions), 3))
        for idx, q in enumerate(questions):
            col_idx = idx % len(cols)
            with cols[col_idx]:
                if st.button(q, key=f"suggested_q_{idx}", use_container_width=True):
                    st.session_state["pending_question"] = q
                    st.session_state["current_page"] = "💬 Conversational AI"
                    st.rerun()


# =====================================================================
# 6.  Data Quality Details (charts)
# =====================================================================

def render_data_quality_details(df: pd.DataFrame) -> None:
    """Show detailed data-quality charts: missing heatmap,
    dtype distribution, and column completeness bar.
    """
    st.markdown('<div class="section-header">🔬 Data Quality Details</div>', unsafe_allow_html=True)

    # ── 6a. Missing-values heatmap
    st.subheader("Missing Values Heatmap")
    missing_df = df.isnull().astype(int)
    if missing_df.sum().sum() > 0:
        # Down-sample rows for a readable heatmap
        max_rows_display = min(len(df), 200)
        sample_idx = np.linspace(0, len(df) - 1, max_rows_display, dtype=int)
        heatmap_data = missing_df.iloc[sample_idx]

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=heatmap_data.values.T,
                x=[str(i) for i in sample_idx],
                y=list(heatmap_data.columns),
                colorscale=[[0, "#1e293b"], [1, "#f87171"]],
                showscale=False,
            )
        )
        fig_hm.update_layout(
            height=max(250, len(df.columns) * 22),
            margin=dict(l=10, r=10, t=30, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            xaxis_title="Row index (sampled)",
            yaxis_title="Column",
        )
        st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.success("🎉 No missing values found!")

    # ── 6b. Data type distribution pie
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Data Type Distribution")
        dtype_counts = df.dtypes.astype(str).value_counts()
        fig_pie = px.pie(
            names=dtype_counts.index,
            values=dtype_counts.values,
            color_discrete_sequence=CHART_COLORS if CHART_COLORS else px.colors.qualitative.Set2,
            hole=0.45,
        )
        fig_pie.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            legend=dict(font=dict(size=11)),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── 6c. Completeness per column
    with col_b:
        st.subheader("Column Completeness")
        completeness_series = ((1 - df.isnull().mean()) * 100).sort_values()
        fig_bar = px.bar(
            x=completeness_series.values,
            y=completeness_series.index.astype(str),
            orientation="h",
            labels={"x": "Completeness %", "y": "Column"},
            color=completeness_series.values,
            color_continuous_scale=["#f87171", "#fbbf24", "#4ade80"],
            range_color=[0, 100],
        )
        fig_bar.update_layout(
            height=max(300, len(df.columns) * 24),
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
