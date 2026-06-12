"""
InsightForge AI - Executive Insights Dashboard
================================================
Dynamically generates KPI cards, findings, charts, data-quality
indicators, and recommendations for any uploaded dataset.

Creator: Joshua Amuthanilavan
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Any, Optional

from utils.config import APP_NAME, CREATOR, get_gemini_model, CHART_COLORS, THEME_COLORS
from utils.schema_detector import detect_column_types, get_column_summary
from utils.data_cleaner import get_data_quality_report
from components.visualization_engine import VisualizationEngine


# ======================================================================
# CSS — Glassmorphism KPI cards
# ======================================================================
_KPI_CSS = """
<style>
.kpi-card {
    background: linear-gradient(135deg, rgba(108,92,231,0.15) 0%, rgba(9,132,227,0.10) 100%);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 22px 18px 18px 18px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    margin-bottom: 8px;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(108,92,231,0.3);
}
.kpi-icon { font-size: 28px; margin-bottom: 4px; }
.kpi-label {
    font-size: 13px;
    color: #a0a0b8;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 6px;
    font-weight: 600;
}
.kpi-value {
    font-size: 28px;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.2;
}
.kpi-delta {
    font-size: 13px;
    margin-top: 6px;
    font-weight: 600;
}
.kpi-delta.positive { color: #00b894; }
.kpi-delta.negative { color: #ff6b6b; }
.kpi-delta.neutral  { color: #a0a0b8; }

.finding-card {
    background: linear-gradient(135deg, rgba(0,184,148,0.08) 0%, rgba(9,132,227,0.06) 100%);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 10px;
    transition: transform 0.2s ease;
}
.finding-card:hover { transform: translateY(-2px); }
.finding-number {
    display: inline-block;
    background: linear-gradient(135deg, #6c5ce7, #0984e3);
    color: #fff;
    width: 28px; height: 28px;
    border-radius: 50%;
    text-align: center;
    line-height: 28px;
    font-weight: 700;
    font-size: 14px;
    margin-right: 10px;
}
.finding-text { color: #e0e0e0; font-size: 15px; }

.section-header {
    font-size: 20px;
    font-weight: 700;
    color: #ffffff;
    margin: 28px 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(108,92,231,0.35);
}
</style>
"""


# ======================================================================
# Public API
# ======================================================================
def render_dashboard(df: pd.DataFrame, viz_engine: VisualizationEngine) -> None:
    """Render the full executive insights dashboard.

    Args:
        df: The uploaded DataFrame.
        viz_engine: An initialised VisualizationEngine instance.
    """
    st.markdown(_KPI_CSS, unsafe_allow_html=True)

    # ── Section 1: KPIs ──────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Key Performance Indicators</div>', unsafe_allow_html=True)
    kpis = generate_dynamic_kpis(df)
    cols = st.columns(min(len(kpis), 6))
    for idx, kpi in enumerate(kpis[:6]):
        with cols[idx % len(cols)]:
            render_kpi_card(kpi["label"], kpi["value"], kpi.get("delta"), kpi.get("icon", "📊"))

    # ── Section 2: Top Findings ──────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Top Findings</div>', unsafe_allow_html=True)
    _render_top_findings(df)

    # ── Section 3: Charts Grid (2×2) ─────────────────────────────────
    st.markdown('<div class="section-header">📈 Visualizations</div>', unsafe_allow_html=True)
    auto_charts = viz_engine.generate_auto_charts()
    if auto_charts:
        rows_needed = (min(len(auto_charts), 4) + 1) // 2
        chart_idx = 0
        for _ in range(rows_needed):
            c1, c2 = st.columns(2)
            for col_widget in (c1, c2):
                if chart_idx < len(auto_charts) and chart_idx < 4:
                    fig, desc = auto_charts[chart_idx]
                    with col_widget:
                        st.plotly_chart(fig, use_container_width=True, key=f"auto_chart_{chart_idx}")
                        st.caption(desc)
                    chart_idx += 1

    # ── Section 4: Data Quality Panel ────────────────────────────────
    st.markdown('<div class="section-header">🛡️ Data Quality</div>', unsafe_allow_html=True)
    _render_data_quality_panel(df)

    # ── Section 5: Recommendations ───────────────────────────────────
    st.markdown('<div class="section-header">💡 Quick Recommendations</div>', unsafe_allow_html=True)
    _render_quick_recommendations(df)


# ======================================================================
# KPI generation
# ======================================================================
def generate_dynamic_kpis(df: pd.DataFrame) -> list[dict]:
    """Analyse columns and produce 4-8 relevant KPIs dynamically.

    Args:
        df: The uploaded DataFrame.

    Returns:
        List of KPI dicts with keys: label, value, delta, icon.
    """
    col_types = detect_column_types(df)
    numeric_cols: list[str] = col_types.get("numeric", [])
    categorical_cols: list[str] = col_types.get("categorical", [])
    datetime_cols: list[str] = col_types.get("datetime", [])

    kpis: list[dict] = []

    # Total rows
    kpis.append({
        "label": "Total Records",
        "value": f"{len(df):,}",
        "delta": None,
        "icon": "📋",
    })

    # Numeric KPIs — total, average, max for up to 3 numeric columns
    icons_num = ["💰", "📊", "📈", "🔢", "⚡"]
    for i, col in enumerate(numeric_cols[:3]):
        total = df[col].sum()
        avg = df[col].mean()
        half = len(df) // 2
        first_half_avg = df[col].iloc[:half].mean() if half > 0 else avg
        second_half_avg = df[col].iloc[half:].mean() if half > 0 else avg
        delta = None
        if first_half_avg and first_half_avg != 0:
            delta = round(((second_half_avg - first_half_avg) / abs(first_half_avg)) * 100, 1)

        kpis.append({
            "label": f"Total {col}",
            "value": _format_number(total),
            "delta": delta,
            "icon": icons_num[i % len(icons_num)],
        })
        kpis.append({
            "label": f"Avg {col}",
            "value": _format_number(avg),
            "delta": delta,
            "icon": "📐",
        })

    # Categorical KPIs
    for col in categorical_cols[:2]:
        n_unique = df[col].nunique()
        most_common = df[col].mode().iloc[0] if not df[col].mode().empty else "N/A"
        kpis.append({
            "label": f"Unique {col}",
            "value": f"{n_unique:,}",
            "delta": None,
            "icon": "🏷️",
        })
        kpis.append({
            "label": f"Top {col}",
            "value": str(most_common)[:20],
            "delta": None,
            "icon": "🏆",
        })

    # Date range KPI
    for col in datetime_cols[:1]:
        try:
            dt_series = pd.to_datetime(df[col], errors="coerce")
            min_d = dt_series.min()
            max_d = dt_series.max()
            if pd.notna(min_d) and pd.notna(max_d):
                span_days = (max_d - min_d).days
                kpis.append({
                    "label": f"{col} Span",
                    "value": f"{span_days:,} days",
                    "delta": None,
                    "icon": "📅",
                })
        except Exception:
            pass

    # Cap to 8 and return best
    return kpis[:8]


def render_kpi_card(
    label: str,
    value: Any,
    delta: Optional[float] = None,
    icon: str = "📊",
) -> None:
    """Render a single glassmorphism KPI card.

    Args:
        label: Display label.
        value: Metric value (pre-formatted string preferred).
        delta: Percentage change (positive → green, negative → red).
        icon: Emoji icon.
    """
    delta_html = ""
    if delta is not None:
        css_cls = "positive" if delta > 0 else ("negative" if delta < 0 else "neutral")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "●")
        delta_html = f'<div class="kpi-delta {css_cls}">{arrow} {abs(delta):.1f}%</div>'

    card_html = f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


# ======================================================================
# Top findings (via Gemini)
# ======================================================================
def _render_top_findings(df: pd.DataFrame) -> None:
    """Generate and display top findings using Gemini.

    Args:
        df: The uploaded DataFrame.
    """
    cache_key = f"top_findings_{id(df)}"
    if cache_key not in st.session_state:
        try:
            model = get_gemini_model()
            summary = get_column_summary(df)
            prompt = (
                "You are a senior data analyst. Based on this dataset summary, "
                "provide exactly 5 key findings as a numbered list. Each finding "
                "must include specific numbers from the data. Be concise — one sentence each.\n\n"
                f"Dataset Summary:\n{summary}\n\n"
                f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n"
                f"Columns: {list(df.columns)}\n"
                f"Numeric stats:\n{df.describe().to_string()}\n"
            )
            response = model.generate_content(prompt)
            findings = [
                line.strip()
                for line in response.text.strip().split("\n")
                if line.strip() and any(c.isalpha() for c in line)
            ]
            st.session_state[cache_key] = findings[:5]
        except Exception as exc:
            st.session_state[cache_key] = _generate_statistical_findings(df)

    findings = st.session_state[cache_key]
    for idx, finding in enumerate(findings, 1):
        # Strip leading numbering if present
        import re
        clean = re.sub(r"^\d+[\.\)]\s*", "", finding)
        st.markdown(
            f'<div class="finding-card">'
            f'<span class="finding-number">{idx}</span>'
            f'<span class="finding-text">{clean}</span></div>',
            unsafe_allow_html=True,
        )


def _generate_statistical_findings(df: pd.DataFrame) -> list[str]:
    """Fallback statistical findings when Gemini is unavailable.

    Args:
        df: The uploaded DataFrame.

    Returns:
        List of finding strings.
    """
    findings: list[str] = []
    col_types = detect_column_types(df)
    numeric_cols = col_types.get("numeric", [])
    categorical_cols = col_types.get("categorical", [])

    findings.append(
        f"The dataset contains {len(df):,} records across {len(df.columns)} columns."
    )

    missing = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    completeness = ((total_cells - missing) / total_cells * 100) if total_cells else 100
    findings.append(
        f"Data completeness is {completeness:.1f}% with {missing:,} missing values across all columns."
    )

    if numeric_cols:
        col = numeric_cols[0]
        findings.append(
            f"{col} ranges from {df[col].min():,.2f} to {df[col].max():,.2f} "
            f"with an average of {df[col].mean():,.2f}."
        )

    if categorical_cols:
        col = categorical_cols[0]
        top = df[col].value_counts().head(1)
        if not top.empty:
            findings.append(
                f"The most common {col} is '{top.index[0]}' appearing {top.values[0]:,} times "
                f"({top.values[0] / len(df) * 100:.1f}% of records)."
            )

    dups = df.duplicated().sum()
    if dups:
        findings.append(f"There are {dups:,} duplicate rows ({dups / len(df) * 100:.1f}% of the dataset).")
    else:
        findings.append("No duplicate rows were detected in the dataset.")

    return findings[:5]


# ======================================================================
# Data quality panel
# ======================================================================
def _render_data_quality_panel(df: pd.DataFrame) -> None:
    """Render data quality indicators.

    Args:
        df: The uploaded DataFrame.
    """
    report = get_data_quality_report(df)
    quality_score = report.get("quality_score", 0)
    missing_pct = report.get("missing_percentage", 0)
    completeness = report.get("completeness", 100)
    duplicate_pct = report.get("duplicate_percentage", 0)

    c1, c2 = st.columns([1, 1])

    with c1:
        # Quality gauge
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=quality_score,
                title=dict(text="Overall Data Quality", font=dict(size=16, color="#e0e0e0")),
                number=dict(suffix="%", font=dict(size=36, color="#ffffff")),
                gauge=dict(
                    axis=dict(range=[0, 100], tickfont=dict(color="#a0a0b8")),
                    bar=dict(color=CHART_COLORS[0]),
                    bgcolor="#1a1a2e",
                    bordercolor="rgba(255,255,255,0.1)",
                    steps=[
                        dict(range=[0, 50], color="rgba(255,107,107,0.2)"),
                        dict(range=[50, 75], color="rgba(253,203,110,0.2)"),
                        dict(range=[75, 100], color="rgba(0,184,148,0.2)"),
                    ],
                    threshold=dict(line=dict(color="#ff6b6b", width=3), thickness=0.8, value=quality_score),
                ),
            )
        )
        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font=dict(color="#e0e0e0"),
            height=280,
            margin=dict(l=30, r=30, t=60, b=20),
        )
        st.plotly_chart(fig, use_container_width=True, key="quality_gauge")

    with c2:
        # Quality metrics
        metrics = [
            ("✅ Completeness", f"{completeness:.1f}%", "rgba(0,184,148,0.15)"),
            ("⚠️ Missing Values", f"{missing_pct:.1f}%", "rgba(253,203,110,0.15)"),
            ("🔁 Duplicate Rows", f"{duplicate_pct:.1f}%", "rgba(255,107,107,0.15)"),
            ("📊 Total Columns", f"{len(df.columns)}", "rgba(108,92,231,0.15)"),
        ]
        for label, val, bg in metrics:
            st.markdown(
                f'<div style="background:{bg};border:1px solid rgba(255,255,255,0.08);'
                f'border-radius:10px;padding:12px 16px;margin-bottom:8px;">'
                f'<span style="color:#a0a0b8;font-size:13px;">{label}</span>'
                f'<span style="float:right;color:#fff;font-weight:700;font-size:15px;">{val}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Missing values breakdown for top offenders
        missing_series = df.isnull().sum()
        top_missing = missing_series[missing_series > 0].sort_values(ascending=False).head(5)
        if not top_missing.empty:
            st.markdown(
                '<p style="color:#a0a0b8;font-size:13px;margin-top:12px;">Top columns with missing data:</p>',
                unsafe_allow_html=True,
            )
            for col_name, cnt in top_missing.items():
                pct = cnt / len(df) * 100
                bar_w = min(pct, 100)
                st.markdown(
                    f'<div style="margin-bottom:4px;">'
                    f'<span style="color:#e0e0e0;font-size:12px;">{col_name} ({pct:.1f}%)</span>'
                    f'<div style="background:rgba(255,255,255,0.06);border-radius:4px;height:6px;margin-top:2px;">'
                    f'<div style="width:{bar_w}%;height:100%;background:linear-gradient(90deg,#ff6b6b,#fdcb6e);'
                    f'border-radius:4px;"></div></div></div>',
                    unsafe_allow_html=True,
                )


# ======================================================================
# Quick recommendations
# ======================================================================
def _render_quick_recommendations(df: pd.DataFrame) -> None:
    """Render quick, dynamically generated recommendations.

    Args:
        df: The uploaded DataFrame.
    """
    recs = _generate_quick_recs(df)
    icons = ["🎯", "⚡", "🔧", "📌"]
    for idx, rec in enumerate(recs[:4]):
        icon = icons[idx % len(icons)]
        st.markdown(
            f'<div style="background:linear-gradient(135deg,rgba(108,92,231,0.08),rgba(9,132,227,0.05));'
            f'border:1px solid rgba(255,255,255,0.08);border-radius:12px;padding:14px 18px;margin-bottom:8px;">'
            f'<span style="font-size:20px;margin-right:10px;">{icon}</span>'
            f'<span style="color:#e0e0e0;font-size:14px;">{rec}</span></div>',
            unsafe_allow_html=True,
        )


def _generate_quick_recs(df: pd.DataFrame) -> list[str]:
    """Build data-driven recommendation strings.

    Args:
        df: The uploaded DataFrame.

    Returns:
        List of recommendation strings.
    """
    recs: list[str] = []
    col_types = detect_column_types(df)
    numeric_cols = col_types.get("numeric", [])

    # Missing data recommendation
    missing = df.isnull().sum()
    bad_cols = missing[missing > len(df) * 0.1].index.tolist()
    if bad_cols:
        recs.append(
            f"Address missing data in {', '.join(bad_cols[:3])} — "
            f"these columns have >10% missing values which may skew analysis."
        )

    # Duplicate recommendation
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        recs.append(
            f"Remove {dup_count:,} duplicate rows ({dup_count / len(df) * 100:.1f}%) "
            f"to improve data accuracy."
        )

    # Outlier recommendation
    for col in numeric_cols[:3]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        if outliers > len(df) * 0.02:
            recs.append(
                f"Investigate {outliers:,} outliers in {col} "
                f"({outliers / len(df) * 100:.1f}% of records) for potential data quality issues."
            )
            break

    # General analysis recommendation
    if numeric_cols:
        recs.append(
            f"Explore correlations among {len(numeric_cols)} numeric columns "
            f"to identify key drivers and relationships."
        )

    if not recs:
        recs.append("Dataset quality is high — proceed with deeper trend and segmentation analysis.")

    return recs[:4]


# ======================================================================
# Helpers
# ======================================================================
def _format_number(val: float) -> str:
    """Format a number for display (K, M, B suffixes).

    Args:
        val: Numeric value.

    Returns:
        Formatted string.
    """
    try:
        val = float(val)
    except (TypeError, ValueError):
        return str(val)

    abs_val = abs(val)
    if abs_val >= 1_000_000_000:
        return f"{val / 1_000_000_000:,.1f}B"
    if abs_val >= 1_000_000:
        return f"{val / 1_000_000:,.1f}M"
    if abs_val >= 1_000:
        return f"{val / 1_000:,.1f}K"
    if abs_val == int(abs_val):
        return f"{int(val):,}"
    return f"{val:,.2f}"
