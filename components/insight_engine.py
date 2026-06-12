"""
InsightForge AI - Automated Insight Engine
============================================
Generates data-backed insights, anomaly detection, trend analysis,
correlation analysis, and statistical summaries from any dataset.

Creator: Joshua Amuthanilavan
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Any, Optional
import json
import re

from utils.config import APP_NAME, CREATOR, get_gemini_model, CHART_COLORS, THEME_COLORS
from utils.schema_detector import detect_column_types, get_column_summary
from utils.data_cleaner import detect_outliers
from components.visualization_engine import VisualizationEngine


# ======================================================================
# CSS
# ======================================================================
_INSIGHT_CSS = """
<style>
.insight-card {
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 12px;
    border: 1px solid rgba(255,255,255,0.08);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.insight-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 28px rgba(0,0,0,0.3);
}
.insight-critical {
    background: linear-gradient(135deg, rgba(255,107,107,0.15) 0%, rgba(255,107,107,0.06) 100%);
    border-left: 4px solid #ff6b6b;
}
.insight-important {
    background: linear-gradient(135deg, rgba(253,203,110,0.15) 0%, rgba(253,203,110,0.06) 100%);
    border-left: 4px solid #fdcb6e;
}
.insight-info {
    background: linear-gradient(135deg, rgba(9,132,227,0.15) 0%, rgba(9,132,227,0.06) 100%);
    border-left: 4px solid #0984e3;
}
.insight-title {
    font-size: 16px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 8px;
}
.insight-observation {
    font-size: 14px;
    color: #e0e0e0;
    margin-bottom: 6px;
    line-height: 1.5;
}
.insight-evidence {
    font-size: 13px;
    color: #a0a0b8;
    font-style: italic;
    margin-bottom: 6px;
}
.insight-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-right: 6px;
}
.badge-critical { background: rgba(255,107,107,0.25); color: #ff6b6b; }
.badge-important { background: rgba(253,203,110,0.25); color: #fdcb6e; }
.badge-info { background: rgba(9,132,227,0.25); color: #74b9ff; }

.anomaly-alert {
    background: linear-gradient(135deg, rgba(255,107,107,0.10) 0%, rgba(255,107,107,0.04) 100%);
    border: 1px solid rgba(255,107,107,0.2);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 8px;
}
.anomaly-alert-title {
    color: #ff6b6b;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 4px;
}
.anomaly-alert-desc {
    color: #e0e0e0;
    font-size: 13px;
}

.trend-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 8px;
}
.trend-up { border-left: 4px solid #00b894; }
.trend-down { border-left: 4px solid #ff6b6b; }
.trend-stable { border-left: 4px solid #a0a0b8; }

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


class InsightEngine:
    """Automated insight engine that generates data-backed insights,
    detects anomalies, analyses trends, and computes correlations."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initialise the insight engine.

        Args:
            df: The uploaded DataFrame.
        """
        self.df = df
        self.column_types: dict = detect_column_types(df)
        self._numeric_cols: list[str] = self.column_types.get("numeric", [])
        self._categorical_cols: list[str] = self.column_types.get("categorical", [])
        self._datetime_cols: list[str] = self.column_types.get("datetime", [])

        try:
            self._model = get_gemini_model()
        except Exception:
            self._model = None

    # ------------------------------------------------------------------
    # Insights
    # ------------------------------------------------------------------
    def generate_insights(self) -> list[dict]:
        """Generate 5-10 data-backed insights.

        Returns:
            List of insight dicts.
        """
        insights: list[dict] = []

        # Statistical insights first (always reliable)
        insights.extend(self._statistical_insights())

        # AI-generated insights
        ai_insights = self._ai_insights()
        insights.extend(ai_insights)

        # Deduplicate and cap
        seen_titles: set[str] = set()
        unique: list[dict] = []
        for ins in insights:
            key = ins["title"].lower()
            if key not in seen_titles:
                seen_titles.add(key)
                unique.append(ins)
        return unique[:10]

    def _statistical_insights(self) -> list[dict]:
        """Generate purely statistical insights."""
        insights: list[dict] = []

        # Missing data insight
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing = self.df.isnull().sum().sum()
        if missing > 0:
            pct = missing / total_cells * 100
            worst_col = self.df.isnull().sum().idxmax()
            worst_pct = self.df[worst_col].isnull().sum() / len(self.df) * 100
            severity = "critical" if pct > 10 else ("important" if pct > 3 else "info")
            insights.append({
                "title": "Missing Data Detected",
                "observation": f"{missing:,} missing values found ({pct:.1f}% of all data cells).",
                "evidence": f"Column '{worst_col}' has the most missing data at {worst_pct:.1f}%.",
                "explanation": "Missing data can bias analysis results and reduce model accuracy.",
                "impact": "May affect the reliability of aggregations, correlations, and predictions.",
                "recommendation": f"Prioritize imputation for '{worst_col}' or investigate root cause.",
                "severity": severity,
                "category": "Data Quality",
            })

        # Duplicate insight
        dup_count = self.df.duplicated().sum()
        if dup_count > 0:
            insights.append({
                "title": "Duplicate Records Found",
                "observation": f"{dup_count:,} duplicate rows detected ({dup_count / len(self.df) * 100:.1f}%).",
                "evidence": f"Out of {len(self.df):,} total records, {dup_count:,} are exact duplicates.",
                "explanation": "Duplicates inflate counts and skew statistical measures.",
                "impact": "Aggregated metrics like sums and averages may be artificially inflated.",
                "recommendation": "Review and remove duplicate records before further analysis.",
                "severity": "important" if dup_count > len(self.df) * 0.05 else "info",
                "category": "Data Quality",
            })

        # Numeric column insights
        for col in self._numeric_cols[:3]:
            data = self.df[col].dropna()
            if data.empty:
                continue

            mean_v, median_v = data.mean(), data.median()
            std_v = data.std()
            skew_v = data.skew()
            cv = (std_v / mean_v * 100) if mean_v != 0 else 0

            # High variability
            if cv > 100:
                insights.append({
                    "title": f"High Variability in {col}",
                    "observation": f"{col} shows a coefficient of variation of {cv:.1f}%.",
                    "evidence": f"Mean: {mean_v:,.2f}, Std Dev: {std_v:,.2f}, Range: {data.min():,.2f}–{data.max():,.2f}.",
                    "explanation": "High variability suggests the data spans a wide range or contains outliers.",
                    "impact": "Averages may not be representative; segmentation could reveal distinct groups.",
                    "recommendation": f"Segment {col} into groups for more meaningful analysis.",
                    "severity": "important",
                    "category": "Distribution",
                })

            # Skewness
            if abs(skew_v) > 2:
                direction = "right (positive)" if skew_v > 0 else "left (negative)"
                insights.append({
                    "title": f"Skewed Distribution in {col}",
                    "observation": f"{col} is heavily skewed to the {direction} with skewness = {skew_v:.2f}.",
                    "evidence": f"Mean ({mean_v:,.2f}) differs significantly from median ({median_v:,.2f}).",
                    "explanation": "Skewed distributions indicate concentration on one end with long tails.",
                    "impact": "Mean-based metrics are unreliable; use median for central tendency.",
                    "recommendation": "Apply log transformation or use robust statistics for this column.",
                    "severity": "important",
                    "category": "Distribution",
                })

        # Categorical dominance
        for col in self._categorical_cols[:2]:
            vc = self.df[col].value_counts()
            if len(vc) >= 2:
                top_pct = vc.iloc[0] / len(self.df) * 100
                if top_pct > 50:
                    insights.append({
                        "title": f"Dominant Category in {col}",
                        "observation": f"'{vc.index[0]}' dominates {col} at {top_pct:.1f}% of records.",
                        "evidence": f"Top category count: {vc.iloc[0]:,} vs second: {vc.iloc[1]:,}.",
                        "explanation": "Heavy concentration in one category may indicate class imbalance.",
                        "impact": "Analysis and models may be biased toward the dominant category.",
                        "recommendation": "Consider stratified sampling or rebalancing for ML tasks.",
                        "severity": "important" if top_pct > 80 else "info",
                        "category": "Distribution",
                    })

        return insights

    def _ai_insights(self) -> list[dict]:
        """Generate AI-powered insights using Gemini."""
        if self._model is None:
            return []

        try:
            summary_text = get_column_summary(self.df)
            stats = self.df.describe().to_string()

            prompt = (
                "You are a senior data analyst. Analyze this dataset and provide exactly 3 unique insights.\n"
                "Each insight MUST reference specific numbers from the data.\n\n"
                f"Dataset: {self.df.shape[0]} rows × {self.df.shape[1]} columns\n"
                f"Columns: {list(self.df.columns)}\n"
                f"Summary:\n{summary_text}\n\n"
                f"Statistics:\n{stats}\n\n"
                "Return ONLY a JSON array with objects containing these keys:\n"
                '  title, observation, evidence, explanation, impact, recommendation, severity (critical|important|info), category\n'
                "No markdown, no explanation, just the JSON array."
            )
            response = self._model.generate_content(prompt)
            text = response.text.strip()
            # Extract JSON array from response
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
                # Validate structure
                valid: list[dict] = []
                required = {"title", "observation", "evidence", "explanation", "impact", "recommendation", "severity", "category"}
                for item in parsed:
                    if isinstance(item, dict) and required.issubset(item.keys()):
                        if item["severity"] not in ("critical", "important", "info"):
                            item["severity"] = "info"
                        valid.append(item)
                return valid[:3]
        except Exception:
            pass
        return []

    # ------------------------------------------------------------------
    # Anomaly detection
    # ------------------------------------------------------------------
    def detect_anomalies(self) -> list[dict]:
        """Detect anomalies across all columns.

        Returns:
            List of anomaly dicts.
        """
        anomalies: list[dict] = []

        # IQR outliers for numeric columns
        for col in self._numeric_cols:
            data = self.df[col].dropna()
            if data.empty:
                continue
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (data < lower) | (data > upper)
            outlier_count = outlier_mask.sum()
            if outlier_count > 0:
                anomalies.append({
                    "column": col,
                    "type": "Outlier",
                    "description": (
                        f"{outlier_count:,} outliers detected in '{col}' "
                        f"({outlier_count / len(data) * 100:.1f}%). "
                        f"Expected range: [{lower:,.2f}, {upper:,.2f}], "
                        f"actual range: [{data.min():,.2f}, {data.max():,.2f}]."
                    ),
                    "severity": "critical" if outlier_count > len(data) * 0.05 else "important",
                    "affected_rows": int(outlier_count),
                })

        # Missing data patterns
        missing = self.df.isnull().sum()
        for col in missing[missing > 0].index:
            cnt = int(missing[col])
            pct = cnt / len(self.df) * 100
            if pct > 5:
                anomalies.append({
                    "column": col,
                    "type": "Missing Data",
                    "description": f"{cnt:,} missing values in '{col}' ({pct:.1f}% of records).",
                    "severity": "critical" if pct > 30 else ("important" if pct > 10 else "info"),
                    "affected_rows": cnt,
                })

        # Skewness anomalies
        for col in self._numeric_cols:
            data = self.df[col].dropna()
            if len(data) < 10:
                continue
            skew = data.skew()
            if abs(skew) > 2:
                anomalies.append({
                    "column": col,
                    "type": "Distribution Anomaly",
                    "description": (
                        f"'{col}' has extreme skewness ({skew:.2f}). "
                        f"Data is heavily {'right' if skew > 0 else 'left'}-skewed."
                    ),
                    "severity": "important",
                    "affected_rows": len(data),
                })

        return anomalies

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------
    def analyze_trends(self) -> list[dict]:
        """Analyze trends in numeric columns over time.

        Returns:
            List of trend dicts. Empty if no datetime column.
        """
        trends: list[dict] = []
        if not self._datetime_cols or not self._numeric_cols:
            return trends

        dt_col = self._datetime_cols[0]
        try:
            df_sorted = self.df.copy()
            df_sorted[dt_col] = pd.to_datetime(df_sorted[dt_col], errors="coerce")
            df_sorted = df_sorted.dropna(subset=[dt_col]).sort_values(dt_col)
        except Exception:
            return trends

        if len(df_sorted) < 4:
            return trends

        half = len(df_sorted) // 2
        min_date = df_sorted[dt_col].min()
        max_date = df_sorted[dt_col].max()
        period_str = f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}"

        for col in self._numeric_cols[:6]:
            first_half = df_sorted[col].iloc[:half].mean()
            second_half = df_sorted[col].iloc[half:].mean()

            if first_half == 0 or pd.isna(first_half) or pd.isna(second_half):
                continue

            change_pct = ((second_half - first_half) / abs(first_half)) * 100
            if abs(change_pct) < 1:
                direction = "stable"
            elif change_pct > 0:
                direction = "increasing"
            else:
                direction = "decreasing"

            trends.append({
                "column": col,
                "direction": direction,
                "change_pct": round(change_pct, 2),
                "period": period_str,
            })

        return trends

    # ------------------------------------------------------------------
    # Correlation analysis
    # ------------------------------------------------------------------
    def analyze_correlations(self) -> list[dict]:
        """Find strong correlations between numeric columns.

        Returns:
            List of correlation dicts (|r| > 0.7).
        """
        correlations: list[dict] = []
        if len(self._numeric_cols) < 2:
            return correlations

        corr_matrix = self.df[self._numeric_cols].corr()

        seen: set[tuple[str, str]] = set()
        for i, c1 in enumerate(self._numeric_cols):
            for j, c2 in enumerate(self._numeric_cols):
                if i >= j:
                    continue
                pair = (c1, c2)
                if pair in seen:
                    continue
                seen.add(pair)

                r = corr_matrix.loc[c1, c2]
                if pd.isna(r) or abs(r) < 0.7:
                    continue

                if r > 0.9:
                    interp = f"Very strong positive correlation — {c1} and {c2} move closely together."
                elif r > 0.7:
                    interp = f"Strong positive correlation — as {c1} increases, {c2} tends to increase."
                elif r < -0.9:
                    interp = f"Very strong negative correlation — {c1} and {c2} move in opposite directions."
                else:
                    interp = f"Strong negative correlation — as {c1} increases, {c2} tends to decrease."

                correlations.append({
                    "col1": c1,
                    "col2": c2,
                    "correlation": round(r, 4),
                    "interpretation": interp,
                })

        # Sort by absolute correlation descending
        correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        return correlations

    # ------------------------------------------------------------------
    # Statistical summary
    # ------------------------------------------------------------------
    def get_statistical_summary(self) -> dict:
        """Compute a comprehensive statistical summary.

        Returns:
            Dict with 'numeric' and 'categorical' sub-dicts.
        """
        result: dict[str, Any] = {"numeric": {}, "categorical": {}}

        for col in self._numeric_cols:
            data = self.df[col].dropna()
            if data.empty:
                continue
            result["numeric"][col] = {
                "count": int(data.count()),
                "mean": round(float(data.mean()), 4),
                "median": round(float(data.median()), 4),
                "mode": round(float(data.mode().iloc[0]), 4) if not data.mode().empty else None,
                "variance": round(float(data.var()), 4),
                "std": round(float(data.std()), 4),
                "min": round(float(data.min()), 4),
                "q1": round(float(data.quantile(0.25)), 4),
                "q2": round(float(data.quantile(0.50)), 4),
                "q3": round(float(data.quantile(0.75)), 4),
                "max": round(float(data.max()), 4),
                "p5": round(float(data.quantile(0.05)), 4),
                "p95": round(float(data.quantile(0.95)), 4),
                "skewness": round(float(data.skew()), 4),
                "kurtosis": round(float(data.kurtosis()), 4),
                "iqr": round(float(data.quantile(0.75) - data.quantile(0.25)), 4),
            }

        for col in self._categorical_cols:
            vc = self.df[col].value_counts()
            result["categorical"][col] = {
                "unique_count": int(self.df[col].nunique()),
                "most_common": str(vc.index[0]) if not vc.empty else None,
                "most_common_count": int(vc.iloc[0]) if not vc.empty else 0,
                "least_common": str(vc.index[-1]) if not vc.empty else None,
                "least_common_count": int(vc.iloc[-1]) if not vc.empty else 0,
                "top_5": {str(k): int(v) for k, v in vc.head(5).items()},
            }

        return result


# ======================================================================
# Streamlit page renderer
# ======================================================================
def render_insights_page(insight_engine: InsightEngine) -> None:
    """Render the full insights Streamlit page.

    Args:
        insight_engine: An initialised InsightEngine.
    """
    st.markdown(_INSIGHT_CSS, unsafe_allow_html=True)

    # ── Key Insights ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">🧠 Key Insights</div>', unsafe_allow_html=True)

    cache_key = f"insights_{id(insight_engine.df)}"
    if cache_key not in st.session_state:
        with st.spinner("Generating insights..."):
            st.session_state[cache_key] = insight_engine.generate_insights()

    insights = st.session_state[cache_key]
    if not insights:
        st.info("No significant insights detected. The dataset may be too small or homogeneous.")
    else:
        for ins in insights:
            sev = ins.get("severity", "info")
            css_class = f"insight-{sev}"
            badge_class = f"badge-{sev}"
            icon = "🔴" if sev == "critical" else ("🟠" if sev == "important" else "🔵")

            st.markdown(
                f'<div class="insight-card {css_class}">'
                f'<div class="insight-title">{icon} {ins["title"]}</div>'
                f'<span class="insight-badge {badge_class}">{sev}</span>'
                f'<span class="insight-badge badge-info">{ins.get("category", "General")}</span>'
                f'<div class="insight-observation">{ins["observation"]}</div>'
                f'<div class="insight-evidence">📎 {ins["evidence"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"Details — {ins['title']}", expanded=False):
                st.markdown(f"**Explanation:** {ins['explanation']}")
                st.markdown(f"**Impact:** {ins['impact']}")
                st.markdown(f"**Recommendation:** {ins['recommendation']}")

    # ── Anomaly Alerts ───────────────────────────────────────────────
    st.markdown('<div class="section-header">⚠️ Anomaly Alerts</div>', unsafe_allow_html=True)

    anom_key = f"anomalies_{id(insight_engine.df)}"
    if anom_key not in st.session_state:
        st.session_state[anom_key] = insight_engine.detect_anomalies()

    anomalies = st.session_state[anom_key]
    if not anomalies:
        st.success("No significant anomalies detected.")
    else:
        for anom in anomalies[:8]:
            sev_icon = "🔴" if anom["severity"] == "critical" else ("🟠" if anom["severity"] == "important" else "🔵")
            st.markdown(
                f'<div class="anomaly-alert">'
                f'<div class="anomaly-alert-title">{sev_icon} {anom["type"]} — {anom["column"]}</div>'
                f'<div class="anomaly-alert-desc">{anom["description"]} '
                f'({anom["affected_rows"]:,} rows affected)</div></div>',
                unsafe_allow_html=True,
            )

    # ── Trend Analysis ───────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Trend Analysis</div>', unsafe_allow_html=True)

    trend_key = f"trends_{id(insight_engine.df)}"
    if trend_key not in st.session_state:
        st.session_state[trend_key] = insight_engine.analyze_trends()

    trends = st.session_state[trend_key]
    if not trends:
        st.info("No datetime column detected — trend analysis requires a time-based column.")
    else:
        for trend in trends:
            direction = trend["direction"]
            css = "trend-up" if direction == "increasing" else ("trend-down" if direction == "decreasing" else "trend-stable")
            arrow = "📈" if direction == "increasing" else ("📉" if direction == "decreasing" else "➡️")
            color = "#00b894" if direction == "increasing" else ("#ff6b6b" if direction == "decreasing" else "#a0a0b8")

            st.markdown(
                f'<div class="trend-card {css}">'
                f'<span style="font-size:18px;margin-right:8px;">{arrow}</span>'
                f'<span style="color:#fff;font-weight:700;">{trend["column"]}</span> — '
                f'<span style="color:{color};font-weight:600;">{direction.capitalize()} '
                f'({trend["change_pct"]:+.1f}%)</span>'
                f'<br><span style="color:#a0a0b8;font-size:12px;">Period: {trend["period"]}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Trend line charts
        if insight_engine._datetime_cols and insight_engine._numeric_cols:
            viz = VisualizationEngine(insight_engine.df)
            dt_col = insight_engine._datetime_cols[0]
            trend_cols = [t["column"] for t in trends if t["direction"] != "stable"][:3]
            for col in trend_cols:
                try:
                    fig = viz.create_line_chart(dt_col, col, title=f"Trend — {col}")
                    st.plotly_chart(fig, use_container_width=True, key=f"trend_{col}")
                except Exception:
                    pass

    # ── Correlations ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔗 Correlation Analysis</div>', unsafe_allow_html=True)

    corr_key = f"correlations_{id(insight_engine.df)}"
    if corr_key not in st.session_state:
        st.session_state[corr_key] = insight_engine.analyze_correlations()

    correlations = st.session_state[corr_key]
    if not correlations:
        st.info("No strong correlations (|r| > 0.7) detected among numeric columns.")
    else:
        for corr in correlations[:8]:
            r = corr["correlation"]
            color = "#00b894" if r > 0 else "#ff6b6b"
            bar_w = int(abs(r) * 100)
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
                f'border-radius:10px;padding:12px 16px;margin-bottom:8px;">'
                f'<span style="color:#fff;font-weight:700;">{corr["col1"]}</span>'
                f' ↔ <span style="color:#fff;font-weight:700;">{corr["col2"]}</span>'
                f' <span style="color:{color};font-weight:600;float:right;">r = {r:.3f}</span>'
                f'<div style="background:rgba(255,255,255,0.06);border-radius:4px;height:6px;margin-top:8px;">'
                f'<div style="width:{bar_w}%;height:100%;background:{color};border-radius:4px;"></div></div>'
                f'<div style="color:#a0a0b8;font-size:12px;margin-top:4px;">{corr["interpretation"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Correlation heatmap
        if len(insight_engine._numeric_cols) >= 3:
            viz = VisualizationEngine(insight_engine.df)
            fig = viz.create_heatmap(title="Correlation Matrix")
            st.plotly_chart(fig, use_container_width=True, key="corr_heatmap")

    # ── Statistical Summary ──────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Statistical Summary</div>', unsafe_allow_html=True)

    stat_key = f"stats_{id(insight_engine.df)}"
    if stat_key not in st.session_state:
        st.session_state[stat_key] = insight_engine.get_statistical_summary()

    stats = st.session_state[stat_key]

    # Numeric table
    if stats["numeric"]:
        st.markdown("**Numeric Columns**")
        rows = []
        for col_name, s in stats["numeric"].items():
            rows.append({
                "Column": col_name,
                "Mean": f"{s['mean']:,.4f}",
                "Median": f"{s['median']:,.4f}",
                "Std Dev": f"{s['std']:,.4f}",
                "Min": f"{s['min']:,.4f}",
                "Q1": f"{s['q1']:,.4f}",
                "Q3": f"{s['q3']:,.4f}",
                "Max": f"{s['max']:,.4f}",
                "Skew": f"{s['skewness']:.2f}",
                "Kurtosis": f"{s['kurtosis']:.2f}",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Column"), use_container_width=True)

    # Categorical table
    if stats["categorical"]:
        st.markdown("**Categorical Columns**")
        rows = []
        for col_name, s in stats["categorical"].items():
            rows.append({
                "Column": col_name,
                "Unique": s["unique_count"],
                "Most Common": f"{s['most_common']} ({s['most_common_count']:,})",
                "Least Common": f"{s['least_common']} ({s['least_common_count']:,})",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Column"), use_container_width=True)
