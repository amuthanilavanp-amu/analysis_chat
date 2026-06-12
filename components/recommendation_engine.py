"""
InsightForge AI - Smart Recommendation Engine
===============================================
Generates data-backed business recommendations, identifies potential risks,
and uncovers positive opportunities using a combination of heuristics and Google Gemini.

Creator: Joshua Amuthanilavan
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from utils.config import get_gemini_model, THEME_COLORS
from utils.schema_detector import detect_column_types, get_column_summary

# ======================================================================
# CSS for Recommendations Page
# ======================================================================
_RECOMMENDATION_CSS = """
<style>
.rec-card {
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 12px;
    border: 1px solid rgba(255,255,255,0.08);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.rec-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}
.rec-high {
    background: linear-gradient(135deg, rgba(255,107,107,0.12) 0%, rgba(255,107,107,0.04) 100%);
    border-left: 4px solid #ff6b6b;
}
.rec-medium {
    background: linear-gradient(135deg, rgba(253,203,110,0.12) 0%, rgba(253,203,110,0.04) 100%);
    border-left: 4px solid #fdcb6e;
}
.rec-low {
    background: linear-gradient(135deg, rgba(9,132,227,0.12) 0%, rgba(9,132,227,0.04) 100%);
    border-left: 4px solid #0984e3;
}
.rec-title {
    font-size: 16px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
}
.rec-meta {
    font-size: 12px;
    color: #a0a0b8;
    margin-bottom: 8px;
    display: flex;
    gap: 12px;
}
.rec-desc {
    font-size: 14px;
    color: #e0e0e0;
    margin-bottom: 8px;
}
.rec-block {
    background: rgba(255,255,255,0.02);
    border-radius: 8px;
    padding: 10px 14px;
    margin-top: 8px;
    font-size: 13px;
    border-left: 2px solid rgba(255,255,255,0.15);
}
.rec-block strong {
    color: #ffffff;
}

/* Risk Card */
.risk-card {
    background: rgba(255, 76, 76, 0.08);
    border: 1px solid rgba(255, 76, 76, 0.2);
    border-left: 4px solid #ff4c4c;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.risk-title {
    font-size: 15px;
    font-weight: 700;
    color: #ff8b8b;
    margin-bottom: 4px;
}
.risk-desc {
    font-size: 13px;
    color: #e0e0e0;
}

/* Opportunity Card */
.opp-card {
    background: rgba(0, 184, 148, 0.08);
    border: 1px solid rgba(0, 184, 148, 0.2);
    border-left: 4px solid #00b894;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.opp-title {
    font-size: 15px;
    font-weight: 700;
    color: #55efc4;
    margin-bottom: 4px;
}
.opp-desc {
    font-size: 13px;
    color: #e0e0e0;
}
</style>
"""

class RecommendationEngine:
    """Smart recommendation engine that generates business solutions, risk analyses,
    and opportunity analyses based on insights generated from the dataset."""

    def __init__(self, df: pd.DataFrame, insights: List[Dict[str, Any]]) -> None:
        """Initialize the recommendation engine.

        Args:
            df: The loaded DataFrame.
            insights: The list of generated insights from InsightEngine.
        """
        self.df = df
        self.insights = insights
        self.column_types = detect_column_types(df)
        try:
            self._model = get_gemini_model()
        except Exception:
            self._model = None

    def generate_recommendations(self) -> List[Dict[str, Any]]:
        """Generate 5-8 actionable recommendations based on insights and data.

        Returns:
            List of recommendation dicts.
        """
        recs: List[Dict[str, Any]] = []

        # Statistical/Heuristics fallbacks (always reliable)
        recs.extend(self._heuristic_recs())

        # Gemini Q&A recommendations
        if self._model is not None:
            try:
                ai_recs = self._ai_recs()
                recs.extend(ai_recs)
            except Exception:
                pass

        # De-duplicate recommendations by title
        seen_titles = set()
        unique_recs = []
        for r in recs:
            key = r["title"].lower().strip()
            if key not in seen_titles:
                seen_titles.add(key)
                unique_recs.append(r)

        return unique_recs[:8]

    def _heuristic_recs(self) -> List[Dict[str, Any]]:
        """Compute structural recommendations based on metadata and data shape."""
        recs = []

        # Missing values recommendation
        missing_count = self.df.isnull().sum().sum()
        total_cells = self.df.size
        missing_pct = (missing_count / total_cells * 100) if total_cells > 0 else 0
        if missing_pct > 2:
            recs.append({
                "title": "Establish Data Ingestion Validation Checks",
                "description": "Create strict automated schema checks at the ingestion layer to address data sparseness.",
                "priority": "high" if missing_pct > 10 else "medium",
                "category": "immediate" if missing_pct > 10 else "short_term",
                "evidence": f"Dataset has {missing_count:,} missing values representing {missing_pct:.1f}% of total data cells.",
                "expected_impact": "Will improve analysis fidelity and prevent runtime errors during downstream modeling.",
                "icon": "🛡️",
            })

        # Outliers recommendation
        num_cols = self.column_types.get("numeric", [])
        for col in num_cols[:2]:
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            outliers = ((self.df[col] < q1 - 1.5 * iqr) | (self.df[col] > q3 + 1.5 * iqr)).sum()
            outlier_pct = outliers / len(self.df) * 100 if len(self.df) > 0 else 0
            if outlier_pct > 3:
                recs.append({
                    "title": f"Review Extremes and Outliers in '{col}'",
                    "description": "Perform a detailed review of anomalous rows or apply statistical clipping to isolate noise.",
                    "priority": "medium",
                    "category": "short_term",
                    "evidence": f"Outliers represent {outlier_pct:.1f}% ({outliers:,} rows) of the '{col}' column.",
                    "expected_impact": "Reduces regression error and keeps average metrics from being skewed by extremes.",
                    "icon": "📈",
                })
                break

        # Class imbalance recommendation
        cat_cols = self.column_types.get("categorical", [])
        for col in cat_cols[:2]:
            vc = self.df[col].value_counts()
            if len(vc) > 1:
                dominant_pct = vc.iloc[0] / len(self.df) * 100
                if dominant_pct > 75:
                    recs.append({
                        "title": f"Mitigate Distribution Bias on '{col}'",
                        "description": "Introduce stratified groupings or alternative sampling weights when modeling this segment.",
                        "priority": "low",
                        "category": "long_term",
                        "evidence": f"Category '{vc.index[0]}' dominates '{col}' with {dominant_pct:.1f}% of all observations.",
                        "expected_impact": "Prevents predictive models from overfitting to the dominant class.",
                        "icon": "⚖️",
                    })
                    break

        return recs

    def _ai_recs(self) -> List[Dict[str, Any]]:
        """Generate AI recommendations based on insights and schema."""
        summary = get_column_summary(self.df)
        insights_str = "\n".join([
            f"- {ins['title']}: {ins['observation']} ({ins['evidence']})"
            for ins in self.insights[:5]
        ])

        prompt = (
            "You are a Senior Strategic Business Analyst. Review this dataset summary and its top findings, "
            "then generate 3 to 4 highly specific, actionable, and data-backed business recommendations.\n"
            "Each recommendation MUST include actual evidence referencing columns and findings from the dataset.\n\n"
            f"Dataset Structure:\n{summary}\n\n"
            f"Top Insights Identified:\n{insights_str}\n\n"
            "Return ONLY a JSON array with objects containing these exact keys:\n"
            "  title, description, priority (high|medium|low), category (immediate|short_term|long_term), evidence, expected_impact, icon\n"
            "Keep the icon value to a single emoji. Do not write markdown, code fences, or intro texts."
        )

        response = self._model.generate_content(prompt)
        text = response.text.strip()
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            valid = []
            required = {"title", "description", "priority", "category", "evidence", "expected_impact", "icon"}
            for item in parsed:
                if isinstance(item, dict) and required.issubset(item.keys()):
                    if item["priority"] not in ("high", "medium", "low"):
                        item["priority"] = "medium"
                    if item["category"] not in ("immediate", "short_term", "long_term"):
                        item["category"] = "short_term"
                    valid.append(item)
            return valid
        return []

    def generate_risks(self) -> List[Dict[str, Any]]:
        """Identify potential data quality or business patterns risks."""
        risks = []
        
        # 1. Row count risk
        if len(self.df) < 100:
            risks.append({
                "title": "Low Sample Size Risk",
                "description": f"The dataset has only {len(self.df):,} rows. Statistical calculations and ML models will have wide confidence intervals and high variance.",
                "severity": "High",
                "mitigation": "Supplement with historical archives or run simpler parametric tests instead of deep learning.",
            })

        # 2. Missing values risk
        missing_pct = self.df.isnull().mean().mean() * 100
        if missing_pct > 5:
            risks.append({
                "title": "Systemic Missingness Bias",
                "description": f"Average dataset cell missingness is {missing_pct:.1f}%. Models may fail on inference when required features are missing.",
                "severity": "Medium",
                "mitigation": "Design an imputation fallback matrix using K-Nearest Neighbors or median values.",
            })

        # 3. Duplicate entries risk
        dup_count = self.df.duplicated().sum()
        if dup_count > 0:
            risks.append({
                "title": "Observation Inflation Risk",
                "description": f"Found {dup_count:,} duplicate rows. This over-represents certain observations and artificially lowers variance estimates.",
                "severity": "Medium",
                "mitigation": "Deduplicate the source data before training any machine learning models.",
            })

        # AI-augmented risk identification
        if self._model is not None and len(risks) < 3:
            try:
                summary = get_column_summary(self.df)
                prompt = (
                    "Analyze this dataset schema and identify 2 major data-driven business or operational risks.\n"
                    f"Dataset details:\n{summary}\n\n"
                    "Return ONLY a JSON array with objects containing these exact keys:\n"
                    "  title, description, severity (High|Medium|Low), mitigation\n"
                    "Do not write markdown, code blocks, or explanations."
                )
                response = self._model.generate_content(prompt)
                text = response.text.strip()
                match = re.search(r"\[.*\]", text, re.DOTALL)
                if match:
                    parsed = json.loads(match.group())
                    for item in parsed:
                        if isinstance(item, dict) and {"title", "description", "severity", "mitigation"}.issubset(item.keys()):
                            risks.append(item)
            except Exception:
                pass

        return risks

    def generate_opportunities(self) -> List[Dict[str, Any]]:
        """Identify potential high-value segments or growth paths in the data."""
        opps = []

        # Find strong correlations as opportunities
        num_cols = self.column_types.get("numeric", [])
        if len(num_cols) >= 2:
            corr_matrix = self.df[num_cols].corr()
            strong_pairs = []
            for i in range(len(num_cols)):
                for j in range(i+1, len(num_cols)):
                    val = corr_matrix.iloc[i, j]
                    if abs(val) > 0.65:
                        strong_pairs.append((num_cols[i], num_cols[j], val))
            
            if strong_pairs:
                col1, col2, val = strong_pairs[0]
                direction = "positive" if val > 0 else "inverse"
                opps.append({
                    "title": f"Leverage {col1} & {col2} Relationship",
                    "description": f"There is a strong {direction} correlation (r = {val:.2f}) between these fields.",
                    "potential_impact": f"Optimizing {col1} parameters is highly likely to drive changes in {col2} output.",
                })

        # AI opportunity discovery
        if self._model is not None:
            try:
                summary = get_column_summary(self.df)
                prompt = (
                    "Find 2 strategic business opportunities by looking at this dataset schema and metadata.\n"
                    f"Dataset details:\n{summary}\n\n"
                    "Return ONLY a JSON array of objects containing these exact keys:\n"
                    "  title, description, potential_impact\n"
                    "Do not write markdown, code blocks, or explanations."
                )
                response = self._model.generate_content(prompt)
                text = response.text.strip()
                match = re.search(r"\[.*\]", text, re.DOTALL)
                if match:
                    parsed = json.loads(match.group())
                    for item in parsed:
                        if isinstance(item, dict) and {"title", "description", "potential_impact"}.issubset(item.keys()):
                            opps.append(item)
            except Exception:
                pass

        if not opps:
            opps.append({
                "title": "Perform Cohort Segmentation",
                "description": "Group records by categorical identifiers to discover hidden pockets of high performance.",
                "potential_impact": "Enables targeted strategies instead of one-size-fits-all operations.",
            })

        return opps


def render_recommendations_page(rec_engine: RecommendationEngine) -> None:
    """Streamlit render logic for the recommendations page."""
    st.markdown(_RECOMMENDATION_CSS, unsafe_allow_html=True)
    st.markdown('<div class="animated-fade-in">', unsafe_allow_html=True)
    st.title("💡 Smart Recommendation Engine")
    st.caption("Data-backed business solutions, operational risk assessments, and growth opportunities.")

    # Generate recommendations, risks, opportunities
    rec_key = f"recs_{id(rec_engine.df)}"
    risk_key = f"risks_{id(rec_engine.df)}"
    opp_key = f"opps_{id(rec_engine.df)}"

    if rec_key not in st.session_state:
        with st.spinner("Generating recommendations..."):
            st.session_state[rec_key] = rec_engine.generate_recommendations()
            st.session_state[risk_key] = rec_engine.generate_risks()
            st.session_state[opp_key] = rec_engine.generate_opportunities()

    recs = st.session_state[rec_key]
    risks = st.session_state[risk_key]
    opps = st.session_state[opp_key]

    tab1, tab2 = st.tabs(["🎯 Actionable Recommendations", "⚠️ Risks & Opportunities"])

    with tab1:
        st.subheader("Actionable Recommendations")
        if not recs:
            st.info("No major recommendations generated.")
        else:
            # Filter bar
            category_filter = st.selectbox(
                "Filter by Timeframe:",
                ["All timeframes", "Immediate Action", "Short-term Goals", "Long-term Planning"],
            )

            for item in recs:
                # Map timeframe
                cat_map = {
                    "immediate": "Immediate Action",
                    "short_term": "Short-term Goals",
                    "long_term": "Long-term Planning",
                }
                item_cat = cat_map.get(item["category"], "Short-term Goals")
                
                if category_filter != "All timeframes" and category_filter != item_cat:
                    continue

                priority = item["priority"].lower()
                priority_class = f"rec-{priority}"
                priority_badge = f'<span class="badge badge-{"danger" if priority=="high" else ("warning" if priority=="medium" else "info")}">{priority} priority</span>'
                timeframe_badge = f'<span class="badge badge-info">{item_cat}</span>'

                st.markdown(
                    f"""
                    <div class="rec-card {priority_class}">
                        <div class="rec-title">
                            <span style="font-size:20px; margin-right:8px;">{item.get('icon', '💡')}</span>
                            {item['title']}
                        </div>
                        <div class="rec-meta">
                            {priority_badge}
                            {timeframe_badge}
                        </div>
                        <div class="rec-desc">{item['description']}</div>
                        <div class="rec-block">
                            <strong>📊 Evidential Data:</strong> {item['evidence']}
                        </div>
                        <div class="rec-block" style="border-left-color: #00b894;">
                            <strong>⚡ Expected Business Impact:</strong> {item['expected_impact']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab2:
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.subheader("Data & System Risks")
            if not risks:
                st.success("No critical risks identified in the dataset!")
            else:
                for r in risks:
                    severity = r.get("severity", "Medium")
                    badge_style = "color:#ff4c4c;" if severity.lower() == "high" else ("color:#fdcb6e;" if severity.lower() == "medium" else "color:#0984e3;")
                    st.markdown(
                        f"""
                        <div class="risk-card">
                            <div class="risk-title">⚠️ {r['title']} <span style="font-size:11px; float:right; {badge_style}">[{severity}]</span></div>
                            <div class="risk-desc">{r['description']}</div>
                            <div style="font-size:12px; margin-top:8px; color:#ffb3b3;"><strong>Mitigation:</strong> {r.get('mitigation', 'Check values.')}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with col_right:
            st.subheader("Identified Opportunities")
            if not opps:
                st.info("No strategic opportunities found.")
            else:
                for o in opps:
                    st.markdown(
                        f"""
                        <div class="opp-card">
                            <div class="opp-title">✨ {o['title']}</div>
                            <div class="opp-desc">{o['description']}</div>
                            <div style="font-size:12px; margin-top:8px; color:#a3e9d4;"><strong>Expected Return:</strong> {o.get('potential_impact', 'Growth.')}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown("</div>", unsafe_allow_html=True)
