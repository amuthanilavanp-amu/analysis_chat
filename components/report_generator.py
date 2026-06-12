"""
InsightForge AI - Report Generator
====================================
Professional report generation in PDF, DOCX, and Excel formats.
Dynamically generates reports from dataset analysis results.

Author: Joshua Amuthanilavan
"""

import io
import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    from utils.config import APP_NAME, CREATOR, VERSION
except ImportError:
    APP_NAME = "InsightForge AI"
    CREATOR = "Joshua Amuthanilavan"
    VERSION = "1.0.0"

# Optional imports with graceful fallback
try:
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch, mm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False


class ReportGenerator:
    """Professional report generation engine for InsightForge AI."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_type: str = "Unknown",
        quality_report: Optional[Dict[str, Any]] = None,
        insights: Optional[List[Dict[str, Any]]] = None,
        recommendations: Optional[List[Dict[str, Any]]] = None,
        charts: Optional[List[Any]] = None,
    ) -> None:
        """
        Initialize the report generator.

        Args:
            df: The dataset DataFrame.
            dataset_type: Detected dataset type name.
            quality_report: Data quality report dictionary.
            insights: List of insight dictionaries.
            recommendations: List of recommendation dictionaries.
            charts: List of Plotly figure objects.
        """
        self.df = df
        self.dataset_type = dataset_type
        self.quality_report = quality_report or {}
        self.insights = insights or []
        self.recommendations = recommendations or []
        self.charts = charts or []
        self.generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _get_stats_summary(self) -> pd.DataFrame:
        """Generate a statistical summary of numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.empty:
            return pd.DataFrame()
        return numeric_df.describe().round(2).reset_index()

    def _get_dataset_overview(self) -> Dict[str, Any]:
        """Generate dataset overview metadata."""
        return {
            "Total Rows": f"{len(self.df):,}",
            "Total Columns": str(len(self.df.columns)),
            "Numeric Columns": str(len(self.df.select_dtypes(include=[np.number]).columns)),
            "Categorical Columns": str(len(self.df.select_dtypes(include=["object", "category"]).columns)),
            "Missing Values": f"{self.df.isnull().sum().sum():,}",
            "Duplicate Rows": f"{self.df.duplicated().sum():,}",
            "Memory Usage": f"{self.df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
            "Dataset Type": self.dataset_type,
        }

    def generate_pdf_report(self) -> Optional[bytes]:
        """
        Generate a professional PDF report using ReportLab.

        Returns:
            PDF bytes or None if ReportLab is not available.
        """
        if not REPORTLAB_AVAILABLE:
            return None

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=50,
            leftMargin=50,
            topMargin=60,
            bottomMargin=60,
        )

        styles = getSampleStyleSheet()
        story = []

        # Custom styles
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Title"],
            fontSize=28,
            spaceAfter=6,
            textColor=rl_colors.HexColor("#6366f1"),
            alignment=TA_CENTER,
        )
        subtitle_style = ParagraphStyle(
            "CustomSubtitle",
            parent=styles["Normal"],
            fontSize=14,
            spaceAfter=20,
            textColor=rl_colors.HexColor("#8b5cf6"),
            alignment=TA_CENTER,
        )
        heading_style = ParagraphStyle(
            "CustomHeading",
            parent=styles["Heading1"],
            fontSize=18,
            spaceBefore=20,
            spaceAfter=10,
            textColor=rl_colors.HexColor("#6366f1"),
        )
        subheading_style = ParagraphStyle(
            "CustomSubheading",
            parent=styles["Heading2"],
            fontSize=14,
            spaceBefore=14,
            spaceAfter=8,
            textColor=rl_colors.HexColor("#8b5cf6"),
        )
        body_style = ParagraphStyle(
            "CustomBody",
            parent=styles["Normal"],
            fontSize=10,
            spaceAfter=8,
            leading=14,
        )

        # ── Cover Page ──
        story.append(Spacer(1, 120))
        story.append(Paragraph("🔮", ParagraphStyle("Icon", fontSize=48, alignment=TA_CENTER)))
        story.append(Spacer(1, 10))
        story.append(Paragraph(APP_NAME, title_style))
        story.append(Paragraph("Autonomous Data Analysis Report", subtitle_style))
        story.append(Spacer(1, 30))
        story.append(Paragraph(f"Dataset Type: {self.dataset_type}", ParagraphStyle(
            "Cover", fontSize=12, alignment=TA_CENTER, textColor=rl_colors.gray,
        )))
        story.append(Spacer(1, 10))
        story.append(Paragraph(f"Generated: {self.generated_at}", ParagraphStyle(
            "CoverDate", fontSize=10, alignment=TA_CENTER, textColor=rl_colors.gray,
        )))
        story.append(Spacer(1, 10))
        story.append(Paragraph(f"Created by {CREATOR}", ParagraphStyle(
            "CoverCreator", fontSize=10, alignment=TA_CENTER, textColor=rl_colors.gray,
        )))
        story.append(PageBreak())

        # ── Executive Summary ──
        story.append(Paragraph("Executive Summary", heading_style))
        overview = self._get_dataset_overview()
        overview_data = [[k, v] for k, v in overview.items()]
        overview_table = Table(overview_data, colWidths=[200, 280])
        overview_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), rl_colors.HexColor("#f0f0ff")),
            ("TEXTCOLOR", (0, 0), (-1, -1), rl_colors.black),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#d0d0e0")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(overview_table)
        story.append(Spacer(1, 20))

        # ── Data Quality ──
        if self.quality_report:
            story.append(Paragraph("Data Quality Analysis", heading_style))
            for key, value in self.quality_report.items():
                if isinstance(value, (str, int, float)):
                    story.append(Paragraph(
                        f"<b>{key}:</b> {value}", body_style
                    ))
                elif isinstance(value, dict):
                    story.append(Paragraph(f"<b>{key}:</b>", body_style))
                    for sub_k, sub_v in list(value.items())[:10]:
                        story.append(Paragraph(
                            f"&nbsp;&nbsp;&nbsp;&nbsp;• {sub_k}: {sub_v}", body_style
                        ))
            story.append(Spacer(1, 20))

        # ── Statistical Analysis ──
        story.append(Paragraph("Statistical Analysis", heading_style))
        stats = self._get_stats_summary()
        if not stats.empty:
            stats_limited = stats.iloc[:, :8]
            table_data = [list(stats_limited.columns)]
            for _, row in stats_limited.iterrows():
                table_data.append([str(v)[:15] for v in row.values])

            col_width = 480 / len(stats_limited.columns)
            stats_table = Table(table_data, colWidths=[col_width] * len(stats_limited.columns))
            stats_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#6366f1")),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#d0d0e0")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#f8f8ff")]),
            ]))
            story.append(stats_table)
        else:
            story.append(Paragraph("No numeric columns available for statistical analysis.", body_style))
        story.append(Spacer(1, 20))

        # ── Key Findings / Insights ──
        if self.insights:
            story.append(PageBreak())
            story.append(Paragraph("Key Findings &amp; Insights", heading_style))
            for i, insight in enumerate(self.insights[:15], 1):
                title = insight.get("title", insight.get("observation", f"Insight {i}"))
                desc = insight.get("description", insight.get("evidence", ""))
                impact = insight.get("impact", insight.get("potential_impact", ""))
                story.append(Paragraph(f"<b>{i}. {title}</b>", subheading_style))
                if desc:
                    story.append(Paragraph(str(desc), body_style))
                if impact:
                    story.append(Paragraph(f"<i>Impact: {impact}</i>", body_style))
                story.append(Spacer(1, 8))

        # ── Recommendations ──
        if self.recommendations:
            story.append(PageBreak())
            story.append(Paragraph("Recommendations", heading_style))
            for i, rec in enumerate(self.recommendations[:10], 1):
                title = rec.get("title", rec.get("recommendation", f"Recommendation {i}"))
                desc = rec.get("description", rec.get("rationale", ""))
                priority = rec.get("priority", "")
                priority_text = f" [{priority}]" if priority else ""
                story.append(Paragraph(
                    f"<b>{i}. {title}{priority_text}</b>", subheading_style
                ))
                if desc:
                    story.append(Paragraph(str(desc), body_style))
                story.append(Spacer(1, 8))

        # ── Footer ──
        story.append(Spacer(1, 40))
        story.append(Paragraph(
            f"Report generated by {APP_NAME} v{VERSION} | Created by {CREATOR}",
            ParagraphStyle("Footer", fontSize=8, alignment=TA_CENTER, textColor=rl_colors.gray),
        ))

        try:
            doc.build(story)
        except Exception as e:
            # Fallback: minimal PDF
            buffer = io.BytesIO()
            doc2 = SimpleDocTemplate(buffer, pagesize=A4)
            doc2.build([
                Paragraph(f"{APP_NAME} Report", styles["Title"]),
                Paragraph(f"Error building full report: {str(e)}", styles["Normal"]),
            ])

        return buffer.getvalue()

    def generate_docx_report(self) -> Optional[bytes]:
        """
        Generate a professional Word document report.

        Returns:
            DOCX bytes or None if python-docx is not available.
        """
        if not DOCX_AVAILABLE:
            return None

        doc = Document()

        # Style setup
        style = doc.styles["Normal"]
        font = style.font
        font.name = "Calibri"
        font.size = Pt(11)

        # ── Cover Page ──
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run("\n\n\n🔮\n\n")
        run.font.size = Pt(48)

        title = doc.add_heading(APP_NAME, level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        subtitle = doc.add_paragraph("Autonomous Data Analysis Report")
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in subtitle.runs:
            run.font.size = Pt(16)
            run.font.color.rgb = RGBColor(99, 102, 241)

        meta = doc.add_paragraph()
        meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
        meta.add_run(f"Dataset Type: {self.dataset_type}\n").font.size = Pt(12)
        meta.add_run(f"Generated: {self.generated_at}\n").font.size = Pt(10)
        meta.add_run(f"Created by {CREATOR}").font.size = Pt(10)

        doc.add_page_break()

        # ── Table of Contents ──
        doc.add_heading("Table of Contents", level=1)
        sections = ["Executive Summary", "Dataset Overview", "Data Quality Analysis",
                     "Statistical Analysis", "Key Findings", "Recommendations"]
        for i, section in enumerate(sections, 1):
            doc.add_paragraph(f"{i}. {section}", style="List Number")
        doc.add_page_break()

        # ── Executive Summary ──
        doc.add_heading("1. Executive Summary", level=1)
        overview = self._get_dataset_overview()
        table = doc.add_table(rows=len(overview), cols=2)
        table.style = "Light Shading Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, (key, value) in enumerate(overview.items()):
            table.rows[i].cells[0].text = str(key)
            table.rows[i].cells[1].text = str(value)
            for cell in table.rows[i].cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(2)

        doc.add_paragraph()

        # ── Data Quality ──
        doc.add_heading("2. Data Quality Analysis", level=1)
        if self.quality_report:
            for key, value in self.quality_report.items():
                if isinstance(value, (str, int, float)):
                    p = doc.add_paragraph()
                    p.add_run(f"{key}: ").bold = True
                    p.add_run(str(value))
                elif isinstance(value, dict):
                    doc.add_heading(str(key), level=3)
                    for sub_k, sub_v in list(value.items())[:10]:
                        doc.add_paragraph(f"{sub_k}: {sub_v}", style="List Bullet")
        else:
            doc.add_paragraph("Data quality report not available.")

        # ── Statistical Analysis ──
        doc.add_heading("3. Statistical Analysis", level=1)
        stats = self._get_stats_summary()
        if not stats.empty:
            stats_limited = stats.iloc[:, :8]
            table = doc.add_table(rows=len(stats_limited) + 1, cols=len(stats_limited.columns))
            table.style = "Medium Shading 1 Accent 1"
            # Header row
            for j, col_name in enumerate(stats_limited.columns):
                table.rows[0].cells[j].text = str(col_name)
                for paragraph in table.rows[0].cells[j].paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True
                        run.font.size = Pt(8)
            # Data rows
            for i, (_, row) in enumerate(stats_limited.iterrows(), 1):
                for j, val in enumerate(row.values):
                    table.rows[i].cells[j].text = str(val)[:15]
                    for paragraph in table.rows[i].cells[j].paragraphs:
                        for run in paragraph.runs:
                            run.font.size = Pt(8)
        else:
            doc.add_paragraph("No numeric columns available for statistical analysis.")

        # ── Key Findings ──
        doc.add_heading("4. Key Findings", level=1)
        if self.insights:
            for i, insight in enumerate(self.insights[:15], 1):
                title_text = insight.get("title", insight.get("observation", f"Insight {i}"))
                desc = insight.get("description", insight.get("evidence", ""))
                impact = insight.get("impact", insight.get("potential_impact", ""))

                doc.add_heading(f"{i}. {title_text}", level=3)
                if desc:
                    doc.add_paragraph(str(desc))
                if impact:
                    p = doc.add_paragraph()
                    p.add_run("Impact: ").bold = True
                    p.add_run(str(impact))
        else:
            doc.add_paragraph("No insights generated yet.")

        # ── Recommendations ──
        doc.add_heading("5. Recommendations", level=1)
        if self.recommendations:
            for i, rec in enumerate(self.recommendations[:10], 1):
                title_text = rec.get("title", rec.get("recommendation", f"Recommendation {i}"))
                desc = rec.get("description", rec.get("rationale", ""))
                priority = rec.get("priority", "")

                heading_text = f"{i}. {title_text}"
                if priority:
                    heading_text += f" [{priority}]"
                doc.add_heading(heading_text, level=3)
                if desc:
                    doc.add_paragraph(str(desc))
        else:
            doc.add_paragraph("No recommendations generated yet.")

        # ── Footer ──
        doc.add_page_break()
        footer = doc.add_paragraph()
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = footer.add_run(f"\n{APP_NAME} v{VERSION}\nCreated by {CREATOR}\n{self.generated_at}")
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(128, 128, 128)

        buffer = io.BytesIO()
        doc.save(buffer)
        return buffer.getvalue()

    def generate_excel_report(self) -> Optional[bytes]:
        """
        Generate an Excel report with multiple sheets.

        Returns:
            Excel bytes or None if openpyxl is not available.
        """
        if not OPENPYXL_AVAILABLE:
            return None

        buffer = io.BytesIO()

        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            # Sheet 1: Executive Summary
            overview = self._get_dataset_overview()
            summary_df = pd.DataFrame(
                list(overview.items()), columns=["Metric", "Value"]
            )
            summary_df.to_excel(writer, sheet_name="Executive Summary", index=False)

            # Style the summary sheet
            ws = writer.sheets["Executive Summary"]
            header_fill = PatternFill(start_color="6366f1", end_color="6366f1", fill_type="solid")
            header_font = Font(color="FFFFFF", bold=True, size=11)
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center")
            for col in ws.columns:
                max_length = max(len(str(cell.value or "")) for cell in col)
                ws.column_dimensions[col[0].column_letter].width = max(max_length + 4, 15)

            # Sheet 2: Raw Data (first 10000 rows)
            data_df = self.df.head(10000)
            data_df.to_excel(writer, sheet_name="Raw Data", index=False)
            ws2 = writer.sheets["Raw Data"]
            for cell in ws2[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center")

            # Sheet 3: Statistical Summary
            stats = self._get_stats_summary()
            if not stats.empty:
                stats.to_excel(writer, sheet_name="Statistical Summary", index=False)
                ws3 = writer.sheets["Statistical Summary"]
                for cell in ws3[1]:
                    cell.fill = header_fill
                    cell.font = header_font

            # Sheet 4: Insights
            if self.insights:
                insights_data = []
                for i, ins in enumerate(self.insights, 1):
                    insights_data.append({
                        "#": i,
                        "Title": ins.get("title", ins.get("observation", "")),
                        "Description": ins.get("description", ins.get("evidence", "")),
                        "Impact": ins.get("impact", ins.get("potential_impact", "")),
                        "Category": ins.get("category", ins.get("type", "")),
                    })
                ins_df = pd.DataFrame(insights_data)
                ins_df.to_excel(writer, sheet_name="Insights", index=False)
                ws4 = writer.sheets["Insights"]
                for cell in ws4[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                for col in ws4.columns:
                    ws4.column_dimensions[col[0].column_letter].width = 30

            # Sheet 5: Recommendations
            if self.recommendations:
                recs_data = []
                for i, rec in enumerate(self.recommendations, 1):
                    recs_data.append({
                        "#": i,
                        "Title": rec.get("title", rec.get("recommendation", "")),
                        "Description": rec.get("description", rec.get("rationale", "")),
                        "Priority": rec.get("priority", ""),
                        "Category": rec.get("category", rec.get("type", "")),
                    })
                rec_df = pd.DataFrame(recs_data)
                rec_df.to_excel(writer, sheet_name="Recommendations", index=False)
                ws5 = writer.sheets["Recommendations"]
                for cell in ws5[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                for col in ws5.columns:
                    ws5.column_dimensions[col[0].column_letter].width = 30

        return buffer.getvalue()


def render_report_page(
    df: pd.DataFrame,
    dataset_type: str = "Unknown",
    quality_report: Optional[Dict[str, Any]] = None,
    insights: Optional[List[Dict[str, Any]]] = None,
    recommendations: Optional[List[Dict[str, Any]]] = None,
    viz_engine: Any = None,
) -> None:
    """
    Render the report generation page in Streamlit.

    Args:
        df: The dataset DataFrame.
        dataset_type: Detected dataset type.
        quality_report: Data quality report.
        insights: List of insights.
        recommendations: List of recommendations.
        viz_engine: Visualization engine instance.
    """
    st.markdown("## 📄 Report Generator")
    st.markdown("*Generate professional reports from your data analysis*")

    # Collect charts from viz_engine if available
    charts = []
    if viz_engine and hasattr(viz_engine, "charts"):
        charts = viz_engine.charts

    generator = ReportGenerator(
        df=df,
        dataset_type=dataset_type,
        quality_report=quality_report or {},
        insights=insights or [],
        recommendations=recommendations or [],
        charts=charts,
    )

    # ── Report Customization ──
    st.markdown("### ⚙️ Report Configuration")
    col1, col2 = st.columns(2)
    with col1:
        include_summary = st.checkbox("📊 Executive Summary", value=True)
        include_quality = st.checkbox("🔍 Data Quality Analysis", value=True)
        include_stats = st.checkbox("📈 Statistical Analysis", value=True)
    with col2:
        include_insights = st.checkbox("💡 Key Insights", value=True)
        include_recs = st.checkbox("🎯 Recommendations", value=True)

    st.markdown("---")

    # ── Report Preview ──
    st.markdown("### 👁️ Report Preview")

    with st.expander("📊 Executive Summary", expanded=True):
        overview = generator._get_dataset_overview()
        cols = st.columns(4)
        for i, (key, value) in enumerate(overview.items()):
            with cols[i % 4]:
                st.metric(label=key, value=value)

    with st.expander("🔍 Data Quality"):
        if quality_report:
            for key, value in quality_report.items():
                if isinstance(value, (str, int, float)):
                    st.markdown(f"**{key}:** {value}")
                elif isinstance(value, dict):
                    st.markdown(f"**{key}:**")
                    for sub_k, sub_v in list(value.items())[:10]:
                        st.markdown(f"  - {sub_k}: {sub_v}")
        else:
            st.info("Data quality report not available.")

    with st.expander("📈 Statistical Summary"):
        stats = generator._get_stats_summary()
        if not stats.empty:
            st.dataframe(stats, use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns for statistical analysis.")

    with st.expander("💡 Key Insights"):
        if insights:
            for i, ins in enumerate(insights[:10], 1):
                title = ins.get("title", ins.get("observation", f"Insight {i}"))
                desc = ins.get("description", ins.get("evidence", ""))
                st.markdown(f"**{i}. {title}**")
                if desc:
                    st.markdown(f"_{desc}_")
        else:
            st.info("No insights available. Generate insights from the Insights page first.")

    with st.expander("🎯 Recommendations"):
        if recommendations:
            for i, rec in enumerate(recommendations[:10], 1):
                title = rec.get("title", rec.get("recommendation", f"Recommendation {i}"))
                priority = rec.get("priority", "")
                st.markdown(f"**{i}. {title}** {f'`{priority}`' if priority else ''}")
        else:
            st.info("No recommendations available. Generate recommendations from the Recommendations page first.")

    # ── Download Buttons ──
    st.markdown("---")
    st.markdown("### 📥 Download Reports")

    col1, col2, col3 = st.columns(3)

    with col1:
        if REPORTLAB_AVAILABLE:
            if st.button("📕 Generate PDF", type="primary", use_container_width=True):
                with st.spinner("Generating PDF report..."):
                    pdf_bytes = generator.generate_pdf_report()
                    if pdf_bytes:
                        st.session_state["pdf_report"] = pdf_bytes
                        st.success("✅ PDF report ready!")

            if "pdf_report" in st.session_state:
                st.download_button(
                    label="⬇️ Download PDF",
                    data=st.session_state["pdf_report"],
                    file_name=f"insightforge_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
        else:
            st.warning("📕 PDF generation requires `reportlab`. Install with: `pip install reportlab`")

    with col2:
        if DOCX_AVAILABLE:
            if st.button("📘 Generate DOCX", type="primary", use_container_width=True):
                with st.spinner("Generating Word report..."):
                    docx_bytes = generator.generate_docx_report()
                    if docx_bytes:
                        st.session_state["docx_report"] = docx_bytes
                        st.success("✅ DOCX report ready!")

            if "docx_report" in st.session_state:
                st.download_button(
                    label="⬇️ Download DOCX",
                    data=st.session_state["docx_report"],
                    file_name=f"insightforge_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
        else:
            st.warning("📘 DOCX generation requires `python-docx`. Install with: `pip install python-docx`")

    with col3:
        if OPENPYXL_AVAILABLE:
            if st.button("📗 Generate Excel", type="primary", use_container_width=True):
                with st.spinner("Generating Excel report..."):
                    xlsx_bytes = generator.generate_excel_report()
                    if xlsx_bytes:
                        st.session_state["excel_report"] = xlsx_bytes
                        st.success("✅ Excel report ready!")

            if "excel_report" in st.session_state:
                st.download_button(
                    label="⬇️ Download Excel",
                    data=st.session_state["excel_report"],
                    file_name=f"insightforge_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
        else:
            st.warning("📗 Excel generation requires `openpyxl`. Install with: `pip install openpyxl`")
