"""
InsightForge AI - Main Streamlit Orchestrator
===============================================
This is the primary entry point for the Streamlit web application.
It loads assets, manages session state, handles the sidebar panel,
orchestrates file uploads and database connections, and routes pages
to their respective analytics and visualization engines.

Creator: Joshua Amuthanilavan
"""

import os
import sys
import traceback
import streamlit as st
import pandas as pd

# Add current directory to PATH to prevent import errors in sub-directories
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.config import APP_NAME, CREATOR, VERSION, get_gemini_model, THEME_COLORS
from utils.security import validate_uploaded_file
from utils.data_loader import load_file
from utils.data_cleaner import get_data_quality_report
from utils.schema_detector import identify_dataset_type
from utils.database_connector import create_engine_from_params, get_tables, load_table

# Import components
from components.dataset_analyzer import (
    render_dataset_overview,
    render_dataset_identification,
    render_column_profiles,
    render_business_understanding,
    render_ai_greeting,
    render_data_quality_details
)
from components.dashboard import render_dashboard
from components.chat_interface import render_chat_interface
from components.insight_engine import InsightEngine, render_insights_page
from components.recommendation_engine import RecommendationEngine, render_recommendations_page
from components.ml_engine import render_ml_page
from components.report_generator import render_report_page
from components.export_engine import render_export_page
from components.sql_engine import SQLEngine, render_sql_explorer
from components.visualization_engine import VisualizationEngine
import components.visualization_engine as viz_engine_module
import components.insight_engine as insight_engine_module


# ======================================================================
# Streamlit Config & Page Setup
# ======================================================================
st.set_page_config(
    page_title=f"{APP_NAME} — Autonomous Data Analyst",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS Stylesheet
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)

load_css()


# ======================================================================
# State Initialization
# ======================================================================
if "df" not in st.session_state:
    st.session_state.df = None
if "file_metadata" not in st.session_state:
    st.session_state.file_metadata = None
if "dataset_type" not in st.session_state:
    st.session_state.dataset_type = None
if "quality_report" not in st.session_state:
    st.session_state.quality_report = None
if "sql_engine" not in st.session_state:
    st.session_state.sql_engine = None
if "viz_engine" not in st.session_state:
    st.session_state.viz_engine = None
if "insight_engine" not in st.session_state:
    st.session_state.insight_engine = None
if "rec_engine" not in st.session_state:
    st.session_state.rec_engine = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "sql_history" not in st.session_state:
    st.session_state.sql_history = []
if "current_page" not in st.session_state:
    st.session_state.current_page = "📊 Dataset Overview"


# ======================================================================
# Sidebar Controls & Branding
# ======================================================================
with st.sidebar:
    st.markdown(f"# 🔮 {APP_NAME}")
    st.markdown(f"**Autonomous Data Analyst • v{VERSION}**")
    st.markdown("---")

    # Data Source Selection
    source_type = st.radio(
        "🔀 Select Data Source:",
        ["📁 Upload Dataset File", "🗄️ Connect Live Database"]
    )

    df_loaded = None
    meta_data = {}

    if source_type == "📁 Upload Dataset File":
        uploaded_file = st.file_uploader(
            "Upload CSV, Excel, SQLite or SQL dumps:",
            type=["csv", "xlsx", "xls", "sqlite", "db", "sql"],
            help="Maximum file size is 500MB."
        )
        if uploaded_file:
            # Validate security
            is_valid, msg = validate_uploaded_file(uploaded_file)
            if not is_valid:
                st.error(f"❌ Validation Error: {msg}")
            else:
                try:
                    with st.spinner("Parsing file structure..."):
                        df_loaded, meta_data = load_file(uploaded_file)
                        st.success("✅ File parsed successfully!")
                except Exception as e:
                    st.error(f"❌ Parsing failed: {str(e)}")
                    st.exception(e)
    else:
        # Live DB forms
        db_engine = st.selectbox("Database Engine:", ["MySQL", "PostgreSQL", "SQLite"])
        
        if db_engine == "SQLite":
            db_path = st.text_input("SQLite File Path (or `:memory:`):", value=":memory:")
            connect_btn = st.button("🔌 Connect Database", use_container_width=True)
            if connect_btn:
                try:
                    engine = create_engine_from_params(db_type="sqlite", database=db_path)
                    st.session_state["db_engine"] = engine
                    st.success("✅ Connected to SQLite!")
                except Exception as e:
                    st.error(f"❌ Connection failed: {e}")
        else:
            host = st.text_input("Host Address:", value="localhost")
            port_val = 3306 if db_engine == "MySQL" else 5432
            port = st.number_input("Port:", value=port_val, step=1)
            user = st.text_input("Username:")
            password = st.text_input("Password:", type="password")
            database = st.text_input("Database Name:")
            connect_btn = st.button("🔌 Connect Database", use_container_width=True)
            if connect_btn:
                try:
                    with st.spinner("Connecting..."):
                        engine = create_engine_from_params(
                            db_type=db_engine.lower(),
                            host=host,
                            port=int(port),
                            user=user,
                            password=password,
                            database=database
                        )
                        st.session_state["db_engine"] = engine
                        st.success(f"✅ Connected to {db_engine}!")
                except Exception as e:
                    st.error(f"❌ Connection failed: {e}")

        # Choose table if connected
        if "db_engine" in st.session_state:
            try:
                tables = get_tables(st.session_state["db_engine"])
                if tables:
                    selected_table = st.selectbox("📋 Select Table to Analyze:", tables)
                    load_btn = st.button("📥 Fetch Table Data", use_container_width=True)
                    if load_btn:
                        with st.spinner(f"Loading table '{selected_table}'..."):
                            df_loaded = load_table(st.session_state["db_engine"], selected_table)
                            meta_data = {
                                "file_name": selected_table,
                                "file_size_kb": len(df_loaded) * len(df_loaded.columns) * 0.1,  # estimate
                                "format": "database_table",
                                "encoding": "utf-8"
                            }
                            st.success(f"✅ Loaded table: {selected_table}!")
                else:
                    st.warning("⚠️ No tables found in database.")
            except Exception as e:
                st.error(f"Could not load schemas: {e}")

    # Process loaded data into Session State
    if df_loaded is not None:
        st.session_state.df = df_loaded
        st.session_state.file_metadata = meta_data
        
        # Instantiate engines and reports
        with st.spinner("Initializing autonomous analysis engines..."):
            try:
                model = get_gemini_model()
            except Exception:
                model = None

            # 1. Dataset identification
            try:
                st.session_state.dataset_type = identify_dataset_type(df_loaded, model)
            except Exception:
                st.session_state.dataset_type = {"dataset_type": "Custom Dataset", "confidence": 0.5, "reasoning": "Generic dataframe"}

            # 2. Quality report
            try:
                st.session_state.quality_report = get_data_quality_report(df_loaded)
            except Exception:
                st.session_state.quality_report = {}

            # 3. Engines
            st.session_state.sql_engine = SQLEngine(df_loaded)
            st.session_state.viz_engine = VisualizationEngine(df_loaded)
            st.session_state.insight_engine = InsightEngine(df_loaded)
            
            # Insights are pre-computed for recommendation engine
            insights = st.session_state.insight_engine.generate_insights()
            st.session_state.rec_engine = RecommendationEngine(df_loaded, insights)

            # Clear chat history for new data
            st.session_state.chat_history = []
            st.session_state.sql_history = []

    st.markdown("---")

    # Main Navigation
    st.markdown("### 🧭 Main Navigation")
    if st.session_state.df is not None:
        pages = [
            "📊 Dataset Overview",
            "📈 Executive Dashboard",
            "💬 Conversational AI",
            "🔍 Automated Insights",
            "💡 Smart Recommendations",
            "🤖 Predictive Analytics",
            "📄 Report Generator",
            "📤 Export Center",
            "🔧 SQL Explorer"
        ]
        if st.session_state.current_page not in pages:
            st.session_state.current_page = "📊 Dataset Overview"
    else:
        pages = [
            "🔮 Welcome Landing",
            "💬 Conversational AI"
        ]
        if st.session_state.current_page not in pages:
            st.session_state.current_page = "🔮 Welcome Landing"

    st.session_state.current_page = st.radio(
        "Go to page:",
        pages,
        index=pages.index(st.session_state.current_page),
        label_visibility="collapsed"
    )
    
    if st.session_state.df is not None:
        # Action button to clear current dataset
        if st.button("🔄 Reset / Clear Dataset", type="secondary", use_container_width=True):
            st.session_state.df = None
            st.session_state.file_metadata = None
            st.session_state.dataset_type = None
            st.session_state.quality_report = None
            st.session_state.sql_engine = None
            st.session_state.viz_engine = None
            st.session_state.insight_engine = None
            st.session_state.rec_engine = None
            st.session_state.chat_history = []
            st.session_state.sql_history = []
            if "db_engine" in st.session_state:
                del st.session_state["db_engine"]
            st.rerun()

    # Sidebar footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="text-align: center; font-size: 11px; color: #a0a0b8; padding: 10px; border-radius: 8px; background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05);">
            Created by <strong>{CREATOR}</strong><br>
            Powered by Google Gemini & Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )


# ======================================================================
# Main Workspace Routing
# ======================================================================
if st.session_state.df is None:
    page = st.session_state.current_page
    if page == "🔮 Welcome Landing":
        # ── Landing Page (No dataset active) ──
        st.markdown('<div class="animated-fade-in">', unsafe_allow_html=True)
        st.title(f"🔮 Welcome to {APP_NAME}")
        st.markdown(f"### **Autonomous AI Data Analyst Platform** • Creator: **{CREATOR}**")
        st.markdown("---")

        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.markdown(
                """
                InsightForge AI operates like an elite **Senior Data Analyst** embedded in your browser.
                Simply upload a file or connect your database using the panel on the left, and let the AI automatically:
                
                * **Ingest & Clean:** Auto-profiles missing values, duplicates, types, and fixes outliers.
                * **Identify Domain:** Understands whether you uploaded retail, employee, healthcare, or financial files.
                * **Convert Q&A to SQL:** Talk in plain English; the AI writes, validates, and runs SQLite queries against your data.
                * **Auto-Visualize:** Renders beautiful, interactive Plotly charts matching your parameters.
                * **Auto-ML Predictions:** Detects target columns to build regressions, classifications, clusters, or ARIMA forecasts.
                * **Generate Executive Reports:** Produces publication-ready PDFs, Word docs, and Excel sheets.
                """
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("💡 **Getting Started:** Click on the sidebar to choose 'Upload Dataset File' or 'Connect Live Database' and feed your records into the engine.")

        with col2:
            st.markdown(
                f"""
                <div class="glass-card kpi-card" style="margin-top: 10px;">
                    <div class="kpi-icon">📁</div>
                    <div class="kpi-label">Supported Formats</div>
                    <div class="kpi-value" style="font-size: 20px; font-weight:600; background:none; -webkit-text-fill-color:initial; color:#fff;">
                        CSV, XLSX, XLS, SQLite, DB, SQL
                    </div>
                </div>
                <div class="glass-card kpi-card blue">
                    <div class="kpi-icon">🗄️</div>
                    <div class="kpi-label">Live Databases</div>
                    <div class="kpi-value" style="font-size: 20px; font-weight:600; background:none; -webkit-text-fill-color:initial; color:#fff;">
                        MySQL, PostgreSQL, SQLite
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)
    elif page == "💬 Conversational AI":
        render_chat_interface(
            df=None,
            sql_engine=None,
            viz_engine_module=viz_engine_module,
            insight_engine_module=insight_engine_module
        )

else:
    # ── Active Analytics Pages Routing ──
    df = st.session_state.df
    meta = st.session_state.file_metadata
    ds_type = st.session_state.dataset_type
    quality = st.session_state.quality_report
    sql_eng = st.session_state.sql_engine
    viz_eng = st.session_state.viz_engine
    ins_eng = st.session_state.insight_engine
    rec_eng = st.session_state.rec_engine

    try:
        model = get_gemini_model()
    except Exception:
        model = None

    page = st.session_state.current_page

    try:
        if page == "📊 Dataset Overview":
            st.markdown('<div class="animated-fade-in">', unsafe_allow_html=True)
            st.title("📊 Dataset Overview & Profiling")
            st.caption(f"File: {meta.get('file_name', 'Data')} • Format: {meta.get('format', 'CSV')} • Size: {meta.get('file_size_kb', 0):.1f} KB")

            c_left, c_right = st.columns([3, 2])
            with c_left:
                render_dataset_overview(df)
            with c_right:
                render_dataset_identification(df, model)

            render_column_profiles(df)
            render_business_understanding(df, model)
            render_ai_greeting(df, ds_type, model)
            render_data_quality_details(df)
            st.markdown('</div>', unsafe_allow_html=True)

        elif page == "📈 Executive Dashboard":
            render_dashboard(df, viz_eng)

        elif page == "💬 Conversational AI":
            render_chat_interface(df, sql_eng, viz_engine_module, insight_engine_module)

        elif page == "🔍 Automated Insights":
            render_insights_page(ins_eng)

        elif page == "💡 Smart Recommendations":
            render_recommendations_page(rec_eng)

        elif page == "🤖 Predictive Analytics":
            render_ml_page(df)

        elif page == "📄 Report Generator":
            # Retrieve insights and recs
            insights = ins_eng.generate_insights()
            recs = rec_eng.generate_recommendations()
            render_report_page(df, ds_type.get("dataset_type", "Data"), quality, insights, recs, viz_eng)

        elif page == "📤 Export Center":
            insights = ins_eng.generate_insights()
            render_export_page(df, viz_eng, insights)

        elif page == "🔧 SQL Explorer":
            render_sql_explorer(sql_eng)

    except Exception as page_error:
        st.error("⛔ An error occurred while rendering the page.")
        st.exception(page_error)
        st.code(traceback.format_exc(), language="python")
