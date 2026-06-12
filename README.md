# InsightForge AI — Autonomous Data Analyst Platform

InsightForge AI is a production-ready, fully autonomous business intelligence and data science web application built with Streamlit and Python. It acts as a real Senior Data Analyst that ingests, cleans, explores, visualizes, models, and reports on any user-provided dataset with **zero hardcoded assumptions**.

**Creator:** Joshua Amuthanilavan

---

## 🌟 Key Features

1. **Multi-Source Data Ingestion:** Load CSVs, Excel files (`.xlsx`, `.xls`), SQLite databases (`.db`, `.sqlite`), or run live MySQL & PostgreSQL connection streams.
2. **AI-Driven Dataset Profiling:** Automatically detects data shape, null value density, data types, duplicates, and assigns a weighted data-health score.
3. **Domain Classification:** Utilizes Google Gemini to identify the dataset's business sector (e.g., Banking, Healthcare, Employee Workforce, Manufacturing) with confidence ratings and logical justifications.
4. **Natural Language to SQL:** Translates plain English user questions into optimized SELECT queries, runs them against an in-memory SQLite bridge, and displays results as formatted tables.
5. **Interactive Visualization Engine:** Auto-selects appropriate chart configurations (Line, Bar, Pie, Scatter, Heatmap, Box plot) based on input schemas.
6. **Smart Insights & Recommendations:** Generates statistically backed findings, triggers outlier/anomaly warnings, and offers actionable strategies labeled by business impact.
7. **Auto-ML Engine:** Identifies task feasibility and constructs Random Forests, LightGBM, XGBoost, and CatBoost models for classification, regression, clustering, and forecasting with input forecasting UI.
8. **Export & Report Center:** Compiles everything into downloadable PDF, Word (`.docx`), and multi-tab Excel documents.

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone <repository_url>
cd "chat detecter"
```

### 2. Install Dependencies
Make sure you have Python 3.8+ installed. Run the command to install packages:
```bash
pip install -r requirements.txt
```
*(Note: Large machine learning packages like XGBoost, LightGBM, CatBoost, and statsmodels may take a few minutes to fetch and configure).*

### 3. Setup Environment Variables
Create a `.env` file in the root directory (this is already set up for you locally):
```env
GOOGLE_API_KEY=AIzaSyBrx3XdbNvPVc9R6zq4OlU-p1nQ7UjEYco
```

---

## 🚀 Running the Application

Launch the Streamlit web app with:
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📁 Project Architecture

```
D:\chat detecter\
├── app.py                          # Main Streamlit entrance & view router
├── .env                            # API keys & configuration values (gitignored)
├── .gitignore                      # Excluded cache and environment paths
├── requirements.txt                # Full project library list
├── README.md                       # Documentation & guide
│
├── components/
│   ├── __init__.py
│   ├── chat_interface.py           # Conversational AI panel (Gemini routing)
│   ├── dataset_analyzer.py         # Table summary cards & profiling tables
│   ├── sql_engine.py               # SQL generators & manual SQL query run console
│   ├── visualization_engine.py     # Plotly figure builders & default styling
│   ├── dashboard.py                # executive KPI grids & gauge charts
│   ├── insight_engine.py           # Statistical skewness, correlation, anomaly detection
│   ├── recommendation_engine.py    # Priority-based strategic solutions (AI/heuristics)
│   ├── report_generator.py         # ReportLab, python-docx, openpyxl pdf/doc builders
│   ├── ml_engine.py                # Preprocessors, ML trainers & prediction forms
│   └── export_engine.py            # Streamlit download buttons & file builders
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py              # Sniffers, sheet selectors, chunk size managers
│   ├── data_cleaner.py             # IQR outliers, duplicate removers, imputations
│   ├── schema_detector.py          # Column category detectors & prompt templates
│   ├── database_connector.py       # SQL Alchemy pools & schema inspectors
│   ├── security.py                 # Keyword blocklists, file magic validation
│   └── config.py                   # Central constants & color palettes
│
└── assets/
    └── style.css                   # Custom Inter fonts & glassmorphism components stylesheet
```

---

## 🛡️ Security & Performance

* **Anti-SQL Injection:** Formulated blocklists prevent destructive operations (`DROP`, `DELETE`, `ALTER`, etc.) inside natural language or manually executed queries.
* **Malicious File Sniffing:** Magic bytes checking prevents file-spoofing uploads.
* **Streamlit Caching:** Leverages `@st.cache_data` for heavy data load and cleaning phases to maintain fluid navigation.
