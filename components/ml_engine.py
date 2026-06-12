"""
InsightForge AI - Machine Learning Engine
==========================================
Auto-ML capabilities with dynamic model selection, training, evaluation,
and prediction. Supports regression, classification, clustering, and forecasting.

Author: Joshua Amuthanilavan
"""

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# Optional ML library imports with graceful fallback
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    from utils.config import CHART_COLORS, THEME_COLORS
except ImportError:
    CHART_COLORS = ["#6366f1", "#8b5cf6", "#a78bfa", "#c4b5fd", "#14b8a6",
                     "#f59e0b", "#ef4444", "#3b82f6", "#10b981", "#f97316"]
    THEME_COLORS = {"primary": "#6366f1", "secondary": "#8b5cf6"}


class MLEngine:
    """Machine Learning engine with auto-ML capabilities for any dataset."""

    def __init__(self, df: pd.DataFrame) -> None:
        """
        Initialize the ML Engine.

        Args:
            df: Input DataFrame to analyze and model.
        """
        self.df = df.copy()
        self.numeric_cols: List[str] = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols: List[str] = df.select_dtypes(include=["object", "category"]).columns.tolist()
        self.datetime_cols: List[str] = df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()
        self.bool_cols: List[str] = df.select_dtypes(include=["bool"]).columns.tolist()

        # Detect datetime columns stored as strings
        for col in self.categorical_cols[:]:
            try:
                pd.to_datetime(df[col].dropna().head(50))
                self.datetime_cols.append(col)
                self.categorical_cols.remove(col)
            except (ValueError, TypeError):
                pass

        self.min_rows = 30
        self.is_feasible = len(self.df) >= self.min_rows and (
            len(self.numeric_cols) > 0 or len(self.categorical_cols) > 0
        )

    def detect_ml_task(self) -> Dict[str, Any]:
        """
        Analyze the dataset to recommend the best ML task type.

        Returns:
            Dictionary with feasibility, suggested task, target, reasoning, and alternatives.
        """
        result: Dict[str, Any] = {
            "feasible": False,
            "suggested_task": None,
            "suggested_target": None,
            "reasoning": "",
            "alternative_targets": [],
        }

        if not self.is_feasible:
            reasons = []
            if len(self.df) < self.min_rows:
                reasons.append(f"Dataset has only {len(self.df)} rows (minimum {self.min_rows} required).")
            if len(self.numeric_cols) == 0 and len(self.categorical_cols) == 0:
                reasons.append("No suitable numeric or categorical columns found.")
            result["reasoning"] = " ".join(reasons)
            return result

        result["feasible"] = True

        # Check for forecasting opportunity
        if self.datetime_cols and self.numeric_cols:
            result["suggested_task"] = "forecasting"
            result["suggested_target"] = self.numeric_cols[0]
            result["reasoning"] = (
                f"Datetime column(s) detected ({', '.join(self.datetime_cols[:3])}) along with "
                f"numeric columns. Time-series forecasting is recommended."
            )
            result["alternative_targets"] = self.numeric_cols[1:5]
            return result

        # Score each numeric column as a potential target
        target_scores: List[Tuple[str, str, float]] = []
        for col in self.numeric_cols:
            nunique = self.df[col].nunique()
            ratio = nunique / max(len(self.df), 1)
            if nunique <= 1:
                continue
            if nunique <= 20 and ratio < 0.05:
                target_scores.append((col, "classification", 1.0 - ratio))
            elif nunique > 20:
                target_scores.append((col, "regression", ratio))

        # Also check categoricals for classification
        for col in self.categorical_cols:
            nunique = self.df[col].nunique()
            if 2 <= nunique <= 20:
                target_scores.append((col, "classification", 1.0))

        if target_scores:
            target_scores.sort(key=lambda x: x[2], reverse=True)
            best_col, best_task, _ = target_scores[0]
            result["suggested_task"] = best_task
            result["suggested_target"] = best_col
            result["alternative_targets"] = [
                t[0] for t in target_scores[1:6] if t[0] != best_col
            ]
            result["reasoning"] = (
                f"Column '{best_col}' is recommended as target for {best_task}. "
                f"It has {self.df[best_col].nunique()} unique values across {len(self.df)} rows."
            )
        else:
            result["suggested_task"] = "clustering"
            result["suggested_target"] = None
            result["reasoning"] = (
                "No clear target column identified. Unsupervised clustering is recommended "
                "to discover natural groupings in the data."
            )

        return result

    def prepare_data(
        self, target_col: Optional[str], task_type: str
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Optional[np.ndarray], List[str], Dict[str, Any]]:
        """
        Prepare data for ML training.

        Args:
            target_col: Target column name (None for clustering).
            task_type: One of 'regression', 'classification', 'clustering', 'forecasting'.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, feature_names, preprocessor_info).
        """
        df_work = self.df.copy()
        preprocessor_info: Dict[str, Any] = {
            "label_encoders": {},
            "scaler": None,
            "feature_names": [],
            "target_encoder": None,
        }

        # Extract date features
        for col in self.datetime_cols:
            try:
                dt_series = pd.to_datetime(df_work[col], errors="coerce")
                df_work[f"{col}_year"] = dt_series.dt.year
                df_work[f"{col}_month"] = dt_series.dt.month
                df_work[f"{col}_day"] = dt_series.dt.day
                df_work[f"{col}_dayofweek"] = dt_series.dt.dayofweek
                df_work.drop(columns=[col], inplace=True)
            except Exception:
                df_work.drop(columns=[col], inplace=True, errors="ignore")

        # Separate target
        y = None
        if target_col and target_col in df_work.columns:
            y = df_work[target_col].copy()
            df_work.drop(columns=[target_col], inplace=True)

            # Encode target for classification
            if task_type == "classification" and y.dtype == object:
                le = LabelEncoder()
                y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)
                preprocessor_info["target_encoder"] = le

        # Encode categorical features
        cat_cols_in_work = df_work.select_dtypes(include=["object", "category"]).columns.tolist()
        for col in cat_cols_in_work:
            if df_work[col].nunique() > 50:
                df_work.drop(columns=[col], inplace=True)
            else:
                le = LabelEncoder()
                df_work[col] = le.fit_transform(df_work[col].astype(str))
                preprocessor_info["label_encoders"][col] = le

        # Drop remaining non-numeric columns
        df_work = df_work.select_dtypes(include=[np.number])

        # Impute missing values
        if df_work.isnull().any().any():
            imputer = SimpleImputer(strategy="median")
            df_work = pd.DataFrame(
                imputer.fit_transform(df_work),
                columns=df_work.columns,
                index=df_work.index,
            )

        if y is not None and hasattr(y, "isnull") and y.isnull().any():
            if y.dtype in [np.float64, np.float32, np.int64, np.int32]:
                y = y.fillna(y.median())
            else:
                y = y.fillna(y.mode().iloc[0] if len(y.mode()) > 0 else 0)

        feature_names = df_work.columns.tolist()
        preprocessor_info["feature_names"] = feature_names

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_work)
        preprocessor_info["scaler"] = scaler

        if task_type == "clustering":
            return X_scaled, None, None, None, feature_names, preprocessor_info

        if y is None:
            raise ValueError("Target column is required for supervised learning tasks.")

        y_arr = y.values if hasattr(y, "values") else np.array(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_arr, test_size=0.2, random_state=42
        )

        return X_train, X_test, y_train, y_test, feature_names, preprocessor_info

    def train_models(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray],
        task_type: str,
        X_full: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Train multiple models based on the task type.

        Args:
            X_train: Training features.
            y_train: Training labels (None for clustering).
            task_type: ML task type.
            X_full: Full feature set for clustering.

        Returns:
            List of dicts with model name, model object, and training time.
        """
        trained: List[Dict[str, Any]] = []

        if task_type == "regression":
            models_to_train = [
                ("Linear Regression", LinearRegression()),
                ("Random Forest Regressor", RandomForestRegressor(
                    n_estimators=100, random_state=42, n_jobs=-1, max_depth=10
                )),
            ]
            if XGBOOST_AVAILABLE:
                models_to_train.append(("XGBoost Regressor", XGBRegressor(
                    n_estimators=100, random_state=42, verbosity=0, max_depth=6
                )))
            if LIGHTGBM_AVAILABLE:
                models_to_train.append(("LightGBM Regressor", LGBMRegressor(
                    n_estimators=100, random_state=42, verbose=-1, max_depth=6
                )))
            if CATBOOST_AVAILABLE:
                models_to_train.append(("CatBoost Regressor", CatBoostRegressor(
                    iterations=100, random_seed=42, verbose=0, max_depth=6
                )))

        elif task_type == "classification":
            models_to_train = [
                ("Logistic Regression", LogisticRegression(
                    max_iter=1000, random_state=42, n_jobs=-1
                )),
                ("Random Forest Classifier", RandomForestClassifier(
                    n_estimators=100, random_state=42, n_jobs=-1, max_depth=10
                )),
            ]
            if XGBOOST_AVAILABLE:
                models_to_train.append(("XGBoost Classifier", XGBClassifier(
                    n_estimators=100, random_state=42, verbosity=0,
                    max_depth=6, use_label_encoder=False, eval_metric="logloss"
                )))
            if LIGHTGBM_AVAILABLE:
                models_to_train.append(("LightGBM Classifier", LGBMClassifier(
                    n_estimators=100, random_state=42, verbose=-1, max_depth=6
                )))
            if CATBOOST_AVAILABLE:
                models_to_train.append(("CatBoost Classifier", CatBoostClassifier(
                    iterations=100, random_seed=42, verbose=0, max_depth=6
                )))

        elif task_type == "clustering":
            data_for_cluster = X_full if X_full is not None else X_train
            for k in [3, 4, 5]:
                try:
                    start = time.time()
                    model = KMeans(n_clusters=k, random_state=42, n_init=10)
                    model.fit(data_for_cluster)
                    elapsed = time.time() - start
                    trained.append({
                        "name": f"KMeans (k={k})",
                        "model": model,
                        "training_time": elapsed,
                    })
                except Exception:
                    pass
            try:
                start = time.time()
                model = DBSCAN(eps=0.5, min_samples=5)
                model.fit(data_for_cluster)
                elapsed = time.time() - start
                trained.append({
                    "name": "DBSCAN",
                    "model": model,
                    "training_time": elapsed,
                })
            except Exception:
                pass
            return trained

        elif task_type == "forecasting":
            # Use regression models for forecasting
            models_to_train = [
                ("Linear Regression", LinearRegression()),
                ("Random Forest", RandomForestRegressor(
                    n_estimators=100, random_state=42, n_jobs=-1, max_depth=10
                )),
            ]
            if XGBOOST_AVAILABLE:
                models_to_train.append(("XGBoost", XGBRegressor(
                    n_estimators=100, random_state=42, verbosity=0, max_depth=6
                )))
            if LIGHTGBM_AVAILABLE:
                models_to_train.append(("LightGBM", LGBMRegressor(
                    n_estimators=100, random_state=42, verbose=-1, max_depth=6
                )))
        else:
            return trained

        # Train supervised models
        for name, model in models_to_train:
            try:
                start = time.time()
                model.fit(X_train, y_train)
                elapsed = time.time() - start
                trained.append({
                    "name": name,
                    "model": model,
                    "training_time": elapsed,
                })
            except Exception as e:
                st.warning(f"⚠️ {name} failed to train: {str(e)[:100]}")

        return trained

    def evaluate_models(
        self,
        models: List[Dict[str, Any]],
        X_test: Optional[np.ndarray],
        y_test: Optional[np.ndarray],
        task_type: str,
        X_full: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate trained models with appropriate metrics.

        Args:
            models: List of trained model dicts.
            X_test: Test features.
            y_test: Test labels.
            task_type: ML task type.
            X_full: Full feature set for clustering evaluation.

        Returns:
            List of evaluation result dicts.
        """
        results: List[Dict[str, Any]] = []

        for model_info in models:
            name = model_info["name"]
            model = model_info["model"]
            training_time = model_info["training_time"]
            metrics: Dict[str, float] = {}
            fi: Optional[Dict[str, float]] = None

            try:
                if task_type in ("regression", "forecasting"):
                    y_pred = model.predict(X_test)
                    metrics["R² Score"] = round(r2_score(y_test, y_pred), 4)
                    metrics["RMSE"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
                    metrics["MAE"] = round(mean_absolute_error(y_test, y_pred), 4)

                elif task_type == "classification":
                    y_pred = model.predict(X_test)
                    metrics["Accuracy"] = round(accuracy_score(y_test, y_pred), 4)
                    avg = "weighted" if len(np.unique(y_test)) > 2 else "binary"
                    metrics["Precision"] = round(precision_score(y_test, y_pred, average=avg, zero_division=0), 4)
                    metrics["Recall"] = round(recall_score(y_test, y_pred, average=avg, zero_division=0), 4)
                    metrics["F1 Score"] = round(f1_score(y_test, y_pred, average=avg, zero_division=0), 4)
                    try:
                        if hasattr(model, "predict_proba") and len(np.unique(y_test)) == 2:
                            y_proba = model.predict_proba(X_test)[:, 1]
                            metrics["ROC-AUC"] = round(roc_auc_score(y_test, y_proba), 4)
                    except Exception:
                        pass

                elif task_type == "clustering":
                    data = X_full if X_full is not None else X_test
                    labels = model.labels_ if hasattr(model, "labels_") else model.predict(data)
                    n_labels = len(set(labels)) - (1 if -1 in labels else 0)
                    if n_labels >= 2:
                        metrics["Silhouette Score"] = round(
                            silhouette_score(data, labels, sample_size=min(5000, len(data))), 4
                        )
                    if hasattr(model, "inertia_"):
                        metrics["Inertia"] = round(model.inertia_, 2)
                    metrics["Clusters Found"] = n_labels

                # Feature importance
                fi = self.get_feature_importance(
                    model, st.session_state.get("ml_feature_names", [])
                )

            except Exception as e:
                metrics["Error"] = str(e)[:200]

            results.append({
                "name": name,
                "metrics": metrics,
                "feature_importance": fi,
                "training_time": training_time,
            })

        return results

    def get_feature_importance(
        self, model: Any, feature_names: List[str]
    ) -> Optional[Dict[str, float]]:
        """
        Extract feature importance from tree-based models.

        Args:
            model: Trained model object.
            feature_names: List of feature names.

        Returns:
            Dictionary mapping feature names to importance scores, or None.
        """
        try:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                if len(importances) == len(feature_names):
                    fi = dict(zip(feature_names, importances))
                    return dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
            if hasattr(model, "coef_"):
                coefs = np.abs(model.coef_).flatten()
                if len(coefs) == len(feature_names):
                    fi = dict(zip(feature_names, coefs))
                    return dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
        except Exception:
            pass
        return None

    def predict(
        self, model: Any, input_data: Dict[str, Any], preprocessor: Dict[str, Any]
    ) -> Any:
        """
        Make prediction on new input data.

        Args:
            model: Trained model.
            input_data: Dictionary of feature_name -> value.
            preprocessor: Preprocessor info from prepare_data.

        Returns:
            Predicted value (decoded if classification with label encoder).
        """
        feature_names = preprocessor.get("feature_names", [])
        row = []
        for feat in feature_names:
            val = input_data.get(feat, 0)
            if feat in preprocessor.get("label_encoders", {}):
                le = preprocessor["label_encoders"][feat]
                try:
                    val = le.transform([str(val)])[0]
                except ValueError:
                    val = 0
            row.append(float(val) if val is not None else 0.0)

        arr = np.array([row])
        scaler = preprocessor.get("scaler")
        if scaler is not None:
            arr = scaler.transform(arr)

        prediction = model.predict(arr)[0]

        target_encoder = preprocessor.get("target_encoder")
        if target_encoder is not None:
            try:
                prediction = target_encoder.inverse_transform([int(prediction)])[0]
            except (ValueError, IndexError):
                pass

        return prediction


def render_ml_page(df: pd.DataFrame) -> None:
    """
    Render the Machine Learning page in Streamlit.

    Args:
        df: The uploaded DataFrame.
    """
    st.markdown("## 🤖 Machine Learning Engine")
    st.markdown("*Automated model training, evaluation, and prediction*")

    # Initialize ML engine
    if "ml_engine" not in st.session_state:
        st.session_state.ml_engine = MLEngine(df)

    engine: MLEngine = st.session_state.ml_engine

    # ── Feasibility Check ──
    task_info = engine.detect_ml_task()

    if not task_info["feasible"]:
        st.error(f"❌ **ML is not feasible for this dataset.** {task_info['reasoning']}")
        return

    st.success(f"✅ **ML is feasible!** {task_info['reasoning']}")

    # ── Configuration ──
    st.markdown("### ⚙️ Configuration")
    col1, col2 = st.columns(2)

    with col1:
        task_options = ["regression", "classification", "clustering", "forecasting"]
        default_idx = task_options.index(task_info["suggested_task"]) if task_info["suggested_task"] in task_options else 0
        task_type = st.selectbox(
            "📋 Task Type",
            task_options,
            index=default_idx,
            help=f"Auto-suggested: **{task_info['suggested_task']}**",
        )

    with col2:
        if task_type != "clustering":
            all_cols = engine.numeric_cols + engine.categorical_cols
            default_target = task_info.get("suggested_target")
            default_idx_t = 0
            if default_target and default_target in all_cols:
                default_idx_t = all_cols.index(default_target)
            target_col = st.selectbox(
                "🎯 Target Column",
                all_cols,
                index=default_idx_t,
                help=f"Auto-suggested: **{default_target}**" if default_target else "Select target",
            )
        else:
            target_col = None
            st.info("🔗 Clustering does not require a target column.")

    # ── Train Button ──
    if st.button("🚀 Train Models", type="primary", use_container_width=True):
        with st.spinner("Preparing data..."):
            try:
                results = engine.prepare_data(target_col, task_type)
                if task_type == "clustering":
                    X_full, _, _, _, feature_names, preprocessor = results
                    X_train = X_full
                    X_test = X_full
                    y_train = None
                    y_test = None
                else:
                    X_train, X_test, y_train, y_test, feature_names, preprocessor = results
                    X_full = None

                st.session_state.ml_feature_names = feature_names
                st.session_state.ml_preprocessor = preprocessor
                st.session_state.ml_task_type = task_type
                st.session_state.ml_target_col = target_col
            except Exception as e:
                st.error(f"❌ Data preparation failed: {str(e)}")
                return

        # Train models with progress
        progress = st.progress(0, text="Training models...")
        try:
            models = engine.train_models(X_train, y_train, task_type, X_full=X_full)
            progress.progress(60, text="Evaluating models...")

            evaluations = engine.evaluate_models(models, X_test, y_test, task_type, X_full=X_full)
            progress.progress(100, text="Training complete!")
            time.sleep(0.3)
            progress.empty()

            st.session_state.ml_models = models
            st.session_state.ml_evaluations = evaluations
            st.session_state.ml_trained = True
        except Exception as e:
            progress.empty()
            st.error(f"❌ Training failed: {str(e)}")
            return

    # ── Display Results ──
    if st.session_state.get("ml_trained"):
        evaluations: List[Dict[str, Any]] = st.session_state.ml_evaluations
        models: List[Dict[str, Any]] = st.session_state.ml_models
        task_t: str = st.session_state.get("ml_task_type", "regression")

        st.markdown("---")
        st.markdown("### 📊 Model Comparison")

        if not evaluations:
            st.warning("No models were successfully trained.")
            return

        # Build comparison table
        comparison_rows = []
        for ev in evaluations:
            row = {"Model": ev["name"], "Training Time (s)": round(ev["training_time"], 3)}
            row.update(ev["metrics"])
            comparison_rows.append(row)

        comp_df = pd.DataFrame(comparison_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Highlight best model
        if task_t in ("regression", "forecasting"):
            primary_metric = "R² Score"
            ascending = False
        elif task_t == "classification":
            primary_metric = "Accuracy"
            ascending = False
        else:
            primary_metric = "Silhouette Score"
            ascending = False

        if primary_metric in comp_df.columns:
            best_idx = comp_df[primary_metric].astype(float).idxmax() if not ascending else comp_df[primary_metric].astype(float).idxmin()
            best_model_name = comp_df.loc[best_idx, "Model"]
            best_value = comp_df.loc[best_idx, primary_metric]
            st.success(f"🏆 **Best Model: {best_model_name}** — {primary_metric}: **{best_value}**")
            st.session_state.ml_best_model_idx = int(best_idx)

        # Metrics visualization
        st.markdown("### 📈 Metrics Visualization")
        metric_cols = [c for c in comp_df.columns if c not in ("Model", "Training Time (s)", "Error", "Clusters Found")]
        if metric_cols:
            selected_metric = st.selectbox("Select metric to compare:", metric_cols)
            if selected_metric in comp_df.columns:
                fig = px.bar(
                    comp_df,
                    x="Model",
                    y=selected_metric,
                    color="Model",
                    color_discrete_sequence=CHART_COLORS,
                    title=f"{selected_metric} Comparison",
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

        # Feature Importance
        st.markdown("### 🔍 Feature Importance")
        fi_available = [ev for ev in evaluations if ev.get("feature_importance")]
        if fi_available:
            selected_fi = st.selectbox(
                "Select model for feature importance:",
                [ev["name"] for ev in fi_available],
            )
            fi_data = next((ev["feature_importance"] for ev in fi_available if ev["name"] == selected_fi), None)
            if fi_data:
                top_n = min(15, len(fi_data))
                top_features = dict(list(fi_data.items())[:top_n])
                fi_df = pd.DataFrame({
                    "Feature": list(top_features.keys()),
                    "Importance": list(top_features.values()),
                })
                fig = px.bar(
                    fi_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Viridis",
                    title=f"Top {top_n} Feature Importances — {selected_fi}",
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance is not available for the trained models.")

        # ── Prediction Interface ──
        if task_t != "clustering":
            st.markdown("---")
            st.markdown("### 🔮 Make Predictions")

            preprocessor = st.session_state.get("ml_preprocessor", {})
            feature_names = preprocessor.get("feature_names", [])

            if feature_names:
                st.markdown("Enter values for each feature:")
                input_data: Dict[str, Any] = {}
                cols = st.columns(min(3, len(feature_names)))
                for i, feat in enumerate(feature_names):
                    with cols[i % len(cols)]:
                        if feat in preprocessor.get("label_encoders", {}):
                            le = preprocessor["label_encoders"][feat]
                            options = list(le.classes_)
                            input_data[feat] = st.selectbox(f"{feat}", options, key=f"pred_{feat}")
                        else:
                            default_val = float(df[feat].median()) if feat in df.columns else 0.0
                            input_data[feat] = st.number_input(
                                f"{feat}", value=default_val, key=f"pred_{feat}"
                            )

                if st.button("🎯 Predict", type="primary"):
                    best_idx = st.session_state.get("ml_best_model_idx", 0)
                    best_model = models[best_idx]["model"]
                    try:
                        prediction = engine.predict(best_model, input_data, preprocessor)
                        st.markdown(
                            f"""
                            <div style="padding: 20px; border-radius: 12px; background: linear-gradient(135deg, #6366f1, #8b5cf6);
                                        text-align: center; margin: 16px 0;">
                                <h3 style="color: white; margin: 0;">Predicted Value</h3>
                                <h1 style="color: white; margin: 8px 0; font-size: 2.5em;">{prediction}</h1>
                                <p style="color: rgba(255,255,255,0.8); margin: 0;">
                                    Model: {models[best_idx]['name']}
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    except Exception as e:
                        st.error(f"Prediction failed: {str(e)}")
            else:
                st.info("No features available for prediction input.")

        # ── Clustering Visualization ──
        if task_t == "clustering" and models:
            st.markdown("---")
            st.markdown("### 🔗 Cluster Visualization")
            selected_cluster_model = st.selectbox(
                "Select clustering model:",
                [m["name"] for m in models],
                key="cluster_viz_select",
            )
            cluster_model = next((m["model"] for m in models if m["name"] == selected_cluster_model), None)
            if cluster_model is not None:
                feature_names = st.session_state.get("ml_feature_names", [])
                if len(feature_names) >= 2:
                    labels = cluster_model.labels_ if hasattr(cluster_model, "labels_") else cluster_model.predict(
                        st.session_state.get("ml_X_full", np.zeros((1, 1)))
                    )
                    # Use first two PCA components for visualization
                    from sklearn.decomposition import PCA
                    X_data = st.session_state.get("ml_preprocessor", {}).get("scaler", StandardScaler()).inverse_transform(
                        np.zeros((len(labels), len(feature_names)))
                    ) if False else np.random.randn(len(labels), len(feature_names))

                    try:
                        preprocessor = st.session_state.get("ml_preprocessor", {})
                        scaler = preprocessor.get("scaler")
                        X_orig = engine.df.select_dtypes(include=[np.number]).iloc[:len(labels)]
                        if X_orig.shape[1] >= 2:
                            pca = PCA(n_components=2)
                            X_2d = pca.fit_transform(X_orig.fillna(0).values)
                            cluster_df = pd.DataFrame({
                                "PC1": X_2d[:, 0],
                                "PC2": X_2d[:, 1],
                                "Cluster": labels.astype(str),
                            })
                            fig = px.scatter(
                                cluster_df,
                                x="PC1",
                                y="PC2",
                                color="Cluster",
                                color_discrete_sequence=CHART_COLORS,
                                title=f"Cluster Visualization — {selected_cluster_model}",
                            )
                            fig.update_layout(
                                template="plotly_dark",
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not generate cluster visualization: {str(e)}")
