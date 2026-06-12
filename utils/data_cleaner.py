"""
InsightForge AI - Data Cleaner Module.

Provides data-quality assessment, missing-value handling, duplicate removal,
outlier detection, per-column quality metrics, and an overall dataset health
score.  All logic is fully dynamic — no column names or business rules are
hardcoded.

Author: Joshua Amuthanilavan
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_data_quality_report(df: pd.DataFrame) -> dict:
    """Generate a comprehensive data-quality report for the entire DataFrame.

    Args:
        df: The input DataFrame.

    Returns:
        A dictionary containing:
        - ``missing_values``: per-column missing counts
        - ``missing_pct``: per-column missing percentages
        - ``total_missing``: total missing cells
        - ``duplicates``: number of fully-duplicated rows
        - ``outliers``: per-numeric-column outlier counts (IQR method)
        - ``completeness_score``: 0-100  (% of non-null cells)
        - ``quality_score``: 0-100  (composite)
        - ``health_score``: 0-100  (weighted composite)
        - ``row_count``: number of rows
        - ``column_count``: number of columns
        - ``numeric_columns``: list of numeric column names
        - ``categorical_columns``: list of non-numeric column names
        - ``column_quality``: per-column quality dicts
    """
    total_cells = df.shape[0] * df.shape[1] if df.shape[1] > 0 else 1

    # --- Missing values ---
    missing_per_col: Dict[str, int] = df.isnull().sum().to_dict()
    missing_pct_per_col: Dict[str, float] = {
        col: round(cnt / max(len(df), 1) * 100, 2)
        for col, cnt in missing_per_col.items()
    }
    total_missing: int = int(df.isnull().sum().sum())

    # --- Duplicates ---
    duplicates: int = int(df.duplicated().sum())

    # --- Outliers ---
    outlier_info = detect_outliers(df, method="iqr")
    outlier_counts: Dict[str, int] = {
        col: len(indices) for col, indices in outlier_info.items()
    }

    # --- Column lists ---
    numeric_cols: List[str] = df.select_dtypes(include="number").columns.tolist()
    categorical_cols: List[str] = df.select_dtypes(exclude="number").columns.tolist()

    # --- Scores ---
    completeness_score = round(
        (1 - total_missing / total_cells) * 100, 2
    ) if total_cells > 0 else 0.0

    duplicate_penalty = (duplicates / max(len(df), 1)) * 100
    quality_score = round(max(0, completeness_score - duplicate_penalty), 2)

    health_score = calculate_health_score(df)

    # --- Per-column quality ---
    col_quality = {col: get_column_quality(df, col) for col in df.columns}

    return {
        "missing_values": missing_per_col,
        "missing_pct": missing_pct_per_col,
        "total_missing": total_missing,
        "duplicates": duplicates,
        "outliers": outlier_counts,
        "completeness_score": completeness_score,
        "quality_score": quality_score,
        "health_score": health_score,
        "row_count": len(df),
        "column_count": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "column_quality": col_quality,
    }


def handle_missing_values(
    df: pd.DataFrame, strategy: str = "auto"
) -> pd.DataFrame:
    """Handle missing values in the DataFrame.

    Strategies:
        - ``'auto'``: Intelligent per-column strategy — mean for numeric,
          mode for categorical, drop column if >50 % missing.
        - ``'mean'``: Fill numeric columns with their mean.
        - ``'median'``: Fill numeric columns with their median.
        - ``'mode'``: Fill all columns with their mode.
        - ``'ffill'``: Forward-fill.
        - ``'bfill'``: Backward-fill.
        - ``'drop_rows'``: Drop any row containing a null.
        - ``'drop_cols'``: Drop any column containing a null.

    Args:
        df: The input DataFrame.
        strategy: Imputation strategy (default ``'auto'``).

    Returns:
        A new DataFrame with missing values handled.
    """
    df = df.copy()

    if strategy == "auto":
        cols_to_drop: List[str] = []

        for col in df.columns:
            missing_ratio = df[col].isnull().sum() / max(len(df), 1)

            if missing_ratio > 0.5:
                cols_to_drop.append(col)
            elif missing_ratio > 0:
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].mean())
                else:
                    mode_vals = df[col].mode()
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    df[col] = df[col].fillna(fill_val)

        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

    elif strategy == "mean":
        for col in df.select_dtypes(include="number").columns:
            df[col] = df[col].fillna(df[col].mean())

    elif strategy == "median":
        for col in df.select_dtypes(include="number").columns:
            df[col] = df[col].fillna(df[col].median())

    elif strategy == "mode":
        for col in df.columns:
            mode_vals = df[col].mode()
            if not mode_vals.empty:
                df[col] = df[col].fillna(mode_vals.iloc[0])

    elif strategy == "ffill":
        df = df.ffill()

    elif strategy == "bfill":
        df = df.bfill()

    elif strategy == "drop_rows":
        df = df.dropna()

    elif strategy == "drop_cols":
        df = df.dropna(axis=1)

    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Choose from: auto, mean, median, "
            "mode, ffill, bfill, drop_rows, drop_cols."
        )

    return df


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove duplicate rows from the DataFrame.

    Args:
        df: The input DataFrame.

    Returns:
        A tuple of ``(cleaned_df, count_removed)``.
    """
    original_len = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    removed = original_len - len(df_clean)
    return df_clean, removed


def detect_outliers(
    df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5
) -> Dict[str, List[int]]:
    """Detect outliers in numeric columns.

    Args:
        df: The input DataFrame.
        method: Detection method — ``'iqr'`` (default) or ``'zscore'``.
        threshold: For IQR, the multiplier (default 1.5). For Z-score, the
                   number of standard deviations (default 3 when method is
                   ``'zscore'``).

    Returns:
        A dict mapping column names to lists of row indices that are outliers.
    """
    outliers: Dict[str, List[int]] = {}
    numeric_df = df.select_dtypes(include="number")

    if method == "iqr":
        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                continue

            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            mask = (df[col] < lower) | (df[col] > upper)
            indices = df.index[mask & df[col].notna()].tolist()
            if indices:
                outliers[col] = indices

    elif method == "zscore":
        z_threshold = threshold if threshold > 1 else 3.0
        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if series.empty or series.std() == 0:
                continue

            z_scores = np.abs((df[col] - series.mean()) / series.std())
            mask = z_scores > z_threshold
            indices = df.index[mask & df[col].notna()].tolist()
            if indices:
                outliers[col] = indices

    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose from: iqr, zscore."
        )

    return outliers


def get_column_quality(df: pd.DataFrame, col: str) -> dict:
    """Compute quality metrics for a single column.

    Args:
        df: The input DataFrame.
        col: Column name.

    Returns:
        A dictionary with completeness, uniqueness, and data-type info.
    """
    series = df[col]
    total = len(series)
    non_null = int(series.notna().sum())
    null_count = int(series.isnull().sum())
    nunique = int(series.nunique())

    completeness = round((non_null / max(total, 1)) * 100, 2)
    uniqueness = round((nunique / max(non_null, 1)) * 100, 2)

    is_numeric = pd.api.types.is_numeric_dtype(series)

    stats: dict = {
        "column": col,
        "dtype": str(series.dtype),
        "total": total,
        "non_null": non_null,
        "null_count": null_count,
        "null_pct": round((null_count / max(total, 1)) * 100, 2),
        "nunique": nunique,
        "uniqueness_pct": uniqueness,
        "completeness_pct": completeness,
        "is_numeric": is_numeric,
    }

    if is_numeric:
        desc = series.describe()
        stats.update(
            {
                "mean": round(float(desc.get("mean", 0)), 4),
                "std": round(float(desc.get("std", 0)), 4),
                "min": float(desc.get("min", 0)),
                "max": float(desc.get("max", 0)),
                "median": round(float(series.median()), 4) if non_null > 0 else 0,
            }
        )
    else:
        top_values = series.value_counts().head(5).to_dict()
        stats["top_values"] = {str(k): int(v) for k, v in top_values.items()}

    return stats


def calculate_health_score(df: pd.DataFrame) -> float:
    """Calculate a weighted health score for the dataset (0–100).

    The score is composed of three weighted dimensions:
    - **Completeness (50 %)**: Proportion of non-null cells.
    - **Consistency (30 %)**: Inverse of the duplicate-row ratio.
    - **Validity (20 %)**: Inverse of the outlier ratio across numeric columns.

    Args:
        df: The input DataFrame.

    Returns:
        A float between 0 and 100.
    """
    total_cells = df.shape[0] * df.shape[1] if df.shape[1] > 0 else 1

    # --- Completeness (0-100) ---
    total_missing = int(df.isnull().sum().sum())
    completeness = (1 - total_missing / total_cells) * 100

    # --- Consistency (0-100) ---
    dup_ratio = df.duplicated().sum() / max(len(df), 1)
    consistency = (1 - dup_ratio) * 100

    # --- Validity (0-100) – based on outlier proportion ---
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] > 0 and len(df) > 0:
        outlier_info = detect_outliers(df, method="iqr")
        total_outliers = sum(len(v) for v in outlier_info.values())
        total_numeric_cells = numeric_df.shape[0] * numeric_df.shape[1]
        outlier_ratio = total_outliers / max(total_numeric_cells, 1)
        validity = (1 - min(outlier_ratio, 1)) * 100
    else:
        validity = 100.0

    # --- Weighted composite ---
    health = (0.50 * completeness) + (0.30 * consistency) + (0.20 * validity)

    return round(max(0, min(health, 100)), 2)
