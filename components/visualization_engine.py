"""
InsightForge AI - Dynamic Visualization Engine
================================================
Automatically generates beautiful, context-aware Plotly charts
based on the uploaded dataset's structure and column types.

Creator: Joshua Amuthanilavan
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Tuple, Optional

from utils.config import CHART_COLORS, THEME_COLORS, APP_NAME
from utils.schema_detector import detect_column_types


class VisualizationEngine:
    """Dynamic visualization engine that auto-selects and creates
    beautiful Plotly charts based on data structure and column types."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initialize the visualization engine.

        Args:
            df: The uploaded DataFrame to visualize.
        """
        self.df = df
        self.column_types: dict = detect_column_types(df)
        self._numeric_cols: list[str] = self.column_types.get("numeric", [])
        self._categorical_cols: list[str] = self.column_types.get("categorical", [])
        self._datetime_cols: list[str] = self.column_types.get("datetime", [])
        self._text_cols: list[str] = self.column_types.get("text", [])

    # ------------------------------------------------------------------
    # Chart-type selection
    # ------------------------------------------------------------------
    def auto_select_chart(self, columns: list[str]) -> str:
        """Determine the best chart type for the given column names.

        Args:
            columns: List of column names to visualize.

        Returns:
            A string key for the recommended chart type.
        """
        if not columns:
            return "histogram"

        col_categories = []
        for col in columns:
            if col in self._datetime_cols:
                col_categories.append("datetime")
            elif col in self._numeric_cols:
                col_categories.append("numeric")
            elif col in self._categorical_cols:
                col_categories.append("categorical")
            else:
                col_categories.append("text")

        num_count = col_categories.count("numeric")
        cat_count = col_categories.count("categorical")
        dt_count = col_categories.count("datetime")

        # 1 datetime + 1 numeric → line
        if dt_count >= 1 and num_count >= 1:
            return "line"

        # 1 categorical + 1 numeric → bar
        if cat_count >= 1 and num_count >= 1:
            return "bar"

        # 1 categorical (few unique values) → pie
        if cat_count == 1 and num_count == 0:
            col = columns[col_categories.index("categorical")]
            if self.df[col].nunique() <= 12:
                return "pie"
            return "bar"

        # 1 numeric only → histogram
        if num_count == 1 and cat_count == 0 and dt_count == 0:
            return "histogram"

        # 2 numeric → scatter
        if num_count == 2:
            return "scatter"

        # 3+ numeric → heatmap
        if num_count >= 3:
            return "heatmap"

        # Fallback
        return "bar"

    # ------------------------------------------------------------------
    # Master chart dispatcher
    # ------------------------------------------------------------------
    def create_chart(
        self,
        chart_type: str,
        columns: list[str],
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a Plotly figure for the requested chart type.

        Args:
            chart_type: One of line, bar, pie, histogram, scatter, heatmap, box.
            columns: Column names relevant to the chart.
            title: Optional chart title (auto-generated if *None*).

        Returns:
            A fully styled ``plotly.graph_objects.Figure``.
        """
        dispatch = {
            "line": lambda: self.create_line_chart(
                columns[0], columns[1] if len(columns) > 1 else self._numeric_cols[0],
                title,
            ),
            "bar": lambda: self.create_bar_chart(
                columns[0], columns[1] if len(columns) > 1 else columns[0], title,
            ),
            "pie": lambda: self.create_pie_chart(columns[0], title),
            "histogram": lambda: self.create_histogram(columns[0], title=title),
            "scatter": lambda: self.create_scatter(columns[0], columns[1], title),
            "heatmap": lambda: self.create_heatmap(columns, title),
            "box": lambda: self.create_box_plot(columns[0], title),
        }
        creator = dispatch.get(chart_type, lambda: self.create_bar_chart(columns[0], columns[-1], title))
        fig = creator()
        return self.apply_theme(fig)

    # ------------------------------------------------------------------
    # Individual chart builders
    # ------------------------------------------------------------------
    def create_line_chart(
        self,
        x_col: str,
        y_col: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a modern line chart with gradient area fill.

        Args:
            x_col: X-axis column (typically datetime).
            y_col: Y-axis column (numeric).
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"{y_col} over {x_col}"
        df_sorted = self.df.dropna(subset=[x_col, y_col]).sort_values(x_col)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_sorted[x_col],
                y=df_sorted[y_col],
                mode="lines+markers",
                name=y_col,
                line=dict(color=CHART_COLORS[0], width=2.5, shape="spline"),
                marker=dict(size=4, color=CHART_COLORS[0]),
                fill="tozeroy",
                fillcolor=f"rgba({_hex_to_rgb(CHART_COLORS[0])}, 0.12)",
                hovertemplate=f"<b>{x_col}</b>: %{{x}}<br><b>{y_col}</b>: %{{y:,.2f}}<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(text=title, font=dict(size=18)),
            xaxis_title=x_col,
            yaxis_title=y_col,
        )
        return self.apply_theme(fig)

    def create_bar_chart(
        self,
        x_col: str,
        y_col: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a gradient bar chart.

        Args:
            x_col: Categorical / X-axis column.
            y_col: Numeric / Y-axis column.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"{y_col} by {x_col}"

        if x_col == y_col:
            # Single column value-counts bar
            vc = self.df[x_col].value_counts().head(20)
            fig = go.Figure(
                go.Bar(
                    x=vc.index.astype(str),
                    y=vc.values,
                    marker=dict(
                        color=vc.values,
                        colorscale=[[0, CHART_COLORS[0]], [1, CHART_COLORS[1]]],
                        line=dict(width=0),
                    ),
                    hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
                )
            )
            fig.update_layout(title=dict(text=title), xaxis_title=x_col, yaxis_title="Count")
        else:
            agg = self.df.groupby(x_col, observed=True)[y_col].mean().sort_values(ascending=False).head(20)
            fig = go.Figure(
                go.Bar(
                    x=agg.index.astype(str),
                    y=agg.values,
                    marker=dict(
                        color=agg.values,
                        colorscale=[[0, CHART_COLORS[2]], [1, CHART_COLORS[0]]],
                        line=dict(width=0),
                    ),
                    hovertemplate=f"<b>%{{x}}</b><br>Avg {y_col}: %{{y:,.2f}}<extra></extra>",
                )
            )
            fig.update_layout(title=dict(text=title), xaxis_title=x_col, yaxis_title=f"Average {y_col}")

        return self.apply_theme(fig)

    def create_pie_chart(
        self,
        col: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a donut-style pie chart.

        Args:
            col: Categorical column.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"Distribution of {col}"
        vc = self.df[col].value_counts().head(10)

        fig = go.Figure(
            go.Pie(
                labels=vc.index.astype(str),
                values=vc.values,
                hole=0.45,
                marker=dict(colors=CHART_COLORS[: len(vc)], line=dict(color="#1a1a2e", width=2)),
                textinfo="percent+label",
                textfont=dict(size=12, color="#ffffff"),
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        )
        fig.update_layout(title=dict(text=title))
        return self.apply_theme(fig)

    def create_histogram(
        self,
        col: str,
        bins: int = 30,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a histogram with KDE-style overlay.

        Args:
            col: Numeric column.
            bins: Number of bins.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"Distribution of {col}"
        data = self.df[col].dropna()

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=data,
                nbinsx=bins,
                marker=dict(
                    color=CHART_COLORS[0],
                    line=dict(color="#1a1a2e", width=1),
                ),
                opacity=0.8,
                name="Frequency",
                hovertemplate=f"<b>{col}</b>: %{{x:,.2f}}<br>Count: %{{y}}<extra></extra>",
            )
        )

        # Add mean / median lines
        mean_val = data.mean()
        median_val = data.median()
        fig.add_vline(x=mean_val, line_dash="dash", line_color=CHART_COLORS[1],
                      annotation_text=f"Mean: {mean_val:,.2f}", annotation_position="top right")
        fig.add_vline(x=median_val, line_dash="dot", line_color=CHART_COLORS[2],
                      annotation_text=f"Median: {median_val:,.2f}", annotation_position="top left")

        fig.update_layout(title=dict(text=title), xaxis_title=col, yaxis_title="Frequency")
        return self.apply_theme(fig)

    def create_scatter(
        self,
        x_col: str,
        y_col: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a scatter plot with trendline.

        Args:
            x_col: Numeric X column.
            y_col: Numeric Y column.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"{y_col} vs {x_col}"
        clean = self.df[[x_col, y_col]].dropna()

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=clean[x_col],
                y=clean[y_col],
                mode="markers",
                marker=dict(
                    size=7,
                    color=clean[y_col],
                    colorscale=[[0, CHART_COLORS[2]], [0.5, CHART_COLORS[0]], [1, CHART_COLORS[1]]],
                    showscale=True,
                    colorbar=dict(title=y_col, tickfont=dict(color="#cccccc"), titlefont=dict(color="#cccccc")),
                    opacity=0.75,
                    line=dict(width=0.5, color="#1a1a2e"),
                ),
                hovertemplate=f"<b>{x_col}</b>: %{{x:,.2f}}<br><b>{y_col}</b>: %{{y:,.2f}}<extra></extra>",
            )
        )

        # Trendline
        try:
            z = np.polyfit(clean[x_col], clean[y_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(clean[x_col].min(), clean[x_col].max(), 100)
            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=p(x_range),
                    mode="lines",
                    name="Trend",
                    line=dict(color=CHART_COLORS[3], width=2, dash="dash"),
                )
            )
        except Exception:
            pass

        fig.update_layout(title=dict(text=title), xaxis_title=x_col, yaxis_title=y_col)
        return self.apply_theme(fig)

    def create_heatmap(
        self,
        columns: Optional[list[str]] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a correlation heatmap.

        Args:
            columns: Numeric columns to include (defaults to all numeric).
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or "Correlation Matrix"
        cols = columns if columns else self._numeric_cols
        # Filter to only valid numeric columns present in df
        cols = [c for c in cols if c in self._numeric_cols]
        if len(cols) < 2:
            cols = self._numeric_cols[:10]

        corr = self.df[cols].corr()

        fig = go.Figure(
            go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.index.tolist(),
                colorscale=[
                    [0.0, "#6c5ce7"],
                    [0.25, "#0984e3"],
                    [0.5, "#1a1a2e"],
                    [0.75, "#00b894"],
                    [1.0, "#fdcb6e"],
                ],
                zmin=-1,
                zmax=1,
                text=np.round(corr.values, 2).astype(str),
                texttemplate="%{text}",
                textfont=dict(size=11, color="#ffffff"),
                hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
                colorbar=dict(title="Corr", tickfont=dict(color="#cccccc"), titlefont=dict(color="#cccccc")),
            )
        )
        fig.update_layout(title=dict(text=title))
        return self.apply_theme(fig)

    def create_box_plot(
        self,
        col: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a box plot for outlier analysis.

        Args:
            col: Numeric column.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"Box Plot — {col}"
        fig = go.Figure()
        fig.add_trace(
            go.Box(
                y=self.df[col].dropna(),
                name=col,
                marker_color=CHART_COLORS[0],
                boxpoints="outliers",
                jitter=0.3,
                pointpos=-1.5,
                line=dict(color=CHART_COLORS[1]),
                fillcolor=f"rgba({_hex_to_rgb(CHART_COLORS[0])}, 0.35)",
                hovertemplate=f"<b>{col}</b>: %{{y:,.2f}}<extra></extra>",
            )
        )
        fig.update_layout(title=dict(text=title), yaxis_title=col)
        return self.apply_theme(fig)

    def create_distribution_chart(
        self,
        col: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a combined histogram + KDE distribution chart.

        Args:
            col: Numeric column.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        title = title or f"Distribution Analysis — {col}"
        data = self.df[col].dropna()

        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Histogram on primary y
        fig.add_trace(
            go.Histogram(
                x=data,
                nbinsx=40,
                marker=dict(color=CHART_COLORS[0], line=dict(color="#1a1a2e", width=1)),
                opacity=0.7,
                name="Histogram",
            ),
            secondary_y=False,
        )

        # KDE on secondary y
        try:
            from scipy.stats import gaussian_kde

            kde_x = np.linspace(data.min(), data.max(), 300)
            kde = gaussian_kde(data)
            kde_y = kde(kde_x)
            fig.add_trace(
                go.Scatter(
                    x=kde_x,
                    y=kde_y,
                    mode="lines",
                    name="Density",
                    line=dict(color=CHART_COLORS[1], width=2.5),
                ),
                secondary_y=True,
            )
        except Exception:
            pass

        fig.update_layout(
            title=dict(text=title),
            xaxis_title=col,
            barmode="overlay",
        )
        fig.update_yaxes(title_text="Frequency", secondary_y=False)
        fig.update_yaxes(title_text="Density", secondary_y=True)
        return self.apply_theme(fig)

    # ------------------------------------------------------------------
    # Auto chart generation
    # ------------------------------------------------------------------
    def generate_auto_charts(self) -> list[Tuple[go.Figure, str]]:
        """Automatically generate the 4-6 most relevant charts for the dataset.

        Returns:
            List of (Figure, description) tuples.
        """
        charts: list[Tuple[go.Figure, str]] = []

        # 1. If datetime + numeric → line chart of first date vs first numeric
        if self._datetime_cols and self._numeric_cols:
            dt_col = self._datetime_cols[0]
            num_col = self._numeric_cols[0]
            fig = self.create_line_chart(dt_col, num_col)
            charts.append((fig, f"Trend of {num_col} over {dt_col}"))

        # 2. Distribution of first numeric column
        if self._numeric_cols:
            col = self._numeric_cols[0]
            fig = self.create_distribution_chart(col)
            charts.append((fig, f"Distribution analysis of {col}"))

        # 3. If categorical + numeric → bar chart
        if self._categorical_cols and self._numeric_cols:
            cat_col = self._categorical_cols[0]
            num_col = self._numeric_cols[0]
            fig = self.create_bar_chart(cat_col, num_col)
            charts.append((fig, f"Average {num_col} by {cat_col}"))

        # 4. Pie chart for first categorical column (if ≤12 unique)
        if self._categorical_cols:
            for cat in self._categorical_cols:
                if self.df[cat].nunique() <= 12:
                    fig = self.create_pie_chart(cat)
                    charts.append((fig, f"Distribution of {cat}"))
                    break

        # 5. Scatter of two numeric columns
        if len(self._numeric_cols) >= 2:
            fig = self.create_scatter(self._numeric_cols[0], self._numeric_cols[1])
            charts.append((fig, f"{self._numeric_cols[1]} vs {self._numeric_cols[0]}"))

        # 6. Correlation heatmap if 3+ numeric
        if len(self._numeric_cols) >= 3:
            fig = self.create_heatmap(self._numeric_cols[:10])
            charts.append((fig, "Correlation matrix of numeric columns"))

        # 7. Box plot for numeric with high variance
        if self._numeric_cols:
            variances = {c: self.df[c].var() for c in self._numeric_cols if self.df[c].var() is not None}
            if variances:
                high_var_col = max(variances, key=variances.get)
                fig = self.create_box_plot(high_var_col)
                charts.append((fig, f"Outlier analysis of {high_var_col}"))

        # Cap at 6 most relevant
        return charts[:6]

    # ------------------------------------------------------------------
    # Theming
    # ------------------------------------------------------------------
    def apply_theme(self, fig: go.Figure, dark_mode: bool = True) -> go.Figure:
        """Apply a consistent modern dark theme to a Plotly figure.

        Args:
            fig: The Plotly figure to theme.
            dark_mode: Whether to use dark background.

        Returns:
            The styled figure.
        """
        bg_color = "#0e1117" if dark_mode else "#ffffff"
        paper_color = "#0e1117" if dark_mode else "#f8f9fa"
        font_color = "#e0e0e0" if dark_mode else "#1a1a2e"
        grid_color = "rgba(255,255,255,0.06)" if dark_mode else "rgba(0,0,0,0.08)"

        fig.update_layout(
            template="plotly_dark" if dark_mode else "plotly_white",
            paper_bgcolor=paper_color,
            plot_bgcolor=bg_color,
            font=dict(family="Inter, Segoe UI, sans-serif", color=font_color, size=13),
            title=dict(font=dict(size=18, color=font_color), x=0.01, xanchor="left"),
            margin=dict(l=50, r=30, t=60, b=50),
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                bordercolor="rgba(255,255,255,0.1)",
                borderwidth=1,
                font=dict(size=11, color=font_color),
            ),
            hoverlabel=dict(
                bgcolor="#1e1e2f",
                font_size=13,
                font_family="Inter, Segoe UI, sans-serif",
                font_color="#ffffff",
                bordercolor="rgba(255,255,255,0.15)",
            ),
            xaxis=dict(
                showgrid=True,
                gridcolor=grid_color,
                gridwidth=0.5,
                zeroline=False,
                title_font=dict(size=13, color=font_color),
                tickfont=dict(size=11, color=font_color),
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor=grid_color,
                gridwidth=0.5,
                zeroline=False,
                title_font=dict(size=13, color=font_color),
                tickfont=dict(size=11, color=font_color),
            ),
        )
        return fig


# ======================================================================
# Helpers
# ======================================================================
def _hex_to_rgb(hex_color: str) -> str:
    """Convert a hex colour string to an 'r, g, b' string.

    Args:
        hex_color: e.g. '#6c5ce7'.

    Returns:
        Comma-separated RGB values, e.g. '108, 92, 231'.
    """
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"{r}, {g}, {b}"


def generate_chart(df: pd.DataFrame, chart_data: dict) -> go.Figure:
    """Create a Plotly figure from chart_data suggestions (from Gemini/AI).

    Args:
        df: The DataFrame to visualize.
        chart_data: A dictionary containing 'type', 'x_column', 'y_column', and 'title'.

    Returns:
        A styled plotly.graph_objects.Figure.
    """
    engine = VisualizationEngine(df)
    chart_type = chart_data.get("type", "bar")
    title = chart_data.get("title")
    x_col = chart_data.get("x_column")
    y_col = chart_data.get("y_column")

    cols = []
    if x_col and x_col in df.columns:
        cols.append(x_col)
    if y_col and y_col in df.columns:
        cols.append(y_col)

    if not cols:
        if engine._numeric_cols:
            cols.append(engine._numeric_cols[0])
        else:
            cols = list(df.columns[:2])

    # Ensure at least two items if the chart type expects them
    if len(cols) == 1 and chart_type in ("line", "scatter", "bar"):
        # find another column
        for c in df.columns:
            if c not in cols:
                cols.append(c)
                break

    return engine.create_chart(chart_type, cols, title)

