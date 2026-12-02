"""Shared configuration, color palettes, formatters, and Plotly theme utilities."""

from pathlib import Path
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = DATA_DIR / "raw_transactions.csv"
DB_PATH = DATA_DIR / "ecommerce.db"
MODEL_ARTIFACTS_PATH = MODELS_DIR / "churn_artifacts.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "metadata.json"

SEGMENTS_ORDER = [
    "Champions",
    "Loyal Customers",
    "New Customers",
    "At-Risk High Value",
    "Hibernating",
]

SEGMENT_COLORS = {
    "Champions": "#10B981",          # Emerald
    "Loyal Customers": "#38BDF8",    # Sky Blue
    "New Customers": "#A78BFA",      # Violet
    "At-Risk High Value": "#F59E0B", # Amber
    "Hibernating": "#EF4444",        # Rose / Red
}

DARK_PALETTE = {
    "bg": "#0B0F19",
    "card": "#111827",
    "card_alt": "#162033",
    "border": "#1F2937",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "accent": "#38BDF8",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#A78BFA",
}


def apply_executive_plotly_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply consistent dark-mode executive styling to any Plotly figure without clobbering legend overrides."""
    legend_cfg = dict(
        bgcolor="rgba(15,23,42,0.75)",
        bordercolor="rgba(148,163,184,0.18)",
        borderwidth=1,
        font=dict(size=11, color="#CBD5E1"),
    )
    existing_legend = fig.layout.legend.to_plotly_json() if fig.layout.legend else {}
    legend_cfg.update(existing_legend)

    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#E2E8F0", size=12),
        title_font=dict(size=15, color="#F8FAFC"),
        legend=legend_cfg,
        margin=dict(l=16, r=16, t=56, b=24),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#38BDF8",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zerolinecolor="rgba(148,163,184,0.18)",
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zerolinecolor="rgba(148,163,184,0.18)",
    )
    return fig


def fmt_currency(value: float, decimals: int = 0) -> str:
    """Format monetary values cleanly with $ and thousands separators."""
    if decimals == 0:
        return f"${value:,.0f}"
    return f"${value:,.{decimals}f}"


def fmt_compact_currency(value: float) -> str:
    """Format large currency amounts compactly (e.g. $1.42M, $245.3K)."""
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{sign}${abs_val / 1_000:.1f}K"
    return f"{sign}${abs_val:.0f}"
