"""Executive E-Commerce Customer Churn & RFM Segmentation Dashboard."""

from __future__ import annotations

import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import simulate_retention_roi
from src.utils import (
    DB_PATH,
    MODEL_ARTIFACTS_PATH,
    MODEL_METADATA_PATH,
    SEGMENT_COLORS,
    SEGMENTS_ORDER,
    apply_executive_plotly_theme,
    fmt_compact_currency,
    fmt_currency,
)

st.set_page_config(
    page_title="RetentionIQ | E-Commerce Churn & RFM Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global Executive Dark Styling */
    .stApp {
        background: radial-gradient(circle at top right, #111c33 0%, #0b0f19 48%, #070a12 100%);
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1525 0%, #090D16 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        max-width: 1520px;
    }
    /* Prevent multi-chart columns from squeezing Plotly subplots below readable width */
    @media (max-width: 1200px) {
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPlotlyChart"]) {
            flex-wrap: wrap !important;
        }
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPlotlyChart"]) > div[data-testid="stColumn"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
    }
    /* Executive Header Banner */
    .exec-header {
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(15, 31, 56, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .exec-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .exec-subtitle {
        font-size: 0.90rem;
        color: #94A3B8;
        margin-top: 0.3rem;
    }
    /* Glassmorphic KPI Cards */
    .kpi-card {
        background: linear-gradient(160deg, rgba(22, 32, 51, 0.90), rgba(13, 19, 33, 0.95));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid var(--kpi-accent, #38BDF8);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.80rem;
        color: #CBD5E1;
        margin-top: 0.45rem;
    }
    .section-card {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 1rem;
    }
    /* Sleek Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.72);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.14);
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 8px;
        padding: 0 18px;
        color: #94A3B8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0284C7, #2563EB) !important;
        color: #FFFFFF !important;
    }
    .sidebar-badge {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.8rem 0.9rem;
        font-size: 0.80rem;
        color: #CBD5E1;
        line-height: 1.55;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, delta: str, accent: str = "#38BDF8") -> None:
    """Render an executive glassmorphic KPI metric card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading analytics warehouse...")
def load_dashboard_data() -> dict:
    """Load processed tables and ML artifacts from SQLite & joblib."""
    if not DB_PATH.exists() or not MODEL_ARTIFACTS_PATH.exists():
        raise FileNotFoundError(
            "Pipeline artifacts not found. Run `python -m src.generate_data`, "
            "`python -m src.pipeline`, and `python -m src.model` first."
        )

    with sqlite3.connect(DB_PATH) as conn:
        tx_df = pd.read_sql_query(
            """
            SELECT
                InvoiceNo,
                Category,
                Quantity,
                InvoiceDate,
                order_month,
                UnitPrice,
                line_revenue,
                is_return,
                CustomerID,
                Country
            FROM clean_transactions
            """,
            conn,
            parse_dates=["InvoiceDate", "order_month"],
        )
        cust_df = pd.read_sql_query("SELECT * FROM customer_predictions", conn)
        cohort_df = pd.read_sql_query("SELECT * FROM cohort_retention", conn)
        fi_df = pd.read_sql_query("SELECT * FROM feature_importances", conn)
        audit_df = pd.read_sql_query("SELECT * FROM pipeline_audit", conn)

    artifacts = joblib.load(MODEL_ARTIFACTS_PATH)
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8")) if MODEL_METADATA_PATH.exists() else {}

    return {
        "tx": tx_df,
        "customers": cust_df,
        "cohorts": cohort_df,
        "feature_importances": fi_df,
        "audit": audit_df.iloc[0].to_dict() if not audit_df.empty else {},
        "artifacts": artifacts,
        "metadata": metadata,
    }


def main() -> None:
    try:
        data = load_dashboard_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    tx_df: pd.DataFrame = data["tx"]
    cust_df: pd.DataFrame = data["customers"]
    cohort_df: pd.DataFrame = data["cohorts"]
    fi_df: pd.DataFrame = data["feature_importances"]
    audit: dict = data["audit"]
    artifacts: dict = data["artifacts"]
    metadata: dict = data["metadata"]

    # --- Header ---
    snapshot_label = metadata.get("snapshot_date", "N/A")
    best_model_name = metadata.get("best_model", artifacts.get("best_model_name", "Calibrated Random Forest"))
    st.markdown(
        f"""
        <div class="exec-header">
            <div class="exec-title">RetentionIQ — E-Commerce Churn & RFM Executive Suite</div>
            <div class="exec-subtitle">
                End-to-End SQL Cohort Warehouse, K-Means RFM Segmentation & Calibrated Predictive Churn Engine
                &nbsp;|&nbsp; Snapshot Date: <b>{snapshot_label}</b> &nbsp;|&nbsp; Active Model: <b>{best_model_name}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Sidebar Global Filters ---
    with st.sidebar:
        st.markdown("### Global Controls")
        min_dt = tx_df["InvoiceDate"].min().date()
        max_dt = tx_df["InvoiceDate"].max().date()

        date_range = st.date_input(
            "Transaction Date Range",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
        )
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        else:
            start_dt = pd.Timestamp(min_dt)
            end_dt = pd.Timestamp(max_dt) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

        available_segments = [s for s in SEGMENTS_ORDER if s in cust_df["segment"].unique()]
        selected_segments = st.multiselect(
            "Customer Segments",
            options=available_segments,
            default=available_segments,
        )
        if not selected_segments:
            selected_segments = available_segments

        churn_threshold = st.slider(
            "Churn Risk Threshold (%)",
            min_value=10,
            max_value=95,
            value=50,
            step=5,
            help="Customers with predicted churn probability >= threshold are flagged as High Risk.",
        )

        st.markdown("---")
        st.markdown("### Data & Model Health")
        best_key = "random_forest" if "Random Forest" in best_model_name else "logistic_regression"
        best_auc = artifacts["metrics"][best_key]["roc_auc"]
        st.markdown(
            f"""
            <div class="sidebar-badge">
                <b>Raw Rows Ingested:</b> {int(audit.get('raw_rows', 0)):,}<br>
                <b>Clean Transactions:</b> {int(audit.get('clean_rows', 0)):,}<br>
                <b>Duplicates Stripped:</b> {int(audit.get('duplicate_rows_removed', 0)):,}<br>
                <b>Missing IDs Dropped:</b> {int(audit.get('missing_customer_rows', 0)):,}<br>
                <b>K-Means Silhouette:</b> {audit.get('kmeans_silhouette_score', 0):.3f}<br>
                <b>Holdout ROC-AUC:</b> {best_auc:.3f}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Apply Global Filters ---
    filtered_cust = cust_df[cust_df["segment"].isin(selected_segments)].copy()
    filtered_tx = tx_df[
        (tx_df["InvoiceDate"] >= start_dt)
        & (tx_df["InvoiceDate"] <= end_dt)
        & (tx_df["CustomerID"].isin(filtered_cust["CustomerID"]))
    ].copy()

    high_risk_cust = filtered_cust[filtered_cust["churn_probability"] >= churn_threshold]

    # --- 4 Executive Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Executive Overview",
            "2. RFM & Cohort Analysis",
            "3. Churn Risk & Drivers",
            "4. Retention Strategy Simulator",
        ]
    )

    # =========================================================================
    # TAB 1: EXECUTIVE OVERVIEW
    # =========================================================================
    with tab1:
        total_net_rev = float(filtered_tx["line_revenue"].sum())
        gross_rev = float(filtered_tx.loc[filtered_tx["is_return"] == 0, "line_revenue"].sum())
        returns_abs = float(abs(filtered_tx.loc[filtered_tx["is_return"] == 1, "line_revenue"].sum()))
        return_pct = (returns_abs / gross_rev * 100.0) if gross_rev > 0 else 0.0

        active_customers_in_window = int(filtered_tx.loc[filtered_tx["is_return"] == 0, "CustomerID"].nunique())
        total_selected_customers = len(filtered_cust)

        churn_rate_90d = float(filtered_cust["is_churned_90d"].mean() * 100.0) if len(filtered_cust) else 0.0
        avg_pred_prob = float(filtered_cust["churn_probability"].mean()) if len(filtered_cust) else 0.0

        rev_at_risk_threshold = float(high_risk_cust["revenue_at_risk"].sum())
        n_high_risk = len(high_risk_cust)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Total Net Revenue",
                fmt_compact_currency(total_net_rev),
                f"Gross {fmt_compact_currency(gross_rev)} • Returns {return_pct:.1f}%",
                accent="#10B981",
            )
        with k2:
            pct_active = (active_customers_in_window / max(total_selected_customers, 1)) * 100.0
            render_kpi_card(
                "Active Customers",
                f"{active_customers_in_window:,}",
                f"Of {total_selected_customers:,} in selected segments ({pct_active:.1f}%)",
                accent="#38BDF8",
            )
        with k3:
            render_kpi_card(
                "Overall Churn Rate (90d)",
                f"{churn_rate_90d:.1f}%",
                f"Avg ML Churn Probability: {avg_pred_prob:.1f}%",
                accent="#F59E0B",
            )
        with k4:
            render_kpi_card(
                f"Revenue at Risk (≥{churn_threshold}%)",
                fmt_compact_currency(rev_at_risk_threshold),
                f"{n_high_risk:,} high-risk customers flagged",
                accent="#EF4444",
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1.35, 1.0])

        with col_left:
            monthly_df = (
                filtered_tx.groupby("order_month", as_index=False)
                .agg(
                    net_revenue=("line_revenue", "sum"),
                    orders=("InvoiceNo", lambda s: s[filtered_tx.loc[s.index, "is_return"] == 0].nunique()),
                    active_buyers=("CustomerID", lambda s: s[filtered_tx.loc[s.index, "is_return"] == 0].nunique()),
                )
                .sort_values("order_month")
            )
            monthly_df["rolling_3m"] = monthly_df["net_revenue"].rolling(3, min_periods=1).mean()

            fig_rev = go.Figure()
            fig_rev.add_trace(
                go.Scatter(
                    x=monthly_df["order_month"],
                    y=monthly_df["net_revenue"],
                    name="Monthly Net Revenue",
                    mode="lines+markers",
                    line=dict(color="#38BDF8", width=2.8),
                    marker=dict(size=6, color="#38BDF8"),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.14)",
                    customdata=np.stack([monthly_df["orders"], monthly_df["active_buyers"]], axis=-1),
                    hovertemplate=(
                        "<b>%{x|%b %Y}</b><br>"
                        "Net Revenue: $%{y:,.0f}<br>"
                        "Completed Orders: %{customdata[0]:,}<br>"
                        "Active Buyers: %{customdata[1]:,}<extra></extra>"
                    ),
                )
            )
            fig_rev.add_trace(
                go.Scatter(
                    x=monthly_df["order_month"],
                    y=monthly_df["rolling_3m"],
                    name="3-Month Moving Avg",
                    mode="lines",
                    line=dict(color="#10B981", width=2.2, dash="dash"),
                    hovertemplate="3M Avg: $%{y:,.0f}<extra></extra>",
                )
            )
            fig_rev.update_layout(
                title="Monthly Net Revenue Trend & Momentum",
                xaxis_title="Month",
                yaxis_title="Net Revenue ($)",
                yaxis_tickprefix="$",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            apply_executive_plotly_theme(fig_rev, height=420)
            st.plotly_chart(fig_rev, width="stretch")

        with col_right:
            treemap_metric = st.radio(
                "Treemap Size Metric",
                options=["Predicted 12M LTV", "Historical Net Revenue", "Customer Count"],
                horizontal=True,
                key="treemap_metric_radio",
            )
            seg_summary = (
                filtered_cust.groupby("segment", as_index=False)
                .agg(
                    customers=("CustomerID", "count"),
                    historical_revenue=("monetary", "sum"),
                    predicted_ltv=("predicted_ltv", "sum"),
                    avg_churn_prob=("churn_probability", "mean"),
                    revenue_at_risk=("revenue_at_risk", "sum"),
                )
            )
            size_col = {
                "Predicted 12M LTV": "predicted_ltv",
                "Historical Net Revenue": "historical_revenue",
                "Customer Count": "customers",
            }[treemap_metric]
            seg_summary[size_col] = seg_summary[size_col].clip(lower=1)

            fig_tree = px.treemap(
                seg_summary,
                path=["segment"],
                values=size_col,
                color="segment",
                color_discrete_map=SEGMENT_COLORS,
                custom_data=["customers", "historical_revenue", "predicted_ltv", "avg_churn_prob", "revenue_at_risk"],
                title=f"Customer Segment Distribution (by {treemap_metric})",
            )
            fig_tree.update_traces(
                texttemplate="<b>%{label}</b><br>%{percentRoot:.1%}",
                textfont=dict(size=13, color="#F8FAFC"),
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Customers: %{customdata[0]:,}<br>"
                    "Historical Spend: $%{customdata[1]:,.0f}<br>"
                    "Predicted 12M LTV: $%{customdata[2]:,.0f}<br>"
                    "Avg Churn Risk: %{customdata[3]:.1f}%<br>"
                    "Revenue at Risk: $%{customdata[4]:,.0f}<extra></extra>"
                ),
            )
            apply_executive_plotly_theme(fig_tree, height=372)
            st.plotly_chart(fig_tree, width="stretch")

        # Category Breakdown Row
        cat_df = (
            filtered_tx.groupby("Category", as_index=False)
            .agg(
                net_revenue=("line_revenue", "sum"),
                orders=("InvoiceNo", lambda s: s[filtered_tx.loc[s.index, "is_return"] == 0].nunique()),
            )
            .sort_values("net_revenue", ascending=True)
        )
        fig_cat = px.bar(
            cat_df,
            x="net_revenue",
            y="Category",
            orientation="h",
            text=cat_df["net_revenue"].map(fmt_compact_currency),
            color="net_revenue",
            color_continuous_scale=["#1E3A8A", "#0284C7", "#10B981"],
            title="Net Revenue by Product Category (Filtered Date Range & Segments)",
        )
        fig_cat.update_traces(textposition="outside", hovertemplate="<b>%{y}</b><br>Net Revenue: $%{x:,.0f}<extra></extra>")
        fig_cat.update_layout(
            coloraxis_showscale=False,
            xaxis_title="Net Revenue ($)",
            yaxis_title="",
            xaxis_range=[0, float(cat_df["net_revenue"].max()) * 1.14] if not cat_df.empty else None,
        )
        apply_executive_plotly_theme(fig_cat, height=280)
        st.plotly_chart(fig_cat, width="stretch")

    # =========================================================================
    # TAB 2: RFM & COHORT ANALYSIS
    # =========================================================================
    with tab2:
        c_top_l, c_top_r = st.columns([1.15, 1.0])

        with c_top_l:
            plot_mode = st.radio(
                "RFM Visualization Mode",
                options=["3D RFM Cube", "2D: Recency vs Monetary", "2D: Frequency vs Monetary"],
                horizontal=True,
                key="rfm_plot_mode",
            )
            sample_n = min(2500, len(filtered_cust))
            rfm_plot_df = filtered_cust.sample(sample_n, random_state=42) if len(filtered_cust) > sample_n else filtered_cust

            if plot_mode == "3D RFM Cube":
                fig_rfm = px.scatter_3d(
                    rfm_plot_df,
                    x="recency_days",
                    y="frequency",
                    z="monetary",
                    color="segment",
                    color_discrete_map=SEGMENT_COLORS,
                    category_orders={"segment": SEGMENTS_ORDER},
                    opacity=0.72,
                    hover_data={
                        "CustomerID": True,
                        "churn_probability": ":.1f",
                        "predicted_ltv": ":,.0f",
                    },
                    title=f"3D RFM Customer Landscape ({sample_n:,} sampled customers)",
                )
                fig_rfm.update_traces(marker=dict(size=3.5))
                fig_rfm.update_layout(
                    scene=dict(
                        xaxis_title="Recency (Days)",
                        yaxis_title="Frequency (Orders)",
                        zaxis_title="Monetary ($)",
                        bgcolor="rgba(17,24,39,0.55)",
                    ),
                    scene_camera=dict(eye=dict(x=1.7, y=1.7, z=1.35)),
                )
            elif plot_mode == "2D: Recency vs Monetary":
                fig_rfm = px.scatter(
                    rfm_plot_df,
                    x="recency_days",
                    y="monetary",
                    color="segment",
                    color_discrete_map=SEGMENT_COLORS,
                    category_orders={"segment": SEGMENTS_ORDER},
                    opacity=0.68,
                    hover_data=["CustomerID", "frequency", "churn_probability", "predicted_ltv"],
                    title="Recency vs. Monetary Value by Segment",
                )
                fig_rfm.update_layout(xaxis_title="Recency (Days Since Last Order)", yaxis_title="Net Monetary ($)")
            else:
                fig_rfm = px.scatter(
                    rfm_plot_df,
                    x="frequency",
                    y="monetary",
                    color="segment",
                    color_discrete_map=SEGMENT_COLORS,
                    category_orders={"segment": SEGMENTS_ORDER},
                    opacity=0.68,
                    hover_data=["CustomerID", "recency_days", "churn_probability", "predicted_ltv"],
                    title="Order Frequency vs. Monetary Value by Segment",
                )
                fig_rfm.update_layout(xaxis_title="Completed Orders (Frequency)", yaxis_title="Net Monetary ($)")

            apply_executive_plotly_theme(fig_rfm, height=450)
            st.plotly_chart(fig_rfm, width="stretch")

        with c_top_r:
            st.markdown("#### Segment Breakdown Summary")
            seg_table = (
                filtered_cust.groupby("segment", as_index=False)
                .agg(
                    Customers=("CustomerID", "count"),
                    Avg_Recency=("recency_days", "mean"),
                    Avg_Frequency=("frequency", "mean"),
                    Avg_Monetary=("monetary", "mean"),
                    Avg_Churn_Pct=("churn_probability", "mean"),
                    Total_LTV=("predicted_ltv", "sum"),
                    Rev_at_Risk=("revenue_at_risk", "sum"),
                )
            )
            seg_table["Share %"] = (seg_table["Customers"] / max(len(filtered_cust), 1) * 100.0).round(1)
            seg_table = seg_table[
                [
                    "segment",
                    "Customers",
                    "Share %",
                    "Avg_Recency",
                    "Avg_Frequency",
                    "Avg_Monetary",
                    "Avg_Churn_Pct",
                    "Total_LTV",
                    "Rev_at_Risk",
                ]
            ].sort_values("Total_LTV", ascending=False)

            st.dataframe(
                seg_table,
                width="stretch",
                hide_index=True,
                height=240,
                column_config={
                    "segment": st.column_config.TextColumn("Segment"),
                    "Customers": st.column_config.NumberColumn("Customers", format="%d"),
                    "Share %": st.column_config.NumberColumn("Share %", format="%.1f%%"),
                    "Avg_Recency": st.column_config.NumberColumn("Avg Recency (d)", format="%.1f"),
                    "Avg_Frequency": st.column_config.NumberColumn("Avg Freq", format="%.1f"),
                    "Avg_Monetary": st.column_config.NumberColumn("Avg Spend", format="$%,.0f"),
                    "Avg_Churn_Pct": st.column_config.NumberColumn("Churn Risk", format="%.1f%%"),
                    "Total_LTV": st.column_config.NumberColumn("12M LTV", format="$%,.0f"),
                    "Rev_at_Risk": st.column_config.NumberColumn("Rev at Risk", format="$%,.0f"),
                },
            )

            # Segment Churn Risk Violin/Box comparison
            fig_box = px.box(
                filtered_cust,
                x="segment",
                y="churn_probability",
                color="segment",
                color_discrete_map=SEGMENT_COLORS,
                category_orders={"segment": SEGMENTS_ORDER},
                title="Churn Probability Distribution by Segment",
            )
            fig_box.update_layout(
                showlegend=False,
                xaxis_title="",
                yaxis_title="Churn Risk (%)",
                xaxis=dict(tickangle=-18),
            )
            apply_executive_plotly_theme(fig_box, height=280)
            st.plotly_chart(fig_box, width="stretch")

        # Cohort Retention Heatmap
        st.markdown("#### Monthly Acquisition Cohort Retention Matrix (Months 0–12)")
        pivot_ret = cohort_df.pivot(index="cohort_month", columns="cohort_index", values="retention_pct").sort_index()
        pivot_cnt = cohort_df.pivot(index="cohort_month", columns="cohort_index", values="active_customers").sort_index()
        cohort_sizes = cohort_df.groupby("cohort_month")["cohort_size"].max().reindex(pivot_ret.index)

        y_labels = [f"{m} (n={int(cohort_sizes.loc[m]):,})" for m in pivot_ret.index]
        x_labels = [f"M{int(c)}" for c in pivot_ret.columns]

        z_vals = pivot_ret.to_numpy(dtype=float)
        text_matrix = np.where(np.isnan(z_vals), "", np.vectorize(lambda v: f"{v:.0f}%")(np.nan_to_num(z_vals)))
        custom_cnt = np.nan_to_num(pivot_cnt.to_numpy(dtype=float), nan=0.0)

        fig_cohort = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                text=text_matrix,
                texttemplate="%{text}",
                textfont=dict(size=11, color="#F8FAFC"),
                customdata=custom_cnt,
                colorscale=[
                    [0.0, "#0F172A"],
                    [0.25, "#1E3A5F"],
                    [0.55, "#0284C7"],
                    [0.80, "#0D9488"],
                    [1.0, "#10B981"],
                ],
                zmin=0,
                zmax=100,
                colorbar=dict(title="Retention %", ticksuffix="%"),
                hovertemplate=(
                    "<b>Cohort %{y}</b><br>"
                    "Period: %{x}<br>"
                    "Retention: %{z:.1f}%<br>"
                    "Active Customers: %{customdata:,.0f}<extra></extra>"
                ),
            )
        )
        fig_cohort.update_layout(
            xaxis_title="Months Since First Purchase",
            yaxis_title="Acquisition Cohort",
            yaxis=dict(autorange="reversed"),
        )
        apply_executive_plotly_theme(fig_cohort, height=560)
        st.plotly_chart(fig_cohort, width="stretch")

    # =========================================================================
    # TAB 3: CHURN RISK & DRIVERS
    # =========================================================================
    with tab3:
        lr_m = artifacts["metrics"]["logistic_regression"]
        rf_m = artifacts["metrics"]["random_forest"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Random Forest ROC-AUC",
                f"{rf_m['roc_auc']:.3f}",
                f"LR ROC-AUC: {lr_m['roc_auc']:.3f} (Stratified Holdout)",
                accent="#10B981",
            )
        with m2:
            render_kpi_card(
                "Precision / Recall (RF)",
                f"{rf_m['precision']*100:.1f}% / {rf_m['recall']*100:.1f}%",
                f"F1 Score: {rf_m['f1']:.3f}",
                accent="#38BDF8",
            )
        with m3:
            render_kpi_card(
                "Precision / Recall (LR)",
                f"{lr_m['precision']*100:.1f}% / {lr_m['recall']*100:.1f}%",
                f"F1 Score: {lr_m['f1']:.3f}",
                accent="#A78BFA",
            )
        with m4:
            render_kpi_card(
                "Calibration Brier Score",
                f"{rf_m['brier_score']:.4f}",
                f"LR Brier: {lr_m['brier_score']:.4f} (Lower is better)",
                accent="#F59E0B",
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        c_roc, c_fi = st.columns([1.0, 1.25])

        with c_roc:
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=rf_m["roc_fpr"],
                    y=rf_m["roc_tpr"],
                    mode="lines",
                    name=f"Calibrated Random Forest (AUC={rf_m['roc_auc']:.3f})",
                    line=dict(color="#10B981", width=3),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=lr_m["roc_fpr"],
                    y=lr_m["roc_tpr"],
                    mode="lines",
                    name=f"Calibrated Logistic Reg (AUC={lr_m['roc_auc']:.3f})",
                    line=dict(color="#38BDF8", width=2.5),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline (AUC=0.500)",
                    line=dict(color="#64748B", width=1.5, dash="dash"),
                )
            )
            fig_roc.update_layout(
                title="Model Discrimination (Holdout ROC Curves)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                legend=dict(x=0.98, y=0.04, xanchor="right", yanchor="bottom"),
            )
            apply_executive_plotly_theme(fig_roc, height=390)
            st.plotly_chart(fig_roc, width="stretch")

        with c_fi:
            imp_source = st.radio(
                "Driver Attribution View",
                options=["Random Forest Feature Importance", "Logistic Regression Standardized Weights"],
                horizontal=True,
                key="fi_source_radio",
            )
            imp_col = "rf_importance" if "Random Forest" in imp_source else "lr_normalized_weight"
            fi_sorted = fi_df.sort_values(imp_col, ascending=True)

            fig_fi = px.bar(
                fi_sorted,
                x=imp_col,
                y="label",
                orientation="h",
                text=(fi_sorted[imp_col] * 100).round(1).astype(str) + "%",
                color=imp_col,
                color_continuous_scale=["#1E3A8A", "#38BDF8", "#10B981"],
                title="Top Behavioral Drivers of 90-Day Customer Churn",
            )
            fig_fi.update_traces(textposition="outside")
            fig_fi.update_layout(
                coloraxis_showscale=False,
                xaxis_title="Relative Importance Share",
                yaxis_title="",
                xaxis_tickformat=".0%",
                xaxis_range=[0, float(fi_sorted[imp_col].max()) * 1.18] if not fi_sorted.empty else None,
            )
            apply_executive_plotly_theme(fig_fi, height=342)
            st.plotly_chart(fig_fi, width="stretch")

        # Searchable / Sortable At-Risk High-LTV Customer Table
        st.markdown(f"#### Top At-Risk High-LTV Customers (Churn Risk ≥ {churn_threshold}%)")
        f1, f2, f3 = st.columns([1.4, 1.0, 0.8])
        with f1:
            search_query = st.text_input(
                "Search by Customer ID, Country, or Category",
                placeholder="e.g., CUST_00124, United States, Electronics...",
            )
        with f2:
            sort_col_label = st.selectbox(
                "Sort Customers By",
                options=["Revenue at Risk", "Predicted 12M LTV", "Churn Probability (%)", "Historical Spend ($)"],
            )
        with f3:
            max_rows_show = st.selectbox("Rows to Display", options=[50, 100, 250, 500], index=1)

        sort_map = {
            "Revenue at Risk": "revenue_at_risk",
            "Predicted 12M LTV": "predicted_ltv",
            "Churn Probability (%)": "churn_probability",
            "Historical Spend ($)": "monetary",
        }

        at_risk_table = high_risk_cust.copy()
        if search_query.strip():
            q = search_query.strip().lower()
            at_risk_table = at_risk_table[
                at_risk_table["CustomerID"].str.lower().str.contains(q, na=False)
                | at_risk_table["country"].str.lower().str.contains(q, na=False)
                | at_risk_table["favorite_category"].str.lower().str.contains(q, na=False)
                | at_risk_table["segment"].str.lower().str.contains(q, na=False)
            ]

        at_risk_table = at_risk_table.sort_values(sort_map[sort_col_label], ascending=False)
        export_cols = [
            "CustomerID",
            "segment",
            "country",
            "favorite_category",
            "recency_days",
            "frequency",
            "monetary",
            "churn_probability",
            "predicted_ltv",
            "revenue_at_risk",
            "return_rate",
        ]
        display_df = at_risk_table[export_cols].head(max_rows_show)

        c_info, c_dl = st.columns([3, 1])
        with c_info:
            st.caption(
                f"Showing top {len(display_df):,} of {len(at_risk_table):,} customers matching risk ≥ {churn_threshold}%."
            )
        with c_dl:
            csv_bytes = at_risk_table[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered CSV",
                data=csv_bytes,
                file_name=f"at_risk_customers_ge_{churn_threshold}pct.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            height=380,
            column_config={
                "CustomerID": st.column_config.TextColumn("Customer ID"),
                "segment": st.column_config.TextColumn("Segment"),
                "country": st.column_config.TextColumn("Country"),
                "favorite_category": st.column_config.TextColumn("Top Category"),
                "recency_days": st.column_config.NumberColumn("Recency (d)", format="%d"),
                "frequency": st.column_config.NumberColumn("Orders", format="%d"),
                "monetary": st.column_config.NumberColumn("Net Spend", format="$%,.2f"),
                "churn_probability": st.column_config.ProgressColumn(
                    "Churn Risk (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "predicted_ltv": st.column_config.NumberColumn("12M LTV", format="$%,.2f"),
                "revenue_at_risk": st.column_config.NumberColumn("Rev at Risk", format="$%,.2f"),
                "return_rate": st.column_config.NumberColumn("Return Rate", format="%.1%"),
            },
        )

    # =========================================================================
    # TAB 4: RETENTION STRATEGY SIMULATOR
    # =========================================================================
    with tab4:
        st.markdown("#### Campaign Parameter Simulator")
        s1, s2, s3, s4 = st.columns([1.2, 1.0, 1.0, 1.0])

        with s1:
            sim_target_options = ["All Segments"] + available_segments
            default_idx = sim_target_options.index("At-Risk High Value") if "At-Risk High Value" in sim_target_options else 0
            target_segment = st.selectbox(
                "Target Segment",
                options=sim_target_options,
                index=default_idx,
                key="sim_target_segment",
            )
        with s2:
            discount_pct = st.slider(
                "Offer Discount (%)",
                min_value=0,
                max_value=45,
                value=15,
                step=1,
                key="sim_discount_pct",
            )
        with s3:
            campaign_cost = st.slider(
                "Campaign Cost / User ($)",
                min_value=0,
                max_value=50,
                value=5,
                step=1,
                key="sim_campaign_cost",
            )
        with s4:
            winback_rate = st.slider(
                "Expected Win-Back Rate (%)",
                min_value=5,
                max_value=75,
                value=25,
                step=1,
                key="sim_winback_rate",
            )

        apply_thresh = st.checkbox(
            f"Restrict campaign only to customers above sidebar Churn Risk Threshold (≥ {churn_threshold}%)",
            value=False,
            key="sim_apply_thresh",
        )
        min_risk_arg = float(churn_threshold) if apply_thresh else 0.0

        sim_result = simulate_retention_roi(
            df=filtered_cust,
            target_segments=target_segment,
            discount_pct=float(discount_pct),
            campaign_cost_per_user=float(campaign_cost),
            expected_winback_rate=float(winback_rate),
            min_churn_risk_pct=min_risk_arg,
        )

        # Simulator KPIs
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card(
                "Targeted Customers",
                f"{sim_result['targeted_customers']:,}",
                f"Pool Rev at Risk: {fmt_compact_currency(sim_result['revenue_at_risk'])}",
                accent="#38BDF8",
            )
        with r2:
            render_kpi_card(
                "Gross Recovered Revenue",
                fmt_compact_currency(sim_result["gross_recovered"]),
                f"At {winback_rate}% expected win-back rate",
                accent="#A78BFA",
            )
        with r3:
            render_kpi_card(
                "Total Campaign Cost",
                fmt_compact_currency(sim_result["total_cost"]),
                f"Discount {fmt_compact_currency(sim_result['discount_cost'])} + Outreach {fmt_compact_currency(sim_result['outreach_cost'])}",
                accent="#F59E0B",
            )
        with r4:
            net_color = "#10B981" if sim_result["net_profit"] >= 0 else "#EF4444"
            render_kpi_card(
                "Projected Net Profit & ROI",
                fmt_compact_currency(sim_result["net_profit"]),
                f"ROI: {sim_result['roi_pct']:,.1f}% • Break-even Win-Back: {sim_result['breakeven_winback_pct']:.1f}%",
                accent=net_color,
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        sim_left, sim_right = st.columns(2)

        with sim_left:
            # Economics Waterfall
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["relative", "relative", "relative", "total"],
                    x=["Gross<br>Recovered", "Discount<br>Cost", "Outreach<br>Cost", "Net<br>Profit"],
                    y=[
                        sim_result["gross_recovered"],
                        -sim_result["discount_cost"],
                        -sim_result["outreach_cost"],
                        sim_result["net_profit"],
                    ],
                    text=[
                        fmt_compact_currency(sim_result["gross_recovered"]),
                        f"-{fmt_compact_currency(sim_result['discount_cost'])}",
                        f"-{fmt_compact_currency(sim_result['outreach_cost'])}",
                        fmt_compact_currency(sim_result["net_profit"]),
                    ],
                    textposition="outside",
                    increasing=dict(marker=dict(color="#10B981")),
                    decreasing=dict(marker=dict(color="#EF4444")),
                    totals=dict(marker=dict(color="#38BDF8")),
                    connector=dict(line=dict(color="rgba(148,163,184,0.35)")),
                )
            )
            wf_max = max(sim_result["gross_recovered"], sim_result["net_profit"], 100.0)
            wf_min = min(0.0, sim_result["net_profit"] * 1.15)
            fig_wf.update_layout(
                title=f"Campaign Economics Waterfall ({target_segment})",
                yaxis_title="USD ($)",
                yaxis_tickprefix="$",
                yaxis_range=[wf_min, wf_max * 1.18],
                showlegend=False,
                xaxis=dict(tickangle=0),
            )
            apply_executive_plotly_theme(fig_wf, height=390)
            st.plotly_chart(fig_wf, width="stretch")

        with sim_right:
            # Win-back Sensitivity Curve
            wb_grid = list(range(5, 76, 5))
            sens_rows = []
            for wb in wb_grid:
                res = simulate_retention_roi(
                    df=filtered_cust,
                    target_segments=target_segment,
                    discount_pct=float(discount_pct),
                    campaign_cost_per_user=float(campaign_cost),
                    expected_winback_rate=float(wb),
                    min_churn_risk_pct=min_risk_arg,
                )
                sens_rows.append(
                    {"winback_pct": wb, "net_profit": res["net_profit"], "roi_pct": res["roi_pct"]}
                )
            sens_df = pd.DataFrame(sens_rows)

            fig_sens = go.Figure()
            fig_sens.add_trace(
                go.Scatter(
                    x=sens_df["winback_pct"],
                    y=sens_df["net_profit"],
                    mode="lines+markers",
                    name="Projected Net Profit ($)",
                    line=dict(color="#10B981", width=3),
                    hovertemplate="Win-Back: %{x}%<br>Net Profit: $%{y:,.0f}<extra></extra>",
                )
            )
            fig_sens.add_vline(
                x=winback_rate,
                line_dash="dash",
                line_color="#38BDF8",
                annotation_text=f"Selected: {winback_rate}%",
                annotation_position="top right",
            )
            fig_sens.add_hline(y=0, line_dash="dot", line_color="#EF4444")
            fig_sens.update_layout(
                title="Net Profit Sensitivity to Win-Back Rate",
                xaxis_title="Expected Win-Back Rate (%)",
                yaxis_title="Net Profit ($)",
                yaxis_tickprefix="$",
            )
            apply_executive_plotly_theme(fig_sens, height=390)
            st.plotly_chart(fig_sens, width="stretch")

        # All-Segments Benchmark Table & Chart at current campaign parameters
        all_seg_sim = simulate_retention_roi(
            df=filtered_cust,
            target_segments="All Segments",
            discount_pct=float(discount_pct),
            campaign_cost_per_user=float(campaign_cost),
            expected_winback_rate=float(winback_rate),
            min_churn_risk_pct=min_risk_arg,
        )["segment_breakdown"]

        if not all_seg_sim.empty:
            st.markdown("#### Cross-Segment ROI Comparison (At Current Offer Parameters)")
            fig_seg_roi = px.bar(
                all_seg_sim,
                x="segment",
                y="net_profit",
                color="roi_pct",
                text=all_seg_sim["net_profit"].map(fmt_compact_currency),
                color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
                custom_data=["targeted_customers", "gross_recovered", "total_cost", "roi_pct"],
                title="Projected Net Profit & ROI % by Segment",
            )
            fig_seg_roi.update_traces(
                textposition="outside",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Targeted Users: %{customdata[0]:,}<br>"
                    "Gross Recovered: $%{customdata[1]:,.0f}<br>"
                    "Total Cost: $%{customdata[2]:,.0f}<br>"
                    "Net Profit: $%{y:,.0f}<br>"
                    "ROI: %{customdata[3]:.1f}%<extra></extra>"
                ),
            )
            max_np = float(all_seg_sim["net_profit"].max()) if not all_seg_sim.empty else 100.0
            min_np = float(all_seg_sim["net_profit"].min()) if not all_seg_sim.empty else 0.0
            fig_seg_roi.update_layout(
                xaxis_title="",
                yaxis_title="Net Profit ($)",
                yaxis_tickprefix="$",
                yaxis_range=[min(0.0, min_np * 1.15), max(100.0, max_np * 1.18)],
                coloraxis_colorbar=dict(title="ROI %", thickness=12, len=0.75),
            )
            apply_executive_plotly_theme(fig_seg_roi, height=340)
            st.plotly_chart(fig_seg_roi, width="stretch")

            st.dataframe(
                all_seg_sim,
                width="stretch",
                hide_index=True,
                column_config={
                    "segment": st.column_config.TextColumn("Segment"),
                    "targeted_customers": st.column_config.NumberColumn("Targeted Users", format="%d"),
                    "revenue_at_risk": st.column_config.NumberColumn("Rev at Risk", format="$%,.0f"),
                    "gross_recovered": st.column_config.NumberColumn("Gross Recovered", format="$%,.0f"),
                    "discount_cost": st.column_config.NumberColumn("Discount Cost", format="$%,.0f"),
                    "outreach_cost": st.column_config.NumberColumn("Outreach Cost", format="$%,.0f"),
                    "total_cost": st.column_config.NumberColumn("Total Cost", format="$%,.0f"),
                    "net_profit": st.column_config.NumberColumn("Net Profit", format="$%,.0f"),
                    "roi_pct": st.column_config.NumberColumn("ROI %", format="%.1f%%"),
                },
            )


if __name__ == "__main__":
    main()
