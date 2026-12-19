"""
Visualization Module
Generates interactive, responsive Plotly charts and Matplotlib figures
with clean, professional business dashboard styling.
"""

from typing import Dict, Any, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# Consistent Theme Color Palette
COLOR_PALETTE = {
    "primary_blue": "#1E3A8A",
    "accent_blue": "#3B82F6",
    "high_profit": "#10B981",    # Emerald Green
    "medium_profit": "#F59E0B",  # Amber/Yellow
    "low_profit": "#EF4444",     # Crimson Red
    "background": "#FFFFFF",
    "card_bg": "#F8FAFC",
    "grid": "#E2E8F0",
    "text": "#1E293B"
}

TIER_COLOR_MAP = {
    "High Profit": COLOR_PALETTE["high_profit"],
    "Medium Profit": COLOR_PALETTE["medium_profit"],
    "Low Profit": COLOR_PALETTE["low_profit"]
}


def create_monthly_profit_trend(trend_df: pd.DataFrame) -> go.Figure:
    """Creates a clean dual-line chart showing Monthly Profit and Revenue trend."""
    if trend_df.empty or "YearMonth" not in trend_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No monthly date data available for trend chart", showarrow=False)
        return fig

    fig = go.Figure()

    # Revenue trace
    fig.add_trace(go.Scatter(
        x=trend_df["YearMonth"],
        y=trend_df["Revenue"],
        name="Revenue ($)",
        mode="lines+markers",
        line=dict(color=COLOR_PALETTE["accent_blue"], width=2.5),
        marker=dict(size=6),
        hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>"
    ))

    # Profit trace
    fig.add_trace(go.Scatter(
        x=trend_df["YearMonth"],
        y=trend_df["Profit"],
        name="Profit ($)",
        mode="lines+markers",
        line=dict(color=COLOR_PALETTE["high_profit"], width=3),
        marker=dict(size=7),
        hovertemplate="<b>%{x}</b><br>Profit: $%{y:,.2f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text="Monthly Financial Trend (Revenue vs. Profit)", font=dict(size=16, color=COLOR_PALETTE["text"])),
        xaxis=dict(title="Month", showgrid=True, gridcolor=COLOR_PALETTE["grid"]),
        yaxis=dict(title="Amount ($)", showgrid=True, gridcolor=COLOR_PALETTE["grid"], tickformat="$,.0f"),
        plot_bgcolor=COLOR_PALETTE["background"],
        paper_bgcolor=COLOR_PALETTE["background"],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
        hovermode="x unified"
    )
    return fig


def create_product_profit_bar_chart(prod_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Creates a horizontal bar chart showing product-wise profit color-coded by tier."""
    df_plot = prod_df.head(top_n).sort_values("Total_Profit", ascending=True)

    colors = [TIER_COLOR_MAP.get(tier, COLOR_PALETTE["accent_blue"]) for tier in df_plot["Profitability_Tier"]]

    fig = go.Figure(go.Bar(
        x=df_plot["Total_Profit"],
        y=df_plot["Product"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=1, color="#CBD5E1")),
        text=[f"${v:,.0f}" for v in df_plot["Total_Profit"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Profit: $%{x:,.2f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text="Product-wise Profit Comparison", font=dict(size=16, color=COLOR_PALETTE["text"])),
        xaxis=dict(title="Total Profit ($)", showgrid=True, gridcolor=COLOR_PALETTE["grid"], tickformat="$,.0f"),
        yaxis=dict(title="", showgrid=False),
        plot_bgcolor=COLOR_PALETTE["background"],
        paper_bgcolor=COLOR_PALETTE["background"],
        margin=dict(l=40, r=60, t=50, b=40),
        height=400
    )
    return fig


def create_profitability_donut_chart(prod_df: pd.DataFrame) -> go.Figure:
    """Creates a donut chart displaying distribution across High, Medium, and Low Profit tiers."""
    tier_counts = prod_df["Profitability_Tier"].value_counts().reset_index()
    tier_counts.columns = ["Tier", "Count"]

    colors = [TIER_COLOR_MAP.get(t, "#94A3B8") for t in tier_counts["Tier"]]

    fig = go.Figure(go.Pie(
        labels=tier_counts["Tier"],
        values=tier_counts["Count"],
        hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Products: %{value} (%{percent})<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text="Profitability Tier Distribution", font=dict(size=16, color=COLOR_PALETTE["text"])),
        plot_bgcolor=COLOR_PALETTE["background"],
        paper_bgcolor=COLOR_PALETTE["background"],
        margin=dict(l=20, r=20, t=50, b=20),
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
    )
    return fig


def create_margin_vs_profit_scatter(prod_df: pd.DataFrame) -> go.Figure:
    """Creates a scatter plot comparing Profit Margin % vs. Total Profit."""
    fig = px.scatter(
        prod_df,
        x="Profit_Margin",
        y="Total_Profit",
        size="Units_Sold",
        color="Profitability_Tier",
        color_discrete_map=TIER_COLOR_MAP,
        hover_name="Product",
        hover_data={
            "Profit_Margin": ":.1f%",
            "Total_Profit": ":$,.2f",
            "Units_Sold": ":,",
            "Category": True,
            "Profitability_Tier": False
        },
        title="Profit Margin (%) vs. Total Profit ($)"
    )

    fig.update_layout(
        xaxis=dict(title="Profit Margin (%)", showgrid=True, gridcolor=COLOR_PALETTE["grid"]),
        yaxis=dict(title="Total Profit ($)", showgrid=True, gridcolor=COLOR_PALETTE["grid"], tickformat="$,.0f"),
        plot_bgcolor=COLOR_PALETTE["background"],
        paper_bgcolor=COLOR_PALETTE["background"],
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def create_forecast_comparison_chart(forecast_df: pd.DataFrame) -> go.Figure:
    """Creates a bar chart comparing Next Month Forecasted Profit by product."""
    df_sorted = forecast_df.sort_values("Predicted Profit ($)", ascending=True)
    colors = [TIER_COLOR_MAP.get(tier, COLOR_PALETTE["accent_blue"]) for tier in df_sorted["Predicted Tier"]]

    fig = go.Figure(go.Bar(
        x=df_sorted["Predicted Profit ($)"],
        y=df_sorted["Product"],
        orientation="h",
        marker=dict(color=colors),
        text=[f"${v:,.0f}" for v in df_sorted["Predicted Profit ($)"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Forecasted Profit: $%{x:,.2f}<br>Planned Qty: %{customdata[0]:,}<extra></extra>",
        customdata=df_sorted[["Planned Quantity"]].values
    ))

    fig.update_layout(
        title=dict(text="Next Month Expected Profit by Product", font=dict(size=16, color=COLOR_PALETTE["text"])),
        xaxis=dict(title="Expected Profit ($)", showgrid=True, gridcolor=COLOR_PALETTE["grid"], tickformat="$,.0f"),
        yaxis=dict(title=""),
        plot_bgcolor=COLOR_PALETTE["background"],
        paper_bgcolor=COLOR_PALETTE["background"],
        margin=dict(l=40, r=60, t=50, b=40),
        height=max(350, len(forecast_df) * 35)
    )
    return fig
