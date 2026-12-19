"""
Overview View Module
Renders the executive summary dashboard:
KPI cards, monthly trend line, profitability distribution donut,
product-wise profit bar chart, and top profitable products table.
"""

import streamlit as st
import pandas as pd
from analysis.profit_analysis import (
    compute_overview_kpis,
    aggregate_product_performance,
    get_monthly_profit_trend
)
from visualization.charts import (
    create_monthly_profit_trend,
    create_product_profit_bar_chart,
    create_profitability_donut_chart
)


def render_overview(df: pd.DataFrame, reg_metrics: dict, clf_metrics: dict):
    """Renders the executive business overview page."""
    st.subheader("Business Executive Overview")

    # 1. Compute KPIs
    kpis = compute_overview_kpis(df)
    prod_perf = aggregate_product_performance(df)
    trend_df = get_monthly_profit_trend(df)

    # 2. Render Top KPI Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Total Revenue",
            value=f"${kpis['total_revenue']:,.2f}",
            delta=f"{kpis['total_quantity']:,} units"
        )
    with col2:
        st.metric(
            label="Total Profit",
            value=f"${kpis['total_profit']:,.2f}",
            delta=f"{kpis['profit_margin']:.1f}% margin"
        )
    with col3:
        st.metric(
            label="Profit Margin",
            value=f"{kpis['profit_margin']:.1f}%",
            delta="Overall Health"
        )
    with col4:
        st.metric(
            label="Total Products",
            value=kpis['total_products'],
            delta=f"{df['Category'].nunique()} categories"
        )

    st.markdown("---")

    # 3. Model Accuracy Status Strip
    if reg_metrics and clf_metrics:
        r_col, c_col = st.columns(2)
        with r_col:
            st.info(f"**Regression Engine**: Linear Regression (R² Score: **{reg_metrics.get('r2_score', 0):.2f}**, MAE: **${reg_metrics.get('mae', 0):,.2f}**)")
        with c_col:
            st.success(f"**Classifier Engine**: Random Forest (Accuracy: **{clf_metrics.get('accuracy', 0)*100:.1f}%**, F1: **{clf_metrics.get('f1_score', 0):.2f}**)")

    # 4. Charts Section
    c1, c2 = st.columns([3, 2])
    with c1:
        if not trend_df.empty:
            fig_trend = create_monthly_profit_trend(trend_df)
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("Upload dataset with a Date column to view monthly profit trends.")

    with c2:
        fig_donut = create_profitability_donut_chart(prod_perf)
        st.plotly_chart(fig_donut, use_container_width=True)

    # 5. Product Profit Comparison Bar Chart
    st.markdown("### Product Performance Ranking")
    fig_bar = create_product_profit_bar_chart(prod_perf)
    st.plotly_chart(fig_bar, use_container_width=True)

    # 6. Top Profitable Products Table
    st.markdown("### Top Profitable Products Summary")
    display_df = prod_perf.copy()
    display_df = display_df.rename(columns={
        "Units_Sold": "Quantity Sold",
        "Avg_Selling_Price": "Avg Price ($)",
        "Avg_Unit_Cost": "Avg Cost ($)",
        "Total_Revenue": "Total Revenue ($)",
        "Total_Cost": "Total Cost ($)",
        "Total_Profit": "Total Profit ($)",
        "Profit_Margin": "Margin (%)",
        "Profitability_Tier": "Profit Tier"
    })

    st.dataframe(
        display_df.head(10).style.format({
            "Avg Price ($)": "${:,.2f}",
            "Avg Cost ($)": "${:,.2f}",
            "Total Revenue ($)": "${:,.2f}",
            "Total Cost ($)": "${:,.2f}",
            "Total Profit ($)": "${:,.2f}",
            "Margin (%)": "{:.1f}%",
            "Quantity Sold": "{:,}"
        }),
        use_container_width=True,
        hide_index=True
    )
