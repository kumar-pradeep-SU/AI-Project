"""
Product Analysis View Module
Provides product search, deep-dive financial metrics,
side-by-side product comparisons, and master catalog tables.
"""

import streamlit as st
import pandas as pd
from analysis.profit_analysis import aggregate_product_performance, search_product_details
from visualization.charts import create_margin_vs_profit_scatter, TIER_COLOR_MAP


def render_product_analysis(df: pd.DataFrame):
    """Renders the product search, deep dive, and comparative analysis view."""
    st.subheader("Product Performance & Profitability Analysis")

    prod_perf = aggregate_product_performance(df)

    if prod_perf.empty:
        st.warning("No product data available.")
        return

    # Section 1: Product Search & Deep Dive
    st.markdown("### Search & Deep Dive")
    all_products = sorted(prod_perf["Product"].unique().tolist())

    col_search, col_select = st.columns([1, 1])
    with col_search:
        search_query = st.text_input("Search Product or Category:", placeholder="e.g. Laptop, Mobile, Mouse, Audio...")
    with col_select:
        filtered_products = search_product_details(prod_perf, search_query)
        available_choices = filtered_products["Product"].tolist() if not filtered_products.empty else all_products
        selected_product = st.selectbox("Select Product to Inspect:", options=available_choices, index=0)

    # Detailed metrics for selected product
    p_row = prod_perf[prod_perf["Product"] == selected_product].iloc[0]

    tier = p_row["Profitability_Tier"]
    tier_color = TIER_COLOR_MAP.get(tier, "#3B82F6")

    st.markdown(f"""
    <div style="background-color: #F8FAFC; padding: 16px; border-radius: 8px; border-left: 6px solid {tier_color}; margin-bottom: 20px;">
        <h3 style="margin: 0; color: #1E293B;">{p_row['Product']} <span style="font-size: 14px; background: {tier_color}; color: white; padding: 3px 8px; border-radius: 4px; margin-left: 8px;">{tier}</span></h3>
        <p style="margin: 4px 0 0 0; color: #64748B;">Category: <b>{p_row['Category']}</b> | Historical Average Price: <b>${p_row['Avg_Selling_Price']:,.2f}</b> | Cost: <b>${p_row['Avg_Unit_Cost']:,.2f}</b></p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Units Sold", f"{p_row['Units_Sold']:,}")
    with m2:
        st.metric("Total Revenue", f"${p_row['Total_Revenue']:,.2f}")
    with m3:
        st.metric("Total Cost", f"${p_row['Total_Cost']:,.2f}")
    with m4:
        st.metric("Total Profit", f"${p_row['Total_Profit']:,.2f}")
    with m5:
        st.metric("Profit Margin", f"{p_row['Profit_Margin']:.1f}%")

    st.markdown("---")

    # Section 2: Side-by-Side Product Comparison
    st.markdown("### Side-by-Side Product Comparison")
    default_compare = [all_products[0], all_products[1]] if len(all_products) >= 2 else all_products
    compare_selection = st.multiselect("Select Products to Compare:", options=all_products, default=default_compare)

    if compare_selection:
        comp_df = prod_perf[prod_perf["Product"].isin(compare_selection)].copy()
        comp_display = comp_df[[
            "Product", "Category", "Units_Sold", "Avg_Selling_Price",
            "Avg_Unit_Cost", "Total_Revenue", "Total_Profit", "Profit_Margin", "Profitability_Tier"
        ]].rename(columns={
            "Units_Sold": "Units Sold",
            "Avg_Selling_Price": "Avg Price ($)",
            "Avg_Unit_Cost": "Avg Cost ($)",
            "Total_Revenue": "Revenue ($)",
            "Total_Profit": "Profit ($)",
            "Profit_Margin": "Margin (%)",
            "Profitability_Tier": "Profitability Tier"
        })

        st.dataframe(
            comp_display.style.format({
                "Avg Price ($)": "${:,.2f}",
                "Avg Cost ($)": "${:,.2f}",
                "Revenue ($)": "${:,.2f}",
                "Profit ($)": "${:,.2f}",
                "Margin (%)": "{:.1f}%",
                "Units Sold": "{:,}"
            }),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    # Section 3: Profit Margin vs. Total Profit Matrix
    st.markdown("### Margin vs. Profit Portfolio Matrix")
    fig_matrix = create_margin_vs_profit_scatter(prod_perf)
    st.plotly_chart(fig_matrix, use_container_width=True)
