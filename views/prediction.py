"""
Prediction View Module
Provides two predictive workflows:
1. Individual Product Profit Simulator (What-If analysis)
2. Next Month Profit Forecast (batch sales plan upload and multi-model inference)
"""

import streamlit as st
import pandas as pd
from preprocessing.column_mapper import detect_columns
from preprocessing.data_processor import load_file
from analysis.profit_analysis import aggregate_product_performance, forecast_next_month
from visualization.charts import create_forecast_comparison_chart, TIER_COLOR_MAP, COLOR_PALETTE


def render_prediction(df_historical: pd.DataFrame, reg_model, clf_model):
    """Renders the ML Profit Prediction and Next Month Forecasting page."""
    st.subheader("AI Machine Learning Profit Prediction")

    if not reg_model.is_trained or not clf_model.is_trained:
        st.error("Machine Learning models are not trained. Please upload historical sales data first.")
        return

    prod_perf = aggregate_product_performance(df_historical)
    all_products = sorted(prod_perf["Product"].unique().tolist())

    # Tab navigation between Individual Simulation and Batch Forecast
    tab_individual, tab_forecast = st.tabs([
        "Individual Product Profit Predictor",
        "Next Month Profit Forecast (Sales Plan)"
    ])

    # ==========================================
    # TAB 1: INDIVIDUAL PRODUCT PROFIT PREDICTION
    # ==========================================
    with tab_individual:
        st.markdown("### What-If Scenario Profit Simulator")
        st.caption("Select a product, modify planned quantities and pricing parameters, and run real-time inference using the trained Scikit-learn Multiple Linear Regression and Random Forest models.")

        c_left, c_right = st.columns([1, 1])

        with c_left:
            sel_prod = st.selectbox("Select Target Product:", options=all_products, index=0, key="sim_prod")
            prod_row = prod_perf[prod_perf["Product"] == sel_prod].iloc[0]

            default_qty = 50
            default_sp = float(prod_row["Avg_Selling_Price"])
            default_uc = float(prod_row["Avg_Unit_Cost"])

            planned_qty = st.number_input("Planned Quantity (Units):", min_value=1, max_value=100000, value=default_qty, step=5)
            planned_sp = st.number_input("Expected Selling Price ($):", min_value=0.1, value=default_sp, step=1.0)
            planned_uc = st.number_input("Unit Cost ($):", min_value=0.01, value=default_uc, step=1.0)
            planned_disc = st.slider("Promotional Discount (%):", min_value=0, max_value=50, value=0, step=1) / 100.0

            predict_btn = st.button("Predict Profit", type="primary", use_container_width=True)

        with c_right:
            st.markdown("#### Real-Time Prediction Output")
            if predict_btn or True:  # Display initial prediction by default
                infer_df = pd.DataFrame([{
                    "Selling Price": planned_sp,
                    "Quantity": planned_qty,
                    "Unit Cost": planned_uc,
                    "Discount": planned_disc,
                    "Category": prod_row["Category"]
                }])

                # Run ML Models
                predicted_profit = float(reg_model.predict(infer_df)[0])
                predicted_tier = str(clf_model.predict(infer_df)[0])

                pred_rev = round(planned_sp * (1.0 - planned_disc) * planned_qty, 2)
                pred_cost = round(planned_uc * planned_qty, 2)
                pred_margin = round((predicted_profit / pred_rev * 100.0), 2) if pred_rev > 0 else 0.0

                tier_color = TIER_COLOR_MAP.get(predicted_tier, "#3B82F6")

                st.markdown(f"""
                <div style="background-color: #F8FAFC; padding: 20px; border-radius: 10px; border: 1px solid #E2E8F0; border-left: 8px solid {tier_color};">
                    <h4 style="margin: 0; color: #1E293B;">Target Product: <b>{sel_prod}</b></h4>
                    <p style="margin: 4px 0 16px 0; color: #64748B;">Category: {prod_row['Category']} | Model: Multiple Linear Regression + Random Forest</p>
                    
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px;">
                        <div>
                            <span style="font-size: 12px; color: #64748B;">Predicted Profit</span>
                            <h2 style="margin: 0; color: {COLOR_PALETTE.get('high_profit' if predicted_profit > 0 else 'low_profit', '#10B981')};">${predicted_profit:,.2f}</h2>
                        </div>
                        <div>
                            <span style="font-size: 12px; color: #64748B;">Profitability Category</span>
                            <h2 style="margin: 0; color: {tier_color};">{predicted_tier}</h2>
                        </div>
                        <div>
                            <span style="font-size: 12px; color: #64748B;">Expected Revenue</span>
                            <h4 style="margin: 0; color: #1E293B;">${pred_rev:,.2f}</h4>
                        </div>
                        <div>
                            <span style="font-size: 12px; color: #64748B;">Expected Cost</span>
                            <h4 style="margin: 0; color: #1E293B;">${pred_cost:,.2f}</h4>
                        </div>
                    </div>
                    
                    <div style="margin-top: 14px; padding-top: 10px; border-top: 1px solid #E2E8F0;">
                        <span style="font-size: 12px; color: #64748B;">Expected Profit Margin: </span>
                        <b>{pred_margin:.1f}%</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ==========================================
    # TAB 2: NEXT MONTH PROFIT FORECAST
    # ==========================================
    with tab_forecast:
        st.markdown("### Next Month Profit Forecast (Planned Sales Sheet)")
        st.caption("Upload a future sales plan containing planned products and target sales volumes (CSV or Excel). The system maps columns dynamically, queries historical profiles, and generates full-scale batch predictions.")

        col_upload, col_sample = st.columns([3, 1])
        with col_upload:
            uploaded_plan = st.file_uploader(
                "Upload Planned Sales Sheet (CSV or Excel):",
                type=["csv", "xlsx", "xls"],
                key="future_plan_uploader"
            )
        with col_sample:
            use_sample_plan = st.button("Use Sample Plan", use_container_width=True)

        plan_df = None
        if uploaded_plan is not None:
            try:
                plan_df = load_file(uploaded_plan)
                st.success(f"Loaded future plan: **{uploaded_plan.name}** ({len(plan_df)} planned entries)")
            except Exception as e:
                st.error(f"Error reading uploaded file: {e}")
        elif use_sample_plan or "plan_df" in st.session_state:
            try:
                plan_df = pd.read_csv("data/future_sales_sample.csv")
                st.session_state["plan_df"] = plan_df
                st.info("Loaded built-in sample planned sales sheet (`data/future_sales_sample.csv`).")
            except Exception as e:
                st.error(f"Could not load sample plan: {e}")

        if plan_df is not None:
            # Run forecasting engine
            forecast_result = forecast_next_month(
                planned_df=plan_df,
                historical_df=df_historical,
                reg_model=reg_model,
                clf_model=clf_model
            )

            # Display any warnings
            for warn in forecast_result["warnings"]:
                st.warning(warn)

            if forecast_result["success"] and not forecast_result["forecast_df"].empty:
                f_df = forecast_result["forecast_df"]

                # 1. High-level Forecast KPIs
                st.markdown("#### Forecast Summary")
                f1, f2, f3, f4 = st.columns(4)
                with f1:
                    st.metric("Total Forecasted Profit", f"${forecast_result['total_forecasted_profit']:,.2f}")
                with f2:
                    st.metric("Expected Revenue", f"${forecast_result['total_forecasted_revenue']:,.2f}")
                with f3:
                    st.metric("Forecasted Margin", f"{forecast_result['forecasted_margin']:.1f}%")
                with f4:
                    st.metric("Top Profit Driver", forecast_result["top_profit_product"])

                # 2. Forecast Comparison Bar Chart
                fig_forecast = create_forecast_comparison_chart(f_df)
                st.plotly_chart(fig_forecast, use_container_width=True)

                # 3. Product-wise Forecast Details Table
                st.markdown("#### Product-wise Forecast Breakdown")
                st.dataframe(
                    f_df.style.format({
                        "Planned Quantity": "{:,}",
                        "Unit Price ($)": "${:,.2f}",
                        "Unit Cost ($)": "${:,.2f}",
                        "Est. Revenue ($)": "${:,.2f}",
                        "Est. Cost ($)": "${:,.2f}",
                        "Predicted Profit ($)": "${:,.2f}",
                        "Est. Margin (%)": "{:.1f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                # Export option
                csv_data = f_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Next-Month Forecast (CSV)",
                    data=csv_data,
                    file_name="next_month_profit_forecast.csv",
                    mime="text/csv"
                )
