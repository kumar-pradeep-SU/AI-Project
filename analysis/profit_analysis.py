"""
Profit Analysis Module
Provides business analytics, high-level KPIs, product-level aggregations,
search/comparison functions, and next-month sales forecast orchestration.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np


def compute_overview_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes high-level business KPI metrics from the processed dataset."""
    total_revenue = float(df["Revenue"].sum()) if "Revenue" in df.columns else 0.0
    total_cost = float(df["Total Cost"].sum()) if "Total Cost" in df.columns else 0.0
    total_profit = float(df["Profit"].sum()) if "Profit" in df.columns else (total_revenue - total_cost)
    total_quantity = int(df["Quantity"].sum()) if "Quantity" in df.columns else 0
    total_products = int(df["Product"].nunique()) if "Product" in df.columns else 0

    profit_margin = ((total_profit / total_revenue) * 100.0) if total_revenue > 0 else 0.0

    return {
        "total_revenue": round(total_revenue, 2),
        "total_cost": round(total_cost, 2),
        "total_profit": round(total_profit, 2),
        "total_quantity": total_quantity,
        "total_products": total_products,
        "profit_margin": round(profit_margin, 2)
    }


def aggregate_product_performance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates performance by Product:
    Quantity Sold, Revenue, Total Cost, Total Profit, Profit Margin %, Category, Tier.
    """
    grouped = df.groupby("Product").agg(
        Category=("Category", lambda x: x.mode().iloc[0] if not x.empty else "General"),
        Units_Sold=("Quantity", "sum"),
        Avg_Selling_Price=("Selling Price", "mean"),
        Avg_Unit_Cost=("Unit Cost", "mean"),
        Total_Revenue=("Revenue", "sum"),
        Total_Cost=("Total Cost", "sum"),
        Total_Profit=("Profit", "sum"),
    ).reset_index()

    # Calculate actual aggregate margin
    safe_rev = grouped["Total_Revenue"].replace(0, np.nan)
    grouped["Profit_Margin"] = ((grouped["Total_Profit"] / safe_rev) * 100.0).round(2).fillna(0.0)

    # Assign Profitability Tier
    conditions = [
        (grouped["Profit_Margin"] > 30.0) & (grouped["Total_Profit"] > 0),
        (grouped["Profit_Margin"] >= 15.0) & (grouped["Profit_Margin"] <= 30.0) & (grouped["Total_Profit"] > 0),
        (grouped["Profit_Margin"] < 15.0) | (grouped["Total_Profit"] <= 0)
    ]
    choices = ["High Profit", "Medium Profit", "Low Profit"]
    grouped["Profitability_Tier"] = np.select(conditions, choices, default="Low Profit")

    # Round currency fields
    for col in ["Avg_Selling_Price", "Avg_Unit_Cost", "Total_Revenue", "Total_Cost", "Total_Profit"]:
        grouped[col] = grouped[col].round(2)

    return grouped.sort_values("Total_Profit", ascending=False).reset_index(drop=True)


def get_monthly_profit_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Computes monthly aggregated profit and revenue for trend visualization."""
    if "Date" not in df.columns or "YearMonth" not in df.columns:
        return pd.DataFrame()

    trend = df.groupby("YearMonth").agg(
        Revenue=("Revenue", "sum"),
        Profit=("Profit", "sum"),
        Units_Sold=("Quantity", "sum")
    ).reset_index().sort_values("YearMonth")

    safe_rev = trend["Revenue"].replace(0, np.nan)
    trend["Profit_Margin"] = ((trend["Profit"] / safe_rev) * 100.0).round(2).fillna(0.0)
    return trend


def search_product_details(df_products: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive search for products by name or category."""
    if not query:
        return df_products
    q = query.strip().lower()
    return df_products[
        df_products["Product"].str.lower().str.contains(q, na=False) |
        df_products["Category"].str.lower().str.contains(q, na=False)
    ]


def forecast_next_month(
    planned_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    reg_model,
    clf_model
) -> Dict[str, Any]:
    """
    Executes Next-Month Profit Forecasting:
    1. Matches planned products with historical product profiles.
    2. Flags any unrecognized products.
    3. Feeds features to trained Linear Regression for expected profit.
    4. Feeds features to trained Random Forest for expected tier.
    5. Aggregates total forecasted business profit and metrics.
    """
    results = {
        "success": True,
        "warnings": [],
        "forecast_df": pd.DataFrame(),
        "total_planned_qty": 0,
        "total_forecasted_profit": 0.0,
        "total_forecasted_revenue": 0.0,
        "total_forecasted_cost": 0.0,
        "forecasted_margin": 0.0,
        "top_profit_product": "N/A"
    }

    # Identify product and quantity columns in planned sheet
    prod_col = None
    qty_col = None

    for col in planned_df.columns:
        norm = col.lower().strip().replace(" ", "_")
        if norm in ["product", "product_name", "item", "item_name"]:
            prod_col = col
        elif norm in ["planned_quantity", "quantity", "qty", "planned_qty", "units"]:
            qty_col = col

    if not prod_col or not qty_col:
        results["success"] = False
        results["warnings"].append(
            f"Planned sales sheet must contain product name and planned quantity columns. Found: {list(planned_df.columns)}"
        )
        return results

    # Get historical profile per product (median price, cost, discount, predominant category)
    hist_profiles = historical_df.groupby("Product").agg(
        Category=("Category", lambda x: x.mode().iloc[0] if not x.empty else "General"),
        Selling_Price=("Selling Price", "median"),
        Unit_Cost=("Unit Cost", "median"),
        Discount=("Discount", "mean")
    ).reset_index()

    forecast_rows = []
    unmatched_products = []

    for _, row in planned_df.iterrows():
        p_name = str(row[prod_col]).strip()
        p_qty = pd.to_numeric(row[qty_col], errors='coerce')

        if pd.isna(p_qty) or p_qty <= 0:
            continue

        p_qty = int(p_qty)

        # Match against historical profiles
        match = hist_profiles[hist_profiles["Product"].str.lower() == p_name.lower()]

        if match.empty:
            unmatched_products.append(p_name)
            continue

        p_info = match.iloc[0]
        cat = p_info["Category"]
        sp = float(p_info["Selling_Price"])
        uc = float(p_info["Unit_Cost"])
        disc = float(p_info["Discount"])

        # Prepare single-row DataFrame for model inference
        infer_df = pd.DataFrame([{
            "Selling Price": sp,
            "Quantity": p_qty,
            "Unit Cost": uc,
            "Discount": disc,
            "Category": cat
        }])

        # Regression prediction
        predicted_profit = float(reg_model.predict(infer_df)[0])
        # Classification prediction
        predicted_tier = str(clf_model.predict(infer_df)[0])

        # Financial expected revenue & cost
        exp_revenue = round(sp * (1.0 - disc) * p_qty, 2)
        exp_cost = round(uc * p_qty, 2)
        exp_profit = round(predicted_profit, 2)
        exp_margin = round((exp_profit / exp_revenue * 100.0), 2) if exp_revenue > 0 else 0.0

        forecast_rows.append({
            "Product": p_info["Product"],
            "Category": cat,
            "Planned Quantity": p_qty,
            "Unit Price ($)": round(sp, 2),
            "Unit Cost ($)": round(uc, 2),
            "Est. Revenue ($)": exp_revenue,
            "Est. Cost ($)": exp_cost,
            "Predicted Profit ($)": exp_profit,
            "Est. Margin (%)": exp_margin,
            "Predicted Tier": predicted_tier
        })

    if unmatched_products:
        results["warnings"].append(
            f"The following {len(unmatched_products)} product(s) in the planned sheet were not found in historical data and were skipped: {', '.join(unmatched_products)}"
        )

    if not forecast_rows:
        results["success"] = False
        results["warnings"].append("No valid matching products could be forecasted.")
        return results

    f_df = pd.DataFrame(forecast_rows).sort_values("Predicted Profit ($)", ascending=False).reset_index(drop=True)
    results["forecast_df"] = f_df

    total_qty = int(f_df["Planned Quantity"].sum())
    total_rev = round(float(f_df["Est. Revenue ($)"].sum()), 2)
    total_cost = round(float(f_df["Est. Cost ($)"].sum()), 2)
    total_prof = round(float(f_df["Predicted Profit ($)"].sum()), 2)
    overall_margin = round((total_prof / total_rev * 100.0), 2) if total_rev > 0 else 0.0

    results["total_planned_qty"] = total_qty
    results["total_forecasted_revenue"] = total_rev
    results["total_forecasted_cost"] = total_cost
    results["total_forecasted_profit"] = total_prof
    results["forecasted_margin"] = overall_margin
    results["top_profit_product"] = f_df.iloc[0]["Product"] if not f_df.empty else "N/A"

    return results
