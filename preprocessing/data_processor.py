"""
Data Processor Module
Handles file loading (CSV/Excel), data cleaning, type conversion,
derived metric calculations, and validation.
"""

from typing import Tuple, Dict, Any, Optional
import io
import pandas as pd
import numpy as np


def load_file(file_obj_or_path) -> pd.DataFrame:
    """Load CSV or Excel file into a pandas DataFrame."""
    if isinstance(file_obj_or_path, str):
        if file_obj_or_path.endswith('.xlsx') or file_obj_or_path.endswith('.xls'):
            return pd.read_excel(file_obj_or_path)
        return pd.read_csv(file_obj_or_path)
    
    # Uploaded file object from Streamlit
    name = getattr(file_obj_or_path, 'name', '')
    if name.endswith('.xlsx') or name.endswith('.xls'):
        return pd.read_excel(file_obj_or_path)
    return pd.read_csv(file_obj_or_path)


def process_and_validate_data(
    df_raw: pd.DataFrame, 
    mapping: Dict[str, str]
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Applies column mapping, cleans data, computes derived business metrics,
    and returns (processed_df, validation_summary).
    """
    summary = {
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "initial_rows": len(df_raw),
        "cleaned_rows": 0,
        "duplicates_removed": 0,
        "missing_imputed": 0,
        "derived_metrics": []
    }

    if df_raw.empty:
        summary["is_valid"] = False
        summary["errors"].append("The uploaded dataset is empty.")
        return None, summary

    # Rename according to mapping
    df = df_raw.rename(columns=mapping).copy()

    # Verify essential columns
    if "Product" not in df.columns:
        summary["is_valid"] = False
        summary["errors"].append("Missing required 'Product' column. Could not identify product names.")
        return None, summary

    if "Quantity" not in df.columns:
        summary["is_valid"] = False
        summary["errors"].append("Missing required 'Quantity' column. Units sold count is needed for analysis.")
        return None, summary

    # Handle duplicates
    initial_count = len(df)
    df = df.drop_duplicates()
    dupes = initial_count - len(df)
    summary["duplicates_removed"] = dupes
    if dupes > 0:
        summary["warnings"].append(f"Removed {dupes} duplicate rows from the dataset.")

    # Clean Product & Category strings
    df["Product"] = df["Product"].astype(str).str.strip()
    df = df[df["Product"].str.len() > 0]
    df = df[~df["Product"].str.lower().isin(["nan", "null", "none"])]

    if "Category" in df.columns:
        df["Category"] = df["Category"].fillna("General").astype(str).str.strip()
    else:
        df["Category"] = "General"

    # Numeric conversion & cleaning
    numeric_cols = ["Quantity", "Selling Price", "Unit Cost", "Discount", "Revenue", "Profit", "Total Cost"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows where Quantity is missing or invalid
    df = df.dropna(subset=["Quantity"])
    df = df[df["Quantity"] > 0]
    df["Quantity"] = df["Quantity"].astype(int)

    # Clean Discount
    if "Discount" in df.columns:
        # If discount is on 0-100 scale, normalize to 0-1
        if df["Discount"].dropna().max() > 1.0:
            df["Discount"] = df["Discount"] / 100.0
        df["Discount"] = df["Discount"].fillna(0.0).clip(0.0, 0.99)
    else:
        df["Discount"] = 0.0

    # Ensure Unit Cost and Selling Price exist or derive them
    has_sp = "Selling Price" in df.columns and df["Selling Price"].notna().sum() > 0
    has_uc = "Unit Cost" in df.columns and df["Unit Cost"].notna().sum() > 0
    has_rev = "Revenue" in df.columns and df["Revenue"].notna().sum() > 0
    has_prof = "Profit" in df.columns and df["Profit"].notna().sum() > 0

    # Fallback derivation for Selling Price
    if not has_sp:
        if has_rev:
            df["Selling Price"] = (df["Revenue"] / df["Quantity"]).round(2)
            summary["derived_metrics"].append("Selling Price derived from Revenue / Quantity")
            has_sp = True
        else:
            summary["is_valid"] = False
            summary["errors"].append("Dataset lacks both 'Selling Price' and 'Revenue'. Cannot calculate financial returns.")
            return None, summary

    # Fallback derivation for Unit Cost
    if not has_uc:
        if has_prof and has_rev:
            # Profit = Revenue - Total Cost => Total Cost = Revenue - Profit => Unit Cost = Total Cost / Qty
            df["Total Cost"] = df["Revenue"] - df["Profit"]
            df["Unit Cost"] = (df["Total Cost"] / df["Quantity"]).round(2)
            summary["derived_metrics"].append("Unit Cost derived from (Revenue - Profit) / Quantity")
            has_uc = True
        elif has_sp:
            summary["warnings"].append("Unit Cost missing; estimated assuming average 30% margin for baseline calculations.")
            df["Unit Cost"] = (df["Selling Price"] * 0.70).round(2)
            has_uc = True
        else:
            summary["is_valid"] = False
            summary["errors"].append("Dataset lacks cost information needed for profit calculations.")
            return None, summary

    # Impute any sporadic missing selling prices or unit costs
    sp_median = df["Selling Price"].median() if not df["Selling Price"].isna().all() else 10.0
    uc_median = df["Unit Cost"].median() if not df["Unit Cost"].isna().all() else 7.0
    df["Selling Price"] = df["Selling Price"].fillna(sp_median)
    df["Unit Cost"] = df["Unit Cost"].fillna(uc_median)

    # Derived Calculations (Without overwriting valid existing ground truth)
    if not has_rev or df["Revenue"].isna().any():
        effective_price = df["Selling Price"] * (1.0 - df["Discount"])
        df["Revenue"] = (effective_price * df["Quantity"]).round(2)
        summary["derived_metrics"].append("Revenue = Selling Price × (1 - Discount) × Quantity")

    if "Total Cost" not in df.columns or df["Total Cost"].isna().any():
        df["Total Cost"] = (df["Unit Cost"] * df["Quantity"]).round(2)
        summary["derived_metrics"].append("Total Cost = Unit Cost × Quantity")

    if not has_prof or df["Profit"].isna().any():
        df["Profit"] = (df["Revenue"] - df["Total Cost"]).round(2)
        summary["derived_metrics"].append("Profit = Revenue - Total Cost")

    # Profit Margin %
    # Avoid division by zero
    safe_rev = df["Revenue"].replace(0, np.nan)
    df["Profit Margin"] = ((df["Profit"] / safe_rev) * 100.0).round(2)
    df["Profit Margin"] = df["Profit Margin"].fillna(0.0)

    # Date parsing
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors='coerce')
        # If dates are completely unparseable, fill with a default index
        if df["Date"].isna().all():
            summary["warnings"].append("Date column could not be parsed as valid dates; trend charts will use row order.")
            df["YearMonth"] = "Overall"
        else:
            df["Date"] = df["Date"].bfill().ffill()
            df["YearMonth"] = df["Date"].dt.strftime("%Y-%m")
    else:
        df["Date"] = pd.Timestamp.now()
        df["YearMonth"] = "Overall"

    # Assign Ground-Truth Profitability Tier for classification
    # High Profit: Margin > 30%
    # Medium Profit: 15% <= Margin <= 30%
    # Low Profit: Margin < 15% (or negative)
    conditions = [
        (df["Profit Margin"] > 30.0) & (df["Profit"] > 0),
        (df["Profit Margin"] >= 15.0) & (df["Profit Margin"] <= 30.0) & (df["Profit"] > 0),
        (df["Profit Margin"] < 15.0) | (df["Profit"] <= 0)
    ]
    choices = ["High Profit", "Medium Profit", "Low Profit"]
    df["Profitability_Tier"] = np.select(conditions, choices, default="Low Profit")

    summary["cleaned_rows"] = len(df)
    return df, summary
