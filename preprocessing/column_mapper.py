"""
Dynamic Column Mapper Module
Uses predefined business aliases and RapidFuzz fuzzy matching to automatically
detect and map diverse dataset schemas to standardized internal column names.
"""

import re
import pandas as pd
from rapidfuzz import fuzz

# Standard internal column names used throughout the project
STANDARD_COLUMNS = {
    "product": "Product",
    "category": "Category",
    "quantity": "Quantity",
    "selling_price": "Selling Price",
    "unit_cost": "Unit Cost",
    "revenue": "Revenue",
    "profit": "Profit",
    "date": "Date",
    "discount": "Discount",
}

# Predefined business alias dictionary for common ERP/POS column naming schemes
COLUMN_ALIASES = {
    "product": [
        "product", "product_name", "item", "item_name", "item_desc",
        "item_description", "sku", "product_title", "model", "article"
    ],
    "category": [
        "category", "product_category", "department", "dept", "item_type",
        "group", "family", "class", "segment"
    ],
    "quantity": [
        "quantity", "qty", "units_sold", "units", "sales_volume",
        "volume", "count", "num_units", "qty_sold", "order_qty"
    ],
    "selling_price": [
        "selling_price", "sales_price", "price", "unit_price", "retail_price",
        "selling_rate", "rate", "unit_rate", "list_price", "price_per_unit"
    ],
    "unit_cost": [
        "unit_cost", "cost", "purchase_cost", "cost_price", "cogs",
        "buying_price", "base_cost", "cost_per_unit", "wholesale_price", "production_cost"
    ],
    "revenue": [
        "revenue", "sales", "total_sales", "gross_revenue", "turnover",
        "total_amount", "gross_sales", "total_revenue", "sales_amount"
    ],
    "profit": [
        "profit", "net_profit", "earnings", "income", "net_income",
        "net_earnings", "operating_profit", "profit_loss", "margin_dollar"
    ],
    "date": [
        "date", "order_date", "transaction_date", "sale_date", "invoice_date",
        "time", "timestamp", "posting_date", "created_at"
    ],
    "discount": [
        "discount", "disc", "rebate", "discount_rate", "discount_percent",
        "discount_pct", "promotional_discount"
    ]
}


def normalize_string(s: str) -> str:
    """Normalize text: lowercase, strip whitespace, replace symbols with underscores."""
    if not isinstance(s, str):
        s = str(s)
    s = s.lower().strip()
    s = re.sub(r'[\s\-_\./\\()$%\+]+', '_', s)
    return s.strip('_')


def validate_column_semantic(series: pd.Series, standard_key: str) -> bool:
    """
    Validate whether a column's data type and values match the intended semantic.
    Prevents false matches (e.g., mapping a text column as selling price, or
    confusing total sales revenue with per-unit price).
    """
    sample = series.dropna()
    if sample.empty:
        return True

    # Product and Category should typically be string/object/categorical
    if standard_key in ["product", "category"]:
        # Should not be entirely float/int (unless product IDs, but usually strings)
        num_numeric = pd.to_numeric(sample, errors='coerce').notna().sum()
        if len(sample) > 0 and (num_numeric / len(sample)) > 0.95:
            # Check if values look like numbers rather than product descriptions
            return False
        return True

    # Date should be parseable as datetime
    if standard_key == "date":
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        sample_subset = sample.astype(str).head(10)
        parsed = pd.to_datetime(sample_subset, errors='coerce')
        return parsed.notna().sum() >= max(1, len(sample_subset) * 0.7)

    # Numerical fields
    if standard_key in ["quantity", "selling_price", "unit_cost", "revenue", "profit", "discount"]:
        numeric_series = pd.to_numeric(sample, errors='coerce')
        valid_ratio = numeric_series.notna().sum() / len(sample)
        if valid_ratio < 0.6:
            return False

        # Additional semantic checks
        if standard_key == "quantity":
            # Quantities are almost always non-negative integers or counts
            if (numeric_series.dropna() < 0).any():
                return False

        if standard_key in ["selling_price", "unit_cost"]:
            # Prices/costs should be positive numbers
            if (numeric_series.dropna() < 0).any():
                return False

        if standard_key == "discount":
            # Discounts are usually between 0 and 1 (or 0 to 100)
            max_val = numeric_series.max()
            if max_val > 100 or numeric_series.min() < 0:
                return False

    return True


def detect_columns(df: pd.DataFrame, fuzzy_threshold: float = 78.0) -> dict:
    """
    Automatically detects and maps uploaded DataFrame columns to standard internal names.
    Returns:
        {
            "mapping": {original_col: standard_name},
            "confidences": {standard_name: score},
            "unmapped_original": [cols],
            "missing_standard": [cols]
        }
    """
    original_cols = list(df.columns)
    normalized_cols = {col: normalize_string(col) for col in original_cols}

    mapping = {}          # {original_col: standard_col_display_name}
    confidences = {}      # {standard_col_display_name: score}
    matched_standard = set()
    used_original = set()

    # Pass 1: Exact Match with Standard Keys or Aliases
    for key, display_name in STANDARD_COLUMNS.items():
        aliases = COLUMN_ALIASES.get(key, [])
        for orig_col in original_cols:
            if orig_col in used_original or key in matched_standard:
                continue
            norm = normalized_cols[orig_col]
            if norm == key or norm in aliases:
                # Semantic check
                if validate_column_semantic(df[orig_col], key):
                    mapping[orig_col] = display_name
                    confidences[display_name] = 100.0
                    matched_standard.add(key)
                    used_original.add(orig_col)
                    break

    # Pass 2: Fuzzy Matching using RapidFuzz for remaining columns
    for key, display_name in STANDARD_COLUMNS.items():
        if key in matched_standard:
            continue
        aliases = COLUMN_ALIASES.get(key, [key])

        best_score = 0.0
        best_col = None

        for orig_col in original_cols:
            if orig_col in used_original:
                continue
            norm = normalized_cols[orig_col]

            # Compare normalized column against standard key and all aliases
            scores = [fuzz.token_sort_ratio(norm, alias) for alias in aliases]
            scores.append(fuzz.ratio(norm, key))
            # Also check if alias is a clean substring
            if any(alias in norm or norm in alias for alias in aliases if len(alias) >= 4):
                scores.append(85.0)

            max_score = max(scores) if scores else 0.0

            if max_score > best_score:
                best_score = max_score
                best_col = orig_col

        if best_col and best_score >= fuzzy_threshold:
            if validate_column_semantic(df[best_col], key):
                mapping[best_col] = display_name
                confidences[display_name] = round(best_score, 1)
                matched_standard.add(key)
                used_original.add(best_col)

    unmapped_original = [c for c in original_cols if c not in used_original]
    missing_standard = [STANDARD_COLUMNS[k] for k in STANDARD_COLUMNS if k not in matched_standard]

    return {
        "mapping": mapping,
        "confidences": confidences,
        "unmapped_original": unmapped_original,
        "missing_standard": missing_standard
    }
                                                                                