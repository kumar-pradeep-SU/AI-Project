"""
AI-Based Business Profit Predictor & Analytics Dashboard
Main Streamlit Application Entry Point
"""

import streamlit as st
import pandas as pd
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="AI Business Profit Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom minimal clean styling (pure CSS injected via st.markdown)
st.markdown("""
<style>
    .main {
        background-color: #F8FAFC;
    }
    h1, h2, h3, h4 {
        color: #1E293B;
        font-weight: 600;
    }
    .stMetric {
        background-color: #FFFFFF;
        padding: 14px 18px;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        border: 1px solid #E2E8F0;
    }
    .stMetric label {
        color: #64748B !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-size: 24px !important;
        font-weight: 700 !important;
    }
    .sidebar .sidebar-content {
        background-color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

# Imports from local modular packages
from preprocessing.column_mapper import detect_columns, STANDARD_COLUMNS
from preprocessing.data_processor import load_file, process_and_validate_data
from models.regression_model import ProfitRegressionModel
from models.classification_model import ProfitabilityClassifierModel
from views.overview import render_overview
from views.product_analysis import render_product_analysis
from views.prediction import render_prediction


def initialize_session_state():
    """Initializes persistent session state variables."""
    if "raw_df" not in st.session_state:
        # Load default sample dataset automatically
        try:
            st.session_state["raw_df"] = pd.read_csv("data/sample_dataset.csv")
            st.session_state["dataset_name"] = "Built-in Sample Dataset (Tech Retail)"
        except Exception:
            st.session_state["raw_df"] = None
            st.session_state["dataset_name"] = "None"

    if "user_mapping" not in st.session_state:
        st.session_state["user_mapping"] = None

    if "processed_df" not in st.session_state:
        st.session_state["processed_df"] = None

    if "reg_model" not in st.session_state:
        st.session_state["reg_model"] = ProfitRegressionModel()

    if "clf_model" not in st.session_state:
        st.session_state["clf_model"] = ProfitabilityClassifierModel()

    if "reg_metrics" not in st.session_state:
        st.session_state["reg_metrics"] = {}

    if "clf_metrics" not in st.session_state:
        st.session_state["clf_metrics"] = {}


def train_models_on_data(processed_df: pd.DataFrame):
    """Trains both Scikit-learn models on the processed dataset."""
    reg = ProfitRegressionModel()
    r_res = reg.train(processed_df)
    st.session_state["reg_model"] = reg
    st.session_state["reg_metrics"] = r_res.get("metrics", {})

    clf = ProfitabilityClassifierModel()
    c_res = clf.train(processed_df)
    st.session_state["clf_model"] = clf
    st.session_state["clf_metrics"] = c_res.get("metrics", {})


def main():
    initialize_session_state()

    # Title & Banner
    st.title("📈 AI-Based Business Profit Predictor & Analytics")
    st.caption("Intelligent dynamic schema matching, profit analytics, Scikit-learn regression, Random Forest product classification, and sales plan forecasting.")

    # ==========================
    # SIDEBAR: CONTROLS & UPLOAD
    # ==========================
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/combo-chart.png", width=64)
        st.title("Dashboard Menu")

        # 1. Navigation (Only 3 pages as required)
        page = st.radio(
            "Navigate To:",
            options=["Overview", "Product Analysis", "Profit Prediction"],
            index=0
        )

        st.markdown("---")
        st.subheader("Data Management")

        # 2. File Upload
        uploaded_file = st.file_uploader(
            "Upload Sales Dataset (CSV or Excel):",
            type=["csv", "xlsx", "xls"],
            help="Upload your company sales data. Column names are dynamically mapped automatically using RapidFuzz."
        )

        col_sample, col_variant = st.columns(2)
        with col_sample:
            if st.button("Load Sample", use_container_width=True):
                st.session_state["raw_df"] = pd.read_csv("data/sample_dataset.csv")
                st.session_state["dataset_name"] = "Sample Dataset (Standard)"
                st.session_state["user_mapping"] = None
                st.session_state["processed_df"] = None
                st.rerun()

        with col_variant:
            if st.button("Load Variant", use_container_width=True):
                st.session_state["raw_df"] = pd.read_csv("data/sample_dataset_variant.csv")
                st.session_state["dataset_name"] = "Variant Schema Dataset"
                st.session_state["user_mapping"] = None
                st.session_state["processed_df"] = None
                st.rerun()

        if uploaded_file is not None:
            try:
                new_df = load_file(uploaded_file)
                st.session_state["raw_df"] = new_df
                st.session_state["dataset_name"] = uploaded_file.name
                st.session_state["user_mapping"] = None
                st.session_state["processed_df"] = None
            except Exception as e:
                st.error(f"Error loading file: {e}")

        st.caption(f"Active Data: **{st.session_state.get('dataset_name', 'None')}**")

        # 3. Dynamic Column Detection & Verification Expander
        if st.session_state["raw_df"] is not None:
            raw_df = st.session_state["raw_df"]

            # Perform detection if not already manual
            auto_detection = detect_columns(raw_df)

            with st.expander("⚙️ Dynamic Column Mapping", expanded=False):
                st.markdown("Verify or adjust automatically detected column associations:")

                active_mapping = {}
                col_options = ["(Unmapped / None)"] + list(raw_df.columns)

                for std_key, std_display in STANDARD_COLUMNS.items():
                    # Find default detected match
                    detected_col = None
                    for orig, mapped in auto_detection["mapping"].items():
                        if mapped == std_display:
                            detected_col = orig
                            break

                    default_idx = col_options.index(detected_col) if detected_col in col_options else 0
                    user_selected = st.selectbox(
                        f"{std_display}:",
                        options=col_options,
                        index=default_idx,
                        key=f"map_{std_key}"
                    )
                    if user_selected != "(Unmapped / None)":
                        active_mapping[user_selected] = std_display

                st.session_state["user_mapping"] = active_mapping

                # Display match confidences
                st.markdown("##### Detection Confidence")
                for std_name, score in auto_detection["confidences"].items():
                    st.text(f"✓ {std_name}: {score:.0f}% confidence")

    # ==========================
    # DATA PROCESSING & TRAINING
    # ==========================
    if st.session_state["raw_df"] is None:
        st.warning("Please upload a CSV or Excel dataset, or click 'Load Sample' in the sidebar to begin.")
        return

    raw_df = st.session_state["raw_df"]
    mapping_to_use = st.session_state["user_mapping"] or detect_columns(raw_df)["mapping"]

    # Process if not yet processed
    if st.session_state["processed_df"] is None or st.session_state.get("_last_map") != mapping_to_use:
        with st.spinner("Processing data and training machine learning models..."):
            proc_df, val_summary = process_and_validate_data(raw_df, mapping_to_use)

            if not val_summary["is_valid"]:
                for err in val_summary["errors"]:
                    st.error(f"Data Validation Error: {err}")
                return

            st.session_state["processed_df"] = proc_df
            st.session_state["_last_map"] = mapping_to_use
            train_models_on_data(proc_df)

    processed_df = st.session_state["processed_df"]
    reg_model = st.session_state["reg_model"]
    clf_model = st.session_state["clf_model"]
    reg_metrics = st.session_state["reg_metrics"]
    clf_metrics = st.session_state["clf_metrics"]

    # ==========================
    # PAGE ROUTING
    # ==========================
    if page == "Overview":
        render_overview(processed_df, reg_metrics, clf_metrics)
    elif page == "Product Analysis":
        render_product_analysis(processed_df)
    elif page == "Profit Prediction":
        render_prediction(processed_df, reg_model, clf_model)


if __name__ == "__main__":
    main()
