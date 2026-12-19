# AI-Based Business Profit Predictor & Analytics Dashboard

An intelligent, production-ready AI/ML business intelligence dashboard built with **Python**, **Streamlit**, and **Scikit-learn**. The application empowers companies to upload their raw sales data (CSV or Excel) with arbitrary column names, automatically maps them via **RapidFuzz**, performs exploratory data analysis, trains real Scikit-learn Machine Learning models, and provides what-if scenario simulations and batch next-month sales plan profit forecasting.

---

## 🌟 Key Features

1. **Dynamic Column Name Detection (RapidFuzz + Aliases)**:
   - Eliminates tedious manual column renaming.
   - Leverages a curated business alias dictionary and RapidFuzz token matching to identify columns such as `Product_Name`, `Qty_Sold`, `Purchase_Cost`, `Sales_Price`, and `Net_Earnings`.
   - Incorporates semantic data type validation to prevent false matches (e.g., distinguishing total sales revenue from per-unit price).
   - Provides an intuitive manual verification interface in the sidebar.

2. **Scikit-learn Machine Learning Pipeline**:
   - **Model 1: Multiple Linear Regression (`LinearRegression`)**: Predicts continuous numerical profit. Strictly excludes revenue and total cost from training features to prevent target leakage.
   - **Model 2: Random Forest Classifier (`RandomForestClassifier`)**: Classifies products into `High Profit`, `Medium Profit`, and `Low Profit` profitability tiers.
   - Evaluated via live metrics: $R^2$ Score, MAE, RMSE, Accuracy, Precision, Recall, and F1-Score.

3. **Executive Overview Dashboard**:
   - High-level KPI metric cards: Total Revenue, Total Profit, Profit Margin %, Total Products.
   - Monthly Financial Trend dual-line chart (Profit & Revenue over time).
   - Profitability Tier distribution donut chart.
   - Top profitable products summary ranking table.

4. **Product Search & Performance Deep Dive**:
   - Instant search and auto-complete for products (e.g., Laptop, Mobile, Mouse, Keyboard, Monitor).
   - In-depth product unit economics (Units Sold, Revenue, Cost, Profit, Margin %).
   - Side-by-side product comparison tool.
   - Margin vs. Profit portfolio matrix.

5. **Individual What-If Simulator & Next-Month Forecast**:
   - **Simulator**: Test hypothetical selling prices, quantities, costs, and discounts with instant ML profit predictions.
   - **Next-Month Forecast**: Upload a planned sales sheet (`Product`, `Planned Quantity`). The system dynamically maps columns, retrieves historical product economics, runs multi-model inference, calculates total expected business profit, and provides downloadable CSV reports.

---

## 🏗️ Architecture & Project Structure

```
AI_PROJECT/
│
├── app.py                      # Main Streamlit application entry point & navigation
├── requirements.txt            # Project dependencies
├── README.md                   # Complete documentation & usage guide
│
├── data/                       # Datasets
│   ├── sample_dataset.csv      # Standard multi-product sales dataset (12 months, 350 transactions)
│   ├── sample_dataset_variant.csv # Enterprise variant schema (testing RapidFuzz dynamic detection)
│   └── future_sales_sample.csv # Sample planned sales sheet for next-month forecasting
│
├── preprocessing/              # Data intake and schema alignment
│   ├── __init__.py
│   ├── column_mapper.py        # RapidFuzz + business alias dynamic column matcher
│   └── data_processor.py       # Data cleaning, validation, and derived metric calculations
│
├── models/                     # Scikit-learn Machine Learning models
│   ├── __init__.py
│   ├── regression_model.py     # Multiple Linear Regression for continuous profit prediction
│   └── classification_model.py # Random Forest Classifier for High/Medium/Low profitability
│
├── analysis/                   # Business analytics and aggregation engine
│   ├── __init__.py
│   └── profit_analysis.py      # Product search, KPIs, margin ranking, and comparisons
│
├── visualization/              # Chart generation module
│   ├── __init__.py
│   └── charts.py               # Plotly interactive graphs with modern visual theme
│
└── views/                      # Streamlit dashboard pages
    ├── __init__.py
    ├── overview.py             # Page 1: Executive KPI cards, monthly trends, distribution
    ├── product_analysis.py     # Page 2: Product search, metrics, and side-by-side comparison
    └── prediction.py           # Page 3: Individual what-if simulator & next-month forecast
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python 3.10+** | Core programming language |
| **Streamlit** | Interactive web dashboard framework |
| **Pandas & NumPy** | Data manipulation, cleaning, and mathematical operations |
| **Scikit-learn** | Multiple Linear Regression and Random Forest Classification |
| **RapidFuzz** | High-performance approximate string matching for dynamic schemas |
| **Plotly** | Responsive, interactive data visualizations and charts |
| **OpenPyXL** | Native Excel file (.xlsx) ingestion support |

---

## 🚀 Installation & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

The application will launch locally at `http://localhost:8501`.

---

## 📊 Testing with Variant Datasets

1. Launch the app and click **"Load Sample"** in the sidebar to test standard headers (`Date`, `Product`, `Category`, `Quantity`, `Unit Cost`, `Selling Price`, etc.).
2. Click **"Load Variant"** to test dynamic column mapping on enterprise non-standard headers (`Order_Date`, `Item_Name`, `Department`, `Qty_Sold`, `Purchase_Cost`, `Sales_Price`, `Gross_Sales`, `Net_Earnings`).
3. Open the **"⚙️ Dynamic Column Mapping"** expander in the sidebar to review RapidFuzz confidence scores and manual override options.
4. Navigate to **"Profit Prediction"** $\rightarrow$ **"Next Month Profit Forecast"** $\rightarrow$ click **"Use Sample Plan"** to run batch inference on future planned quantities.
