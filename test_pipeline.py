import pandas as pd
from preprocessing.column_mapper import detect_columns
from preprocessing.data_processor import process_and_validate_data
from models.regression_model import ProfitRegressionModel
from models.classification_model import ProfitabilityClassifierModel
from analysis.profit_analysis import compute_overview_kpis, aggregate_product_performance, get_monthly_profit_trend, forecast_next_month
from visualization.charts import (
    create_monthly_profit_trend,
    create_product_profit_bar_chart,
    create_profitability_donut_chart,
    create_margin_vs_profit_scatter,
    create_forecast_comparison_chart
)

print("--- RUNNING FULL SYSTEM TEST ---")

datasets = [
    ('data/sample_dataset.csv', 'Standard Dataset'),
    ('data/sample_dataset_variant.csv', 'Variant Dataset')
]

for ds_path, name in datasets:
    print(f"\nTesting {name} ({ds_path})...")
    df_raw = pd.read_csv(ds_path)
    
    # 1. Detection
    det = detect_columns(df_raw)
    print("Mapped Columns:", len(det['mapping']))
    
    # 2. Processing
    df_proc, summary = process_and_validate_data(df_raw, det['mapping'])
    assert summary['is_valid'] is True, "Processing failed"
    print(f"Processed Rows: {len(df_proc)}")
    
    # 3. Models
    reg = ProfitRegressionModel()
    r_res = reg.train(df_proc)
    assert r_res['success'] is True
    print(f"Regression R2: {r_res['metrics']['r2_score']}")
    
    clf = ProfitabilityClassifierModel()
    c_res = clf.train(df_proc)
    assert c_res['success'] is True
    print(f"Classifier Accuracy: {c_res['metrics']['accuracy']*100:.1f}%")
    
    # 4. Analytics
    kpis = compute_overview_kpis(df_proc)
    prod_agg = aggregate_product_performance(df_proc)
    trend = get_monthly_profit_trend(df_proc)
    
    # 5. Charts
    fig1 = create_monthly_profit_trend(trend)
    fig2 = create_product_profit_bar_chart(prod_agg)
    fig3 = create_profitability_donut_chart(prod_agg)
    fig4 = create_margin_vs_profit_scatter(prod_agg)
    assert fig1 and fig2 and fig3 and fig4
    print("All charts successfully created.")
    
    # 6. Next Month Forecast
    plan = pd.read_csv('data/future_sales_sample.csv')
    f_res = forecast_next_month(plan, df_proc, reg, clf)
    assert f_res['success'] is True
    fig5 = create_forecast_comparison_chart(f_res['forecast_df'])
    assert fig5
    print(f"Forecast Total Expected Profit: ${f_res['total_forecasted_profit']:,.2f}")

print("\n*** ALL END-TO-END PIPELINE TESTS COMPLETED SUCCESSFULLY! ***")
