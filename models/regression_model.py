"""
Multiple Linear Regression Model Module
Trains a Scikit-Learn LinearRegression model to predict numerical profit.
Includes target leakage prevention, feature alignment, train-test splitting,
evaluation metrics (R2, MAE, RMSE), and inference routines.
"""

from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


class ProfitRegressionModel:
    """Encapsulates the Linear Regression profit prediction pipeline."""

    def __init__(self):
        self.model = LinearRegression()
        self.feature_columns = []
        self.categorical_columns = []
        self.category_levels = {}
        self.is_trained = False
        self.metrics = {}

    def prepare_features(self, df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
        """
        Extracts features and strictly prevents target leakage by excluding
        Revenue, Total Cost, Profit Margin, or Profit.
        """
        # Base numerical features
        features = pd.DataFrame(index=df.index)
        features["Selling Price"] = pd.to_numeric(df["Selling Price"], errors='coerce').fillna(0.0)
        features["Quantity"] = pd.to_numeric(df["Quantity"], errors='coerce').fillna(1.0)
        features["Unit Cost"] = pd.to_numeric(df["Unit Cost"], errors='coerce').fillna(0.0)
        features["Discount"] = pd.to_numeric(df.get("Discount", 0.0), errors='coerce').fillna(0.0)

        # Categorical feature: Category
        if "Category" in df.columns:
            cat_series = df["Category"].fillna("General").astype(str)
            if is_training:
                self.category_levels["Category"] = sorted(cat_series.unique().tolist())

            for level in self.category_levels.get("Category", []):
                features[f"Cat_{level}"] = (cat_series == level).astype(float)

        if is_training:
            self.feature_columns = list(features.columns)
        else:
            # Ensure unseen data matches the exact training feature structure
            for col in self.feature_columns:
                if col not in features.columns:
                    features[col] = 0.0
            features = features[self.feature_columns]

        return features

    def train(self, df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42) -> Dict[str, Any]:
        """
        Trains the Linear Regression model on historical data.
        Returns evaluation metrics dictionary.
        """
        if len(df) < 10:
            return {
                "success": False,
                "error": "Dataset has too few records (<10) to train a reliable regression model."
            }

        X = self.prepare_features(df, is_training=True)
        y = pd.to_numeric(df["Profit"], errors='coerce')

        # Drop any row with NaN target
        valid_mask = y.notna()
        X = X[valid_mask]
        y = y[valid_mask]

        if len(y) < 10:
            return {
                "success": False,
                "error": "Insufficient valid historical profit records to train regression model."
            }

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))

        self.metrics = {
            "r2_score": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "coefficients": {
                col: round(coef, 4) for col, coef in zip(self.feature_columns, self.model.coef_)
            },
            "intercept": round(float(self.model.intercept_), 4)
        }
        self.is_trained = True

        return {
            "success": True,
            "metrics": self.metrics
        }

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """Predicts profit for given input DataFrame."""
        if not self.is_trained:
            raise ValueError("The regression model has not been trained yet.")
        X = self.prepare_features(input_df, is_training=False)
        return self.model.predict(X)
