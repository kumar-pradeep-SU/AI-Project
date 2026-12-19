"""
Random Forest Classification Model Module
Trains a Scikit-Learn RandomForestClassifier to classify products into
'High Profit', 'Medium Profit', and 'Low Profit' profitability tiers.
Includes target leakage prevention, feature alignment, train-test splitting,
evaluation metrics, and inference routines.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


class ProfitabilityClassifierModel:
    """Encapsulates the Random Forest product profitability classification pipeline."""

    CLASSES = ["High Profit", "Medium Profit", "Low Profit"]

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_split=4,
            random_state=42
        )
        self.feature_columns = []
        self.category_levels = {}
        self.is_trained = False
        self.metrics = {}

    def prepare_features(self, df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
        """
        Extracts features while strictly preventing target leakage
        (Excludes raw Profit and Profit Margin).
        Uses unit economic ratios, costs, prices, volume, and categories.
        """
        features = pd.DataFrame(index=df.index)

        sp = pd.to_numeric(df["Selling Price"], errors='coerce').fillna(1.0)
        uc = pd.to_numeric(df["Unit Cost"], errors='coerce').fillna(0.7)
        qty = pd.to_numeric(df["Quantity"], errors='coerce').fillna(1.0)
        disc = pd.to_numeric(df.get("Discount", 0.0), errors='coerce').fillna(0.0)

        features["Selling Price"] = sp
        features["Unit Cost"] = uc
        features["Quantity"] = qty
        features["Discount"] = disc

        # Unit economics ratios (leakage-free relative indicators)
        safe_sp = sp.replace(0, 1.0)
        safe_uc = uc.replace(0, 1.0)
        features["Cost_to_Price_Ratio"] = (uc / safe_sp).clip(0.0, 5.0)
        features["Markup_Ratio"] = ((sp - uc) / safe_uc).clip(-1.0, 10.0)
        features["Effective_Price"] = sp * (1.0 - disc)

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
            for col in self.feature_columns:
                if col not in features.columns:
                    features[col] = 0.0
            features = features[self.feature_columns]

        return features

    def train(self, df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42) -> Dict[str, Any]:
        """
        Trains the Random Forest Classifier on historical labeled data.
        Returns evaluation metrics dictionary.
        """
        if len(df) < 15:
            return {
                "success": False,
                "error": "Dataset has too few records (<15) to train a reliable classification model."
            }

        if "Profitability_Tier" not in df.columns:
            return {
                "success": False,
                "error": "Profitability_Tier target labels missing from preprocessed data."
            }

        X = self.prepare_features(df, is_training=True)
        y = df["Profitability_Tier"].astype(str)

        unique_classes = y.unique()
        if len(unique_classes) < 2:
            return {
                "success": False,
                "error": f"Dataset contains only 1 class ({unique_classes[0]}). Minimum 2 classes required to train a classifier."
            }

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if len(unique_classes) > 1 else None
        )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
        rec = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))

        # Feature importances
        importances = {
            col: round(float(imp), 4)
            for col, imp in zip(self.feature_columns, self.model.feature_importances_)
        }
        sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

        self.metrics = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "feature_importances": sorted_importances,
            "classes": sorted(list(self.model.classes_))
        }
        self.is_trained = True

        return {
            "success": True,
            "metrics": self.metrics
        }

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """Predicts profitability category ('High Profit', 'Medium Profit', 'Low Profit')."""
        if not self.is_trained:
            raise ValueError("The classification model has not been trained yet.")
        X = self.prepare_features(input_df, is_training=False)
        return self.model.predict(X)

    def predict_proba(self, input_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Returns class prediction probabilities."""
        if not self.is_trained:
            raise ValueError("The classification model has not been trained yet.")
        X = self.prepare_features(input_df, is_training=False)
        probas = self.model.predict_proba(X)
        return {cls: probas[:, idx] for idx, cls in enumerate(self.model.classes_)}
