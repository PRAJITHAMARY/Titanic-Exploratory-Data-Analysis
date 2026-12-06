"""Train and evaluate a Decision Tree Classifier for Titanic survival prediction.

This script loads the Titanic dataset (from local ``titanic.csv`` or the public
DataScienceDojo mirror if the local CSV is absent), preprocesses the four core
passenger features (``Pclass``, ``Sex``, ``Age``, ``Fare``), trains a
``DecisionTreeClassifier`` with ``max_depth=4``, evaluates it on a stratified
80/20 test split and 5-fold cross-validation, and persists ``model.joblib`` and
``model_metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "titanic.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"
DATASET_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "Fare"]
TARGET_COLUMN = "Survived"
SEX_ENCODING = {"male": 0, "female": 1}


def load_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Titanic dataset from disk, downloading it if not found locally."""
    if csv_path.exists():
        return pd.read_csv(csv_path)

    df = pd.read_csv(DATASET_URL)
    df.to_csv(csv_path, index=False)
    return df


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Select core features, remove rows with missing values, and encode Sex."""
    required_cols = [TARGET_COLUMN, *FEATURE_COLUMNS]
    clean_df = df[required_cols].dropna().copy()

    # Standardize Sex strings and encode deterministically to match app inference.
    clean_df["Sex"] = clean_df["Sex"].astype(str).str.strip().str.lower()
    clean_df = clean_df[clean_df["Sex"].isin(SEX_ENCODING)].copy()
    clean_df["Sex_Label"] = clean_df["Sex"].str.title()
    clean_df["Sex"] = clean_df["Sex"].map(SEX_ENCODING).astype(int)

    clean_df["Pclass"] = clean_df["Pclass"].astype(int)
    clean_df["Age"] = clean_df["Age"].astype(float)
    clean_df["Fare"] = clean_df["Fare"].astype(float)
    clean_df[TARGET_COLUMN] = clean_df[TARGET_COLUMN].astype(int)

    features = clean_df[FEATURE_COLUMNS]
    target = clean_df[TARGET_COLUMN]
    return features, target, clean_df


def train_and_evaluate(
    features: pd.DataFrame, target: pd.Series
) -> tuple[DecisionTreeClassifier, dict[str, Any]]:
    """Train a DecisionTreeClassifier and compute evaluation metrics."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        random_state=42,
    )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    cv_scores = cross_val_score(model, features, target, cv=5, scoring="accuracy")
    cm = confusion_matrix(y_test, y_pred)

    feature_importances = {
        col: round(float(imp), 4)
        for col, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }

    metrics: dict[str, Any] = {
        "model_type": "DecisionTreeClassifier",
        "criterion": "gini",
        "max_depth": 4,
        "tree_depth": int(model.get_depth()),
        "n_leaves": int(model.get_n_leaves()),
        "features": FEATURE_COLUMNS,
        "sex_encoding": SEX_ENCODING,
        "total_records": int(len(features)),
        "train_records": int(len(x_train)),
        "test_records": int(len(x_test)),
        "survival_rate": round(float(target.mean()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "confusion_matrix": cm.tolist(),
        "feature_importances": feature_importances,
    }
    return model, metrics


def save_artifacts(
    model: DecisionTreeClassifier,
    metrics: dict[str, Any],
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    """Persist trained model and evaluation metrics to disk."""
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> None:
    """Run the full training pipeline and print summary metrics."""
    raw_df = load_data()
    features, target, _ = preprocess_data(raw_df)
    model, metrics = train_and_evaluate(features, target)
    save_artifacts(model, metrics)

    print("Model trained successfully.")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Dataset records (complete): {metrics['total_records']}")
    print(f"Test Accuracy: {metrics['test_accuracy'] * 100:.1f}%")
    print(f"5-Fold CV Accuracy: {metrics['cv_accuracy_mean'] * 100:.1f}%")
    print(f"Feature Importances: {metrics['feature_importances']}")


if __name__ == "__main__":
    main()