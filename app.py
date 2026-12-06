"""Titanic Survival Prediction – Machine Learning Web App.

A responsive, production-ready Streamlit application powered by a trained
Decision Tree Classifier (``model.joblib``) for predicting passenger survival
on the RMS Titanic from Passenger Class, Gender, Age, and Fare.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from train_model import (
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    SEX_ENCODING,
    load_data,
    preprocess_data,
    save_artifacts,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "titanic.csv"

PCLASS_OPTIONS: dict[int, str] = {
    1: "1st Class — Upper Deck",
    2: "2nd Class — Middle Deck",
    3: "3rd Class — Lower Deck",
}

PRESET_PASSENGERS: dict[str, dict[str, Any]] = {
    "first_class_woman": {"pclass": 1, "sex": "Female", "age": 28.0, "fare": 84.50},
    "third_class_man": {"pclass": 3, "sex": "Male", "age": 26.0, "fare": 7.90},
    "child_passenger": {"pclass": 2, "sex": "Female", "age": 6.0, "fare": 26.00},
}

DEFAULT_METRICS: dict[str, Any] = {
    "model_type": "DecisionTreeClassifier",
    "criterion": "gini",
    "max_depth": 4,
    "tree_depth": 4,
    "n_leaves": 14,
    "features": FEATURE_COLUMNS,
    "sex_encoding": SEX_ENCODING,
    "total_records": 714,
    "train_records": 571,
    "test_records": 143,
    "survival_rate": 0.4062,
    "test_accuracy": 0.7972,
    "precision": 0.7636,
    "recall": 0.7241,
    "f1_score": 0.7434,
    "cv_accuracy_mean": 0.7900,
    "cv_accuracy_std": 0.0250,
    "confusion_matrix": [[72, 13], [16, 42]],
    "feature_importances": {
        "Pclass": 0.2350,
        "Sex": 0.5451,
        "Age": 0.1376,
        "Fare": 0.0824,
    },
}


@st.cache_resource(show_spinner=False)
def load_model_and_metrics() -> tuple[Any, dict[str, Any], str]:
    """Load ``model.joblib`` and metrics, falling back to training if missing."""
    metrics = dict(DEFAULT_METRICS)
    if METRICS_PATH.exists():
        try:
            loaded_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded_metrics, dict):
                metrics.update(loaded_metrics)
        except (OSError, json.JSONDecodeError):
            pass

    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
            # Support either a bare sklearn estimator/pipeline or a dict bundle.
            if isinstance(loaded, dict) and "model" in loaded:
                model = loaded["model"]
                if isinstance(loaded.get("metrics"), dict):
                    metrics.update(loaded["metrics"])
                return model, metrics, "Loaded pre-trained model.joblib"
            return loaded, metrics, "Loaded pre-trained model.joblib"
        except Exception as exc:
            # If pickle fails (e.g., cross-version mismatch on cloud), retrain cleanly.
            raw_df = load_data(DATA_PATH)
            features, target, _ = preprocess_data(raw_df)
            model, trained_metrics = train_and_evaluate(features, target)
            save_artifacts(model, trained_metrics)
            return (
                model,
                trained_metrics,
                f"Rebuilt model.joblib after load warning ({type(exc).__name__})",
            )

    raw_df = load_data(DATA_PATH)
    features, target, _ = preprocess_data(raw_df)
    model, trained_metrics = train_and_evaluate(features, target)
    save_artifacts(model, trained_metrics)
    return model, trained_metrics, "Trained fresh model.joblib from dataset"


@st.cache_data(show_spinner=False)
def load_dataset_summary() -> pd.DataFrame:
    """Load cleaned Titanic records for dashboard visualizations."""
    raw_df = load_data(DATA_PATH)
    _, _, clean_df = preprocess_data(raw_df)
    return clean_df


def validate_inputs(
    pclass: Any, sex: Any, age: Any, fare: Any
) -> tuple[bool, list[str]]:
    """Validate passenger input values before feature encoding and inference."""
    errors: list[str] = []

    if pclass not in (1, 2, 3):
        errors.append("Passenger Class must be 1st (1), 2nd (2), or 3rd (3).")

    if not isinstance(sex, str) or sex.strip().title() not in ("Male", "Female"):
        errors.append("Gender must be either Female or Male.")

    try:
        age_val = float(age)
        if not math.isfinite(age_val) or age_val < 0.0 or age_val > 120.0:
            errors.append("Age must be a valid number between 0 and 120 years.")
    except (TypeError, ValueError):
        errors.append("Age must be a valid numeric value.")

    try:
        fare_val = float(fare)
        if not math.isfinite(fare_val) or fare_val < 0.0 or fare_val > 1000.0:
            errors.append("Ticket Fare must be between £0.00 and £1,000.00.")
    except (TypeError, ValueError):
        errors.append("Ticket Fare must be a valid numeric value.")

    return len(errors) == 0, errors


def build_feature_frame(
    model: Any,
    pclass: int,
    sex: str,
    age: float,
    fare: float,
    sex_encoding: dict[str, int],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the trained model's feature schema."""
    sex_key = sex.strip().lower()
    encoded_values: dict[str, Any] = {
        "Pclass": int(pclass),
        "Sex": int(sex_encoding[sex_key]),
        "Age": float(age),
        "Fare": float(fare),
    }

    expected_cols = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
    row = {col: encoded_values[col] for col in expected_cols if col in encoded_values}
    if len(row) != len(expected_cols):
        missing = [col for col in expected_cols if col not in row]
        raise ValueError(f"Model expects unsupported feature columns: {missing}")

    return pd.DataFrame([row], columns=expected_cols)


def extract_decision_rules(model: Any, input_df: pd.DataFrame) -> list[str]:
    """Extract the actual decision path rules traversed by the Decision Tree."""
    if not hasattr(model, "tree_") or not hasattr(model, "decision_path"):
        return []

    tree = model.tree_
    feature_names = list(input_df.columns)
    node_indicator = model.decision_path(input_df)
    node_index = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    rules: list[str] = []
    for node_id in node_index[:-1]:
        feat_idx = int(tree.feature[node_id])
        if feat_idx < 0:
            continue
        feat_name = feature_names[feat_idx]
        threshold = float(tree.threshold[node_id])
        sample_val = float(input_df.iloc[0, feat_idx])
        went_left = sample_val <= threshold

        if feat_name == "Sex":
            label = "Male (0)" if went_left else "Female (1)"
            rules.append(f"Gender is {label}")
        elif feat_name == "Pclass":
            op = "<=" if went_left else ">"
            rules.append(f"Passenger Class {int(sample_val)} ({op} {threshold:.1f})")
        elif feat_name == "Age":
            op = "<=" if went_left else ">"
            rules.append(f"Age {sample_val:.1f} yrs ({op} {threshold:.1f})")
        elif feat_name == "Fare":
            op = "<=" if went_left else ">"
            rules.append(f"Fare £{sample_val:.2f} ({op} £{threshold:.2f})")
        else:
            op = "<=" if went_left else ">"
            rules.append(f"{feat_name} {sample_val:.2f} ({op} {threshold:.2f})")

    return rules


def predict_survival(
    model: Any,
    pclass: int,
    sex: str,
    age: float,
    fare: float,
    sex_encoding: dict[str, int],
) -> dict[str, Any]:
    """Run real inference on the loaded model and return probabilities and rules."""
    input_df = build_feature_frame(model, pclass, sex, age, fare, sex_encoding)
    prediction = int(model.predict(input_df)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        surv_idx = classes.index(1) if 1 in classes else -1
        survival_prob = float(probs[surv_idx])
    else:
        survival_prob = float(prediction)

    survival_prob = min(max(survival_prob, 0.0), 1.0)
    rules = extract_decision_rules(model, input_df)

    return {
        "survived": prediction == 1,
        "prediction_label": "Survived" if prediction == 1 else "Not Survived",
        "survival_probability": survival_prob,
        "non_survival_probability": 1.0 - survival_prob,
        "pclass": pclass,
        "sex": sex,
        "age": age,
        "fare": fare,
        "decision_rules": rules,
    }


def svg_icon(name: str, color: str = "#00E5CC", size: int = 18) -> str:
    """Return a crisp monochrome/teal inline SVG icon."""
    icons = {
        "anchor": (
            '<circle cx="12" cy="5" r="2.2"/>'
            '<line x1="12" y1="7.2" x2="12" y2="21"/>'
            '<path d="M5 13H2a10 10 0 0 0 20 0h-3"/>'
            '<line x1="9" y1="10" x2="15" y2="10"/>'
        ),
        "sliders": (
            '<line x1="4" y1="21" x2="4" y2="14"/>'
            '<line x1="4" y1="10" x2="4" y2="3"/>'
            '<line x1="12" y1="21" x2="12" y2="12"/>'
            '<line x1="12" y1="8" x2="12" y2="3"/>'
            '<line x1="20" y1="21" x2="20" y2="16"/>'
            '<line x1="20" y1="12" x2="20" y2="3"/>'
            '<line x1="1" y1="14" x2="7" y2="14"/>'
            '<line x1="9" y1="8" x2="15" y2="8"/>'
            '<line x1="17" y1="16" x2="23" y2="16"/>'
        ),
        "pulse": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
        "shield_check": (
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<polyline points="9 12 11.2 14.2 15.5 9.8"/>'
        ),
        "shield_alert": (
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<line x1="12" y1="8" x2="12" y2="12"/>'
            '<line x1="12" y1="16" x2="12.01" y2="16"/>'
        ),
        "compass": (
            '<circle cx="12" cy="12" r="10"/>'
            '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>'
        ),
        "cpu": (
            '<rect x="4" y="4" width="16" height="16" rx="2"/>'
            '<rect x="9" y="9" width="6" height="6"/>'
            '<line x1="9" y1="1" x2="9" y2="4"/>'
            '<line x1="15" y1="1" x2="15" y2="4"/>'
            '<line x1="9" y1="20" x2="9" y2="23"/>'
            '<line x1="15" y1="20" x2="15" y2="23"/>'
            '<line x1="20" y1="9" x2="23" y2="9"/>'
            '<line x1="20" y1="14" x2="23" y2="14"/>'
            '<line x1="1" y1="9" x2="4" y2="9"/>'
            '<line x1="1" y1="14" x2="4" y2="14"/>'
        ),
        "bar_chart": (
            '<line x1="18" y1="20" x2="18" y2="10"/>'
            '<line x1="12" y1="20" x2="12" y2="4"/>'
            '<line x1="6" y1="20" x2="6" y2="14"/>'
        ),
        "info": (
            '<circle cx="12" cy="12" r="10"/>'
            '<line x1="12" y1="16" x2="12" y2="12"/>'
            '<line x1="12" y1="8" x2="12.01" y2="8"/>'
        ),
    }
    body = icons.get(name, icons["anchor"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align:middle; flex-shrink:0;">{body}</svg>'
    )


def inject_custom_css() -> None:
    """Inject responsive Black & Teal Dark Luxury CSS and glassmorphism styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {
            --bg-black: #000000;
            --bg-charcoal: #111111;
            --bg-graphite: #1A1A1A;
            --teal-electric: #00E5CC;
            --cyan-accent: #00B8D9;
            --text-white: #FFFFFF;
            --text-grey: #A0A0A0;
            --border-dark: #333333;
        }

        html, body, .stApp, [data-testid="stAppViewContainer"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background-color: #000000;
            background-image:
                radial-gradient(circle at 15% 0%, rgba(0, 229, 204, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 88% 12%, rgba(0, 184, 217, 0.06) 0%, transparent 36%);
            color: #FFFFFF;
        }

        [data-testid="stHeader"] {
            background-color: rgba(0, 0, 0, 0.85);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid #1A1A1A;
        }

        [data-testid="stSidebar"] {
            background-color: #111111;
            border-right: 1px solid #333333;
        }

        [data-testid="stSidebar"] * {
            color: #FFFFFF;
        }

        h1, h2, h3, h4, .hero-title, .section-heading {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        hr {
            border-color: #262626 !important;
            margin: 1.75rem 0 !important;
        }

        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(14px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes fillBar {
            from {
                width: 0%;
            }
        }

        .hero-banner {
            background: linear-gradient(145deg, #111111 0%, #1A1A1A 65%, #072226 100%);
            border-radius: 22px;
            padding: 2.3rem 2.5rem;
            color: #FFFFFF;
            margin-bottom: 1.9rem;
            border: 1px solid #333333;
            box-shadow:
                0 24px 60px rgba(0, 0, 0, 0.85),
                0 0 40px rgba(0, 229, 204, 0.07);
            position: relative;
            overflow: hidden;
            animation: fadeInUp 0.55s ease-out;
        }

        .hero-banner::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, transparent 0%, #00E5CC 45%, #00B8D9 75%, transparent 100%);
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(0, 229, 204, 0.10);
            border: 1px solid rgba(0, 229, 204, 0.38);
            color: #00E5CC;
            padding: 0.38rem 0.92rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.95rem;
        }

        .hero-title {
            font-size: clamp(1.6rem, 3vw, 2.45rem);
            font-weight: 800;
            line-height: 1.18;
            margin: 0 0 0.7rem 0;
            letter-spacing: -0.025em;
            background: linear-gradient(95deg, #FFFFFF 0%, #00E5CC 58%, #00B8D9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            font-size: 1rem;
            line-height: 1.62;
            color: #A0A0A0;
            max-width: 760px;
            margin: 0 0 1.35rem 0;
        }

        .hero-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.7rem;
        }

        .hero-chip {
            background: #111111;
            border: 1px solid #333333;
            border-radius: 10px;
            padding: 0.45rem 0.85rem;
            font-size: 0.82rem;
            color: #A0A0A0;
            font-weight: 500;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        .hero-chip:hover {
            border-color: rgba(0, 229, 204, 0.55);
            box-shadow: 0 0 14px rgba(0, 229, 204, 0.14);
        }

        .hero-chip strong {
            color: #00E5CC;
            font-weight: 700;
        }

        .section-heading {
            font-size: 1.25rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0.35rem 0 0.25rem 0;
            display: flex;
            align-items: center;
            gap: 0.55rem;
            letter-spacing: -0.01em;
        }

        .section-sub {
            font-size: 0.92rem;
            color: #A0A0A0;
            margin-bottom: 1.05rem;
        }

        .section-sub code {
            background: #111111;
            color: #00E5CC;
            border: 1px solid #333333;
            padding: 0.12rem 0.42rem;
            border-radius: 6px;
            font-size: 0.84rem;
        }

        [data-testid="stForm"] {
            background: #1A1A1A;
            border: 1px solid #333333;
            border-radius: 18px;
            padding: 1.5rem 1.5rem 1.35rem 1.5rem;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.65);
        }

        [data-testid="stForm"] label,
        [data-testid="stWidgetLabel"] p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > div {
            background-color: #111111 !important;
            border-color: #333333 !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }

        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover,
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within {
            border-color: #00E5CC !important;
            box-shadow: 0 0 0 1px #00E5CC, 0 0 16px rgba(0, 229, 204, 0.22) !important;
        }

        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {
            color: #FFFFFF !important;
        }

        div[data-testid="stNumberInput"] button {
            background-color: #1A1A1A !important;
            color: #00E5CC !important;
            border-color: #333333 !important;
        }

        div[data-testid="stNumberInput"] button:hover {
            background-color: #242424 !important;
            color: #FFFFFF !important;
        }

        div[role="radiogroup"] {
            gap: 0.75rem;
        }

        div[role="radiogroup"] > label {
            background: #111111;
            border: 1px solid #333333;
            border-radius: 10px;
            padding: 0.48rem 0.95rem;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        div[role="radiogroup"] > label:hover {
            border-color: #00E5CC;
            box-shadow: 0 0 12px rgba(0, 229, 204, 0.16);
        }

        .surface-card {
            background: #1A1A1A;
            border: 1px solid #333333;
            border-radius: 18px;
            padding: 1.55rem;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.65);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            animation: fadeInUp 0.45s ease-out;
        }

        .surface-card:hover {
            border-color: rgba(0, 229, 204, 0.4);
            box-shadow: 0 18px 44px rgba(0, 0, 0, 0.8), 0 0 24px rgba(0, 229, 204, 0.08);
        }

        .surface-card code {
            background: #111111;
            color: #00E5CC;
            border: 1px solid #333333;
            padding: 0.1rem 0.4rem;
            border-radius: 6px;
        }

        /* Glassmorphism Prediction Result Card */
        .result-card {
            border-radius: 20px;
            padding: 1.85rem;
            animation: fadeInUp 0.45s ease-out;
            background: linear-gradient(
                145deg,
                rgba(26, 26, 26, 0.88) 0%,
                rgba(17, 17, 17, 0.72) 100%
            );
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid #333333;
            box-shadow: 0 22px 50px rgba(0, 0, 0, 0.8);
            position: relative;
            overflow: hidden;
        }

        .result-card-survived {
            border: 1px solid rgba(0, 229, 204, 0.45);
            box-shadow:
                0 22px 52px rgba(0, 0, 0, 0.82),
                0 0 36px rgba(0, 229, 204, 0.14);
        }

        .result-card-survived::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #00E5CC 0%, #00B8D9 100%);
        }

        .result-card-not-survived {
            border: 1px solid rgba(160, 160, 160, 0.32);
            box-shadow:
                0 22px 52px rgba(0, 0, 0, 0.82),
                0 0 26px rgba(0, 184, 217, 0.07);
        }

        .result-card-not-survived::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #4B5563 0%, #00B8D9 100%);
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.48rem;
            padding: 0.42rem 0.98rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        .pill-survived {
            background: rgba(0, 229, 204, 0.14);
            color: #00E5CC;
            border: 1px solid rgba(0, 229, 204, 0.45);
            box-shadow: 0 0 18px rgba(0, 229, 204, 0.18);
        }

        .pill-not-survived {
            background: rgba(255, 255, 255, 0.06);
            color: #FFFFFF;
            border: 1px solid #444444;
        }

        .prob-hero {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: clamp(2.35rem, 4.2vw, 3.35rem);
            font-weight: 800;
            line-height: 1.05;
            margin: 0.9rem 0 0.3rem 0;
            background: linear-gradient(95deg, #00E5CC 0%, #00B8D9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .prob-hero-muted {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: clamp(2.35rem, 4.2vw, 3.35rem);
            font-weight: 800;
            line-height: 1.05;
            margin: 0.9rem 0 0.3rem 0;
            background: linear-gradient(95deg, #FFFFFF 0%, #A0A0A0 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .prob-caption {
            font-size: 0.92rem;
            color: #A0A0A0;
            margin-bottom: 1rem;
        }

        .prob-caption strong {
            color: #FFFFFF;
        }

        .prob-track {
            width: 100%;
            height: 12px;
            background: #111111;
            border: 1px solid #333333;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.65rem 0 1.2rem 0;
        }

        .prob-fill-survived {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #00B8D9 0%, #00E5CC 100%);
            box-shadow: 0 0 16px rgba(0, 229, 204, 0.65);
            animation: fillBar 0.7s ease-out;
        }

        .prob-fill-not-survived {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #333333 0%, #00B8D9 100%);
            animation: fillBar 0.7s ease-out;
        }

        .summary-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.7rem;
            margin-top: 1rem;
        }

        .summary-item {
            background: rgba(17, 17, 17, 0.85);
            border: 1px solid #333333;
            border-radius: 12px;
            padding: 0.72rem 0.9rem;
            transition: border-color 0.2s ease;
        }

        .summary-item:hover {
            border-color: rgba(0, 229, 204, 0.45);
        }

        .summary-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #A0A0A0;
        }

        .summary-value {
            font-size: 0.96rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 0.2rem;
        }

        .rule-box {
            margin-top: 1.15rem;
            padding-top: 0.95rem;
            border-top: 1px solid #333333;
        }

        .rule-title {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #00E5CC;
        }

        .rule-list {
            margin: 0.55rem 0 0 0;
            padding-left: 1.15rem;
            color: #D4D4D4;
            font-size: 0.88rem;
            line-height: 1.65;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.45rem 0;
        }

        .kpi-card {
            background: #1A1A1A;
            border: 1px solid #333333;
            border-top: 2px solid #00E5CC;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.6);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }

        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(0, 229, 204, 0.55);
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.75), 0 0 22px rgba(0, 229, 204, 0.14);
        }

        .kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #A0A0A0;
        }

        .kpi-value {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.78rem;
            font-weight: 800;
            color: #00E5CC;
            margin: 0.3rem 0 0.2rem 0;
        }

        .kpi-note {
            font-size: 0.8rem;
            color: #A0A0A0;
            font-weight: 500;
        }

        .step-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.35rem 0;
        }

        .step-card {
            background: #1A1A1A;
            border: 1px solid #333333;
            border-radius: 16px;
            padding: 1.25rem;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.6);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }

        .step-card:hover {
            transform: translateY(-2px);
            border-color: rgba(0, 229, 204, 0.5);
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.75), 0 0 20px rgba(0, 229, 204, 0.1);
        }

        .step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 30px;
            border-radius: 8px;
            background: rgba(0, 229, 204, 0.12);
            border: 1px solid rgba(0, 229, 204, 0.45);
            color: #00E5CC;
            font-weight: 800;
            font-size: 0.86rem;
            margin-bottom: 0.7rem;
        }

        .step-title {
            font-weight: 700;
            color: #FFFFFF;
            font-size: 1rem;
            margin-bottom: 0.38rem;
        }

        .step-desc {
            font-size: 0.87rem;
            color: #A0A0A0;
            line-height: 1.58;
        }

        .placeholder-card {
            background: linear-gradient(
                145deg,
                rgba(26, 26, 26, 0.85) 0%,
                rgba(17, 17, 17, 0.72) 100%
            );
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px dashed rgba(0, 229, 204, 0.42);
            border-radius: 20px;
            padding: 2.5rem 1.75rem;
            text-align: center;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.7);
            animation: fadeInUp 0.45s ease-out;
        }

        .placeholder-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 54px;
            height: 54px;
            border-radius: 14px;
            background: rgba(0, 229, 204, 0.1);
            border: 1px solid rgba(0, 229, 204, 0.35);
            margin-bottom: 0.85rem;
            box-shadow: 0 0 20px rgba(0, 229, 204, 0.14);
        }

        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] button {
            background: linear-gradient(135deg, #00E5CC 0%, #00B8D9 100%) !important;
            color: #000000 !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 800 !important;
            letter-spacing: 0.01em;
            padding: 0.68rem 1.3rem !important;
            box-shadow: 0 6px 20px rgba(0, 229, 204, 0.32) !important;
            transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
        }

        .stButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            transform: translateY(-1px);
            box-shadow: 0 0 26px rgba(0, 229, 204, 0.6), 0 8px 22px rgba(0, 184, 217, 0.38) !important;
            filter: brightness(1.06);
        }

        .stButton > button[kind="secondary"] {
            background: #1A1A1A !important;
            border-radius: 10px !important;
            border: 1px solid #333333 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease, color 0.2s ease, transform 0.18s ease !important;
        }

        .stButton > button[kind="secondary"]:hover {
            border-color: #00E5CC !important;
            color: #00E5CC !important;
            box-shadow: 0 0 18px rgba(0, 229, 204, 0.24) !important;
            transform: translateY(-1px);
        }

        .footer-bar {
            margin-top: 2.3rem;
            padding-top: 1.25rem;
            border-top: 1px solid #333333;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.75rem;
            font-size: 0.84rem;
            color: #A0A0A0;
        }

        .footer-bar strong {
            color: #00E5CC;
        }

        @media (max-width: 900px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .step-grid {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 640px) {
            .block-container {
                padding-top: 0.9rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .hero-banner {
                padding: 1.5rem 1.25rem;
                border-radius: 16px;
            }
            .kpi-grid,
            .summary-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metrics: dict[str, Any], model_status: str) -> None:
    """Render a consistent Black & Teal sidebar with model overview."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="background:#1A1A1A; border:1px solid #333333; border-radius:14px; padding:1.1rem; margin-bottom:1rem;">
                <div style="display:flex; align-items:center; gap:0.5rem; color:#00E5CC; font-weight:700; font-size:0.86rem; text-transform:uppercase; letter-spacing:0.05em;">
                    {svg_icon("anchor", "#00E5CC", 16)} Model Telemetry
                </div>
                <div style="color:#FFFFFF; font-size:1.45rem; font-weight:800; margin:0.45rem 0 0.15rem 0;">
                    {metrics['test_accuracy'] * 100:.1f}%
                </div>
                <div style="color:#A0A0A0; font-size:0.82rem; line-height:1.5;">
                    Decision Tree Classifier<br/>
                    Max Depth: {metrics.get('tree_depth', 4)} · Leaves: {metrics.get('n_leaves', 14)}<br/>
                    Status: {html.escape(model_status)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hero(metrics: dict[str, Any]) -> None:
    """Render the top hero banner."""
    acc_pct = metrics["test_accuracy"] * 100
    anchor_svg = svg_icon("anchor", "#00E5CC", 15)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{anchor_svg} Maritime AI Survival Classifier</div>
            <h1 class="hero-title">Titanic Survival Prediction – Machine Learning Web App</h1>
            <p class="hero-subtitle">
                Estimate passenger survival probability aboard the RMS Titanic using a
                Scikit-learn Decision Tree Classifier trained on historical passenger records.
            </p>
            <div class="hero-chips">
                <span class="hero-chip">Test Accuracy: <strong>{acc_pct:.1f}%</strong></span>
                <span class="hero-chip">Model: <strong>Decision Tree (depth {metrics.get('tree_depth', 4)})</strong></span>
                <span class="hero-chip">Features: <strong>Class · Gender · Age · Fare</strong></span>
                <span class="hero-chip">Dataset: <strong>{metrics.get('total_records', 714)} records</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_form_state() -> None:
    """Initialize passenger input session state keys once."""
    defaults = {
        "input_pclass": 1,
        "input_sex": "Female",
        "input_age": 28.0,
        "input_fare": 84.50,
        "last_prediction": None,
        "validation_errors": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_key: str) -> None:
    """Apply a sample passenger preset into session state."""
    preset = PRESET_PASSENGERS[preset_key]
    st.session_state["input_pclass"] = preset["pclass"]
    st.session_state["input_sex"] = preset["sex"]
    st.session_state["input_age"] = preset["age"]
    st.session_state["input_fare"] = preset["fare"]
    st.session_state["validation_errors"] = []


def render_prediction_result(result: dict[str, Any] | None) -> None:
    """Render either the onboarding state or the glassmorphism prediction card."""
    if result is None:
        compass_svg = svg_icon("compass", "#00E5CC", 26)
        st.markdown(
            f"""
            <div class="placeholder-card">
                <div class="placeholder-icon">{compass_svg}</div>
                <h3 style="color:#FFFFFF; margin:0 0 0.45rem 0;">Ready to Predict Survival</h3>
                <p style="color:#A0A0A0; font-size:0.94rem; max-width:420px; margin:0 auto; line-height:1.6;">
                    Configure a passenger's class, gender, age, and ticket fare on the left,
                    then click <strong style="color:#00E5CC;">Predict Survival</strong> to compute real-time survival probability.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    survived = result["survived"]
    surv_pct = result["survival_probability"] * 100
    non_surv_pct = result["non_survival_probability"] * 100
    card_cls = "result-card-survived" if survived else "result-card-not-survived"
    pill_cls = "pill-survived" if survived else "pill-not-survived"
    prob_cls = "prob-hero" if survived else "prob-hero-muted"
    fill_cls = "prob-fill-survived" if survived else "prob-fill-not-survived"
    badge_icon = svg_icon("shield_check", "#00E5CC", 15) if survived else svg_icon("shield_alert", "#A0A0A0", 15)
    status_text = html.escape(result["prediction_label"])

    rules_html = ""
    if result["decision_rules"]:
        items = "".join(
            f"<li>{html.escape(rule)}</li>" for rule in result["decision_rules"]
        )
        rules_html = (
            '<div class="rule-box">'
            '<div class="rule-title">Decision Tree Path Used</div>'
            f'<ol class="rule-list">{items}</ol>'
            "</div>"
        )

    summary_class = html.escape(PCLASS_OPTIONS[result["pclass"]].split(" — ")[0])
    summary_sex = html.escape(result["sex"])

    st.markdown(
        f"""
        <div class="result-card {card_cls}">
            <span class="status-pill {pill_cls}">{badge_icon} Prediction: {status_text}</span>
            <div class="{prob_cls}">{surv_pct:.1f}%</div>
            <div class="prob-caption">
                Estimated Survival Probability &nbsp;·&nbsp;
                Non-Survival Probability: <strong>{non_surv_pct:.1f}%</strong>
            </div>
            <div class="prob-track" role="progressbar" aria-valuenow="{surv_pct:.1f}" aria-valuemin="0" aria-valuemax="100">
                <div class="{fill_cls}" style="width: {surv_pct:.1f}%;"></div>
            </div>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-label">Passenger Class</div>
                    <div class="summary-value">{summary_class}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Gender</div>
                    <div class="summary-value">{summary_sex}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Age</div>
                    <div class="summary-value">{result['age']:.1f} years</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Ticket Fare</div>
                    <div class="summary-value">£{result['fare']:.2f}</div>
                </div>
            </div>
            {rules_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_explanation(model: Any, metrics: dict[str, Any]) -> None:
    """Render how the Decision Tree Classifier works plus real feature importances."""
    st.markdown(
        f'<h2 class="section-heading">{svg_icon("cpu", "#00E5CC", 20)} How the Machine Learning Model Works</h2>'
        '<p class="section-sub">Transparent, rule-based classification learned directly from historical RMS Titanic passenger data.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="step-grid">
            <div class="step-card">
                <div class="step-num">01</div>
                <div class="step-title">Feature Encoding</div>
                <div class="step-desc">
                    Passenger Class (1–3), Age, and Fare are kept numeric, while Gender is mapped
                    deterministically (Male = 0, Female = 1) to match training encoding.
                </div>
            </div>
            <div class="step-card">
                <div class="step-num">02</div>
                <div class="step-title">Gini Impurity Splitting</div>
                <div class="step-desc">
                    During training, the Decision Tree selects thresholds on Gender, Class, Age, and Fare
                    that best separate survivors from non-survivors up to depth 4.
                </div>
            </div>
            <div class="step-card">
                <div class="step-num">03</div>
                <div class="step-title">Leaf Probability Estimate</div>
                <div class="step-desc">
                    Each input traverses the tree to a leaf node; the survival probability equals the
                    proportion of training survivors in that leaf.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hasattr(model, "feature_importances_"):
        cols = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
        importances = {
            col: float(val) for col, val in zip(cols, model.feature_importances_)
        }
    else:
        importances = metrics.get("feature_importances", DEFAULT_METRICS["feature_importances"])

    imp_df = (
        pd.DataFrame(
            {
                "Feature": list(importances.keys()),
                "Importance": [v * 100 for v in importances.values()],
            }
        )
        .sort_values("Importance", ascending=True)
        .reset_index(drop=True)
    )

    label_map = {
        "Sex": "Gender (Sex)",
        "Pclass": "Passenger Class",
        "Age": "Age (Years)",
        "Fare": "Ticket Fare (£)",
    }
    imp_df["Display"] = imp_df["Feature"].map(lambda c: label_map.get(c, c))

    fig = go.Figure(
        go.Bar(
            x=imp_df["Importance"],
            y=imp_df["Display"],
            orientation="h",
            text=[f"{v:.1f}%" for v in imp_df["Importance"]],
            textposition="outside",
            textfont=dict(color="#FFFFFF", size=12),
            marker=dict(
                color=["#264E54", "#007D8F", "#00B8D9", "#00E5CC"][: len(imp_df)],
                line=dict(color="#333333", width=1),
            ),
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Feature Importance Breakdown (Trained Decision Tree)",
            font=dict(size=15, color="#FFFFFF", family="Plus Jakarta Sans, Inter, sans-serif"),
        ),
        xaxis=dict(
            title=dict(text="Relative Importance (%)", font=dict(color="#A0A0A0", size=12)),
            range=[0, max(imp_df["Importance"].max() * 1.24, 10)],
            gridcolor="#262626",
            tickfont=dict(color="#A0A0A0", size=11),
            zeroline=False,
        ),
        yaxis=dict(title="", tickfont=dict(color="#FFFFFF", size=12)),
        plot_bgcolor="#1A1A1A",
        paper_bgcolor="#1A1A1A",
        margin=dict(l=24, r=36, t=52, b=40),
        height=275,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_dashboard(
    metrics: dict[str, Any], clean_df: pd.DataFrame, model_status: str
) -> None:
    """Render the model performance KPIs, charts, and project information dashboard."""
    st.markdown(
        f'<h2 class="section-heading">{svg_icon("bar_chart", "#00E5CC", 20)} Model Performance &amp; Project Dashboard</h2>'
        '<p class="section-sub">Evaluated on a stratified 80/20 holdout split and 5-fold cross-validation.</p>',
        unsafe_allow_html=True,
    )

    acc_pct = metrics["test_accuracy"] * 100
    cv_pct = metrics["cv_accuracy_mean"] * 100
    f1_pct = metrics["f1_score"] * 100
    total_records = metrics["total_records"]
    train_records = metrics["train_records"]
    test_records = metrics["test_records"]

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Model Accuracy</div>
                <div class="kpi-value">{acc_pct:.1f}%</div>
                <div class="kpi-note">Held-out test set ({test_records} passengers)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">5-Fold CV Accuracy</div>
                <div class="kpi-value">{cv_pct:.1f}%</div>
                <div class="kpi-note">Mean cross-validation score</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">F1 Score (Survived)</div>
                <div class="kpi-value">{f1_pct:.1f}%</div>
                <div class="kpi-note">Precision {metrics['precision']*100:.1f}% · Recall {metrics['recall']*100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Dataset Coverage</div>
                <div class="kpi-value">{total_records}</div>
                <div class="kpi-note">{train_records} train · {test_records} test records</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        cm = np.array(metrics.get("confusion_matrix", DEFAULT_METRICS["confusion_matrix"]))
        labels = ["Not Survived (0)", "Survived (1)"]
        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=[f"Pred: {lbl}" for lbl in labels],
                y=[f"Actual: {lbl}" for lbl in labels],
                text=cm,
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=16, color="#FFFFFF"),
                colorscale=[[0, "#111111"], [0.5, "#006B78"], [1, "#00E5CC"]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
            )
        )
        cm_fig.update_layout(
            title=dict(
                text="Test Set Confusion Matrix (143 Passengers)",
                font=dict(size=15, color="#FFFFFF", family="Plus Jakarta Sans, Inter, sans-serif"),
            ),
            xaxis=dict(tickfont=dict(color="#A0A0A0", size=11)),
            yaxis=dict(autorange="reversed", tickfont=dict(color="#A0A0A0", size=11)),
            plot_bgcolor="#1A1A1A",
            paper_bgcolor="#1A1A1A",
            margin=dict(l=24, r=24, t=52, b=40),
            height=315,
        )
        st.plotly_chart(cm_fig, width="stretch", config={"displayModeBar": False})

    with chart_col2:
        grouped = (
            clean_df.groupby(["Pclass", "Sex_Label"], as_index=False)["Survived"]
            .mean()
            .assign(Rate=lambda d: d["Survived"] * 100)
        )
        grouped["ClassLabel"] = grouped["Pclass"].map(
            {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
        )

        hist_fig = go.Figure()
        for gender, color in [("Female", "#00E5CC"), ("Male", "#006E82")]:
            subset = grouped[grouped["Sex_Label"] == gender]
            hist_fig.add_trace(
                go.Bar(
                    name=gender,
                    x=subset["ClassLabel"],
                    y=subset["Rate"],
                    text=[f"{v:.1f}%" for v in subset["Rate"]],
                    textposition="outside",
                    textfont=dict(color="#FFFFFF", size=11),
                    marker_color=color,
                    hovertemplate=f"{gender} · %{{x}}<br>Survival Rate: %{{y:.1f}}%<extra></extra>",
                )
            )
        hist_fig.update_layout(
            title=dict(
                text="Historical Survival Rate by Class & Gender",
                font=dict(size=15, color="#FFFFFF", family="Plus Jakarta Sans, Inter, sans-serif"),
            ),
            barmode="group",
            yaxis=dict(
                title=dict(text="Survival Rate (%)", font=dict(color="#A0A0A0", size=12)),
                range=[0, 114],
                gridcolor="#262626",
                tickfont=dict(color="#A0A0A0", size=11),
            ),
            xaxis=dict(title="", tickfont=dict(color="#FFFFFF", size=12)),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1,
                font=dict(color="#FFFFFF", size=12),
            ),
            plot_bgcolor="#1A1A1A",
            paper_bgcolor="#1A1A1A",
            margin=dict(l=24, r=24, t=58, b=40),
            height=315,
        )
        st.plotly_chart(hist_fig, width="stretch", config={"displayModeBar": False})

    safe_status = html.escape(model_status)
    info_svg = svg_icon("info", "#00E5CC", 18)
    st.markdown(
        f"""
        <div class="surface-card" style="margin-top:0.55rem;">
            <h3 style="margin:0 0 0.65rem 0; color:#FFFFFF; font-size:1.08rem; display:flex; align-items:center; gap:0.5rem;">
                {info_svg} Project Information &amp; Technical Architecture
            </h3>
            <p style="color:#A0A0A0; font-size:0.92rem; line-height:1.65; margin-bottom:0.9rem;">
                This application predicts RMS Titanic passenger survival using a supervised
                <strong style="color:#FFFFFF;">DecisionTreeClassifier</strong> (Gini criterion, <code>max_depth=4</code>)
                trained on 714 complete passenger records from the classic Titanic manifest dataset.
            </p>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-label">Model Artifact</div>
                    <div class="summary-value">model.joblib ({safe_status})</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Feature Encoding</div>
                    <div class="summary-value">Pclass (1–3), Sex (Male=0, Female=1), Age, Fare</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Technology Stack</div>
                    <div class="summary-value">Python · Streamlit · Scikit-learn · Pandas · Joblib</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Validation Split</div>
                    <div class="summary-value">80% Train / 20% Stratified Test (random_state=42)</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit web application."""
    st.set_page_config(
        page_title="Titanic Survival Prediction – Machine Learning Web App",
        page_icon="⚓",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    init_form_state()

    try:
        model, metrics, model_status = load_model_and_metrics()
        clean_df = load_dataset_summary()
    except Exception as exc:
        st.error(
            f"Unable to initialize the ML model or dataset: {exc}. "
            "Please verify that `model.joblib` or `titanic.csv` is present and valid."
        )
        st.stop()

    render_sidebar(metrics, model_status)
    render_hero(metrics)

    left_col, right_col = st.columns([1.02, 1.13], gap="large")

    with left_col:
        st.markdown(
            f'<h2 class="section-heading">{svg_icon("sliders", "#00E5CC", 20)} Passenger Details</h2>'
            '<p class="section-sub">Enter passenger attributes or choose a quick profile preset.</p>',
            unsafe_allow_html=True,
        )

        p_col1, p_col2, p_col3 = st.columns(3, gap="small")
        with p_col1:
            if st.button("1st Class Woman", width="stretch"):
                apply_preset("first_class_woman")
        with p_col2:
            if st.button("3rd Class Man", width="stretch"):
                apply_preset("third_class_man")
        with p_col3:
            if st.button("Child (2nd Class)", width="stretch"):
                apply_preset("child_passenger")

        with st.form("passenger_prediction_form", clear_on_submit=False):
            pclass = st.selectbox(
                "Passenger Class",
                options=[1, 2, 3],
                format_func=lambda c: PCLASS_OPTIONS[c],
                key="input_pclass",
                help="Ticket class reflects socio-economic status and deck location.",
            )

            sex = st.radio(
                "Gender",
                options=["Female", "Male"],
                horizontal=True,
                key="input_sex",
                help="Encoded as Male = 0, Female = 1 to match the trained model.",
            )

            age = st.number_input(
                "Age (Years)",
                min_value=0.0,
                max_value=120.0,
                step=1.0,
                format="%.1f",
                key="input_age",
                help="Passenger age in years (0 to 120).",
            )

            fare = st.number_input(
                "Ticket Fare (£ GBP)",
                min_value=0.0,
                max_value=1000.0,
                step=1.0,
                format="%.2f",
                key="input_fare",
                help="1912 ticket fare in British Pounds (typical medians: 3rd ~£8, 2nd ~£15, 1st ~£84).",
            )

            submitted = st.form_submit_button(
                "Predict Survival",
                type="primary",
                width="stretch",
            )

        if submitted:
            is_valid, errors = validate_inputs(pclass, sex, age, fare)
            if not is_valid:
                st.session_state["validation_errors"] = errors
                st.session_state["last_prediction"] = None
            else:
                st.session_state["validation_errors"] = []
                sex_encoding = metrics.get("sex_encoding", SEX_ENCODING)
                try:
                    st.session_state["last_prediction"] = predict_survival(
                        model=model,
                        pclass=int(pclass),
                        sex=str(sex),
                        age=float(age),
                        fare=float(fare),
                        sex_encoding=sex_encoding,
                    )
                except Exception as exc:
                    st.session_state["validation_errors"] = [
                        f"Prediction failed due to model inference error: {exc}"
                    ]
                    st.session_state["last_prediction"] = None

        for err in st.session_state.get("validation_errors", []):
            st.error(err)

    with right_col:
        st.markdown(
            f'<h2 class="section-heading">{svg_icon("pulse", "#00E5CC", 20)} Survival Prediction Result</h2>'
            '<p class="section-sub">Real-time prediction output and probability breakdown from <code>model.joblib</code>.</p>',
            unsafe_allow_html=True,
        )
        render_prediction_result(st.session_state.get("last_prediction"))

    st.divider()
    render_model_explanation(model, metrics)

    st.divider()
    render_dashboard(metrics, clean_df, model_status)

    st.markdown(
        """
        <div class="footer-bar">
            <span><strong>Titanic Survival Prediction</strong> · Decision Tree Classifier (79.7% Test Accuracy)</span>
            <span>Built with Python, Streamlit, Pandas, Scikit-learn &amp; Joblib</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
