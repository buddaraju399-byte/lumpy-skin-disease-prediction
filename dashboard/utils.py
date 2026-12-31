# DASHBOARD UTILITY FUNCTIONS

from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import joblib


# Project paths

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
CHARTS_DIR = ROOT / "charts"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


# Load dataset

@st.cache_data
def load_data():

    return pd.read_csv(
        DATA_DIR / "cleaned_lumpy.csv"
    )


# Load optimized model

@st.cache_resource
def load_model():

    return joblib.load(
        MODELS_DIR /
        "optimized_random_forest.joblib"
    )


# Load reports

@st.cache_data
def load_report(filename):

    return pd.read_csv(
        REPORTS_DIR / filename
    )


# Input validation

def validate_input(input_df, reference_df):

    features = reference_df.drop(
        columns=["lumpy"]
    ).columns.tolist()

    missing = [
        col for col in features
        if col not in input_df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing features: {missing}"
        )

    result = input_df[features].copy()

    for col in features:

        result[col] = pd.to_numeric(
            result[col],
            errors="raise"
        )

    if not np.isfinite(
        result.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Missing or infinite values detected."
        )

    for col in features:

        if col == "dominant_land_cover":

            allowed = reference_df[col].unique()

            if not result[col].isin(allowed).all():

                raise ValueError(
                    "Unknown land cover category."
                )

        else:

            minimum = reference_df[col].min()
            maximum = reference_df[col].max()

            if not result[col].between(
                minimum, maximum
            ).all():

                raise ValueError(
                    f"{col} must be between "
                    f"{minimum} and {maximum}."
                )

    return result


# Generate predictions

def predict_disease(input_df):

    reference_df = load_data()

    validated_df = validate_input(
        input_df,
        reference_df
    )

    model = load_model()

    prediction = model.predict(
        validated_df
    )

    probability = model.predict_proba(
        validated_df
    )[:, 1]

    return prediction, probability