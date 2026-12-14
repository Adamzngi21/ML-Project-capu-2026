
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR
    / "part_a_numerical"
    / "data"
    / "full_hatla2ee2026_dataset.csv"
)

MODEL_PATH = (
    ROOT_DIR
    / "Models"
    / "part_a_models"
    / "Linear_regression.joblib"
)


@st.cache_data
def load_car_data():
    df = pd.read_csv(DATA_PATH)

    df["brand_model"] = (
        df["brand"].fillna("").astype(str)
        + " "
        + df["model"].fillna("").astype(str)
    ).str.strip()

    return df


@st.cache_resource
def load_car_model():
    return joblib.load(MODEL_PATH)


def get_car_options():
    df = load_car_data()

    return {
        "brands": sorted(df["brand"].dropna().unique().tolist()),
        "fuels": sorted(
            df["fuel"].fillna("Gas").unique().tolist()
        ),
        "transmissions": sorted(
            df["transmission"].dropna().unique().tolist()
        ),
        "years": (
            int(df["year"].min()),
            2026
        ),
        "data": df
    }


def predict_car_price(features):
    model = load_car_model()

    features = features.copy()

    if features["km"] == 0 and features["car_age"] >= 2:
        features["km"] = float("nan")

    input_df = pd.DataFrame([features])

    prediction = model.predict(input_df)

    return max(0, float(prediction[0]))
