
from pathlib import Path

import joblib
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "Models" / "part_c_models" / "logistic_regression_model.joblib"


@st.cache_resource
def load_news_model():
    return joblib.load(MODEL_PATH)


def classify_news(text):
    if not text or not text.strip():
        raise ValueError("Please enter some news text.")

    bundle = load_news_model()

    model = bundle["model"]
    vectorizer = bundle["vectorizer"]

    # Use the original trained TF-IDF vectorizer
    features = vectorizer.transform([text.strip()])

    probabilities = model.predict_proba(features)[0]
    predicted_class = model.predict(features)[0]

    results = {
        str(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }

    return str(predicted_class), float(max(probabilities)), results
