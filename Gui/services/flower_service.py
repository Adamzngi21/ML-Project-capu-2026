
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "Models" / "part_b_models" / "logreg_flowers.joblib"


def rgb_to_hsv_np(img):
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    maxc = np.max(img, axis=2)
    minc = np.min(img, axis=2)
    delta = maxc - minc

    v = maxc
    s = np.where(maxc != 0, delta / (maxc + 1e-8), 0.0)

    rc = (maxc - r) / (delta + 1e-8)
    gc = (maxc - g) / (delta + 1e-8)
    bc = (maxc - b) / (delta + 1e-8)

    h = np.zeros_like(maxc)
    h = np.where(maxc == r, bc - gc, h)
    h = np.where(maxc == g, 2.0 + rc - bc, h)
    h = np.where(maxc == b, 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    h = np.where(delta == 0, 0.0, h)

    return np.stack([h, s, v], axis=2)


def get_hsv_hist(hsv_img, bins):
    histograms = []

    for channel in range(3):
        hist, _ = np.histogram(
            hsv_img[:, :, channel],
            bins=bins,
            range=(0, 1)
        )
        histograms.append(hist)

    hist = np.concatenate(histograms)
    return hist / (np.sum(hist) + 1e-8)


def extract_features(img, img_size, bins):
    hsv = rgb_to_hsv_np(img)

    full_color = get_hsv_hist(hsv, bins)

    margin = img_size // 4
    center = hsv[margin:-margin, margin:-margin, :]
    center_color = get_hsv_hist(center, bins)

    gray = np.mean(img, axis=2)
    gx = np.diff(gray, axis=1)[:-1, :]
    gy = np.diff(gray, axis=0)[:, :-1]

    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx)

    edge_hist, _ = np.histogram(
        orientation,
        bins=bins,
        range=(-np.pi, np.pi),
        weights=magnitude
    )

    edge_features = edge_hist / (np.sum(edge_hist) + 1e-8)

    return np.concatenate([
        full_color,
        center_color,
        edge_features
    ])


@st.cache_resource
def load_flower_model():
    return joblib.load(MODEL_PATH)


def predict_flower(image):
    bundle = load_flower_model()

    img_size = bundle["img_size"]
    bins = bundle["bins"]

    image = image.convert("RGB").resize((img_size, img_size))
    img = np.asarray(image, dtype=np.float32) / 255.0

    features = extract_features(img, img_size, bins)
    features = features.reshape(1, -1)

    features = (features - bundle["mean"]) / bundle["std"]

    model = bundle["model"]
    probabilities = model.predict_proba(features)[0]
    predicted_label = model.predict(features)[0]

    classes = model.classes_
    class_names = bundle["class_names"]

    class_index = list(classes).index(predicted_label)
    prediction = class_names[int(predicted_label)]

    results = {
        class_names[int(label)]: float(probability)
        for label, probability in zip(classes, probabilities)
    }

    return prediction, float(probabilities[class_index]), results
