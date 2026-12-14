"""Unified model loader and prediction interface for Part D.

This module exposes one common `predict(model_id, raw_input)` entry point that
works identically from CLI scripts and a future Streamlit GUI.
"""
from __future__ import annotations

import io
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from Gui.kmeans_features import KMEANS_IMG_SIZE, extract_kmeans_features
from Gui.registry import PROJECT_ROOT, ModelSpec, get_model_spec
from Gui.wrangle_pred import wrangle

# Import ONLY shared read-only preprocessing helpers (never training scripts).
_PART_B_CODE = PROJECT_ROOT / "part_b_images" / "code"
_PART_C_NOTEBOOKS = PROJECT_ROOT / "part_c_text" / "notebooks"

for _p in (_PART_B_CODE, _PART_C_NOTEBOOKS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from flower_classification import extract_features  # noqa: E402
from preprocess import load_config as load_text_config, preprocess_text  # noqa: E402

_BUNDLE_CACHE: dict[str, Any] = {}
_NUMERIC_SCHEMA_CACHE: dict[str, Any] | None = None

REQUIRED_NUMERIC = ("car_age", "brand", "brand_model")


@dataclass
class PredictionResult:
    model_id: str
    model_name: str
    input_type: str
    prediction: str
    raw_prediction: Any
    unit: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "input_type": self.input_type,
            "prediction": self.prediction,
            "raw_prediction": self.raw_prediction,
            "unit": self.unit,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "details": self.details,
        }

    def format_human(self) -> str:
        lines = [
            f"Model      : {self.model_name}",
            f"Prediction : {self.prediction}",
        ]
        if "cluster" in self.details:
            lines.append(f"Cluster    : #{self.details['cluster']} -> {self.prediction}")
        if self.confidence is not None:
            lines.append(f"Confidence : {self.confidence:.2%}")
        if self.probabilities:
            top3 = list(self.probabilities.items())[:3]
            probs_str = ", ".join(f"{cls}: {p:.2%}" for cls, p in top3)
            lines.append(f"Top Probs  : {probs_str}")
        if "table" in self.details:
            lines.append("\nResults table:")
            lines.append(self.details["table"].to_string(index=False))
        return "\n".join(lines)


def clear_cache() -> None:
    """Clear cached model bundles."""
    _BUNDLE_CACHE.clear()


def load_bundle(model_id: str) -> tuple[ModelSpec, Any]:
    """Load and cache the saved model bundle for `model_id`."""
    spec = get_model_spec(model_id)
    if not spec.available:
        reason = spec.unavailable_reason or "Model is marked unavailable."
        raise RuntimeError(f"Model '{spec.name}' cannot run: {reason}")
    if not spec.model_path.exists():
        raise FileNotFoundError(f"Model file not found: {spec.model_path}")
    if spec.model_path.stat().st_size < 16:
        raise RuntimeError(
            f"Model file {spec.model_path} appears empty/corrupt ({spec.model_path.stat().st_size} bytes)."
        )

    if model_id not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[model_id] = joblib.load(spec.model_path)
    return spec, _BUNDLE_CACHE[model_id]


def get_numeric_schema() -> dict[str, Any]:
    """Return known brands, models-per-brand, fuel, and transmission options for forms."""
    global _NUMERIC_SCHEMA_CACHE
    if _NUMERIC_SCHEMA_CACHE is not None:
        return _NUMERIC_SCHEMA_CACHE

    csv_path = PROJECT_ROOT / "part_a_numerical" / "data" / "full_hatla2ee2026_dataset.csv"
    if not csv_path.exists():
        _NUMERIC_SCHEMA_CACHE = {
            "brands": [],
            "models_by_brand": {},
            "fuels": ["Gas", "Diesel", "Natural Gas", "Electric", "Hybrid"],
            "transmissions": ["Automatic", "Manual"],
        }
        return _NUMERIC_SCHEMA_CACHE

    df = pd.read_csv(csv_path, usecols=["brand", "model", "fuel", "transmission"])
    brands = sorted(df["brand"].dropna().astype(str).unique().tolist())
    models_by_brand = {
        str(brand): sorted(grp["model"].dropna().astype(str).unique().tolist())
        for brand, grp in df.groupby("brand")
    }
    fuels = sorted(df["fuel"].dropna().astype(str).unique().tolist())
    transmissions = sorted(df["transmission"].dropna().astype(str).unique().tolist())
    _NUMERIC_SCHEMA_CACHE = {
        "brands": brands,
        "models_by_brand": models_by_brand,
        "fuels": fuels,
        "transmissions": transmissions,
    }
    return _NUMERIC_SCHEMA_CACHE


def _softmax(z: np.ndarray) -> np.ndarray:
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def _predict_numeric(spec: ModelSpec, model: Any, raw_input: Any) -> PredictionResult:
    if isinstance(raw_input, dict):
        source: Any = pd.DataFrame([raw_input])
    elif isinstance(raw_input, list):
        source = pd.DataFrame(raw_input)
    elif isinstance(raw_input, (str, Path)):
        path = Path(raw_input)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        source = path
    elif isinstance(raw_input, pd.DataFrame):
        source = raw_input
    else:
        raise TypeError(
            "Numeric predictor expects a dict, list of dicts, DataFrame, or CSV path."
        )

    df = wrangle(source, for_prediction=True, verbose=False)
    df = df.dropna(subset=list(REQUIRED_NUMERIC)).reset_index(drop=True)
    if df.empty:
        raise ValueError(
            "No valid rows left after wrangling. Required fields: brand, model (or brand_model), year (or car_age)."
        )

    if (df["car_age"] < 0).any() or (df["car_age"] > 100).any():
        raise ValueError("car_age (2026 - year) must be between 0 and 100.")
    if df["km"].notna().any() and (df.loc[df["km"].notna(), "km"] < 0).any():
        raise ValueError("km cannot be negative.")

    features = list(model.feature_names_in_)
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns after wrangling: {missing_cols}")

    preds = np.asarray(model.predict(df[features]), dtype=float)
    preds_rounded = np.maximum(0.0, np.round(preds))

    if len(preds_rounded) == 1:
        price = float(preds_rounded[0])
        return PredictionResult(
            model_id=spec.id,
            model_name=spec.name,
            input_type=spec.input_type,
            prediction=f"{price:,.0f} EGP",
            raw_prediction=price,
            unit="EGP",
            details={
                "cleaned_input": df[features].iloc[0].to_dict(),
            },
        )

    table = df[["brand_model", "car_age", "km", "fuel", "transmission"]].copy()
    table["predicted_price_egp"] = preds_rounded
    return PredictionResult(
        model_id=spec.id,
        model_name=spec.name,
        input_type=spec.input_type,
        prediction=f"{len(preds_rounded)} listings predicted",
        raw_prediction=preds_rounded.tolist(),
        unit="EGP",
        details={"table": table},
    )


def _load_rgb_image(raw_input: Any, img_size: int) -> np.ndarray:
    if isinstance(raw_input, np.ndarray):
        arr = raw_input
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}.")
        if arr.dtype != np.float32 or arr.max() > 1.0:
            pil_img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        else:
            pil_img = Image.fromarray((arr * 255).astype(np.uint8)).convert("RGB")
    else:
        try:
            if isinstance(raw_input, (str, Path)):
                path = Path(raw_input)
                if not path.exists():
                    raise FileNotFoundError(f"Image file not found: {path}")
                pil_img = Image.open(path).convert("RGB")
            elif isinstance(raw_input, (bytes, bytearray)):
                pil_img = Image.open(io.BytesIO(raw_input)).convert("RGB")
            elif isinstance(raw_input, Image.Image):
                pil_img = raw_input.convert("RGB")
            elif hasattr(raw_input, "read"):
                raw_bytes = raw_input.read()
                if hasattr(raw_input, "seek"):
                    raw_input.seek(0)
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            else:
                raise TypeError(
                    "Image predictor expects a file path, PIL Image, bytes, file-like object, or RGB ndarray."
                )
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Could not read image: {exc}") from exc

    resized = pil_img.resize((img_size, img_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _predict_image(spec: ModelSpec, bundle: dict[str, Any], raw_input: Any) -> PredictionResult:
    if "probs" in bundle:
        img_arr = _load_rgb_image(raw_input, img_size=KMEANS_IMG_SIZE)
        X = extract_kmeans_features(img_arr)[None, :]
        cluster = int(bundle["model"].predict(X)[0])

        probs_df = bundle["probs"]
        cluster_probs = probs_df.loc[cluster].sort_values(ascending=False)
        label = str(cluster_probs.index[0])
        probs_dict = {str(cls): float(p) for cls, p in cluster_probs.items()}
        confidence = float(cluster_probs.iloc[0])
        cluster_map = {int(c): str(probs_df.loc[c].idxmax()) for c in probs_df.index}

        return PredictionResult(
            model_id=spec.id,
            model_name=spec.name,
            input_type=spec.input_type,
            prediction=label,
            raw_prediction=label,
            confidence=confidence,
            probabilities=probs_dict,
            details={
                "cluster": cluster,
                "cluster_to_class_map": cluster_map,
                "img_size": KMEANS_IMG_SIZE,
                "num_features": int(X.shape[1]),
            },
        )

    img_size = int(bundle["img_size"])
    bins = int(bundle["bins"])
    class_names = [str(c) for c in bundle["class_names"]]
    mean = np.asarray(bundle["mean"], dtype=np.float64)
    std = np.asarray(bundle["std"], dtype=np.float64)

    img_arr = _load_rgb_image(raw_input, img_size=img_size)
    feat = extract_features(img_arr, img_size=img_size, bins=bins)
    X = (feat[None, :] - mean) / std

    probs_dict: dict[str, float] | None = None
    confidence: float | None = None

    if "W" in bundle and "b" in bundle:
        probs = _softmax(X @ bundle["W"] + bundle["b"])[0]
        pred_idx = int(np.argmax(probs))
        probs_dict = {
            cls: float(p)
            for cls, p in sorted(zip(class_names, probs), key=lambda kv: kv[1], reverse=True)
        }
        confidence = float(probs[pred_idx])
    else:
        model = bundle["model"]
        pred_idx = int(model.predict(X)[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            probs_dict = {
                cls: float(p)
                for cls, p in sorted(zip(class_names, probs), key=lambda kv: kv[1], reverse=True)
            }
            confidence = float(probs[pred_idx])

    label = class_names[pred_idx]
    return PredictionResult(
        model_id=spec.id,
        model_name=spec.name,
        input_type=spec.input_type,
        prediction=label,
        raw_prediction=label,
        confidence=confidence,
        probabilities=probs_dict,
        details={"img_size": img_size, "bins": bins, "num_features": int(X.shape[1])},
    )


def _predict_text(spec: ModelSpec, bundle: dict[str, Any], raw_input: Any) -> PredictionResult:
    if isinstance(raw_input, Path):
        if not raw_input.exists():
            raise FileNotFoundError(f"Text file not found: {raw_input}")
        text = raw_input.read_text(encoding="utf-8")
    elif isinstance(raw_input, str):
        text = raw_input
    else:
        raise TypeError("Text predictor expects a string or Path to a text file.")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    cfg = bundle.get("preprocess_config") or load_text_config()
    cleaned = preprocess_text(text, cfg)
    if not cleaned.strip():
        raise ValueError("Input text became empty after preprocessing.")

    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    X = vectorizer.transform([cleaned])
    pred_label = str(model.predict(X)[0])

    probs_dict: dict[str, float] | None = None
    confidence: float | None = None
    # Only report probabilities for models with predict_proba (LinearSVC margins are not probabilities).
    if hasattr(model, "predict_proba"):
        classes = [str(c) for c in getattr(model, "classes_", bundle.get("classes", []))]
        probs = model.predict_proba(X)[0]
        probs_dict = {
            cls: float(p)
            for cls, p in sorted(zip(classes, probs), key=lambda kv: kv[1], reverse=True)
        }
        confidence = float(max(probs))

    return PredictionResult(
        model_id=spec.id,
        model_name=spec.name,
        input_type=spec.input_type,
        prediction=pred_label,
        raw_prediction=pred_label,
        confidence=confidence,
        probabilities=probs_dict,
        details={"cleaned_preview": cleaned[:160]},
    )


def predict(model_id: str, raw_input: Any) -> PredictionResult:
    """Common prediction entry point: raw input X in -> PredictionResult out."""
    spec, bundle = load_bundle(model_id)
    if spec.input_type == "numeric":
        return _predict_numeric(spec, bundle, raw_input)
    if spec.input_type == "image":
        return _predict_image(spec, bundle, raw_input)
    if spec.input_type == "text":
        return _predict_text(spec, bundle, raw_input)
    raise ValueError(f"Unsupported input_type: {spec.input_type}")
