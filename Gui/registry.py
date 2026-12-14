"""Model registry describing all saved models across Parts A, B, and C.

Adding a model later means adding one ModelSpec entry here (plus its saved
bundle in Models/), without changing the serving or GUI logic.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "Models"

InputType = Literal["numeric", "image", "text"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    input_type: InputType
    model_path: Path
    output_label: str
    description: str
    available: bool = True
    unavailable_reason: str | None = None


REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="car_linear_regression",
        name="Car Price: Linear Regression",
        input_type="numeric",
        model_path=MODELS_ROOT / "part_a_models" / "Linear_regression.joblib",
        output_label="Predicted Price (EGP)",
        description="OLS Linear Regression on log1p(price) using wrangle() + ColumnTransformer.",
    ),
    ModelSpec(
        id="car_knn_regressor",
        name="Car Price: KNN Regressor",
        input_type="numeric",
        model_path=MODELS_ROOT / "part_a_models" / "Knn_regressor.joblib",
        output_label="Predicted Price (EGP)",
        description="Tuned KNN Regressor (k=10, manhattan, distance weights) with TargetEncoder.",
    ),
    ModelSpec(
        id="flowers_logreg",
        name="Flowers: Logistic Regression (sklearn)",
        input_type="image",
        model_path=MODELS_ROOT / "part_b_models" / "logreg_flowers.joblib",
        output_label="Flower Species",
        description="Multiclass Logistic Regression on 224-dim HSV + edge-orientation flower features.",
    ),
    ModelSpec(
        id="flowers_knn",
        name="Flowers: KNN Classifier",
        input_type="image",
        model_path=MODELS_ROOT / "part_b_models" / "knn_flowers.joblib",
        output_label="Flower Species",
        description="Tuned KNN Classifier on 224-dim HSV + edge-orientation flower features.",
    ),
    ModelSpec(
        id="flowers_numpy_softmax",
        name="Flowers: Softmax Logistic Regression (NumPy)",
        input_type="image",
        model_path=MODELS_ROOT / "part_b_models" / "numpy_softmax_flowers.joblib",
        output_label="Flower Species",
        description="From-scratch NumPy Softmax classifier on 224-dim HSV + edge-orientation features.",
    ),
    ModelSpec(
        id="flowers_kmeans",
        name="Flowers: K-Means Clusterer",
        input_type="image",
        model_path=MODELS_ROOT / "part_b_models" / "flower_clusterer_kmeans5.joblib",
        output_label="Flower Species (Cluster Mapped)",
        description="5-cluster K-Means over PCA(50) of 1,956-dim HSV+HOG features, mapped to flower classes.",
    ),
    ModelSpec(
        id="news_logreg",
        name="Arabic News: Logistic Regression",
        input_type="text",
        model_path=MODELS_ROOT / "part_c_models" / "logistic_regression_model.joblib",
        output_label="News Category",
        description="TF-IDF + Logistic Regression across 6 Arabic news categories.",
    ),
    ModelSpec(
        id="news_linear_svm",
        name="Arabic News: Linear SVM",
        input_type="text",
        model_path=MODELS_ROOT / "part_c_models" / "linear_SVM_model.joblib",
        output_label="News Category",
        description="TF-IDF (50k unigrams) + LinearSVC (C=1.0) across 6 Arabic news categories.",
    ),
)

_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in REGISTRY}


def list_models(include_unavailable: bool = True) -> list[ModelSpec]:
    if include_unavailable:
        return list(REGISTRY)
    return [spec for spec in REGISTRY if spec.available]


def get_model_spec(model_id: str) -> ModelSpec:
    if model_id not in _BY_ID:
        valid = ", ".join(_BY_ID.keys())
        raise KeyError(f"Unknown model id {model_id!r}. Available ids: {valid}")
    return _BY_ID[model_id]
