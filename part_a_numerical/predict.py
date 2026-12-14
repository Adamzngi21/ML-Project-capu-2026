"""
Predict prices for new raw listings (no price column needed) with the two saved models.

    python predict.py test_snippet.csv      ->  predictions.csv
"""
import sys
from pathlib import Path

import joblib

GUI_DIR = Path(__file__).resolve().parent.parent / "Gui"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from wrangle_pred import wrangle

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models" / "part_a_models"
MODEL_PATHS = {
    "knn": MODELS_DIR / "Knn_regressor.joblib",
    "linear": MODELS_DIR / "Linear_regression.joblib",
}
REQUIRED = ["car_age", "brand", "brand_model"]   # without these a prediction is a guess


def predict(source):
    df = wrangle(source, for_prediction=True, verbose=False)    # source = CSV path or DataFrame
    df = df.dropna(subset=REQUIRED)                             # rows we can't predict are dropped

    result = df[["brand_model", "car_age", "km"]].copy()
    for name, path in MODEL_PATHS.items():
        model = joblib.load(path)
        result[f"pred_{name}"] = model.predict(df[list(model.feature_names_in_)]).round()
    return result


if __name__ == "__main__" and "ipykernel" not in sys.modules:   # command line only
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py <listings.csv> [output.csv]")
    out_path = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    predict(sys.argv[1]).to_csv(out_path, index=False)
    print(f"saved {out_path}")
