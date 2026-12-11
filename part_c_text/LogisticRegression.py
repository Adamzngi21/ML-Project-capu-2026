from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from Evaluation import evaluate_model
from notebooks.preprocess import load_config, preprocess_text

DATA_PATH = Path(__file__).resolve().parent / "processed_data" / "raw_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / ".." / "Models" / "logistic_regression_model.joblib"

C_VALUES = (0.01, 0.1, 1, 10, 100)
MAX_FEATURES_VALUES = (5000, 20000, 50000)
NGRAM_RANGE_VALUES = ((1, 1), (1, 2))


def prepare_dataset(dataset):
    # Remove rows with missing text or labels
    dataset = dataset.dropna(subset=["text", "label"])

    # Remove empty text documents
    dataset = dataset[dataset["text"].astype(str).str.strip() != ""]

    # Remove duplicate text-label pairs
    dataset = dataset.drop_duplicates(subset=["text", "label"])
    return dataset


def build_vectorizer(max_features=5000, ngram_range=(1, 2)):
    return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)


def build_estimator(C=1.0, random_state=42):
    return LogisticRegression(C=C, solver="lbfgs", max_iter=1000, random_state=random_state)


def tune_logistic_regression(
    X_train,
    y_train,
    X_val,
    y_val,
    C_values=C_VALUES,
    max_features_values=MAX_FEATURES_VALUES,
    ngram_range_values=NGRAM_RANGE_VALUES,
    random_state=42,
    verbose=True,
):
    """Grid search TF-IDF + LogisticRegression on a validation set.

    Returns (results, best_params): the full results table sorted by macro-F1,
    and the hyperparameter dict of the best configuration.
    """
    rows = []
    for max_features in max_features_values:
        for ngram_range in ngram_range_values:
            vectorizer = build_vectorizer(max_features, ngram_range)
            X_train_tfidf = vectorizer.fit_transform(X_train)
            X_val_tfidf = vectorizer.transform(X_val)

            for C in C_values:
                model = build_estimator(C=C, random_state=random_state)
                model.fit(X_train_tfidf, y_train)

                val_pred = model.predict(X_val_tfidf)
                rows.append({
                    "C": C,
                    "max_features": max_features,
                    "ngram_range": ngram_range,
                    "accuracy": accuracy_score(y_val, val_pred),
                    "macro_f1": f1_score(y_val, val_pred, average="macro"),
                    "vocab": X_train_tfidf.shape[1],
                })

                if verbose:
                    r = rows[-1]
                    print(
                        f"C = {r['C']:<6} max_features = {r['max_features']:<6} ngram_range = {r['ngram_range']}"
                        f" | Training: skipped | Validation Accuracy: {r['accuracy']:.4f}"
                        f" | Validation macro-F1: {r['macro_f1']:.4f}"
                    )
                    print("-------------------------")

    results = (
        pd.DataFrame(rows)
        .sort_values(["macro_f1", "accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    best = results.iloc[0]
    best_params = {
        "C": best["C"],
        "max_features": int(best["max_features"]),
        "ngram_range": best["ngram_range"],
    }
    return results, best_params


def train_final_model(X_train, y_train, C, max_features, ngram_range, random_state=42):
    vectorizer = build_vectorizer(max_features, ngram_range)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    model = build_estimator(C=C, random_state=random_state)
    model.fit(X_train_tfidf, y_train)
    return model, vectorizer


def main():
    dataset = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    # Display dataset
    print(dataset.head())

    # Dataset information
    print("Total documents:", len(dataset))
    print("\nDocuments per category:")
    print(dataset["label"].value_counts())

    # Check missing values
    print("Missing values:")
    print(dataset[["text", "label"]].isnull().sum())

    dataset = prepare_dataset(dataset)

    ## Preprocessing
    config = load_config()
    dataset["cleaned_text"] = dataset["text"].apply(lambda text: preprocess_text(text, config))

    # Separate features and target
    X = dataset["cleaned_text"]
    y = dataset["label"]

    ## Splitting Dataset 70% training, 15% validation, 15% testing
    X_train, X_testAndval, y_train, y_testAndval = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_testAndval, y_testAndval, test_size=0.50, random_state=42, stratify=y_testAndval
    )

    ## Hyperparameter tuning (C x max_features x ngram_range)
    results, best_params = tune_logistic_regression(X_train, y_train, X_val, y_val)
    print(f"Best hyperparameters: {best_params}")
    print(f"Best Validation macro-F1: {results.iloc[0]['macro_f1']:.4f}")

    # Logistic regression with best hyperparameters
    final_model, vectorizer = train_final_model(X_train, y_train, **best_params)

    ## Evaluation
    evaluate_model(final_model, vectorizer.transform(X_test), y_test, "Logistic Regression")

    ## Save final model and TF-IDF vectorizer
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "vectorizer": vectorizer}, MODEL_PATH)
    print(f"Model and vectorizer saved successfully at: {MODEL_PATH}")


if __name__ == "__main__":
    main()
