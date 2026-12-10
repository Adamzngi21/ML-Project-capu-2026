from pathlib import Path
from notebooks.preprocess import preprocess_text, load_config
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from Evaluation import evaluate_model
import joblib

dataset_path = Path(__file__).resolve().parent / "processed_data" / "raw_dataset.csv"
dataset = pd.read_csv(dataset_path, encoding="utf-8-sig")

# Display dataset
print(dataset.head())

# Dataset information
print("Total documents:", len(dataset))
print("\nDocuments per category:")
print(dataset["label"].value_counts())

# Check missing values
print("Missing values:")
print(dataset[["text", "label"]].isnull().sum())

# Remove rows with missing text or labels
dataset = dataset.dropna(subset=["text", "label"])

# Remove empty text documents
dataset = dataset[
    dataset["text"].astype(str).str.strip() != ""
]

# Remove duplicate text-label pairs
dataset = dataset.drop_duplicates(
    subset=["text", "label"]
)

## Preprocessing 
config = load_config()
dataset["cleaned_text"]= dataset["text"].apply(lambda text: preprocess_text(text, config))

# Separate features and target
X = dataset["cleaned_text"]
y = dataset["label"]

## Splitting Dataset 70% training, 15% validation, 15% testing

X_train, X_testAndval, y_train, y_testAndval = train_test_split( X, y, test_size=0.30, random_state=42, stratify=y)

X_val, X_test, y_val, y_test = train_test_split(X_testAndval, y_testAndval, test_size=0.50, random_state=42, stratify=y_testAndval)


## Feature extraction Tf-Idf
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

    # Learn vocab and inverse document freq from training data only
X_train_tfidf = vectorizer.fit_transform(X_train)

    # Apply same learned vocab and inv doc freq to validation/test
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

## Logistic Regression

# Hyperparameter tuning
C_values = [0.01, 0.1, 1, 10, 100]

best_C = None
best_val_accuracy = -1

for c in C_values:
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)

    # Training accuracy
    train_pred = model.predict(X_train_tfidf)
    train_acc = accuracy_score(y_train, train_pred)

    # Validation accuracy
    val_pred = model.predict(X_val_tfidf)
    val_acc = accuracy_score(y_val, val_pred)

    if (best_val_accuracy<val_acc):
        best_val_accuracy= val_acc
        best_C = c

    print(f"C = {c}")
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print("-------------------------")
print(f"Best C: {best_C}")
print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")

# Logistic regression with best hyperparameters
final_model = LogisticRegression(C=best_C, solver="lbfgs", max_iter=1000,random_state=42)
final_model.fit(X_train_tfidf, y_train)

## Evaluation
evaluate_model(final_model, X_test_tfidf, y_test, "Logistic Regression")

## Save final model and TF-IDF vectorizer
model_path = Path(__file__).resolve().parent /".."/ "Models" / "logistic_regression_model.joblib"

joblib.dump({"model": final_model,"vectorizer": vectorizer}, model_path)
print(f"Model and vectorizer saved successfully at: {model_path}")