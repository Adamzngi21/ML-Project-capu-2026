import os

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from flower_classification import load_features, save_model_bundle, FEATURES_PATH

if not os.path.exists(FEATURES_PATH):
    raise FileNotFoundError(
        f"{FEATURES_PATH} not found. Run flower_classification.py once to extract and save the features."
    )

# Saved features and the saved 70/15/15 split, standardized with train statistics only.
data = load_features(FEATURES_PATH, normalize=True)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
class_names = data["class_names"]

print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

best_score = 0
best_params = {}

for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    for class_weight in [None, "balanced"]:
        model = LogisticRegression(
            C=C, class_weight=class_weight, solver="lbfgs", max_iter=2000, random_state=42
        )
        model.fit(X_train, y_train)
        score = accuracy_score(y_val, model.predict(X_val))
        print(f"C={C:<7} class_weight={str(class_weight):9s} val acc: {score:.4f}")
        if score > best_score:
            best_score = score
            best_params = {"C": C, "class_weight": class_weight}

print("Best params:", best_params)
print("Validation accuracy:", best_score)

best_model = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42, **best_params)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("Train accuracy:", accuracy_score(y_train, best_model.predict(X_train)))
print("Test accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=class_names))

# Save the best Logistic Regression model (with scaler stats and class names) for predicting on new images
save_model_bundle("models/logreg_flowers.joblib", best_model, data, "Logistic Regression")
