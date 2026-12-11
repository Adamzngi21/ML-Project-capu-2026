import os

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

from flower_classification import load_features, save_model_bundle, FEATURES_PATH

if not os.path.exists(FEATURES_PATH):
    raise FileNotFoundError(
        f"{FEATURES_PATH} not found. Run flower_classification.py once to extract and save the features."
    )

# Saved features and the saved 70/15/15 split, already standardized with
# train statistics only (so no separate scaler or re-splitting is needed).
data = load_features(FEATURES_PATH, normalize=True)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
class_names = data["class_names"]

print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

best_score = 0
best_params = {}

for k in range(1, 31):
    for weights in ["uniform", "distance"]:
        for metric in ["euclidean", "manhattan"]:
            model = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)
            model.fit(X_train, y_train)
            score = accuracy_score(y_val, model.predict(X_val))
            if score > best_score:
                best_score = score
                best_params = {"n_neighbors": k, "weights": weights, "metric": metric}

print("Best params:", best_params)
print("Validation accuracy:", best_score)

best_model = KNeighborsClassifier(**best_params)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("Test accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=class_names))

# Save the best KNN model (with scaler stats and class names) for predicting on new images
save_model_bundle("models/knn_flowers.joblib", best_model, data, "KNN")
