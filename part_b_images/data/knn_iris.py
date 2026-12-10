import tensorflow_datasets as tfds
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

data = tfds.load("iris", split="train", as_supervised=True, batch_size=-1)
X, y = tfds.as_numpy(data)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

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
print(classification_report(y_test, y_pred))
