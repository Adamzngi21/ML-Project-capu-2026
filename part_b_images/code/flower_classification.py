import os

import numpy as np

FEATURES_PATH = "flower_features.npz"


def load_and_preprocess_data(img_size=128):
    # Imported here so that other models can use load_features() below
    # without needing TensorFlow installed.
    import tensorflow as tf
    import tensorflow_datasets as tfds

    dataset, info = tfds.load('tf_flowers', with_info=True, as_supervised=True)
    full_dataset = dataset['train']
    class_names = info.features['label'].names

    def resize_and_normalize(image, label):
        image = tf.image.resize(image, (img_size, img_size))
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    return full_dataset.map(resize_and_normalize), class_names


def rgb_to_hsv_np(img):
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    maxc = np.max(img, axis=2)
    minc = np.min(img, axis=2)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc != 0, deltac / (maxc + 1e-8), 0.0)

    rc = (maxc - r) / (deltac + 1e-8)
    gc = (maxc - g) / (deltac + 1e-8)
    bc = (maxc - b) / (deltac + 1e-8)

    h = np.zeros_like(maxc)
    h = np.where((maxc == r), bc - gc, h)
    h = np.where((maxc == g), 2.0 + rc - bc, h)
    h = np.where((maxc == b), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    h = np.where(deltac == 0, 0.0, h)
    return np.stack([h, s, v], axis=2)


def get_hsv_hist(hsv_img, bins=32):
    h_hist, _ = np.histogram(hsv_img[:, :, 0], bins=bins, range=(0, 1))
    s_hist, _ = np.histogram(hsv_img[:, :, 1], bins=bins, range=(0, 1))
    v_hist, _ = np.histogram(hsv_img[:, :, 2], bins=bins, range=(0, 1))
    hist = np.concatenate([h_hist, s_hist, v_hist])
    return hist / (np.sum(hist) + 1e-8)


def extract_features(img, img_size=128, bins=32):
    hsv_full = rgb_to_hsv_np(img)
    full_color_feat = get_hsv_hist(hsv_full, bins=bins)

    margin = img_size // 4
    hsv_center = hsv_full[margin:-margin, margin:-margin, :]
    center_color_feat = get_hsv_hist(hsv_center, bins=bins)

    gray = np.mean(img, axis=2)
    gx = np.diff(gray, axis=1)[:-1, :]
    gy = np.diff(gray, axis=0)[:, :-1]
    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx)

    edge_hist, _ = np.histogram(
        orientation, bins=bins, range=(-np.pi, np.pi), weights=magnitude
    )
    edge_feat = edge_hist / (np.sum(edge_hist) + 1e-8)

    return np.concatenate([full_color_feat, center_color_feat, edge_feat])


def extract_dataset_features(full_dataset, img_size=128, bins=32):
    import tensorflow_datasets as tfds

    X_list, y_list = [], []
    for img, label in tfds.as_numpy(full_dataset):
        X_list.append(extract_features(img, img_size=img_size, bins=bins))
        y_list.append(label)
    return np.array(X_list), np.array(y_list)


def make_split_indices(n_total, train_ratio=0.70, val_ratio=0.15,
                       test_ratio=0.15, seed=42):
    indices = np.arange(n_total)
    np.random.seed(seed)
    np.random.shuffle(indices)

    train_end = int(train_ratio * n_total)
    val_end = train_end + int(val_ratio * n_total)
    test_end = val_end + int(test_ratio * n_total)
    return indices[:train_end], indices[train_end:val_end], indices[val_end:test_end]


def save_features(path, X, y, class_names, train_idx, val_idx, test_idx,
                  img_size, bins):
    """Save RAW (un-normalized) features, labels and the split indices."""
    np.savez_compressed(
        path,
        X=X, y=y,
        class_names=np.array(class_names),
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        img_size=img_size, bins=bins,
    )
    print(f"Features saved to {path} (X: {X.shape})")


def load_features(path=FEATURES_PATH, normalize=True):
    """
    Load saved features for use in any other model (no TensorFlow needed).

    Returns a dict with X_train, y_train, X_val, y_val, X_test, y_test,
    class_names. With normalize=True the features are standardized using
    the TRAIN statistics only (same as flower_classification.py).
    """
    d = np.load(path, allow_pickle=False)
    X, y = d["X"], d["y"]
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]

    X_train, X_val, X_test = X[tr], X[va], X[te]
    mean = std = None
    if normalize:
        mean = np.mean(X_train, axis=0, keepdims=True)
        std = np.std(X_train, axis=0, keepdims=True) + 1e-8
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std
        X_test = (X_test - mean) / std

    return {
        "X_train": X_train, "y_train": y[tr],
        "X_val": X_val, "y_val": y[va],
        "X_test": X_test, "y_test": y[te],
        "class_names": [str(c) for c in d["class_names"]],
        # Needed to standardize NEW data the same way as the training data
        "mean": mean, "std": std,
        "img_size": int(d["img_size"]), "bins": int(d["bins"]),
    }


def save_model_bundle(path, model, data, model_name):
    """
    Save a fitted model together with everything needed to predict on new
    images: the train mean/std used for standardization, class names, and the
    feature-extraction settings. Use with predict_flowers.py.
    """
    import joblib

    if data["mean"] is None:
        raise ValueError("Load the features with normalize=True before saving a model bundle.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "model_name": model_name,
            "mean": data["mean"],
            "std": data["std"],
            "class_names": data["class_names"],
            "img_size": data["img_size"],
            "bins": data["bins"],
        },
        path,
    )
    print(f"Saved {model_name} to {path}")


class MultinomialLogisticRegression:
    def __init__(self, learning_rate=0.05, epochs=800, batch_size=64, lambda_reg=0.01):
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.lambda_reg = lambda_reg
        self.W = None
        self.b = None
        self.loss_history = []
        self.val_loss_history = []

    def _one_hot(self, y, num_classes):
        one_hot_y = np.zeros((y.shape[0], num_classes))
        one_hot_y[np.arange(y.shape[0]), y] = 1
        return one_hot_y

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _compute_loss(self, y_true_one_hot, y_pred_probs):
        epsilon = 1e-15
        y_pred_probs = np.clip(y_pred_probs, epsilon, 1 - epsilon)
        cross_entropy = -np.mean(
            np.sum(y_true_one_hot * np.log(y_pred_probs), axis=1)
        )
        l2_penalty = 0.5 * self.lambda_reg * np.sum(self.W ** 2)
        return cross_entropy + l2_penalty

    def fit(self, X, y, X_val=None, y_val=None):
        num_samples, num_features = X.shape
        num_classes = len(np.unique(y))

        np.random.seed(42)
        self.W = np.random.randn(num_features, num_classes) * 0.01
        self.b = np.zeros((1, num_classes))

        y_one_hot = self._one_hot(y, num_classes)
        if X_val is not None and y_val is not None:
            y_val_one_hot = self._one_hot(y_val, num_classes)

        for epoch in range(self.epochs):
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y_one_hot[indices]

            for i in range(0, num_samples, self.batch_size):
                X_batch = X_shuffled[i:i + self.batch_size]
                y_batch = y_shuffled[i:i + self.batch_size]
                m = X_batch.shape[0]

                Z = np.dot(X_batch, self.W) + self.b
                Y_hat = self._softmax(Z)

                dZ = Y_hat - y_batch
                dW = (1 / m) * np.dot(X_batch.T, dZ) + (self.lambda_reg * self.W)
                db = (1 / m) * np.sum(dZ, axis=0, keepdims=True)

                self.W -= self.lr * dW
                self.b -= self.lr * db

            if (epoch + 1) % 100 == 0 or epoch == 0:
                full_probs = self.predict_proba(X)
                loss = self._compute_loss(y_one_hot, full_probs)
                train_acc = self.score(X, y)

                log_msg = (
                    f"Epoch {epoch+1:3d}/{self.epochs} | Loss: {loss:.4f} "
                    f"| Train Acc: {train_acc*100:.2f}%"
                )
                if X_val is not None and y_val is not None:
                    val_probs = self.predict_proba(X_val)
                    val_loss = self._compute_loss(y_val_one_hot, val_probs)
                    self.val_loss_history.append(val_loss)
                    val_acc = self.score(X_val, y_val)
                    log_msg += (
                        f" | Val Loss: {val_loss:.4f} "
                        f"| Val Acc: {val_acc*100:.2f}%"
                    )

                self.loss_history.append(loss)
                print(log_msg)

    def predict_proba(self, X):
        Z = np.dot(X, self.W) + self.b
        return self._softmax(Z)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        return np.mean(self.predict(X) == y)


def main():
    img_size = 128
    train_ratio = 0.70
    val_ratio = 0.15
    test_ratio = 0.15

    bins = 32

    cache_ok = False
    if os.path.exists(FEATURES_PATH):
        cached = np.load(FEATURES_PATH, allow_pickle=False)
        cache_ok = (int(cached["img_size"]) == img_size
                    and int(cached["bins"]) == bins)
        if not cache_ok:
            print("Saved features use different settings, re-extracting...")

    if not cache_ok:
        full_dataset, class_names = load_and_preprocess_data(img_size=img_size)

        print("Feature Extracting...")
        X, y = extract_dataset_features(full_dataset, img_size=img_size, bins=bins)

        train_idx, val_idx, test_idx = make_split_indices(
            len(X), train_ratio, val_ratio, test_ratio, seed=42
        )
        save_features(FEATURES_PATH, X, y, class_names,
                      train_idx, val_idx, test_idx, img_size, bins)
    else:
        print(f"Loading saved features from {FEATURES_PATH}")

    data = load_features(FEATURES_PATH, normalize=True)
    class_names = data["class_names"]
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print(
        f"\nTrain Matrix: {X_train.shape} | "
        f"Val Matrix: {X_val.shape} | Test Matrix: {X_test.shape}"
    )
    model = MultinomialLogisticRegression(
        learning_rate=0.05, epochs=800, batch_size=64, lambda_reg=0.01
    )
    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)

    train_accuracy = model.score(X_train, y_train)
    val_accuracy = model.score(X_val, y_val)
    test_accuracy = model.score(X_test, y_test)

    print("\n" + "=" * 50)
    print(f"Train Accuracy      : {train_accuracy * 100:.2f}%")
    print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")
    print(f"Test Accuracy       : {test_accuracy * 100:.2f}%")
    print("=" * 50)

    y_pred = model.predict(X_test)
    print("\nAccuracy details for each class (on Test set):")
    for idx, name in enumerate(class_names):
        class_mask = (y_test == idx)
        class_acc = np.mean(y_pred[class_mask] == y_test[class_mask])
        print(f"- {name:12s}: {class_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
