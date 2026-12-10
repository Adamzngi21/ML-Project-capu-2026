import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, X_test, y_test, model_name):

    # Generate predictions
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{model_name} Evaluation")
    print("-----------------------------")

    print(f"Accuracy: {accuracy:.4f}")

    # Precision, Recall and F1-score
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    # Display Confusion Matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()

    plt.xticks(range(len(model.classes_)), model.classes_, rotation=45)
    plt.yticks(range(len(model.classes_)), model.classes_)

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"{model_name} Confusion Matrix")

    # Display numbers inside the cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.show()

    return accuracy, y_pred