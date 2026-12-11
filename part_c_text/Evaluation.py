from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate_model(model, X_test, y_test, model_name, plot=True):
    """Print accuracy, classification report and (optionally) the confusion matrix.

    Returns (accuracy, y_pred), same as before. The matplotlib import is done
    lazily so the function still works in environments without it.
    """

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

    if plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("(matplotlib is not installed - confusion matrix plot skipped)")
        else:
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


def metrics_summary(y_true, y_pred, labels=None):
    """Machine-readable metrics for saved artifacts (JSON/CSV).

    Unlike evaluate_model this returns everything as plain Python types and
    does not print or plot anything.
    """
    labels = list(labels) if labels is not None else sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "labels": labels,
        "confusion_matrix": {
            true_label: {pred_label: int(cm[i, j]) for j, pred_label in enumerate(labels)}
            for i, true_label in enumerate(labels)
        },
    }
