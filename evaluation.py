
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Shared class configuration
CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = ["NORM", "MI", "STTC"]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(
    y_true,
    y_pred,
    model_name,
    n_leads,
    split="val",
    ecg_ids=None
):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction and label shapes differ")

    if y_true.ndim != 1:
        raise ValueError("Expected one-dimensional labels")

    if not np.isin(y_true, CLASS_LABELS).all():
        raise ValueError("Invalid true labels")

    if not np.isin(y_pred, CLASS_LABELS).all():
        raise ValueError("Invalid predicted labels")

    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true, y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true, y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true, y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true, y_pred,
        labels=CLASS_LABELS,
        average="weighted",
        zero_division=0
    )

    # Individual class recall
    class_recall = recall_score(
        y_true, y_pred,
        labels=CLASS_LABELS,
        average=None,
        zero_division=0
    )

    # Individual class F1
    class_f1 = f1_score(
        y_true, y_pred,
        labels=CLASS_LABELS,
        average=None,
        zero_division=0
    )

    metrics = {
        "model": model_name,
        "n_leads": n_leads,
        "split": split,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "norm_recall": class_recall[0],
        "mi_recall": class_recall[1],
        "sttc_recall": class_recall[2],
        "norm_f1": class_f1[0],
        "mi_f1": class_f1[1],
        "sttc_f1": class_f1[2]
    }

    # Separate folders for each experiment
    output_dir = (
        RESULTS_DIR
        / model_name
        / f"{n_leads}_leads"
        / split
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save metrics
    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    # Save individual predictions
    predictions = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred
    })

    if ecg_ids is not None:
        if len(ecg_ids) != len(y_true):
            raise ValueError("Incorrect number of ECG IDs")

        predictions.insert(
            0, "ecg_id", np.asarray(ecg_ids)
        )

    predictions.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    with open(
        output_dir / "classification_report.txt",
        "w"
    ) as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_LABELS
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - {n_leads} Leads ({split})"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    # Display results
    print("\n" + "=" * 50)
    print(f"Model: {model_name}")
    print(f"Number of leads: {n_leads}")
    print(f"Dataset: {split}")
    print("=" * 50)

    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")
    print(f"Weighted F1:     {weighted_f1:.4f}")

    print("\nPer-class recall:")
    print(f"NORM: {class_recall[0]:.4f}")
    print(f"MI:   {class_recall[1]:.4f}")
    print(f"STTC: {class_recall[2]:.4f}")

    print("\nClassification Report:")
    print(report)

    print(f"Results saved to: {output_dir}")

    return metrics


# Test the evaluation function
if __name__ == "__main__":

    y_true = np.array([
        0, 0, 0, 1, 1, 1, 2, 2, 2
    ])

    y_pred = np.array([
        0, 0, 1, 1, 1, 2, 2, 2, 0
    ])

    evaluate_model(
        y_true=y_true,
        y_pred=y_pred,
        model_name="Demo",
        n_leads=12,
        split="demo"
    )
