
import argparse
from pathlib import Path

import numpy as np
import torch

from cnn_dataset import create_loader
from cnn_model import ECGCNN
from train_cnn import DEVICE, predict
from train_svm import load_split
from evaluation import evaluate_model


LEAD_COUNTS = [12, 6, 3, 2, 1]
RESULTS_DIR = Path("results/CNN")


def evaluate_cnn_test(n_leads):
    print("\n" + "=" * 70)
    print(f"CNN TEST EVALUATION - {n_leads} LEADS")
    print("=" * 70)

    model_path = (
        RESULTS_DIR / f"{n_leads}_leads" / "model.pt"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["n_leads"] == n_leads

    model = ECGCNN(
        n_leads=n_leads,
        dropout=checkpoint["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    test_loader = create_loader(
        split="test",
        n_leads=n_leads,
        batch_size=checkpoint["batch_size"],
        shuffle=False,
        normalized=True
    )

    y_true, y_pred, macro_f1, _ = predict(
        model,
        test_loader
    )

    _, expected_labels, metadata = load_split(
        "test",
        n_leads
    )

    assert np.array_equal(
        y_true, expected_labels
    ), "Test label order mismatch"

    assert len(y_true) == len(y_pred) == 1410

    metrics = evaluate_model(
        y_true=y_true,
        y_pred=y_pred,
        model_name="CNN",
        n_leads=n_leads,
        split="test",
        ecg_ids=metadata["ecg_id"].to_numpy()
    )

    print(f"Test Macro-F1: {macro_f1:.4f}")
    print(f"Completed CNN test evaluation: {n_leads} leads")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained CNNs on test data"
    )

    parser.add_argument(
        "--leads",
        type=int,
        nargs="+",
        choices=LEAD_COUNTS,
        default=LEAD_COUNTS
    )

    args = parser.parse_args()

    print(f"Device: {DEVICE}")

    for n_leads in args.leads:
        evaluate_cnn_test(n_leads)

    print("\n" + "=" * 70)
    print("ALL CNN TEST EVALUATIONS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
