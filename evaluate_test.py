
import argparse
import joblib

from pathlib import Path

from train_svm import load_split
from evaluation import evaluate_model


LEAD_COUNTS = [12, 6, 3, 2, 1]

RESULTS_DIR = Path("results")


def evaluate_test(models):

    for model_name in models:

        for n_leads in LEAD_COUNTS:

            print("\n" + "=" * 60)
            print(
                f"TEST EVALUATION: "
                f"{model_name} - {n_leads} LEADS"
            )
            print("=" * 60)

            # Locate the previously trained model
            model_path = (
                RESULTS_DIR
                / model_name
                / f"{n_leads}_leads"
                / "model.joblib"
            )

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model not found: {model_path}"
                )

            # Load trained model without retraining
            model = joblib.load(model_path)

            # Load independent test dataset
            X_test, y_test, test_metadata = load_split(
                "test", n_leads
            )

            print(f"Test shape: {X_test.shape}")

            # Generate predictions
            y_test_pred = model.predict(X_test)

            # Evaluate using shared metrics
            evaluate_model(
                y_true=y_test,
                y_pred=y_test_pred,
                model_name=model_name,
                n_leads=n_leads,
                split="test",
                ecg_ids=test_metadata[
                    "ecg_id"
                ].to_numpy()
            )

    print("\nALL TEST EVALUATIONS COMPLETED!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["SVM", "RF"],
        default=["SVM", "RF"]
    )

    args = parser.parse_args()

    evaluate_test(args.models)
