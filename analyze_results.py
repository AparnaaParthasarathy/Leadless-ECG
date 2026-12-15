
import argparse
import pandas as pd

from pathlib import Path


RESULTS_DIR = Path("results")

LEAD_COUNTS = [12, 6, 3, 2, 1]

F1_RETENTION_TARGET = 0.95
MAX_RECALL_DROP = 0.05


def analyze_results(models, split):

    rows = []

    for model in models:

        for leads in LEAD_COUNTS:

            path = (
                RESULTS_DIR
                / model
                / f"{leads}_leads"
                / split
                / "metrics.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing results: {path}"
                )

            rows.append(pd.read_csv(path))

    df = pd.concat(rows, ignore_index=True)

    analyzed = []

    for model in models:

        model_df = df[
            df["model"] == model
        ].copy()

        baseline = model_df[
            model_df["n_leads"] == 12
        ].iloc[0]

        # Macro-F1 retention relative to baseline
        model_df["f1_retention"] = (
            model_df["macro_f1"]
            / baseline["macro_f1"]
        )

        # Recall changes relative to baseline
        model_df["mi_recall_change"] = (
            model_df["mi_recall"]
            - baseline["mi_recall"]
        )

        model_df["sttc_recall_change"] = (
            model_df["sttc_recall"]
            - baseline["sttc_recall"]
        )

        # Evaluate individual success criteria
        model_df["f1_pass"] = (
            model_df["f1_retention"]
            >= F1_RETENTION_TARGET
        )

        model_df["mi_pass"] = (
            model_df["mi_recall_change"]
            >= -MAX_RECALL_DROP
        )

        model_df["sttc_pass"] = (
            model_df["sttc_recall_change"]
            >= -MAX_RECALL_DROP
        )

        # All three conditions must pass
        model_df["overall_pass"] = (
            model_df["f1_pass"]
            & model_df["mi_pass"]
            & model_df["sttc_pass"]
        )

        analyzed.append(model_df)

        print("\n" + "=" * 70)
        print(f"{model} - {split.upper()} RESULTS")
        print("=" * 70)

        columns = [
            "n_leads",
            "accuracy",
            "macro_f1",
            "norm_recall",
            "mi_recall",
            "sttc_recall",
            "f1_retention",
            "overall_pass"
        ]

        print(
            model_df[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

        qualifying = model_df[
            model_df["overall_pass"]
        ]

        minimum_leads = int(
            qualifying["n_leads"].min()
        )

        print(
            f"\nMinimum qualifying leads: "
            f"{minimum_leads}"
        )

    final_df = pd.concat(
        analyzed,
        ignore_index=True
    )

    output_dir = RESULTS_DIR / "summary"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / f"{split}_comparison.csv"
    )

    final_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nResults saved to: {output_path}")

    return final_df


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=["SVM", "RF"]
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    args = parser.parse_args()

    analyze_results(
        args.models,
        args.split
    )
