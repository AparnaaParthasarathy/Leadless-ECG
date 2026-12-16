
import argparse
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


RESULTS_DIR = Path("results")
SUMMARY_DIR = RESULTS_DIR / "summary"
FIGURES_DIR = RESULTS_DIR / "figures"

LEAD_COUNTS = [12, 6, 3, 2, 1]

MODEL_NAMES = {
    "SVM": "SVM",
    "RF": "Random Forest",
    "CNN": "1D CNN"
}

COLORS = {
    "SVM": "#2563EB",
    "RF": "#EA580C",
    "CNN": "#16A34A"
}

MARKERS = {
    "SVM": "o",
    "RF": "s",
    "CNN": "^"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150
})


def save_figure(fig, filename):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}.png and .pdf")


def format_axes(ax):

    ax.set_xlabel("Number of ECG Leads")
    ax.set_xticks(LEAD_COUNTS)
    ax.set_xlim(12.5, 0.5)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_results(split, models):

    path = SUMMARY_DIR / f"{split}_comparison.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing summary file: {path}"
        )

    df = pd.read_csv(path)

    for model in models:

        model_df = df[df["model"] == model]

        if (
            len(model_df) != len(LEAD_COUNTS)
            or set(model_df["n_leads"]) != set(LEAD_COUNTS)
        ):
            raise ValueError(
                f"Incomplete or duplicate results "
                f"for {model} on {split}"
            )

    return df[df["model"].isin(models)].copy()


def plot_metric(
    df,
    models,
    metric,
    ylabel,
    title,
    filename,
    threshold=None
):

    fig, ax = plt.subplots(figsize=(8, 5))

    for model in models:

        model_df = df[
            df["model"] == model
        ].sort_values(
            "n_leads",
            ascending=False
        )

        ax.plot(
            model_df["n_leads"],
            model_df[metric] * 100,
            marker=MARKERS[model],
            color=COLORS[model],
            linewidth=2.2,
            markersize=7,
            label=MODEL_NAMES[model]
        )

    if threshold is not None:

        ax.axhline(
            threshold,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=f"Target ({threshold}%)"
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    format_axes(ax)

    ax.set_ylim(0, 105)
    ax.legend()

    save_figure(fig, filename)


def plot_generalization(
    val_df,
    test_df,
    models
):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for model in models:

        for split, df, style in [
            ("Validation", val_df, "--"),
            ("Test", test_df, "-")
        ]:

            model_df = df[
                df["model"] == model
            ].sort_values(
                "n_leads",
                ascending=False
            )

            ax.plot(
                model_df["n_leads"],
                model_df["macro_f1"] * 100,
                marker=MARKERS[model],
                color=COLORS[model],
                linestyle=style,
                linewidth=2,
                markersize=6,
                label=f"{MODEL_NAMES[model]} ({split})"
            )

    ax.set_title("Validation vs Test Macro-F1")
    ax.set_ylabel("Macro-F1 (%)")

    format_axes(ax)

    ax.set_ylim(0, 105)
    ax.legend()

    save_figure(
        fig,
        "validation_vs_test_macro_f1"
    )


def plot_recall_changes(test_df, models):

    for metric, disease in [
        ("mi_recall_change", "MI"),
        ("sttc_recall_change", "STTC")
    ]:

        fig, ax = plt.subplots(figsize=(8, 5))

        for model in models:

            model_df = test_df[
                test_df["model"] == model
            ].sort_values(
                "n_leads",
                ascending=False
            )

            ax.plot(
                model_df["n_leads"],
                model_df[metric] * 100,
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=2.2,
                markersize=7,
                label=MODEL_NAMES[model]
            )

        ax.axhline(
            -5,
            color="red",
            linestyle="--",
            label="Maximum permitted drop (-5 pp)"
        )

        ax.axhline(
            0,
            color="gray",
            linestyle=":",
            linewidth=1
        )

        ax.set_title(
            f"{disease} Recall Change Relative "
            "to 12-Lead Baseline"
        )

        ax.set_ylabel(
            "Recall Change (Percentage Points)"
        )

        format_axes(ax)

        ax.legend()

        save_figure(
            fig,
            f"test_{disease.lower()}_recall_change"
        )


def plot_training_time(models):

    fig, ax = plt.subplots(figsize=(8, 5))

    plotted = False

    for model in models:

        leads_list = []
        times = []

        for leads in LEAD_COUNTS:

            path = (
                RESULTS_DIR
                / model
                / f"{leads}_leads"
                / "training_info.json"
            )

            if not path.exists():
                print(f"Skipping missing timing: {path}")
                continue

            with open(path) as f:
                info = json.load(f)

            if model == "CNN":
                time_key = "total_experiment_time_seconds"
            else:
                time_key = "training_time_seconds"

            if time_key not in info:
                print(f"Skipping missing timing field: {path}")
                continue

            leads_list.append(leads)

            times.append(
                info[time_key] / 60
            )

        if leads_list:

            ax.plot(
                leads_list,
                times,
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=2.2,
                markersize=7,
                label=MODEL_NAMES[model]
            )

            plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.set_title("Recorded Tuning and Final Training Time")
    ax.set_ylabel("Time (Minutes)")

    format_axes(ax)

    ax.set_ylim(bottom=0)
    ax.legend()

    save_figure(fig, "training_time_comparison")


def plot_success_criteria(test_df, models):

    fig, ax = plt.subplots(
        figsize=(9, 2 + len(models))
    )

    for i, model in enumerate(models):

        model_df = test_df[
            test_df["model"] == model
        ].set_index("n_leads")

        for j, leads in enumerate(LEAD_COUNTS):

            value = model_df.loc[
                leads,
                "overall_pass"
            ]

            passed = str(value).lower() == "true"

            color = (
                "#DCFCE7" if passed
                else "#FEE2E2"
            )

            rectangle = plt.Rectangle(
                (j - 0.48, i - 0.4),
                0.96,
                0.8,
                facecolor=color,
                edgecolor="white"
            )

            ax.add_patch(rectangle)

            label = (
                "Baseline" if leads == 12
                else "PASS" if passed
                else "FAIL"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontweight="bold",
                color=(
                    "#166534" if passed
                    else "#991B1B"
                )
            )

    ax.set_xticks(range(len(LEAD_COUNTS)))
    ax.set_xticklabels(LEAD_COUNTS)

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(
        [MODEL_NAMES[m] for m in models]
    )

    ax.set_xlim(-0.5, len(LEAD_COUNTS) - 0.5)
    ax.set_ylim(-0.5, len(models) - 0.5)
    ax.invert_yaxis()

    ax.set_xlabel("Number of ECG Leads")
    ax.set_title("Test-Set Success Criteria")

    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    save_figure(fig, "test_success_criteria")


def main(models):

    val_df = load_results("val", models)
    test_df = load_results("test", models)

    metrics = [
        (
            "macro_f1",
            "Macro-F1 (%)",
            "Macro-F1"
        ),
        (
            "accuracy",
            "Accuracy (%)",
            "Classification Accuracy"
        ),
        (
            "norm_recall",
            "NORM Recall (%)",
            "NORM Recall"
        ),
        (
            "mi_recall",
            "MI Recall (%)",
            "MI Recall"
        ),
        (
            "sttc_recall",
            "STTC Recall (%)",
            "STTC Recall"
        ),
        (
            "f1_retention",
            "Macro-F1 Retention (%)",
            "Macro-F1 Retention"
        )
    ]

    for split, df in [
        ("val", val_df),
        ("test", test_df)
    ]:

        split_name = (
            "Validation" if split == "val"
            else "Test"
        )

        for metric, ylabel, title in metrics:

            threshold = (
                95 if metric == "f1_retention"
                else None
            )

            plot_metric(
                df=df,
                models=models,
                metric=metric,
                ylabel=ylabel,
                title=f"{split_name}: {title} vs Lead Count",
                filename=f"{split}_{metric}",
                threshold=threshold
            )

    plot_generalization(
        val_df,
        test_df,
        models
    )

    plot_recall_changes(
        test_df,
        models
    )

    plot_training_time(models)

    plot_success_criteria(
        test_df,
        models
    )

    print("\n" + "=" * 60)
    print("ALL FIGURES GENERATED SUCCESSFULLY")
    print(f"Output directory: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["SVM", "RF", "CNN"],
        default=["SVM", "RF"]
    )

    args = parser.parse_args()

    main(args.models)
