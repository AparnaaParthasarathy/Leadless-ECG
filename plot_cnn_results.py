
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LEAD_COUNTS = [12, 6, 3, 2, 1]

RESULTS_DIR = Path("results/CNN")
FIGURES_DIR = Path("results/figures/CNN")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.figsize": (8, 5)
})


def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {name}")


def plot_loss_curves(n_leads):
    history = pd.read_csv(
        RESULTS_DIR / f"{n_leads}_leads"
        / "training_history.csv"
    )

    fig, ax = plt.subplots()

    ax.plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        label="Training loss"
    )

    ax.plot(
        history["epoch"],
        history["val_loss"],
        marker="s",
        label="Validation loss"
    )

    ax.set_title(f"CNN Learning Curves - {n_leads} Leads")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(fig, f"loss_curves_{n_leads}_leads")


def plot_f1_curves(n_leads):
    history = pd.read_csv(
        RESULTS_DIR / f"{n_leads}_leads"
        / "training_history.csv"
    )

    fig, ax = plt.subplots()

    ax.plot(
        history["epoch"],
        history["val_macro_f1"] * 100,
        marker="o",
        color="tab:green",
        label="Validation Macro-F1"
    )

    final = history.iloc[-1]

    ax.scatter(
        final["epoch"],
        final["val_macro_f1"] * 100,
        color="red",
        s=80,
        zorder=5,
        label="Final checkpoint"
    )

    ax.set_title(
        f"CNN Validation Macro-F1 - {n_leads} Leads"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(fig, f"f1_curve_{n_leads}_leads")


def plot_hyperparameters(n_leads):
    summary = pd.read_csv(
        RESULTS_DIR / f"{n_leads}_leads"
        / "tuning" / "cv_summary.csv"
    )

    labels = [
        f"LR={row.learning_rate:g}\nDropout={row.dropout}"
        for row in summary.itertuples()
    ]

    scores = summary["mean_cv_macro_f1"] * 100
    errors = summary["std_cv_macro_f1"] * 100

    best_index = int(np.argmax(scores.to_numpy()))

    colors = [
        "tab:green" if i == best_index else "tab:blue"
        for i in range(len(summary))
    ]

    fig, ax = plt.subplots()

    bars = ax.bar(
        labels,
        scores,
        yerr=errors,
        capsize=5,
        color=colors,
        alpha=0.85
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=10
    )

    ax.set_title(
        f"CNN Hyperparameter Tuning - {n_leads} Leads"
    )

    ax.set_ylabel("Mean CV Macro-F1 (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        f"hyperparameter_comparison_{n_leads}_leads"
    )


def load_training_information():
    rows = []

    for n_leads in LEAD_COUNTS:
        path = (
            RESULTS_DIR / f"{n_leads}_leads"
            / "training_info.json"
        )

        with open(path) as file:
            info = json.load(file)

        rows.append({
            "n_leads": n_leads,
            "best_cv_macro_f1": info["best_cv_macro_f1"],
            "cv_std_macro_f1": info["cv_std_macro_f1"],
            "epochs": info["best_params"]["epochs"],
            "trainable_parameters": info["trainable_parameters"],
            "tuning_minutes": info["tuning_time_seconds"] / 60,
            "training_minutes": info["training_time_seconds"] / 60
        })

    return pd.DataFrame(rows)


def plot_best_cv(df):
    fig, ax = plt.subplots()

    ax.errorbar(
        df["n_leads"],
        df["best_cv_macro_f1"] * 100,
        yerr=df["cv_std_macro_f1"] * 100,
        marker="o",
        capsize=5,
        color="tab:green"
    )

    ax.set_title("CNN Best Cross-Validation Performance")
    ax.set_xlabel("Number of Leads")
    ax.set_ylabel("Mean CV Macro-F1 (%)")
    ax.set_xticks(LEAD_COUNTS)
    ax.set_xlim(12.5, 0.5)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)

    save_figure(fig, "best_cv_macro_f1")


def plot_selected_epochs(df):
    fig, ax = plt.subplots()

    bars = ax.bar(
        df["n_leads"].astype(str),
        df["epochs"],
        color="tab:blue"
    )

    ax.bar_label(bars, padding=3)

    ax.set_title("CNN Selected Final Training Epochs")
    ax.set_xlabel("Number of Leads")
    ax.set_ylabel("Epochs")
    ax.set_ylim(0, max(df["epochs"]) * 1.2)
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "selected_epochs")


def plot_parameters(df):
    fig, ax = plt.subplots()

    bars = ax.bar(
        df["n_leads"].astype(str),
        df["trainable_parameters"],
        color="tab:purple"
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in df["trainable_parameters"]
        ],
        padding=3
    )

    ax.set_title("CNN Model Complexity")
    ax.set_xlabel("Number of Leads")
    ax.set_ylabel("Trainable Parameters")
    ax.set_ylim(
        0,
        max(df["trainable_parameters"]) * 1.15
    )

    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "trainable_parameters")


def plot_training_time(df):
    fig, ax = plt.subplots()

    labels = df["n_leads"].astype(str)

    ax.bar(
        labels,
        df["tuning_minutes"],
        label="Hyperparameter tuning",
        color="tab:blue"
    )

    ax.bar(
        labels,
        df["training_minutes"],
        bottom=df["tuning_minutes"],
        label="Final training",
        color="tab:orange"
    )

    totals = (
        df["tuning_minutes"]
        + df["training_minutes"]
    )

    for i, total in enumerate(totals):
        ax.text(
            i,
            total,
            f"{total:.2f}",
            ha="center",
            va="bottom"
        )

    ax.set_title("CNN Recorded Experiment Time")
    ax.set_xlabel("Number of Leads")
    ax.set_ylabel("Time (Minutes)")
    ax.set_ylim(0, max(totals) * 1.2)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "training_time_breakdown")


def main():
    for n_leads in LEAD_COUNTS:
        plot_loss_curves(n_leads)
        plot_f1_curves(n_leads)
        plot_hyperparameters(n_leads)

    df = load_training_information()

    plot_best_cv(df)
    plot_selected_epochs(df)
    plot_parameters(df)
    plot_training_time(df)

    df.to_csv(
        FIGURES_DIR / "cnn_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("ALL CNN FIGURES GENERATED SUCCESSFULLY")
    print(f"Output directory: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
