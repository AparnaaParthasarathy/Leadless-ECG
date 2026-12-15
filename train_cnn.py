
import argparse
import itertools
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import f1_score

from cnn_dataset import create_loader
from cnn_model import ECGCNN, count_parameters
from train_svm import load_split, create_cv
from evaluation import evaluate_model


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5
WEIGHT_DECAY = 1e-4

LEARNING_RATES = [0.001, 0.0003]
DROPOUT_RATES = [0.3, 0.5]

LEAD_COUNTS = [12, 6, 3, 2, 1]

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/CNN")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# SAFE FILE SAVING
# ============================================================

def save_csv(rows, path):

    temp_path = path.with_suffix(".tmp")

    pd.DataFrame(rows).to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(path)


def save_json(data, path):

    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w") as f:
        json.dump(data, f, indent=4)

    temp_path.replace(path)


# ============================================================
# FOLD-SPECIFIC NORMALIZATION
# ============================================================

def calculate_fold_stats(indices):

    X = np.load(
        DATA_DIR / "X_train.npy",
        mmap_mode="r"
    )

    total_sum = np.zeros(
        12,
        dtype=np.float64
    )

    total_squared = np.zeros(
        12,
        dtype=np.float64
    )

    count = 0

    for start in range(0, len(indices), 128):

        batch_indices = indices[start:start + 128]

        batch = np.asarray(
            X[batch_indices],
            dtype=np.float64
        )

        total_sum += batch.sum(axis=(0, 1))

        total_squared += (
            batch ** 2
        ).sum(axis=(0, 1))

        count += batch.shape[0] * batch.shape[1]

    mean = total_sum / count

    variance = (
        total_squared / count
        - mean ** 2
    )

    std = np.sqrt(
        np.maximum(variance, 1e-12)
    )

    return (
        mean.astype(np.float32),
        std.astype(np.float32)
    )


# ============================================================
# CLASS-WEIGHTED LOSS
# ============================================================

def create_loss(labels):

    labels = np.asarray(
        labels,
        dtype=np.int64
    )

    counts = np.bincount(
        labels,
        minlength=3
    )

    if np.any(counts == 0):

        raise ValueError(
            "Training data is missing a class"
        )

    weights = len(labels) / (3 * counts)

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    return nn.CrossEntropyLoss(
        weight=weights
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    model.train()

    total_loss = torch.zeros(
        (),
        device=DEVICE
    )

    total_weight = torch.zeros(
        (),
        device=DEVICE
    )

    for signals, labels in loader:

        signals = signals.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(signals)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        batch_weight = (
            criterion.weight[labels].sum()
        )

        total_loss += (
            loss.detach() * batch_weight
        )

        total_weight += batch_weight

    return (
        total_loss / total_weight
    ).item()


# ============================================================
# PREDICTION AND EVALUATION
# ============================================================

def predict(
    model,
    loader,
    criterion=None
):

    model.eval()

    predictions = []
    targets = []

    total_loss = torch.zeros(
        (),
        device=DEVICE
    )

    total_weight = torch.zeros(
        (),
        device=DEVICE
    )

    with torch.no_grad():

        for signals, labels in loader:

            signals = signals.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(signals)

            if criterion is not None:

                loss = criterion(
                    outputs,
                    labels
                )

                batch_weight = (
                    criterion.weight[labels].sum()
                )

                total_loss += (
                    loss * batch_weight
                )

                total_weight += batch_weight

            predicted = outputs.argmax(dim=1)

            predictions.append(predicted)
            targets.append(labels)

    y_true = (
        torch.cat(targets)
        .cpu()
        .numpy()
    )

    y_pred = (
        torch.cat(predictions)
        .cpu()
        .numpy()
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    avg_loss = None

    if criterion is not None:

        avg_loss = (
            total_loss / total_weight
        ).item()

    return (
        y_true,
        y_pred,
        macro_f1,
        avg_loss
    )


# ============================================================
# TRAIN ONE CROSS-VALIDATION FOLD
# ============================================================

def train_cv_fold(
    n_leads,
    train_loader,
    val_loader,
    train_labels,
    learning_rate,
    dropout
):

    set_seed()

    model = ECGCNN(
        n_leads=n_leads,
        dropout=dropout
    ).to(DEVICE)

    criterion = create_loss(
        train_labels
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        _, _, val_f1, val_loss = predict(
            model,
            val_loader,
            criterion
        )

        epoch_time = (
            time.time() - epoch_start
        )

        if not np.isfinite(train_loss):

            raise RuntimeError(
                "Non-finite training loss detected"
            )

        if not np.isfinite(val_loss):

            raise RuntimeError(
                "Non-finite validation loss detected"
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "epoch_time_seconds": epoch_time
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.4f} | "
            f"Time: {epoch_time:.2f}s",
            flush=True
        )

        if val_f1 > best_f1:

            best_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}",
                flush=True
            )

            break

    return (
        best_f1,
        best_epoch,
        history
    )


# ============================================================
# INDEPENDENT HYPERPARAMETER TUNING
# ============================================================

def tune_cnn(n_leads):

    start_time = time.time()

    tuning_dir = (
        RESULTS_DIR
        / f"{n_leads}_leads"
        / "tuning"
    )

    tuning_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print(
        f"CNN HYPERPARAMETER TUNING: "
        f"{n_leads} LEADS"
    )

    print("=" * 70)

    print(f"Device: {DEVICE}")

    # Reuse the same patient-separated CV folds
    # as SVM and Random Forest

    _, y_train, metadata = load_split(
        "train",
        n_leads
    )

    cv = create_cv(metadata)

    folds = list(cv.split())

    combinations = list(
        itertools.product(
            LEARNING_RATES,
            DROPOUT_RATES
        )
    )

    # Record the experiment settings to prevent
    # accidental mixing of incompatible resume runs

    experiment_settings = {
        "n_leads": n_leads,
        "learning_rates": LEARNING_RATES,
        "dropout_rates": DROPOUT_RATES,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
        "random_state": RANDOM_STATE,
        "cv_folds": len(folds),
        "training_records": len(y_train),
        "device": str(DEVICE),
        "torch_version": str(torch.__version__)
    }

    settings_path = (
        tuning_dir / "experiment_settings.json"
    )

    cv_path = tuning_dir / "cv_results.csv"

    history_path = (
        tuning_dir / "cv_history.csv"
    )

    if settings_path.exists():

        with open(settings_path) as f:

            previous_settings = json.load(f)

        if previous_settings != experiment_settings:

            raise RuntimeError(
                "Experiment settings have changed. "
                "Do not resume using incompatible "
                "hyperparameters."
            )

    else:

        if cv_path.exists() or history_path.exists():

            raise RuntimeError(
                "Existing tuning results have no "
                "experiment settings file. "
                "Move them before starting a new run."
            )

        save_json(
            experiment_settings,
            settings_path
        )

    # ========================================================
    # RESUME COMPLETED FOLDS
    # ========================================================

    cv_rows = []
    all_history = []

    if cv_path.exists():

        cv_rows = pd.read_csv(
            cv_path
        ).to_dict("records")

        print(
            f"\nResuming experiment: "
            f"{len(cv_rows)} completed folds found"
        )

    if history_path.exists():

        all_history = pd.read_csv(
            history_path
        ).to_dict("records")

    completed = {
        (
            int(row["config_id"]),
            int(row["fold"])
        )
        for row in cv_rows
    }

    if len(completed) != len(cv_rows):

        raise RuntimeError(
            "Duplicate completed CV folds found"
        )

    # ========================================================
    # CALCULATE TRAINING-FOLD NORMALIZATION
    # ========================================================

    fold_stats = []

    for fold_id, (
        train_idx,
        val_idx
    ) in enumerate(folds, start=1):

        print(
            f"Calculating normalization "
            f"statistics for fold {fold_id}",
            flush=True
        )

        mean, std = calculate_fold_stats(
            train_idx
        )

        fold_stats.append(
            (mean, std)
        )

    best_score = -1.0
    best_config = None

    summary_rows = []

    total_runs = (
        len(combinations) * len(folds)
    )

    # ========================================================
    # GRID SEARCH
    # ========================================================

    for config_id, (
        lr,
        dropout
    ) in enumerate(combinations, start=1):

        print("\n" + "=" * 70)

        print(
            f"{n_leads} LEADS | "
            f"CONFIGURATION {config_id}/"
            f"{len(combinations)}"
        )

        print(
            f"Learning rate: {lr} | "
            f"Dropout: {dropout}"
        )

        print("=" * 70)

        for fold_id, (
            train_idx,
            val_idx
        ) in enumerate(folds, start=1):

            if (config_id, fold_id) in completed:

                print(
                    f"Skipping completed fold {fold_id}"
                )

                continue

            fold_start = time.time()

            print("\n" + "-" * 60)

            print(
                f"CV FOLD {fold_id}/{len(folds)}"
            )

            print(
                f"Overall tuning progress: "
                f"{len(completed)}/{total_runs} "
                f"completed"
            )

            print(
                f"Training records: {len(train_idx)}"
            )

            print(
                f"Validation records: {len(val_idx)}"
            )

            mean, std = fold_stats[
                fold_id - 1
            ]

            # Use raw ECG arrays with normalization
            # calculated only from this training fold

            train_loader = create_loader(
                split="train",
                n_leads=n_leads,
                batch_size=BATCH_SIZE,
                shuffle=True,
                normalized=False,
                indices=train_idx,
                mean=mean,
                std=std
            )

            val_loader = create_loader(
                split="train",
                n_leads=n_leads,
                batch_size=BATCH_SIZE,
                shuffle=False,
                normalized=False,
                indices=val_idx,
                mean=mean,
                std=std
            )

            score, epoch, history = train_cv_fold(
                n_leads=n_leads,
                train_loader=train_loader,
                val_loader=val_loader,
                train_labels=y_train[train_idx],
                learning_rate=lr,
                dropout=dropout
            )

            fold_time = (
                time.time() - fold_start
            )

            # Remove any previous incomplete
            # history for the same fold

            all_history = [
                row for row in all_history
                if not (
                    int(row["config_id"]) == config_id
                    and int(row["fold"]) == fold_id
                )
            ]

            for row in history:

                all_history.append({
                    "n_leads": n_leads,
                    "config_id": config_id,
                    "fold": fold_id,
                    "learning_rate": lr,
                    "dropout": dropout,
                    **row
                })

            cv_rows.append({
                "n_leads": n_leads,
                "config_id": config_id,
                "fold": fold_id,
                "learning_rate": lr,
                "dropout": dropout,
                "best_macro_f1": score,
                "best_epoch": epoch,
                "epochs_completed": len(history),
                "training_time_seconds": fold_time
            })

            # Save history before marking
            # the fold as completed

            save_csv(
                all_history,
                history_path
            )

            save_csv(
                cv_rows,
                cv_path
            )

            completed.add(
                (config_id, fold_id)
            )

            print(
                f"\nFold {fold_id} best F1: "
                f"{score:.4f}"
            )

            print(f"Best epoch: {epoch}")

            print(
                f"Fold training time: "
                f"{fold_time / 60:.2f} minutes"
            )

            print(
                f"Completed CV runs: "
                f"{len(completed)}/{total_runs}"
            )

            del train_loader
            del val_loader

            if DEVICE.type == "mps":

                torch.mps.empty_cache()

            elif DEVICE.type == "cuda":

                torch.cuda.empty_cache()

        # ====================================================
        # SUMMARIZE CURRENT CONFIGURATION
        # ====================================================

        config_rows = [
            row for row in cv_rows
            if int(row["config_id"]) == config_id
        ]

        assert len(config_rows) == len(folds)

        fold_scores = [
            row["best_macro_f1"]
            for row in config_rows
        ]

        fold_epochs = [
            row["best_epoch"]
            for row in config_rows
        ]

        mean_f1 = float(
            np.mean(fold_scores)
        )

        std_f1 = float(
            np.std(fold_scores)
        )

        selected_epochs = max(
            1,
            int(
                round(
                    np.median(fold_epochs)
                )
            )
        )

        summary_rows.append({
            "n_leads": n_leads,
            "config_id": config_id,
            "learning_rate": lr,
            "dropout": dropout,
            "mean_cv_macro_f1": mean_f1,
            "std_cv_macro_f1": std_f1,
            "selected_epochs": selected_epochs
        })

        save_csv(
            summary_rows,
            tuning_dir / "cv_summary.csv"
        )

        print("\nCONFIGURATION SUMMARY")

        print(
            f"Mean CV Macro-F1: {mean_f1:.4f}"
        )

        print(
            f"CV standard deviation: {std_f1:.4f}"
        )

        print(
            f"Selected epochs: {selected_epochs}"
        )

        if mean_f1 > best_score:

            best_score = mean_f1

            best_config = {
                "n_leads": n_leads,
                "learning_rate": lr,
                "dropout": dropout,
                "epochs": selected_epochs,
                "best_cv_macro_f1": mean_f1,
                "cv_std_macro_f1": std_f1,
                "batch_size": BATCH_SIZE,
                "weight_decay": WEIGHT_DECAY,
                "tuned_on_leads": n_leads,
                "random_state": RANDOM_STATE
            }

    # ========================================================
    # SAVE BEST HYPERPARAMETERS
    # ========================================================

    assert len(completed) == total_runs

    best_config["tuning_time_seconds"] = float(
        sum(
            row["training_time_seconds"]
            for row in cv_rows
        )
    )

    best_config["session_time_seconds"] = (
        time.time() - start_time
    )

    save_json(
        best_config,
        tuning_dir / "best_config.json"
    )

    print("\n" + "=" * 70)

    print(
        f"HYPERPARAMETER TUNING COMPLETED: "
        f"{n_leads} LEADS"
    )

    print("=" * 70)

    print(
        json.dumps(
            best_config,
            indent=4
        )
    )

    print(
        f"\nTotal completed-fold tuning time: "
        f"{best_config['tuning_time_seconds'] / 60:.2f} "
        f"minutes"
    )

    return best_config


# ============================================================
# FINAL CNN TRAINING
# ============================================================

def train_cnn(n_leads):

    start_time = time.time()

    set_seed()

    output_dir = (
        RESULTS_DIR
        / f"{n_leads}_leads"
    )

    config_path = (
        output_dir
        / "tuning"
        / "best_config.json"
    )

    if not config_path.exists():

        raise FileNotFoundError(
            f"Hyperparameter tuning has not been "
            f"completed for {n_leads} leads.\n"
            f"Run: python train_cnn.py "
            f"--tune --leads {n_leads}"
        )

    with open(config_path) as f:

        config = json.load(f)

    assert config["n_leads"] == n_leads

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 70)

    print(
        f"FINAL CNN TRAINING: {n_leads} LEADS"
    )

    print("=" * 70)

    print(f"Device: {DEVICE}")

    print("\nSelected hyperparameters:")

    print(
        json.dumps(
            config,
            indent=4
        )
    )

    # Normalized arrays were calculated using
    # the complete training set only.
    #
    # They are appropriate for final training
    # and held-out validation/test evaluation.

    train_loader = create_loader(
        split="train",
        n_leads=n_leads,
        batch_size=config["batch_size"],
        shuffle=True,
        normalized=True
    )

    val_loader = create_loader(
        split="val",
        n_leads=n_leads,
        batch_size=config["batch_size"],
        shuffle=False,
        normalized=True
    )

    y_train = np.load(
        DATA_DIR / "y_train.npy"
    )

    model = ECGCNN(
        n_leads=n_leads,
        dropout=config["dropout"]
    ).to(DEVICE)

    criterion = create_loss(
        y_train
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    history = []

    epochs = int(
        config["epochs"]
    )

    print(
        f"\nTrainable parameters: "
        f"{count_parameters(model):,}"
    )

    print(
        f"Training epochs: {epochs}"
    )

    # Train for the duration selected using CV.
    # Held-out validation scores are monitored,
    # but not used to select a checkpoint.

    for epoch in range(1, epochs + 1):

        epoch_start = time.time()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        _, _, val_f1, val_loss = predict(
            model,
            val_loader,
            criterion
        )

        epoch_time = (
            time.time() - epoch_start
        )

        if not np.isfinite(train_loss):

            raise RuntimeError(
                "Non-finite training loss detected"
            )

        if not np.isfinite(val_loss):

            raise RuntimeError(
                "Non-finite validation loss detected"
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "epoch_time_seconds": epoch_time
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.4f} | "
            f"Time: {epoch_time:.2f}s",
            flush=True
        )

        save_csv(
            history,
            output_dir / "training_history.csv"
        )

    # ========================================================
    # SAVE FINAL MODEL CHECKPOINT
    # ========================================================

    state_dict = {
        key: value.detach().cpu()
        for key, value
        in model.state_dict().items()
    }

    checkpoint = {
        "model_state_dict": state_dict,
        "n_leads": n_leads,
        "dropout": config["dropout"],
        "learning_rate": config["learning_rate"],
        "epochs": epochs,
        "batch_size": config["batch_size"],
        "random_state": RANDOM_STATE
    }

    checkpoint_path = (
        output_dir / "model.pt"
    )

    temp_checkpoint = (
        output_dir / "model.tmp"
    )

    torch.save(
        checkpoint,
        temp_checkpoint
    )

    temp_checkpoint.replace(
        checkpoint_path
    )

    elapsed = (
        time.time() - start_time
    )

    tuning_time = config[
        "tuning_time_seconds"
    ]

    training_info = {
        "model": "CNN",
        "n_leads": n_leads,
        "best_params": {
            "learning_rate": config["learning_rate"],
            "dropout": config["dropout"],
            "epochs": epochs,
            "batch_size": config["batch_size"],
            "weight_decay": config["weight_decay"]
        },
        "best_cv_macro_f1": (
            config["best_cv_macro_f1"]
        ),
        "cv_std_macro_f1": (
            config["cv_std_macro_f1"]
        ),
        "trainable_parameters": (
            count_parameters(model)
        ),
        "training_time_seconds": elapsed,
        "tuning_time_seconds": tuning_time,
        "total_experiment_time_seconds": (
            tuning_time + elapsed
        ),
        "device": str(DEVICE),
        "random_state": RANDOM_STATE
    }

    save_json(
        training_info,
        output_dir / "training_info.json"
    )

    # ========================================================
    # HELD-OUT VALIDATION EVALUATION
    # ========================================================

    y_true, y_pred, _, _ = predict(
        model,
        val_loader,
        criterion
    )

    _, expected_y, metadata = load_split(
        "val",
        n_leads
    )

    assert np.array_equal(
        y_true,
        expected_y
    ), "Validation label order mismatch"

    evaluate_model(
        y_true=y_true,
        y_pred=y_pred,
        model_name="CNN",
        n_leads=n_leads,
        split="val",
        ecg_ids=metadata["ecg_id"].to_numpy()
    )

    print("\n" + "=" * 70)

    print(
        f"FINAL CNN TRAINING COMPLETED: "
        f"{n_leads} LEADS"
    )

    print("=" * 70)

    print(
        f"Final training time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        f"Tuning time: "
        f"{tuning_time / 60:.2f} minutes"
    )

    print(
        f"Model saved to: {checkpoint_path}"
    )


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Independent CNN hyperparameter tuning "
            "and ECG classification training"
        )
    )

    parser.add_argument(
        "--tune",
        action="store_true",
        help=(
            "Perform independent hyperparameter "
            "tuning for the selected lead count"
        )
    )

    parser.add_argument(
        "--leads",
        type=int,
        choices=LEAD_COUNTS,
        default=12,
        help="Number of ECG leads"
    )

    args = parser.parse_args()

    if args.tune:

        tune_cnn(args.leads)

    else:

        train_cnn(args.leads)
