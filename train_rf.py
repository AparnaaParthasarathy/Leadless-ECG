
import argparse
import json
import time
import joblib
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, make_scorer

from train_svm import load_split, create_cv
from evaluation import evaluate_model


RANDOM_STATE = 42
LEAD_COUNTS = [12, 6, 3, 2, 1]


def train_rf(n_leads):

    start_time = time.time()

    print("\n" + "=" * 60)
    print(f"TRAINING RANDOM FOREST: {n_leads} LEADS")
    print("=" * 60)

    X_train, y_train, train_metadata = load_split(
        "train", n_leads
    )

    X_val, y_val, val_metadata = load_split(
        "val", n_leads
    )

    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")

    # Same patient-separated CV folds as SVM
    cv = create_cv(train_metadata)

    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    # Hyperparameter search space
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_leaf": [1, 5]
    }

    scorer = make_scorer(
        f1_score,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=2,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    grid_search.fit(X_train, y_train)

    print("\nBest hyperparameters:")
    print(grid_search.best_params_)

    print(
        f"Best CV Macro-F1: "
        f"{grid_search.best_score_:.4f}"
    )

    best_model = grid_search.best_estimator_

    output_dir = (
        Path("results")
        / "RF"
        / f"{n_leads}_leads"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save trained model
    joblib.dump(
        best_model,
        output_dir / "model.joblib"
    )

    # Save cross-validation results
    pd.DataFrame(
        grid_search.cv_results_
    ).to_csv(
        output_dir / "cv_results.csv",
        index=False
    )

    elapsed = time.time() - start_time

    training_info = {
        "model": "RF",
        "n_leads": n_leads,
        "best_params": grid_search.best_params_,
        "best_cv_macro_f1": float(
            grid_search.best_score_
        ),
        "training_time_seconds": elapsed
    }

    with open(
        output_dir / "training_info.json",
        "w"
    ) as f:

        json.dump(
            training_info,
            f,
            indent=4
        )

    # Evaluate on held-out validation data
    y_val_pred = best_model.predict(X_val)

    metrics = evaluate_model(
        y_true=y_val,
        y_pred=y_val_pred,
        model_name="RF",
        n_leads=n_leads,
        split="val",
        ecg_ids=val_metadata["ecg_id"].to_numpy()
    )

    print(
        f"\nTraining time: "
        f"{elapsed / 60:.2f} minutes"
    )

    return metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--leads",
        type=int,
        choices=LEAD_COUNTS,
        default=12
    )

    args = parser.parse_args()

    train_rf(args.leads)
