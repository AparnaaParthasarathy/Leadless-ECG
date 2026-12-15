
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import f1_score, make_scorer

from feature_extraction import select_feature_leads
from evaluation import evaluate_model


DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"
FEATURE_DIR = DATA_DIR / "features"

RANDOM_STATE = 42

LEAD_COUNTS = [12, 6, 3, 2, 1]


def load_split(split, n_leads):

    features = np.load(
        FEATURE_DIR / f"X_{split}_features.npy"
    )

    X = select_feature_leads(
        features, n_leads
    )

    y = np.load(
        PROCESSED_DIR / f"y_{split}.npy"
    )

    metadata = pd.read_csv(
        DATA_DIR / f"{split}_metadata.csv"
    )

    assert len(X) == len(y) == len(metadata)

    assert np.array_equal(
        y, metadata["label"].to_numpy()
    )

    assert np.isfinite(X).all()

    return X, y, metadata


def create_cv(metadata):

    # Combine official folds into 4 CV folds.
    fold_mapping = {
        1: 0, 2: 0,
        3: 1, 4: 1,
        5: 2, 6: 2,
        7: 3, 8: 3
    }

    cv_folds = metadata["strat_fold"].map(
        fold_mapping
    )

    assert not cv_folds.isna().any()

    cv_folds = cv_folds.to_numpy(dtype=int)

    cv = PredefinedSplit(
        test_fold=cv_folds
    )

    # Verify patient separation in every CV fold
    patients = metadata["patient_id"].to_numpy()

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(), start=1
    ):

        train_patients = set(
            patients[train_idx]
        )

        val_patients = set(
            patients[val_idx]
        )

        assert train_patients.isdisjoint(
            val_patients
        )

        print(
            f"CV fold {fold}: "
            f"{len(train_idx)} train, "
            f"{len(val_idx)} validation"
        )

    print("CV patient leakage checks passed!")

    return cv


def train_svm(n_leads):

    start_time = time.time()

    print("\n" + "=" * 60)
    print(f"TRAINING SVM: {n_leads} LEADS")
    print("=" * 60)

    X_train, y_train, train_metadata = load_split(
        "train", n_leads
    )

    X_val, y_val, val_metadata = load_split(
        "val", n_leads
    )

    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")

    cv = create_cv(train_metadata)

    # Scaling is fitted independently
    # inside every cross-validation fold.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            cache_size=256
        ))
    ])

    param_grid = [
        {
            "svc__kernel": ["linear"],
            "svc__C": [0.1, 1, 10]
        },
        {
            "svc__kernel": ["rbf"],
            "svc__C": [0.1, 1, 10],
            "svc__gamma": ["scale", 0.01, 0.1]
        }
    ]

    scorer = make_scorer(
        f1_score,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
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

    # Save trained model and tuning results
    output_dir = (
        Path("results")
        / "SVM"
        / f"{n_leads}_leads"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        output_dir / "model.joblib"
    )

    pd.DataFrame(
        grid_search.cv_results_
    ).to_csv(
        output_dir / "cv_results.csv",
        index=False
    )

    elapsed = time.time() - start_time

    training_info = {
        "model": "SVM",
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

    # Evaluate on the held-out validation set
    y_val_pred = best_model.predict(X_val)

    metrics = evaluate_model(
        y_true=y_val,
        y_pred=y_val_pred,
        model_name="SVM",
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

    train_svm(args.leads)
