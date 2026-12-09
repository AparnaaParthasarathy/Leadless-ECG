
import numpy as np
import pandas as pd
from pathlib import Path
from lead_config import select_leads

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed"

EXPECTED_COUNTS = {
    "train": 11189,
    "val": 1402,
    "test": 1410
}

EXPECTED_CLASSES = {
    "train": [7243, 2043, 1903],
    "val": [914, 233, 255],
    "test": [912, 256, 242]
}

LABEL_NAMES = {
    0: "NORM",
    1: "MI",
    2: "STTC"
}

patient_sets = {}

for split, count in EXPECTED_COUNTS.items():

    X = np.load(
        PROCESSED_DIR / f"X_{split}_norm.npy",
        mmap_mode="r"
    )

    y = np.load(
        PROCESSED_DIR / f"y_{split}.npy"
    )

    metadata = pd.read_csv(
        DATA_DIR / f"{split}_metadata.csv"
    )

    print(f"\n--- {split.upper()} ---")

    assert X.shape == (count, 1000, 12)
    assert y.shape == (count,)
    assert np.isin(y, [0, 1, 2]).all()

    assert np.array_equal(
        y,
        metadata["label"].to_numpy()
    )

    assert np.bincount(
        y, minlength=3
    ).tolist() == EXPECTED_CLASSES[split]

    patient_sets[split] = set(
        metadata["patient_id"]
    )

    for start in range(0, len(X), 256):
        batch = X[start:start + 256]
        assert np.isfinite(batch).all()

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    classes, counts = np.unique(
        y,
        return_counts=True
    )

    for label, n in zip(classes, counts):
        print(f"{LABEL_NAMES[label]}: {n}")

    print("Testing lead subsets:")

    # Use a small sample to avoid copying
    # the entire dataset into RAM.
    for n_leads in [12, 6, 3, 2, 1]:

        subset = select_leads(
            X[:10],
            n_leads
        )

        assert subset.shape == (
            10, 1000, n_leads
        )

        print(
            f"{n_leads} leads:",
            subset.shape
        )


assert patient_sets["train"].isdisjoint(
    patient_sets["val"]
)

assert patient_sets["train"].isdisjoint(
    patient_sets["test"]
)

assert patient_sets["val"].isdisjoint(
    patient_sets["test"]
)

print("\nNo patient leakage detected!")

# Check training normalization statistics

X_train = np.load(
    PROCESSED_DIR / "X_train_norm.npy",
    mmap_mode="r"
)

mean = X_train.mean(
    axis=(0, 1),
    dtype=np.float64
)

std = X_train.std(
    axis=(0, 1),
    dtype=np.float64
)

print("\nNormalized training mean:")
print(mean)

print("\nNormalized training std:")
print(std)

assert np.allclose(mean, 0, atol=1e-4)
assert np.allclose(std, 1, atol=1e-4)

print("\nALL PREPROCESSING CHECKS PASSED!")
