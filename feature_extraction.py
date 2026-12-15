
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import skew, kurtosis
from scipy.signal import welch
from tqdm import tqdm

from lead_config import LEAD_NAMES, LEAD_SUBSETS


DATA_DIR = Path("data/processed")
FEATURE_DIR = Path("data/features")

FS = 100
BATCH_SIZE = 128

FEATURE_NAMES = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "range",
    "rms",
    "skewness",
    "kurtosis",
    "q25",
    "q75",
    "iqr",
    "mean_abs_diff",
    "std_diff",
    "max_abs_diff",
    "zero_crossing_rate",
    "power_0_5_5hz",
    "power_5_15hz",
    "power_15_30hz",
    "power_30_45hz"
]

N_FEATURES = len(FEATURE_NAMES)


def extract_batch(X):
    """
    Input: (batch_size, 1000, 12)
    Output: (batch_size, 12, 20)

    Features are calculated independently
    for each ECG lead.
    """

    X = np.asarray(X, dtype=np.float64)

    # Statistical features
    mean = np.mean(X, axis=1)
    std = np.std(X, axis=1)

    minimum = np.min(X, axis=1)
    maximum = np.max(X, axis=1)

    median = np.median(X, axis=1)
    signal_range = maximum - minimum

    rms = np.sqrt(np.mean(X ** 2, axis=1))

    skewness = skew(X, axis=1)
    kurt = kurtosis(X, axis=1)

    q25 = np.percentile(X, 25, axis=1)
    q75 = np.percentile(X, 75, axis=1)

    iqr = q75 - q25

    # Temporal features
    diff = np.diff(X, axis=1)

    mean_abs_diff = np.mean(
        np.abs(diff), axis=1
    )

    std_diff = np.std(diff, axis=1)

    max_abs_diff = np.max(
        np.abs(diff), axis=1
    )

    centered = X - mean[:, None, :]

    zero_crossing_rate = np.mean(
        (centered[:, 1:, :] >= 0)
        != (centered[:, :-1, :] >= 0),
        axis=1
    )

    # Frequency-domain features
    frequencies, psd = welch(
        X,
        fs=FS,
        nperseg=256,
        axis=1
    )

    frequency_resolution = (
        frequencies[1] - frequencies[0]
    )

    bands = [
        (0.5, 5),
        (5, 15),
        (15, 30),
        (30, 45)
    ]

    band_powers = []

    for low, high in bands:

        mask = (
            (frequencies >= low)
            & (frequencies < high)
        )

        power = (
            np.sum(psd[:, mask, :], axis=1)
            * frequency_resolution
        )

        band_powers.append(power)

    # Combine all 20 features
    features = np.stack(
        [
            mean,
            std,
            minimum,
            maximum,
            median,
            signal_range,
            rms,
            skewness,
            kurt,
            q25,
            q75,
            iqr,
            mean_abs_diff,
            std_diff,
            max_abs_diff,
            zero_crossing_rate,
            *band_powers
        ],
        axis=-1
    )

    # Constant signals have undefined
    # skewness and kurtosis.
    constant = std == 0

    features[:, :, 7] = np.where(
        constant, 0, features[:, :, 7]
    )

    features[:, :, 8] = np.where(
        constant, 0, features[:, :, 8]
    )

    features = features.astype(np.float32)

    if not np.isfinite(features).all():
        raise ValueError(
            "Non-finite features detected"
        )

    return features


def extract_split(split):

    print(f"\nExtracting {split} features...")

    # Use original physical-unit ECG signals
    X = np.load(
        DATA_DIR / f"X_{split}.npy",
        mmap_mode="r"
    )

    y = np.load(
        DATA_DIR / f"y_{split}.npy"
    )

    metadata = pd.read_csv(
        Path("data") / f"{split}_metadata.csv"
    )

    assert len(X) == len(y) == len(metadata)

    assert X.shape[1:] == (1000, 12)

    assert np.array_equal(
        y, metadata["label"].to_numpy()
    )

    features = np.empty(
        (len(X), 12, N_FEATURES),
        dtype=np.float32
    )

    # Process in batches to reduce memory usage
    for start in tqdm(
        range(0, len(X), BATCH_SIZE),
        desc=split
    ):

        end = min(start + BATCH_SIZE, len(X))

        features[start:end] = extract_batch(
            X[start:end]
        )

    np.save(
        FEATURE_DIR / f"X_{split}_features.npy",
        features
    )

    print(f"Original shape: {X.shape}")
    print(f"Feature shape:  {features.shape}")
    print(f"Labels shape:   {y.shape}")

    print(
        f"Saved: X_{split}_features.npy"
    )


def select_feature_leads(features, n_leads):
    """
    Select the requested leads and flatten
    their features for SVM and Random Forest.
    """

    if n_leads not in LEAD_SUBSETS:
        raise ValueError("Unsupported lead count")

    indices = LEAD_SUBSETS[n_leads]

    selected = features[:, indices, :]

    return selected.reshape(
        len(features),
        n_leads * N_FEATURES
    )


def verify_features():

    print("\n--- FEATURE VERIFICATION ---")

    for split in ["train", "val", "test"]:

        features = np.load(
            FEATURE_DIR
            / f"X_{split}_features.npy"
        )

        assert features.shape[1:] == (12, 20)
        assert np.isfinite(features).all()

        print(f"\n{split.upper()}")

        for n_leads in LEAD_SUBSETS:

            selected = select_feature_leads(
                features, n_leads
            )

            assert selected.shape == (
                len(features),
                n_leads * N_FEATURES
            )

            print(
                f"{n_leads} leads: "
                f"{selected.shape}"
            )

    print("\nALL FEATURE CHECKS PASSED!")


if __name__ == "__main__":

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split in ["train", "val", "test"]:
        extract_split(split)

    # Save feature names for reproducibility
    pd.DataFrame({
        "feature": FEATURE_NAMES
    }).to_csv(
        FEATURE_DIR / "feature_names.csv",
        index=False
    )

    verify_features()
