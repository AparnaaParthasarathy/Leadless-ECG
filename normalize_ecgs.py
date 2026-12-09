
import numpy as np
from pathlib import Path
from tqdm import tqdm
from numpy.lib.format import open_memmap

DATA_DIR = Path("data/processed")

BATCH_SIZE = 256

X_train = np.load(
    DATA_DIR / "X_train.npy",
    mmap_mode="r"
)

print("Calculating training statistics...")

sums = np.zeros(12, dtype=np.float64)
squared_sums = np.zeros(12, dtype=np.float64)
count = 0

for start in tqdm(
    range(0, len(X_train), BATCH_SIZE)
):
    batch = X_train[
        start:start + BATCH_SIZE
    ].astype(np.float64)

    sums += batch.sum(axis=(0, 1))

    squared_sums += (
        batch ** 2
    ).sum(axis=(0, 1))

    count += batch.shape[0] * batch.shape[1]

mean = sums / count

variance = squared_sums / count - mean ** 2

std = np.sqrt(np.maximum(variance, 0))

if np.any(std < 1e-8):
    raise ValueError("Near-zero standard deviation")

print("Mean shape:", mean.shape)
print("Std shape:", std.shape)

np.savez(
    DATA_DIR / "normalization_stats.npz",
    mean=mean,
    std=std
)

del X_train

mean = mean.astype(np.float32)
std = std.astype(np.float32)


def normalize_split(split):

    X = np.load(
        DATA_DIR / f"X_{split}.npy",
        mmap_mode="r"
    )

    X_norm = open_memmap(
        DATA_DIR / f"X_{split}_norm.npy",
        mode="w+",
        dtype=np.float32,
        shape=X.shape
    )

    for start in tqdm(
        range(0, len(X), BATCH_SIZE),
        desc=f"Normalizing {split}"
    ):
        end = start + BATCH_SIZE

        X_norm[start:end] = (
            X[start:end] - mean
        ) / std

    X_norm.flush()

    print(
        f"{split} normalized:",
        X_norm.shape
    )

    del X
    del X_norm


for split in ["train", "val", "test"]:
    normalize_split(split)

print("\nNormalization completed successfully!")
