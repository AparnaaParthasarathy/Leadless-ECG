
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path
from tqdm import tqdm
from numpy.lib.format import open_memmap

DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_split(split):

    df = pd.read_csv(
        DATA_DIR / f"{split}_metadata.csv"
    )

    n = len(df)

    X = open_memmap(
        OUTPUT_DIR / f"X_{split}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n, 1000, 12)
    )

    y = np.empty(n, dtype=np.int64)

    for i, row in enumerate(
        tqdm(
            df.itertuples(index=False),
            total=n,
            desc=f"Preparing {split}"
        )
    ):
        path = DATA_DIR / row.filename_lr

        record = wfdb.rdrecord(str(path))

        signal = record.p_signal.astype(np.float32)

        if signal.shape != (1000, 12):
            raise ValueError(f"Invalid shape: {path}")

        if not np.isfinite(signal).all():
            raise ValueError(f"Invalid values: {path}")

        X[i] = signal
        y[i] = int(row.label)

    X.flush()

    np.save(
        OUTPUT_DIR / f"y_{split}.npy",
        y
    )

    print(f"\n{split.upper()} completed")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    del X


for split in ["train", "val", "test"]:
    prepare_split(split)

print("\nAll NumPy arrays created successfully!")
