
import pandas as pd
import numpy as np
import wfdb
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("data")

df = pd.read_csv(DATA_DIR / "metadata_filtered.csv")

EXPECTED_LEADS = [
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

failed = []
valid_count = 0

for path in tqdm(
    df["filename_lr"],
    desc="Validating ECGs"
):
    local_path = DATA_DIR / path

    try:
        record = wfdb.rdrecord(str(local_path))
        signal = record.p_signal

        if signal is None:
            raise ValueError("Missing signal")

        if signal.shape != (1000, 12):
            raise ValueError(
                f"Incorrect shape: {signal.shape}"
            )

        if record.fs != 100:
            raise ValueError("Incorrect sampling frequency")

        if [x.upper() for x in record.sig_name] != EXPECTED_LEADS:
            raise ValueError("Incorrect lead order")

        if not np.isfinite(signal).all():
            raise ValueError("NaN or infinite values")

        valid_count += 1

    except Exception as e:
        failed.append({
            "record": path,
            "error": str(e)
        })

print("\nValidation completed!")
print("Total recordings:", len(df))
print("Valid recordings:", valid_count)
print("Invalid recordings:", len(failed))

if failed:
    pd.DataFrame(failed).to_csv(
        DATA_DIR / "invalid_ecgs.csv",
        index=False
    )
    print("Errors saved to data/invalid_ecgs.csv")
else:
    print("All ECG recordings are valid!")
