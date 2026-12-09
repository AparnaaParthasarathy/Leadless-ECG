
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

# Load filtered ECG metadata
df = pd.read_csv(
    DATA_DIR / "metadata_filtered.csv"
)

# Split using official PTB-XL folds
train_df = df[df["strat_fold"].between(1, 8)].copy()
val_df = df[df["strat_fold"] == 9].copy()
test_df = df[df["strat_fold"] == 10].copy()

# Check that no patient appears in multiple splits
train_patients = set(train_df["patient_id"])
val_patients = set(val_df["patient_id"])
test_patients = set(test_df["patient_id"])

assert train_patients.isdisjoint(val_patients), \
    "Patient overlap between train and validation!"

assert train_patients.isdisjoint(test_patients), \
    "Patient overlap between train and test!"

assert val_patients.isdisjoint(test_patients), \
    "Patient overlap between validation and test!"

# Check every recording was assigned
assert len(train_df) + len(val_df) + len(test_df) == len(df)

# Check all three classes are present
for name, subset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    assert set(subset["label"]) == {0, 1, 2}, \
        f"Missing class in {name}"

    print(f"\n{name} set:")
    print("Recordings:", len(subset))
    print("Patients:", subset["patient_id"].nunique())
    print("Class distribution:")
    print(subset["class_name"].value_counts())

# Save each split
train_df.to_csv(DATA_DIR / "train_metadata.csv", index=False)
val_df.to_csv(DATA_DIR / "val_metadata.csv", index=False)
test_df.to_csv(DATA_DIR / "test_metadata.csv", index=False)

print("\nAll checks passed!")
print("No patient leakage detected.")
print("Train, validation and test metadata saved.")
