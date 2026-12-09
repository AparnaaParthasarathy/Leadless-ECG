
import pandas as pd
import ast
from pathlib import Path

DATA_DIR = Path("data")

# Load metadata
df = pd.read_csv(
    DATA_DIR / "ptbxl_database.csv",
    index_col="ecg_id"
)

scp = pd.read_csv(
    DATA_DIR / "scp_statements.csv",
    index_col=0
)

# Only diagnostic SCP codes
diagnostic_scp = scp[scp["diagnostic"] == 1]

# Convert SCP codes to diagnostic superclasses
def get_superclasses(code_string):
    codes = ast.literal_eval(code_string)
    classes = set()

    for code in codes:
        if code in diagnostic_scp.index:
            superclass = diagnostic_scp.loc[
                code, "diagnostic_class"
            ]

            if pd.notna(superclass):
                classes.add(superclass)

    return classes

df["superclasses"] = df["scp_codes"].apply(
    get_superclasses
)

# Target classes
TARGETS = {"NORM", "MI", "STTC"}

label_map = {
    "NORM": 0,
    "MI": 1,
    "STTC": 2
}

# Keep recordings with exactly one target superclass
df_clean = df[
    df["superclasses"].apply(
        lambda x: len(x) == 1 and x.issubset(TARGETS)
    )
].copy()

# Assign numeric labels
df_clean["class_name"] = df_clean["superclasses"].apply(
    lambda x: next(iter(x))
)

df_clean["label"] = df_clean["class_name"].map(
    label_map
)

# Print results
print("\nOriginal recordings:", len(df))
print("Filtered recordings:", len(df_clean))
print("Unique patients:", df_clean["patient_id"].nunique())

print("\nClass distribution:")
print(df_clean["class_name"].value_counts())

# Save filtered metadata
output = DATA_DIR / "metadata_filtered.csv"
df_clean.to_csv(output)

print("\nSaved:", output)
