
import pandas as pd
import numpy as np
import wfdb
from pathlib import Path
from urllib.request import urlretrieve

# Create data folder
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# PTB-XL dataset URL
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"

# Metadata files to download
files = [
    "ptbxl_database.csv",
    "scp_statements.csv"
]

# Download files
for filename in files:
    destination = DATA_DIR / filename

    if not destination.exists():
        print(f"Downloading {filename}...")
        urlretrieve(BASE_URL + filename, destination)

    print(f"Ready: {filename}")

# Load metadata
df = pd.read_csv(
    DATA_DIR / "ptbxl_database.csv",
    index_col="ecg_id"
)

scp = pd.read_csv(
    DATA_DIR / "scp_statements.csv",
    index_col=0
)

# Display information
print("\nDataset shape:", df.shape)
print("\nFirst 5 recordings:")
print(df.head())

print("\nTotal patients:", df["patient_id"].nunique())
