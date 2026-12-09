
import pandas as pd
import wfdb
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("data")
RECORD_DIR = DATA_DIR / "records100"

RECORD_DIR.mkdir(parents=True, exist_ok=True)

# Load filtered metadata
df = pd.read_csv(DATA_DIR / "metadata_filtered.csv")

# Unique ECG paths
paths = df["filename_lr"].unique()

print("Total recordings to download:", len(paths))

failed = []

for path in tqdm(paths, desc="Downloading ECGs"):
    path = Path(path)

    # Preserve the records100/00000/ structure
    local_dir = DATA_DIR / path.parent
    local_dir.mkdir(parents=True, exist_ok=True)

    local_record = local_dir / path.name

    # Skip already downloaded recordings
    if (
        local_record.with_suffix(".hea").exists()
        and local_record.with_suffix(".dat").exists()
    ):
        continue

    try:
        wfdb.dl_files(
            "ptb-xl",
            str(local_dir),
            [str(path) + ".hea", str(path) + ".dat"],
            keep_subdirs=False,
            overwrite=True
        )
    except Exception as e:
        failed.append((str(path), str(e)))

print("\nDownload process finished!")
print("Failed recordings:", len(failed))

if failed:
    pd.DataFrame(
        failed,
        columns=["record", "error"]
    ).to_csv(DATA_DIR / "download_failures.csv", index=False)
