
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("data")

# Load training metadata
df = pd.read_csv(DATA_DIR / "train_metadata.csv")

# Select the first ECG recording
record_path = df.iloc[0]["filename_lr"]

print("Loading ECG:", record_path)

# Read ECG directly from PhysioNet
record = wfdb.rdrecord(
    Path(record_path).name,
    pn_dir="ptb-xl/1.0.3/" + str(Path(record_path).parent)
)

signal = record.p_signal

print("Signal shape:", signal.shape)
print("Sampling frequency:", record.fs)
print("Lead names:", record.sig_name)

# Plot Lead II
lead_index = record.sig_name.index("II")

plt.figure(figsize=(12, 4))
plt.plot(
    range(signal.shape[0]),
    signal[:, lead_index]
)

plt.title("Example ECG - Lead II")
plt.xlabel("Sample")
plt.ylabel("Amplitude (mV)")
plt.grid(True)
plt.tight_layout()
plt.show()
