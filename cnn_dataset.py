
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from lead_config import LEAD_SUBSETS


DATA_DIR = Path("data/processed")

LEAD_COUNTS = [12, 6, 3, 2, 1]


class ECGDataset(Dataset):

    def __init__(
        self,
        split,
        n_leads,
        normalized=True,
        indices=None,
        mean=None,
        std=None
    ):

        if split not in ["train", "val", "test"]:
            raise ValueError("Invalid dataset split")

        if n_leads not in LEAD_SUBSETS:
            raise ValueError("Unsupported lead count")

        self.split = split
        self.n_leads = n_leads
        self.lead_indices = LEAD_SUBSETS[n_leads]

        suffix = "_norm" if normalized else ""

        self.X = np.load(
            DATA_DIR / f"X_{split}{suffix}.npy",
            mmap_mode="r"
        )

        self.y = np.load(
            DATA_DIR / f"y_{split}.npy"
        )

        if indices is None:
            self.indices = np.arange(len(self.y))
        else:
            self.indices = np.asarray(
                indices,
                dtype=np.int64
            )

        self.mean = mean
        self.std = std

        if (mean is None) != (std is None):
            raise ValueError(
                "Mean and std must be supplied together"
            )

        if normalized and mean is not None:
            raise ValueError(
                "Cannot normalize already normalized data"
            )

        assert len(self.X) == len(self.y)

        assert self.X.shape[1:] == (1000, 12)

        assert np.isin(
            self.y,
            [0, 1, 2]
        ).all()

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, idx):

        record_idx = self.indices[idx]

        # Select required ECG leads
        signal = self.X[record_idx][
            :, self.lead_indices
        ]

        signal = np.array(
            signal,
            dtype=np.float32,
            copy=True
        )

        # Optional fold-specific normalization
        if self.mean is not None:

            mean = np.asarray(
                self.mean
            ).reshape(-1)[self.lead_indices]

            std = np.asarray(
                self.std
            ).reshape(-1)[self.lead_indices]

            signal = (
                (signal - mean)
                / np.maximum(std, 1e-8)
            )

        # Convert (time, leads) to (leads, time)
        signal = np.ascontiguousarray(
            signal.T,
            dtype=np.float32
        )

        signal = torch.from_numpy(signal)

        label = torch.tensor(
            int(self.y[record_idx]),
            dtype=torch.long
        )

        return signal, label


def create_loader(
    split,
    n_leads,
    batch_size=64,
    shuffle=False,
    normalized=True,
    indices=None,
    mean=None,
    std=None
):

    dataset = ECGDataset(
        split=split,
        n_leads=n_leads,
        normalized=normalized,
        indices=indices,
        mean=mean,
        std=std
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        generator=torch.Generator().manual_seed(42)
    )

    return loader


def verify_datasets():

    print("=" * 60)
    print("VERIFYING CNN DATASETS")
    print("=" * 60)

    expected_counts = {
        "train": 11189,
        "val": 1402,
        "test": 1410
    }

    for split in ["train", "val", "test"]:

        print(f"\n{split.upper()} DATASET")

        for n_leads in LEAD_COUNTS:

            dataset = ECGDataset(
                split=split,
                n_leads=n_leads
            )

            signal, label = dataset[0]

            assert len(dataset) == expected_counts[split]

            assert signal.shape == (
                n_leads, 1000
            )

            assert torch.isfinite(signal).all()

            assert signal.dtype == torch.float32

            assert label.dtype == torch.long

            print(
                f"{n_leads:2d} leads | "
                f"Records: {len(dataset):5d} | "
                f"Signal shape: {tuple(signal.shape)}"
            )

    print("\nVERIFYING BATCH LOADING")

    loader = create_loader(
        split="train",
        n_leads=12,
        batch_size=64,
        shuffle=True
    )

    signals, labels = next(iter(loader))

    print("Batch signal shape:", signals.shape)
    print("Batch label shape:", labels.shape)

    assert signals.shape == (64, 12, 1000)
    assert labels.shape == (64,)
    assert torch.isfinite(signals).all()

    print("\nALL CNN DATASET CHECKS PASSED!")


if __name__ == "__main__":

    verify_datasets()
