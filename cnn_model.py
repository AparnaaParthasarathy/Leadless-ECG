
import torch
import torch.nn as nn

from lead_config import LEAD_SUBSETS


class ECGCNN(nn.Module):

    def __init__(self, n_leads, dropout=0.3):

        super().__init__()

        if n_leads not in LEAD_SUBSETS:
            raise ValueError("Unsupported lead count")

        self.features = nn.Sequential(

            # Convolutional Block 1
            nn.Conv1d(
                in_channels=n_leads,
                out_channels=32,
                kernel_size=7,
                padding=3
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Convolutional Block 2
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Convolutional Block 3
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Global Average Pooling
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(64, 3)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def verify_model():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("VERIFYING CNN ARCHITECTURE")
    print("=" * 60)

    print(f"Device: {device}")

    for n_leads in [12, 6, 3, 2, 1]:

        model = ECGCNN(
            n_leads=n_leads,
            dropout=0.3
        ).to(device)

        model.eval()

        dummy_input = torch.randn(
            64, n_leads, 1000,
            device=device
        )

        with torch.no_grad():

            output = model(dummy_input)

        assert output.shape == (64, 3)

        assert torch.isfinite(output).all()

        print(f"\n{n_leads}-LEAD CNN")

        print(
            "Input shape:",
            tuple(dummy_input.shape)
        )

        print(
            "Output shape:",
            tuple(output.shape)
        )

        print(
            "Trainable parameters:",
            f"{count_parameters(model):,}"
        )

    print("\nALL CNN MODEL CHECKS PASSED!")


if __name__ == "__main__":

    verify_model()
