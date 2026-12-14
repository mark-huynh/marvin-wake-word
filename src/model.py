"""Model definition."""

from torch import Tensor, nn

import config


class WakeWordCNN(nn.Module):
    """2D CNN: (B, 1, N_MELS, N_FRAMES) -> (B, 1) logits for "marvin".

    Return logits, not probabilities; training uses BCEWithLogitsLoss(pos_weight=...).
    Normalize the input inside the model (e.g. a BatchNorm2d(1) first layer): log-mel
    values have mean about -6.7 and std about 4.8.

    Constructor arguments must be plain values (ints, floats, strings) so they can be
    stored in the checkpoint and passed back by utils.load_model.
    """

    def __init__(self, n_mels: int = config.N_MELS, n_frames: int = config.N_FRAMES):
        super().__init__()
        self.n_mels = n_mels
        self.n_frames = n_frames
        self.input_norm = nn.BatchNorm2d(1)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1:] != (1, self.n_mels, self.n_frames):
            raise ValueError(
                f"expected input shape (batch, 1, {self.n_mels}, {self.n_frames}), "
                f"got {tuple(x.shape)}"
            )
        x = self.input_norm(x)
        return self.classifier(self.features(x))
