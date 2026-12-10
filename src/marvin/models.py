"""Model architectures."""

from torch import Tensor, nn

from marvin import config


class WakeWordCNN(nn.Module):
    """2D CNN: (B, 1, N_MELS, N_FRAMES) -> (B, 1) logits for "marvin".

    Return logits, not probabilities; training uses BCEWithLogitsLoss(pos_weight=...).
    """

    def __init__(self, n_mels: int = config.N_MELS, n_frames: int = config.N_FRAMES):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
