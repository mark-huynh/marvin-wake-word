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
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
