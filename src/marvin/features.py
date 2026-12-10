"""Feature extraction shared by the SVM baseline and the CNN."""

from torch import Tensor

from marvin import config


def log_mel(waveform: Tensor) -> Tensor:
    """(..., CLIP_SAMPLES) -> (..., N_MELS, N_FRAMES) log-mel spectrogram (40 x 101)."""
    raise NotImplementedError


def mfcc(waveform: Tensor) -> Tensor:
    """(..., CLIP_SAMPLES) -> (..., N_MFCC, N_FRAMES) MFCCs for the SVM baseline."""
    raise NotImplementedError


def spec_augment(spec: Tensor, freq_mask: int = 8, time_mask: int = 20) -> Tensor:
    """Randomly mask frequency and time bands. Apply during training only."""
    raise NotImplementedError
