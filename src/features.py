"""Feature extraction shared by the SVM baseline and the CNN."""

import torchaudio.transforms as T
from torch import Tensor

import config

_LOG_EPS = 1e-6
_MEL_KWARGS = {"n_fft": config.N_FFT, "hop_length": config.HOP_LENGTH, "n_mels": config.N_MELS}
_mel = T.MelSpectrogram(sample_rate=config.SAMPLE_RATE, **_MEL_KWARGS)
_mfcc = T.MFCC(sample_rate=config.SAMPLE_RATE, n_mfcc=config.N_MFCC, melkwargs=_MEL_KWARGS)


def log_mel(waveform: Tensor) -> Tensor:
    """(..., CLIP_SAMPLES) -> (..., N_MELS, N_FRAMES) log-mel spectrogram (40 x 101)."""
    return (_mel.to(waveform.device)(waveform) + _LOG_EPS).log()


def mfcc(waveform: Tensor) -> Tensor:
    """(..., CLIP_SAMPLES) -> (..., N_MFCC, N_FRAMES) MFCCs for the SVM baseline."""
    return _mfcc.to(waveform.device)(waveform)


def spec_augment(
    spec: Tensor,
    freq_mask: int = config.FREQ_MASK,
    time_mask: int = config.TIME_MASK,
    num_masks: int = config.NUM_MASKS,
) -> Tensor:
    """Mask `num_masks` random frequency bands and time spans. Apply during training only.

    Masked cells are set to the spectrogram's mean rather than 0, since 0 is not silence on a log scale.
    """
    fill = spec.mean()
    for _ in range(num_masks):
        spec = T.FrequencyMasking(freq_mask)(spec, mask_value=fill)
        spec = T.TimeMasking(time_mask)(spec, mask_value=fill)
    return spec


def cnn_input(waveform: Tensor, augment: bool = False) -> Tensor:
    """(..., CLIP_SAMPLES) waveform -> (..., 1, N_MELS, N_FRAMES) CNN input, with SpecAugment if augment."""
    spec = log_mel(waveform)
    if augment:
        spec = spec_augment(spec)
    return spec.unsqueeze(-3)
