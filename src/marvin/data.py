"""Loading, cleaning, and splitting Speech Commands v2.

Contract for downstream code: each example is a float32 waveform of shape
(CLIP_SAMPLES,) and a label that is 1 for TARGET_WORD and 0 otherwise.
"""

from pathlib import Path

from torch.utils.data import Dataset

from marvin import config


def list_clips(root: Path = config.DATASET_DIR) -> list[tuple[Path, str]]:
    """Return (wav_path, word) for every clip, skipping _background_noise_."""
    raise NotImplementedError


def find_duplicates(clips: list[tuple[Path, str]]) -> set[Path]:
    """Return paths of exact-duplicate clips to drop (~3,527 expected).

    Check duplicates across splits as well, or identical audio can leak from train into test.
    """
    raise NotImplementedError


def load_split(split: str, root: Path = config.DATASET_DIR) -> list[tuple[Path, int]]:
    """Return (wav_path, label) for split in {"train", "val", "test"}.

    Use the dataset's validation_list.txt and testing_list.txt, which are speaker-disjoint;
    every other clip is train. Don't random-split, or the same speaker ends up in train and test.
    """
    raise NotImplementedError


def pad_or_trim(waveform):
    """Zero-pad (about 9.9% of clips are short) or trim a 1-D waveform to CLIP_SAMPLES."""
    raise NotImplementedError


class SpeechCommandsBinary(Dataset):
    """Marvin-vs-rest dataset returning (features, label).

    `transform` maps a padded waveform to model input, e.g. features.log_mel.
    """

    def __init__(self, split: str, transform=None, root: Path = config.DATASET_DIR):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError
