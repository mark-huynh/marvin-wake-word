"""Downloading, loading, cleaning, and splitting Speech Commands v2.

Each example is a float32 waveform of shape (CLIP_SAMPLES,) with label 1 for
TARGET_WORD and 0 otherwise. Per-clip metadata (split, length, audio hash,
duplicate flag) is computed once and cached in <dataset>/manifest.csv.
"""

import csv
import hashlib
import sys
import tarfile
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

import config

NOISE_DIR = "_background_noise_"
MANIFEST_NAME = "manifest.csv"
SPLITS = ("train", "val", "test")
# When identical audio appears more than once, keep the copy in the highest-priority split
# so the official eval sets stay intact and no duplicate of an eval clip remains in train.
_KEEP_PRIORITY = {"test": 0, "val": 1, "train": 2}
_CHUNK = 1 << 20


def _download(url: str, dest: Path) -> None:
    """Stream `url` to `dest`, appending to an existing partial file when the server supports it."""
    done = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # partial file already holds the whole archive
            return
        raise
    with resp:
        resumed = resp.status == 206
        if done and not resumed:
            done = 0
        total = done + int(resp.headers["Content-Length"])
        with open(dest, "ab" if resumed else "wb") as f:
            while chunk := resp.read(_CHUNK):
                f.write(chunk)
                done += len(chunk)
                sys.stdout.write(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
                sys.stdout.flush()
    print()
    if done != total:
        raise OSError(f"Download incomplete ({done} of {total} bytes). Rerun to resume.")


def download_dataset(url: str = config.DATASET_URL, root: Path = config.DATASET_DIR) -> None:
    """Download (~2.4 GB) and extract the dataset into `root`. Rerun to resume after an interruption."""
    root = Path(root)
    archive = root.parent / "speech_commands_v0.02.tar.gz"
    partial = archive.with_suffix(".part")
    # The archive is deleted only after extraction finishes, so a leftover archive means
    # a previous extraction was interrupted.
    if (root / "validation_list.txt").exists() and not archive.exists():
        print(f"Dataset already present at {root}")
        return

    root.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {url}")
        _download(url, partial)
        partial.rename(archive)

    print(f"Extracting to {root}")
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    archive.unlink()
    print("Done.")


def list_clips(root: Path = config.DATASET_DIR) -> list[tuple[Path, str]]:
    """Return (wav_path, word) for every clip, skipping _background_noise_."""
    root = Path(root)
    word_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name != NOISE_DIR)
    clips = [(wav, d.name) for d in word_dirs for wav in sorted(d.glob("*.wav"))]
    if not clips:
        raise FileNotFoundError(f"No clips under {root}. Run 'python src/main.py download' first.")
    return clips


def load_audio(path: Path) -> Tensor:
    """Read a 16 kHz mono WAV as a float32 tensor in [-1, 1]."""
    audio, sr = sf.read(path, dtype="float32")
    if sr != config.SAMPLE_RATE:
        raise ValueError(f"{path}: expected {config.SAMPLE_RATE} Hz, got {sr} Hz")
    return torch.from_numpy(audio)


def pad_or_trim(waveform: Tensor, length: int = config.CLIP_SAMPLES) -> Tensor:
    """Zero-pad at the end (about 9.9% of clips are short) or trim the last dim to `length`."""
    n = waveform.shape[-1]
    if n < length:
        return F.pad(waveform, (0, length - n))
    return waveform[..., :length]


def find_duplicates(rows: list[dict]) -> set[str]:
    """Return relative paths of clips whose audio exactly duplicates another clip.

    Each row needs "path", "split", and "md5" (hash of the decoded samples). One copy per
    group is kept, preferring test, then val, then train, so duplicates can't leak from
    train into evaluation.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["md5"]].append(row)
    drop = set()
    for group in groups.values():
        if len(group) > 1:
            keep = min(group, key=lambda r: (_KEEP_PRIORITY[r["split"]], r["path"]))
            drop.update(r["path"] for r in group if r is not keep)
    return drop


def _official_splits(root: Path) -> dict[str, str]:
    """Map "word/file.wav" to "val" or "test" using the dataset's speaker-disjoint lists."""
    split_of = {}
    for split, list_name in (("val", "validation_list.txt"), ("test", "testing_list.txt")):
        for line in (root / list_name).read_text().splitlines():
            if line.strip():
                split_of[line.strip()] = split
    return split_of


def build_manifest(root: Path = config.DATASET_DIR) -> list[dict]:
    """Index every clip: path, word, split, num_samples, md5 of audio, duplicate flag."""
    root = Path(root)
    split_of = _official_splits(root)
    rows = []
    for path, word in tqdm(list_clips(root), desc="Indexing clips", unit="clip"):
        rel = f"{word}/{path.name}"
        audio, _ = sf.read(path, dtype="int16")
        rows.append({
            "path": rel,
            "word": word,
            "split": split_of.get(rel, "train"),
            "num_samples": len(audio),
            "md5": hashlib.md5(audio.tobytes()).hexdigest(),
        })
    duplicates = find_duplicates(rows)
    for row in rows:
        row["duplicate"] = int(row["path"] in duplicates)
    return rows


def load_manifest(root: Path = config.DATASET_DIR) -> list[dict]:
    """Load the cached manifest, building it on first use (reads every clip once)."""
    manifest = Path(root) / MANIFEST_NAME
    if not manifest.exists():
        rows = build_manifest(root)
        with open(manifest, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["num_samples"] = int(row["num_samples"])
        row["duplicate"] = int(row["duplicate"])
    return rows


def load_split(split: str, root: Path = config.DATASET_DIR) -> list[tuple[Path, int]]:
    """Return (wav_path, label) for split in {"train", "val", "test"}, duplicates removed.

    Splits come from validation_list.txt and testing_list.txt, which keep speakers
    disjoint; every other clip is train.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    root = Path(root)
    return [
        (root / row["path"], int(row["word"] == config.TARGET_WORD))
        for row in load_manifest(root)
        if row["split"] == split and not row["duplicate"]
    ]


def load_background_noise(root: Path = config.DATASET_DIR) -> list[Tensor]:
    """Load the long recordings in _background_noise_ (white/pink noise, dishes, etc.)."""
    return [load_audio(p) for p in sorted((Path(root) / NOISE_DIR).glob("*.wav"))]


def mix_background_noise(
    waveform: Tensor, noises: list[Tensor], snr_db: tuple[float, float] = config.SNR_DB
) -> Tensor:
    """Add a random slice of a random noise recording at a signal-to-noise ratio drawn from snr_db."""
    noise = noises[int(torch.randint(len(noises), ()))]
    n = waveform.shape[-1]
    start = int(torch.randint(noise.shape[-1] - n + 1, ()))
    segment = noise[start : start + n]

    signal_power = waveform.pow(2).mean()
    noise_power = segment.pow(2).mean()
    if signal_power == 0 or noise_power == 0:
        return waveform
    snr = torch.empty(()).uniform_(*snr_db)
    scale = torch.sqrt(signal_power / (noise_power * 10 ** (snr / 10)))
    return waveform + scale * segment


class SpeechCommandsBinary(Dataset):
    """Marvin-vs-rest dataset returning (features, label).

    transform:  maps a padded (CLIP_SAMPLES,) waveform to model input, e.g. features.cnn_input.
                Use functools.partial rather than a lambda so DataLoader workers can pickle it.
    noise_prob: probability of mixing in background noise per clip. Use for train only.
    Labels are float32 scalars (0. or 1.), ready for BCEWithLogitsLoss.
    """

    def __init__(
        self,
        split: str,
        transform: Callable[[Tensor], Tensor] | None = None,
        noise_prob: float = 0.0,
        snr_db: tuple[float, float] = config.SNR_DB,
        root: Path = config.DATASET_DIR,
    ):
        self.items = load_split(split, root)
        self.transform = transform
        self.noise_prob = noise_prob
        self.snr_db = snr_db
        self.noises = load_background_noise(root) if noise_prob > 0 else []

    @property
    def labels(self) -> list[int]:
        """Labels for every item without loading audio, e.g. for computing pos_weight."""
        return [label for _, label in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        path, label = self.items[idx]
        waveform = pad_or_trim(load_audio(path))
        if self.noise_prob > 0 and torch.rand(()) < self.noise_prob:
            waveform = mix_background_noise(waveform, self.noises, self.snr_db)
        if self.transform is not None:
            waveform = self.transform(waveform)
        return waveform, torch.tensor(label, dtype=torch.float32)
