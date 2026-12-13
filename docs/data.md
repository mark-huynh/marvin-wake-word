# Data and features

This is a reference for the data pipeline in `src/dataset.py` and `src/features.py`. For the numbers behind each statement, see [`notebooks/01_data_eda.ipynb`](../notebooks/01_data_eda.ipynb).

## Where the data lives

The dataset isn't in git. Each person downloads it once:

```bash
python src/main.py download
```

This fetches [Speech Commands v2](https://arxiv.org/abs/1804.03209), a 2.4 GB archive licensed CC BY 4.0, from Google's storage. It extracts to `data/speech_commands_v0.02/`, which is gitignored. If the download or extraction is interrupted, rerun the script to resume.

The data stays out of git because GitHub warns about repos over about 1 GB, git history keeps it permanently, and Git LFS bandwidth (10 GiB/month on free plans) runs out after about 4 clones.

**The files on disk are the raw dataset.** Nothing is cleaned in place. Deduplication, padding, and feature extraction all happen when clips are loaded through `dataset.py`. Code that reads `data/` directly skips all of it.

### The manifest

The first call to `load_split` or `SpeechCommandsBinary` reads every clip once (about 6 minutes) and caches the results in `data/speech_commands_v0.02/manifest.csv`:

| column | meaning |
|---|---|
| `path` | `word/file.wav`, relative to the dataset folder |
| `word` | label, taken from the folder name |
| `split` | `train`, `val`, or `test` |
| `num_samples` | length before padding (16,000 = 1 s) |
| `md5` | hash of the decoded audio samples, used to find duplicates |
| `duplicate` | `1` if the clip is dropped as a duplicate |

The manifest comes out the same on every machine. Delete it to force a rebuild.

## Pipeline

```mermaid
flowchart LR
    A[WAV file] --> B[pad_or_trim<br/>to 16,000 samples]
    B --> C{train?}
    C -- yes --> D[mix_background_noise<br/>p = noise_prob]
    C -- no --> E
    D --> E[log_mel<br/>40 x 101]
    E --> F{augment?}
    F -- yes --> G[spec_augment]
    F -- no --> H
    G --> H["(1, 40, 101)<br/>CNN input"]
```

### Splits

The splits come from the dataset's `validation_list.txt` and `testing_list.txt`. Every other clip is train. These lists keep speakers disjoint (the notebook confirms 0 shared speakers), so a random split would leak speakers between train and test. Counts after deduplication:

| split | clips | marvin | negatives per marvin | duplicates dropped |
|---|---:|---:|---:|---:|
| train | 83,150 | 1,699 | 47.9 | 1,693 |
| val | 9,962 | 195 | 50.1 | 19 |
| test | 10,730 | 193 | 54.6 | 275 |

### Duplicates

3,527 clips fall into 1,540 groups of byte-identical audio. The pipeline keeps one clip per group and drops 1,987, 13 of which are "marvin". When the copies are in different splits, the kept copy is chosen in the order test, then val, then train. In practice every group comes from one speaker, one word, and one split, so duplicates never leaked across splits. Dropping them stops repeated recordings from being over-weighted.

### Padding

9.9% of clips are shorter than 1 s; the shortest is 0.21 s. `pad_or_trim` zero-pads them at the end. No clip is longer than 1 s.

### Features

| function | output | details |
|---|---|---|
| `log_mel(wav)` | `(40, 101)` | 25 ms window (`n_fft=400`), 10 ms hop (`hop_length=160`), 40 mel bins, centered frames, `log(power + 1e-6)`. Values range from -13.8 (silence/padding) to about 10, with mean -6.7 and std 4.8 |
| `mfcc(wav)` | `(13, 101)` | torchaudio MFCC with the same framing |
| `spec_augment(spec)` | same shape | 2 frequency masks (up to 8 bins each) and 2 time masks (up to 20 frames each), filled with the spectrogram's mean |
| `cnn_input(wav, augment=False)` | `(1, 40, 101)` | `log_mel`, then `spec_augment` if `augment`, plus a channel dimension |

All feature functions accept batched input `(..., 16000)`. Shape constants and augmentation settings live in `src/config.py`.

### Background noise

`_background_noise_/` holds 6 long recordings: 4 real ones (doing dishes, a cat meowing, an exercise bike, a running tap) and 2 synthetic ones (white and pink noise). `mix_background_noise` adds a random 1 s slice of a random recording at a signal-to-noise ratio between 5 and 20 dB. In `SpeechCommandsBinary`, `noise_prob` controls how often noise is added.

## API

| | |
|---|---|
| `dataset.load_split(split)` | `[(path, label), ...]` for `"train"`, `"val"`, or `"test"`, with duplicates removed. `label` is 1 for "marvin" |
| `dataset.SpeechCommandsBinary(split, transform=None, noise_prob=0.0, snr_db=(5, 20))` | PyTorch `Dataset` that returns `(transform(padded_wav), label)`, where `label` is a float32 `0.` or `1.` |
| `dataset.labels` | All labels as a list of ints, without loading audio |
| `dataset.load_audio(path)` | float32 waveform in [-1, 1] |
| `dataset.pad_or_trim(wav)` | waveform of exactly 16,000 samples |
| `dataset.load_manifest()` | manifest rows as dicts (see above) |

## Recipes

The modules live in `src/`. Run code from `src/`, or put it on the import path first (`sys.path.insert(0, "src")`), as `pytest` and `demo/demo.py` do.

**CNN training data:**

```python
from functools import partial
from torch.utils.data import DataLoader
from dataset import SpeechCommandsBinary
from features import cnn_input

train = SpeechCommandsBinary("train", transform=partial(cnn_input, augment=True), noise_prob=0.5)
val = SpeechCommandsBinary("val", transform=cnn_input)
pos_weight = (len(train.labels) - sum(train.labels)) / sum(train.labels)   # 47.9
loader = DataLoader(train, batch_size=128, shuffle=True, num_workers=4)
```

With 4 workers, one epoch takes about 30 s of data loading. On Windows, put DataLoader code that uses `num_workers > 0` under `if __name__ == "__main__":`, and pass transforms with `functools.partial` instead of a lambda.

**SVM features**, one fixed-length vector per clip:

```python
import numpy as np
from dataset import SpeechCommandsBinary
from features import mfcc

ds = SpeechCommandsBinary("train", transform=mfcc)
X = np.stack([np.concatenate([m.mean(1), m.std(1)]) for m, _ in ds])   # (N, 26)
y = np.array(ds.labels)
```

Building `X` for all of train takes about 10 minutes, so cache it with `np.save` (`.npy` files are gitignored). An RBF SVM on all 83k clips is slow, so try `LinearSVC` first or subsample the negatives.

## Caveats for modeling

- **Class imbalance:** about 48 negatives per positive in train. Use `BCEWithLogitsLoss(pos_weight=...)` or weighted sampling.
- **Normalize the input.** Log-mel values have mean -6.7 and std 4.8. Use `BatchNorm2d(1)` as the first layer, or standardize with those numbers.
- **Augment train only.** Leave `noise_prob=0` and `augment=False` for val and test.
- **Small eval sets:** about 195 "marvin" clips each, so one miss changes FRR by about 0.5 points, and the 5% FRR target allows about 10 misses. Choose thresholds on val and report test once.
- **Padding shortcut:** zero-padding produces a flat block at -13.8, quieter than recorded silence. "marvin" clips are short slightly more often (12.9% vs 10.0%), so a model could learn padding as a weak cue. Noise mixing hides the padded region during training.
- **Label noise:** one person checked each label, so a few clips are probably mislabeled.
