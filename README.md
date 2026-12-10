# Listening for "Marvin": wake word detection with deep learning

Aditya Bagchi · Amith Chivukula · Mark Huynh

The goal is a lightweight wake word detector that decides whether a one-second clip contains the word **"marvin"**. It is trained on [Google Speech Commands v2](https://arxiv.org/abs/1804.03209) (CC BY 4.0). The proposal deck is in [`docs/proposal_deck.pptx`](docs/proposal_deck.pptx).

| | |
|---|---|
| Task | Binary classification: "marvin" vs. everything else. Stretch goal: multi-class over candidate wake words |
| Input | 1 s, 16 kHz audio → 40 × 101 log-mel spectrogram, shape `(B, 1, 40, 101)` |
| Baseline | MFCC features + SVM |
| Model | 2D CNN, positive-weighted BCE (about 1:49 imbalance), SpecAugment |
| Targets | FRR ≤ 5%, FAR ≤ 5%. Also report FRR at fixed FAR, PR-AUC, F1, latency, and model size |

## Setup

```bash
git clone https://github.com/mark-huynh/marvin-wake-word.git
cd marvin-wake-word
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
# NVIDIA GPU: first install the CUDA build from https://pytorch.org/get-started/locally/
#   e.g. pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
python scripts/download_data.py      # ~2.4 GB, extracts to data/speech_commands_v0.02/ (resumes if interrupted)
pytest                               # unit tests, no dataset needed
```

The first call to `load_split` or `SpeechCommandsBinary` indexes every clip into `data/speech_commands_v0.02/manifest.csv` (about 6 minutes). Later runs read the cached index. `data/` and `checkpoints/` are gitignored. Never commit audio or model weights.

## Using the data pipeline

```python
from functools import partial
from torch.utils.data import DataLoader
from marvin.data import SpeechCommandsBinary
from marvin.features import cnn_input

train = SpeechCommandsBinary("train", transform=partial(cnn_input, augment=True), noise_prob=0.5)
val = SpeechCommandsBinary("val", transform=cnn_input)
x, y = train[0]          # x: (1, 40, 101) log-mel, y: float32 0./1. label
pos_weight = (len(train.labels) - sum(train.labels)) / sum(train.labels)   # ~47.9
loader = DataLoader(train, batch_size=128, shuffle=True, num_workers=4)
```

For the SVM, use `transform=features.mfcc` to get `(13, 101)` MFCCs, or call `data.load_split(split)` for `(path, label)` pairs.

**Full reference:** [`docs/data.md`](docs/data.md) covers where the data lives, each processing step, the API, SVM and CNN recipes, and modeling caveats. [`notebooks/01_data_eda.ipynb`](notebooks/01_data_eda.ipynb) has the statistics and plots behind them.

## Layout

```
src/marvin/
  config.py         shared constants (sample rate, spectrogram shape, targets)
  data.py           clip index, dedup, padding, official splits, noise mixing, Dataset
  features.py       log-mel, MFCC, SpecAugment, CNN input
  metrics.py        FRR/FAR, FRR@FAR, PR-AUC, F1, latency
  svm_baseline.py   MFCC + SVM baseline
  models.py         WakeWordCNN
  train.py          CNN training loop
scripts/            one-off utilities (dataset download)
notebooks/          EDA and result plots
tests/              pytest unit tests (run on a tiny generated dataset)
docs/               proposal, data reference (data.md), report material
```

## Data rules

- **Use the official splits.** `validation_list.txt` and `testing_list.txt` keep speakers disjoint. A random split leaks speakers across sets.
- **Remove exact duplicates.** 3,527 clips fall into 1,540 groups of identical audio. `data.py` keeps one clip per group and drops the other 1,987.
- **Zero-pad** clips shorter than 1 s (about 9.9%).
- **Tune on validation only.** Choose thresholds and hyperparameters there. Use the test set only for final numbers.

## Workflow

1. Branch off `main`, using a name like `data/dedup` or `model/cnn-v1`.
2. Open a PR and have one teammate review it before merging.
3. Keep shared interfaces stable: function signatures in `config.py`, `data.py`, `features.py`, and `metrics.py`. Discuss any change in the group chat first.
