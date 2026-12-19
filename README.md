# Listening for "Marvin": wake word detection with deep learning

Aditya Bagchi · Amith Chivukula · Mark Huynh · EE P 596, Autumn 2026

A lightweight wake word detector that decides whether a one-second audio clip contains the word **"marvin"**. It is trained on [Google Speech Commands v2](https://arxiv.org/abs/1804.03209), and a small 2D CNN on log-mel spectrograms is compared against a classical MFCC + RBF SVM baseline. The proposal and final presentation are in [`docs/`](docs/).

**Result:** on speakers never seen in training, the CNN misses 4.1% of "marvin"s (FRR) and falsely wakes on 3.4% of other clips (FAR), meeting both 5% targets with 23,475 parameters and under 1 ms per clip on a CPU.

| | |
|---|---|
| Task | Binary classification: "marvin" vs. everything else |
| Input | 1 s, 16 kHz audio → 40 × 101 log-mel spectrogram, shape `(B, 1, 40, 101)` |
| Baseline | 13 MFCCs + deltas pooled over time → RBF-kernel SVM with hard negative mining |
| Model | 3-block 2D CNN, positive-weighted BCE (about 1:48 imbalance), background-noise mixing |
| Targets | FRR ≤ 5% and FAR ≤ 5% on the test split |

## Repository structure

```
├── README.md
├── requirements.txt
├── pytest.ini
├── src/
│   ├── main.py           # Entry point: download, train, svm
│   ├── model.py          # Model definition (WakeWordCNN)
│   ├── utils.py          # Seeding, device, checkpoint save/load
│   ├── config.py         # All paths and hyperparameters
│   ├── dataset.py        # Download, clip index, dedup, padding, splits, noise mixing, Dataset
│   ├── features.py       # Log-mel, MFCC, SpecAugment
│   ├── train.py          # CNN training loop (with ablation switches)
│   ├── svm_baseline.py   # Runs the SVM baseline in svm/
│   └── metrics.py        # FRR/FAR, FRR@FAR, PR-AUC, F1, latency, results files
├── svm/                  # MFCC + RBF SVM baseline, its README, and its experiment log
├── data/                 # Dataset is downloaded here (not in git); see data/README.md
├── checkpoints/          # Model weights go here (not in git); see checkpoints/README.md
├── demo/
│   ├── demo.py           # Demo script
│   └── samples/          # 8 sample clips from the test split + labels.csv
├── results/              # CNN metrics and PR curves, demo predictions
├── notebooks/            # Data exploration (01_data_eda.ipynb)
├── tests/                # Unit tests (run on tiny generated data, no download needed)
└── docs/                 # Proposal, final presentation, data reference (data.md)
```

## Setup

Requires Python 3.10+ (tested on 3.11).

```bash
git clone https://github.com/mark-huynh/marvin-wake-word.git
cd marvin-wake-word
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate

# Optional, NVIDIA GPU: install the CUDA build of PyTorch first
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
pytest                                # 20 unit tests, no dataset needed
```

## How to run

Run commands from the repository root.

**Demo** (no dataset needed):

1. Download the trained CNN from [Google Drive](https://drive.google.com/file/d/1pMHcDEzxh_IlMjaR3di1ASwNi0EtDQV-/view?usp=sharing) (about 100 KB).
2. Save it as `checkpoints/wakeword_cnn_no_specaugment.pt`.
3. Run:

```bash
python demo/demo.py
```

The demo loads the checkpoint, scores the 8 clips in `demo/samples/`, prints a table, and writes `results/demo_predictions.csv`. To use another checkpoint, pass `--checkpoint PATH`.

**Reproduce the results:**

```bash
python src/main.py download                 # ~2.4 GB into data/; rerun to resume if interrupted
python src/main.py train --no-specaugment   # final CNN -> checkpoints/wakeword_cnn_no_specaugment.pt, results/cnn_no_specaugment/
python src/main.py svm                      # SVM baseline, ~10–15 min; prints test metrics, saves checkpoints/trained_svm_model.joblib
```

The first command that reads the data indexes every clip into `data/speech_commands_v0.02/manifest.csv`, which takes about 6 minutes. Later runs reuse the index. `train` also accepts `--no-background-noise` and `--no-pos-weight` for ablations, and `--epochs`, `--batch-size`, and `--lr`. Retrained numbers can differ slightly from ours because GPU training isn't bit-for-bit deterministic.

## Expected output

`python demo/demo.py` prints one row per sample clip and saves the same table to `results/demo_predictions.csv`:

```
Threshold: 0.237

file            word      P(marvin)  detected correct
01_marvin.wav   marvin        1.000  True     True
02_marvin.wav   marvin        1.000  True     True
03_marvin.wav   marvin        0.982  True     True
04_sheila.wav   sheila        0.000  False    True
05_house.wav    house         0.004  False    True
06_bird.wav     bird          0.040  False    True
07_yes.wav      yes           0.000  False    True
08_nine.wav     nine          0.013  False    True

8/8 correct
Saved results/demo_predictions.csv
```

## Pretrained model

[`wakeword_cnn_no_specaugment.pt` on Google Drive](https://drive.google.com/file/d/1pMHcDEzxh_IlMjaR3di1ASwNi0EtDQV-/view?usp=sharing): the final CNN (23,475 parameters), trained with `python src/main.py train --no-specaugment`. The checkpoint stores the weights and the decision threshold chosen on validation (0.237), and loads with `utils.load_model`.

## Results

Test split (official speaker-disjoint list). Thresholds were chosen on validation; the test set was scored once.

| Model | PR-AUC | F1 | FRR | FAR | FRR @ 5% FAR | Latency (CPU) | Size |
|---|---|---|---|---|---|---|---|
| MFCC + RBF SVM | 0.856 | 0.787 | 32.8% (64/195) | 0.06% (7/10,810) | not measured | not measured | 6,357 support vectors |
| **2D CNN** | **0.919** | 0.501 | **4.1%** (8/193) | **3.4%** (361/10,537) | **3.6%** | 0.68 ms/clip | 23,475 params |

- **The CNN meets both 5% targets** and has the higher PR-AUC, so it ranks "marvin" above other clips better at every threshold.
- **The two rows use different operating points.** The CNN's threshold allows up to 5% FAR on validation; the SVM's threshold maximizes F1, so it rarely false-triggers but misses a third of the "marvin"s. The CNN's lower F1 comes from that choice: at 3.4% FAR its false wake-ups outnumber the "marvin"s, which are only 2% of clips. PR-AUC is the threshold-independent comparison.
- **The SVM loads the data on its own,** with the official splits but without duplicate removal (195 vs. 193 test "marvin"s), so its numbers are close to, but not exactly, the same test set. Its numbers come from [`svm/README.md`](svm/README.md).
- CNN files: [`results/cnn_no_specaugment/`](results/cnn_no_specaugment/) (val and test metrics, PR curves). Latency is the mean single-clip inference time on a desktop AMD CPU, measured with `metrics.measure_latency`.

## Training setup and hyperparameters

CNN settings are in [`src/config.py`](src/config.py); `main.py train` flags override them.

| Setting | Value |
|---|---|
| Features | 40 log-mel bins, 25 ms window (`n_fft=400`), 10 ms hop → 40 × 101 |
| Splits | Official `validation_list.txt` / `testing_list.txt` (speaker-disjoint), exact duplicates removed |
| Architecture | BatchNorm on the input, then 3 × [Conv 3×3 → BatchNorm → ReLU → MaxPool 2] with 16/32/64 channels, global average pooling, dropout 0.25, linear → 1 logit |
| Class imbalance | `BCEWithLogitsLoss(pos_weight=47.9)`, the negative-to-positive ratio in train |
| Noise augmentation | Background noise mixed into 50% of train clips at 5–20 dB SNR |
| SpecAugment | Implemented (2 frequency masks ≤ 8 bins, 2 time masks ≤ 20 frames) but **off in the final model** (`--no-specaugment`) |
| Optimizer | Adam, learning rate 1e-3 |
| Batch size / epochs | 128 / 30, keeping the epoch with the best validation PR-AUC |
| Decision threshold | Lowest validation FRR with FAR ≤ 5% |
| Seed | 0 |
| SVM | MFCCs pooled over 8 time segments (624 values per clip), standardized; RBF SVM with C = 200, γ = 0.8 / 624, `class_weight="balanced"`; 5 random negatives per "marvin" plus 2 rounds of hard negative mining; threshold −0.20 (best validation F1). Tuning log: [`svm/EXPERIMENTS.md`](svm/EXPERIMENTS.md) |

## Data

See [`docs/data.md`](docs/data.md) for the full pipeline and [`notebooks/01_data_eda.ipynb`](notebooks/01_data_eda.ipynb) for the statistics behind it.

- **Official splits.** `validation_list.txt` and `testing_list.txt` keep speakers disjoint. A random split leaks speakers across sets.
- **Exact duplicates removed.** 3,527 clips fall into 1,540 groups of identical audio. One clip per group is kept and the other 1,987 are dropped.
- **Zero-padding.** 9.9% of clips are shorter than 1 s and are padded.
- **Tune on validation only.** Thresholds and hyperparameters are chosen on val. The test set is used only for final numbers.

## Acknowledgments

- **Dataset:** P. Warden, [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209), 2018, CC BY 4.0. The clips in `demo/samples/` come from its test split; `demo/samples/labels.csv` lists the original file for each.
- **SpecAugment:** D. Park et al., [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779), 2019.
- **Libraries:** PyTorch, torchaudio, scikit-learn, SciPy, NumPy, matplotlib, soundfile, joblib, Optuna.
