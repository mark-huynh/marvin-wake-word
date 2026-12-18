# Listening for "Marvin": wake word detection with deep learning

Aditya Bagchi ? Amith Chivukula ? Mark Huynh ? EE P 596, Autumn 2026

A lightweight wake word detector that decides whether a one-second audio clip contains the word **"marvin"**. It is trained on [Google Speech Commands v2](https://arxiv.org/abs/1804.03209), and a 2D CNN on log-mel spectrograms is compared against a classical MFCC + SVM baseline. The proposal deck is in [`docs/proposal_deck.pptx`](docs/proposal_deck.pptx).

| | |
|---|---|
| Task | Binary classification: "marvin" vs. everything else |
| Input | 1 s, 16 kHz audio ? 40 ? 101 log-mel spectrogram, shape `(B, 1, 40, 101)` |
| Baseline | MFCC features + SVM |
| Model | 2D CNN, positive-weighted BCE (about 1:48 imbalance), background-noise mixing, SpecAugment |
| Targets | FRR ? 5% and FAR ? 5%. Also reported: FRR at fixed FAR, PR-AUC, F1, latency, model size |

## Repository structure

```
??? README.md
??? requirements.txt
??? pytest.ini
??? src/
?   ??? main.py           # Entry point: download, train, svm
?   ??? model.py          # Model definition (WakeWordCNN)
?   ??? utils.py          # Seeding, device, checkpoint save/load/download
?   ??? config.py         # All paths and hyperparameters
?   ??? dataset.py        # Download, clip index, dedup, padding, splits, noise mixing, Dataset
?   ??? features.py       # Log-mel, MFCC, SpecAugment
?   ??? train.py          # CNN training loop
?   ??? svm_baseline.py   # MFCC + SVM baseline
?   ??? metrics.py        # FRR/FAR, FRR@FAR, PR-AUC, F1, latency, results files
??? data/                 # Dataset is downloaded here (not in git); see data/README.md
??? checkpoints/          # Saved model weights (not in git); see checkpoints/README.md
??? demo/
?   ??? demo.py           # Demo script
?   ??? samples/          # 8 sample clips from the test split + labels.csv
??? results/              # Generated metrics, plots, and demo predictions
??? notebooks/            # Data exploration (01_data_eda.ipynb)
??? tests/                # Unit tests (run on a tiny generated dataset)
??? docs/                 # Proposal, data reference (data.md), presentation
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
pytest                                # unit tests, no dataset needed
```

## How to run

Run commands from the repository root.

**Demo:** first download the final CNN checkpoint from [Google Drive](https://drive.google.com/file/d/1pMHcDEzxh_IlMjaR3di1ASwNi0EtDQV-/view?usp=sharing) and place it at `checkpoints/wakeword_cnn_no_specaugment.pt`. The `checkpoints/` directory is gitignored, so the model stays out of the repository. Then run:

```bash
python demo/demo.py
```

The demo loads that checkpoint, scores the 8 clips in `demo/samples/`, and writes `results/demo_predictions.csv`. To use another compatible checkpoint, pass `--checkpoint PATH`.

**Reproduce the results:**

```bash
python src/main.py download   # ~2.4 GB into data/; rerun to resume if interrupted
python src/main.py svm        # MFCC + SVM baseline -> results/svm/
python src/main.py train      # CNN -> checkpoints/wakeword_cnn.pt and results/cnn/
```

The first command that reads the data indexes every clip into `data/speech_commands_v0.02/manifest.csv`, which takes about 6 minutes. Later runs reuse the index.

## Expected output

`python demo/demo.py` prints one row per sample clip and saves the same table to `results/demo_predictions.csv`:

```
TODO: paste the real demo output after training. Format:
Threshold: <chosen on val>

file            word     P(marvin)  detected correct
01_marvin.wav   marvin       ...    True     True
...
04_sheila.wav   sheila       ...    False    True
...
N/8 correct
```

## Pretrained model

The final no-SpecAugment CNN checkpoint is hosted on [Google Drive](https://drive.google.com/file/d/1pMHcDEzxh_IlMjaR3di1ASwNi0EtDQV-/view?usp=sharing). Download it to `checkpoints/wakeword_cnn_no_specaugment.pt` before running the demo.

## Results

Test-split results, with the threshold chosen on val. Full numbers are in `results/`.

| Model | PR-AUC | F1 | FRR | FAR | FRR @ 5% FAR | Latency (ms/clip) | Size |
|---|---|---|---|---|---|---|---|
| MFCC + SVM | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 2D CNN | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## Training setup and hyperparameters

Every setting is in [`src/config.py`](src/config.py). `main.py train` flags override the training values.

| Setting | Value |
|---|---|
| Features | 40 log-mel bins, 25 ms window (`n_fft=400`), 10 ms hop ? 40 ? 101 |
| Splits | Official `validation_list.txt` / `testing_list.txt` (speaker-disjoint), exact duplicates removed |
| Class imbalance | `BCEWithLogitsLoss(pos_weight=47.9)`, the negative-to-positive ratio in train |
| Noise augmentation | Background noise mixed into 50% of train clips at 5?20 dB SNR |
| SpecAugment | 2 frequency masks (? 8 bins) and 2 time masks (? 20 frames), train only |
| Optimizer | TODO (Adam?), learning rate 1e-3 |
| Batch size / epochs | 128 / 30, keeping the epoch with the best val PR-AUC |
| Decision threshold | Lowest FRR with FAR ? 5% on val |
| Seed | 0 |
| SVM | TODO: kernel, C, gamma, feature summary |

## Data

See [`docs/data.md`](docs/data.md) for the full pipeline and [`notebooks/01_data_eda.ipynb`](notebooks/01_data_eda.ipynb) for the statistics behind it.

- **Official splits.** `validation_list.txt` and `testing_list.txt` keep speakers disjoint. A random split leaks speakers across sets.
- **Exact duplicates removed.** 3,527 clips fall into 1,540 groups of identical audio. One clip per group is kept and the other 1,987 are dropped.
- **Zero-padding.** 9.9% of clips are shorter than 1 s and are padded.
- **Tune on validation only.** Thresholds and hyperparameters are chosen on val. The test set is used only for final numbers.

## Contributing

1. Branch off `main`, using a name like `model/cnn-v1`.
2. Open a PR and have one teammate review it before merging.
3. Keep shared interfaces stable: function signatures in `config.py`, `dataset.py`, `features.py`, `metrics.py`, and `utils.py`. Discuss any change in the group chat first.

## Acknowledgments

- **Dataset:** P. Warden, [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209), 2018, CC BY 4.0. The clips in `demo/samples/` come from its test split; `demo/samples/labels.csv` lists the original file for each.
- **SpecAugment:** D. Park et al., [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779), 2019.
- **Libraries:** PyTorch, torchaudio, scikit-learn, NumPy, matplotlib, soundfile.
