# MFCC + RBF SVM baseline

A self-contained classical baseline for the "marvin" detector: MFCC features, pooled over 8 time segments (624 numbers per clip), go into an RBF-kernel SVM trained with hard negative mining. The setup and every experiment, including a 30-trial Optuna search, are written up in [`EXPERIMENTS.md`](EXPERIMENTS.md).

| File | What it is |
|---|---|
| `marvin_svm.py` | The model: feature extraction, training, evaluation, and `--predict` for a single clip |
| `svm_experiments.py` | The experiment harness behind `EXPERIMENTS.md` (the Optuna search, E5) |
| `EXPERIMENTS.md` | What was tried, the results, and why the final settings were chosen |

## Run

The trained model is in `checkpoints/trained_svm_model.joblib`; `--predict` uses it directly.

From the repository root, after `python src/main.py download`:

```bash
pip install -r svm/requirements.txt
python svm/marvin_svm.py --data data/speech_commands_v0.02    # train + evaluate, ~7.5 min; saves checkpoints/trained_svm_model.joblib
python svm/marvin_svm.py --predict demo/samples/01_marvin.wav # classify one clip
python svm/svm_experiments.py optuna --trials 30              # rerun the Optuna search (caches to data/cache/)
```

The commands in `EXPERIMENTS.md` omit the `svm/` prefix because they were run from this folder's original location.

## Settings and results

C = 200, γ = 0.8 / 624, `class_weight="balanced"`, 5 negatives per "marvin", 2 rounds of hard negative mining, decision threshold −0.20 (chosen on validation).

Test split (official speaker-disjoint lists): PR-AUC 0.856. At the chosen threshold, recall is 0.672 (131/195), precision 0.949 and F1 0.787, with 7 false triggers out of 10,810 non-marvin clips.

This version uses its own data loading (the official split lists, without the duplicate removal in `src/dataset.py`), so its numbers are not yet directly comparable with the CNN's.
