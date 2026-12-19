"""Classical baseline: MFCC features + RBF-kernel SVM.

Run with: python src/main.py svm
(equivalent to: python svm/marvin_svm.py --data data/speech_commands_v0.02)

The implementation lives in svm/marvin_svm.py. See svm/README.md for the settings and
results, and svm/EXPERIMENTS.md for the tuning log. Training and evaluation take about
10–15 minutes; the script prints test metrics and saves checkpoints/trained_svm_model.joblib.
"""

import sys

import config


def run() -> None:
    """Train the SVM on the official train split, pick the threshold on val, report test."""
    sys.path.insert(0, str(config.ROOT / "svm"))
    import marvin_svm

    marvin_svm.train(config.DATASET_DIR)
