"""Classical baseline: MFCC features + SVM.

Run with: python src/main.py svm

An RBF-kernel SVM scales roughly quadratically with training size, so ~83k clips is slow.
Summarize each clip's MFCCs (e.g. mean/std per coefficient) and/or subsample negatives,
or start with LinearSVC. Building MFCC features for train takes about 10 minutes, so
cache them with np.save under data/.
"""

import config


def build_features(split: str):
    """Return (X, y) MFCC feature matrix and labels for a split."""
    raise NotImplementedError


def run() -> None:
    """Fit on train, tune C/gamma and the threshold on val, then call
    metrics.write_results("svm", split, ...) for val and test."""
    raise NotImplementedError
