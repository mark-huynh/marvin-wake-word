"""Classical baseline: MFCC features + SVM.

Usage: python -m marvin.svm_baseline

An RBF-kernel SVM scales roughly quadratically with training size, so ~100k clips is slow.
Summarize each clip's MFCCs (e.g. mean/std per coefficient) and/or subsample negatives,
or start with LinearSVC.
"""

from marvin import config


def build_features(split: str):
    """Return (X, y) MFCC feature matrix and labels for a split."""
    raise NotImplementedError


def main() -> None:
    """Fit on train, tune C/gamma and the threshold on val, then report metrics.summarize on test."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
