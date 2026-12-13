"""Evaluation shared by every model, so the SVM and CNN results are directly comparable.

`y_true` is a 1-D array of 0/1 labels; `scores` is a 1-D array of P("marvin").
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

import config


def frr_far(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    """Return (false rejection rate, false acceptance rate) at a decision threshold.

    FRR = missed "marvin"s / all "marvin"s. FAR = false triggers / all non-"marvin" clips.
    """
    raise NotImplementedError


def frr_at_far(
    y_true: np.ndarray, scores: np.ndarray, target_far: float = config.TARGET_FAR
) -> tuple[float, float]:
    """Return (lowest FRR with FAR <= target_far, threshold that achieves it).

    Choose the threshold on the validation set, then report test FRR/FAR at that threshold.
    """
    raise NotImplementedError


def summarize(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Return PR-AUC, F1, precision, recall, FRR, FAR, and the confusion matrix."""
    raise NotImplementedError


def measure_latency(predict: Callable, example, n_runs: int = 100) -> dict:
    """Return mean and p95 single-clip inference time in ms for `predict(example)`."""
    raise NotImplementedError


def write_results(
    model_name: str, split: str, y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> Path:
    """Save summarize() output and plots for one model and split; return the output folder.

    Writes results/<model_name>/<split>_metrics.json and a precision-recall curve PNG.
    The README results table and the presentation slides are built from these files,
    so the SVM ("svm") and CNN ("cnn") must both use this function.
    """
    raise NotImplementedError
