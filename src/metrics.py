"""Evaluation shared by every model, so the SVM and CNN results are directly comparable.

`y_true` is a 1-D array of 0/1 labels; `scores` is a 1-D array of P("marvin").
"""

from collections.abc import Callable
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score

import config


def _validate_inputs(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y_true.size == 0:
        raise ValueError("y_true and scores must not be empty")
    if y_true.shape != scores.shape:
        raise ValueError("y_true and scores must have the same number of elements")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be finite probabilities between 0 and 1")
    y_true = y_true.astype(np.int8, copy=False)
    if not np.any(y_true == 1) or not np.any(y_true == 0):
        raise ValueError("y_true must contain both positive and negative examples")
    return y_true, scores


def frr_far(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    """Return (false rejection rate, false acceptance rate) at a decision threshold.

    FRR = missed "marvin"s / all "marvin"s. FAR = false triggers / all non-"marvin" clips.
    """
    y_true, scores = _validate_inputs(y_true, scores)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    predicted_positive = scores >= threshold
    positives = y_true == 1
    negatives = ~positives
    frr = np.count_nonzero(~predicted_positive & positives) / np.count_nonzero(positives)
    far = np.count_nonzero(predicted_positive & negatives) / np.count_nonzero(negatives)
    return float(frr), float(far)


def frr_at_far(
    y_true: np.ndarray, scores: np.ndarray, target_far: float = config.TARGET_FAR
) -> tuple[float, float]:
    """Return (lowest FRR with FAR <= target_far, threshold that achieves it).

    Choose the threshold on the validation set, then report test FRR/FAR at that threshold.
    """
    y_true, scores = _validate_inputs(y_true, scores)
    if not np.isfinite(target_far) or not 0 <= target_far <= 1:
        raise ValueError("target_far must be between 0 and 1")

    positives = y_true == 1
    negatives = ~positives
    positive_scores = np.sort(scores[positives])
    negative_scores = np.sort(scores[negatives])
    candidates = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))

    # Evaluate each distinct score once; all equal scores cross the threshold together.
    false_rejections = np.searchsorted(positive_scores, candidates, side="left")
    false_acceptances = len(negative_scores) - np.searchsorted(
        negative_scores, candidates, side="left"
    )
    frrs = false_rejections / len(positive_scores)
    fars = false_acceptances / len(negative_scores)
    eligible = np.flatnonzero(fars <= target_far)
    best = min(eligible, key=lambda i: (frrs[i], fars[i], -candidates[i]))
    return float(frrs[best]), float(candidates[best])


def summarize(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Return PR-AUC, F1, precision, recall, FRR, FAR, and the confusion matrix."""
    y_true, scores = _validate_inputs(y_true, scores)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    frr, far = frr_far(y_true, scores, threshold)
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "frr": frr,
        "far": far,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def measure_latency(predict: Callable, example, n_runs: int = 100) -> dict:
    """Return mean and p95 single-clip inference time in ms for `predict(example)`."""
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1")

    def synchronize(value) -> None:
        device = getattr(value, "device", None)
        if device is not None and getattr(device, "type", None) == "cuda":
            import torch

            torch.cuda.synchronize(device)

    durations = np.empty(n_runs, dtype=np.float64)
    for run in range(n_runs):
        synchronize(example)
        start = perf_counter()
        output = predict(example)
        synchronize(output)
        durations[run] = (perf_counter() - start) * 1000
    return {"mean_ms": float(durations.mean()), "p95_ms": float(np.percentile(durations, 95))}


def write_results(
    model_name: str, split: str, y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> Path:
    """Save summarize() output and plots for one model and split; return the output folder.

    Writes results/<model_name>/<split>_metrics.json and a precision-recall curve PNG.
    The README results table and the presentation slides are built from these files,
    so the SVM ("svm") and CNN ("cnn") must both use this function.
    """
    y_true, scores = _validate_inputs(y_true, scores)
    summary = summarize(y_true, scores, threshold)
    output_dir = config.RESULTS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / f"{split}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    precision, recall, _ = precision_recall_curve(y_true, scores)
    figure, axis = plt.subplots()
    axis.step(recall, precision, where="post", label=f"AP = {summary['pr_auc']:.4f}")
    axis.set(title=f"{model_name.upper()} {split} precision-recall", xlabel="Recall", ylabel="Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(output_dir / f"{split}_pr_curve.png", dpi=150)
    plt.close(figure)
    return output_dir
