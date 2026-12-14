import json

import numpy as np
import pytest

import config
import metrics


def test_frr_far_uses_inclusive_threshold():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.8, 0.4, 0.8, 0.2])
    assert metrics.frr_far(labels, scores, threshold=0.8) == (0.5, 0.5)


def test_frr_at_far_respects_limit_and_tied_scores():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.7, 0.7, 0.1])
    frr, threshold = metrics.frr_at_far(labels, scores, target_far=0.0)
    assert frr == pytest.approx(0.5)
    assert threshold == pytest.approx(0.9)
    assert metrics.frr_far(labels, scores, threshold)[1] <= 0.0


def test_summarize_reports_expected_metrics():
    summary = metrics.summarize(
        np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.8, 0.1]), threshold=0.5
    )
    assert summary["pr_auc"] == pytest.approx(5 / 6)
    assert summary["f1"] == pytest.approx(0.5)
    assert summary["frr"] == pytest.approx(0.5)
    assert summary["far"] == pytest.approx(0.5)
    assert summary["confusion_matrix"] == [[1, 1], [1, 1]]


def test_metric_functions_reject_invalid_inputs():
    with pytest.raises(ValueError, match="same number"):
        metrics.frr_far(np.array([1, 0]), np.array([0.8]), threshold=0.5)
    with pytest.raises(ValueError, match="both positive and negative"):
        metrics.summarize(np.array([1, 1]), np.array([0.8, 0.7]), threshold=0.5)
    with pytest.raises(ValueError, match="target_far"):
        metrics.frr_at_far(np.array([1, 0]), np.array([0.8, 0.2]), target_far=1.1)


def test_measure_latency_returns_mean_and_p95():
    result = metrics.measure_latency(lambda value: value + 1, 2, n_runs=3)
    assert set(result) == {"mean_ms", "p95_ms"}
    assert result["mean_ms"] >= 0
    assert result["p95_ms"] >= result["mean_ms"]


def test_write_results_creates_json_and_precision_recall_plot(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.7, 0.4, 0.1])
    output_dir = metrics.write_results("cnn", "val", labels, scores, threshold=0.5)

    with (output_dir / "val_metrics.json").open(encoding="utf-8") as file:
        result = json.load(file)
    assert result["threshold"] == 0.5
    assert (output_dir / "val_pr_curve.png").is_file()