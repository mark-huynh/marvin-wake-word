import csv
import importlib.util
from pathlib import Path

import torch
from torch import nn

import config
import utils

DEMO_PATH = Path(__file__).resolve().parents[1] / "demo" / "demo.py"


class TinyModel(nn.Module):
    """Stand-in for WakeWordCNN with the same input/output shapes."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(config.N_MELS, 1)

    def forward(self, x):
        return self.fc(x.mean(dim=-1).flatten(1))


def test_demo_runs_from_checkpoint_and_writes_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "WakeWordCNN", TinyModel)
    ckpt = tmp_path / "model.pt"
    utils.save_checkpoint(TinyModel(), ckpt, threshold=0.5)

    spec = importlib.util.spec_from_file_location("demo", DEMO_PATH)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    out = tmp_path / "predictions.csv"
    demo.main(["--checkpoint", str(ckpt), "--out", str(out)])

    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(config.DEMO_DIR / "samples" / "labels.csv", newline="") as f:
        n_samples = sum(1 for _ in csv.DictReader(f))
    assert len(rows) == n_samples == 8
    assert list(rows[0]) == ["file", "word", "p_marvin", "detected", "correct"]
    assert all(0.0 <= float(r["p_marvin"]) <= 1.0 for r in rows)
