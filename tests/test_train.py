import torch
from torch.utils.data import Dataset

import config
import train as training
import utils


class TinyDataset(Dataset):
    def __init__(self, split, transform=None, noise_prob=0.0, snr_db=None):
        self.labels = [1, 0]
        self.examples = [
            (torch.randn(1, config.N_MELS, config.N_FRAMES), torch.tensor(label, dtype=torch.float32))
            for label in self.labels
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def test_train_saves_best_model_and_reports_validation_and_test(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "SpeechCommandsBinary", TinyDataset)
    monkeypatch.setattr(training.config, "NUM_WORKERS", 0)
    monkeypatch.setattr(training.config, "CHECKPOINT_PATH", tmp_path / "model.pt")
    monkeypatch.setattr(training.utils, "get_device", lambda: torch.device("cpu"))

    writes = []
    monkeypatch.setattr(training.metrics, "summarize", lambda *args, **kwargs: {"pr_auc": 0.5})
    monkeypatch.setattr(training.metrics, "frr_at_far", lambda *args: (0.0, 0.37))
    monkeypatch.setattr(
        training.metrics,
        "write_results",
        lambda model, split, *args: writes.append((model, split)),
    )

    training.train(epochs=1, batch_size=2, lr=1e-3)

    model, threshold = utils.load_model(config.CHECKPOINT_PATH)
    assert threshold == 0.37
    assert model(torch.randn(1, 1, config.N_MELS, config.N_FRAMES)).shape == (1, 1)
    assert writes == [("cnn", "val"), ("cnn", "test")]