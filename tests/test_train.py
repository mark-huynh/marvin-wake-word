import torch
from torch.utils.data import Dataset

import config
import main as entrypoint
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


def test_train_ablation_flags_change_augmentation_weight_and_outputs(tmp_path, monkeypatch):
    dataset_calls = []
    loss_weights = []
    result_names = []

    class CapturingDataset(TinyDataset):
        def __init__(self, split, transform=None, noise_prob=0.0, snr_db=None):
            super().__init__(split, transform, noise_prob, snr_db)
            self.labels = [1, 0, 0]
            self.examples.append(
                (torch.randn(1, config.N_MELS, config.N_FRAMES), torch.tensor(0.0))
            )
            dataset_calls.append((split, transform, noise_prob))

    original_loss = torch.nn.BCEWithLogitsLoss

    def capture_loss(*args, **kwargs):
        loss_weights.append(kwargs["pos_weight"].item())
        return original_loss(*args, **kwargs)

    monkeypatch.setattr(training, "SpeechCommandsBinary", CapturingDataset)
    monkeypatch.setattr(training.config, "NUM_WORKERS", 0)
    monkeypatch.setattr(training.config, "CHECKPOINT_PATH", tmp_path / "model.pt")
    monkeypatch.setattr(training.utils, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(training.nn, "BCEWithLogitsLoss", capture_loss)
    monkeypatch.setattr(training.metrics, "summarize", lambda *args, **kwargs: {"pr_auc": 0.5})
    monkeypatch.setattr(training.metrics, "frr_at_far", lambda *args: (0.0, 0.37))
    monkeypatch.setattr(
        training.metrics,
        "write_results",
        lambda model, split, *args: result_names.append((model, split)),
    )

    training.train(
        epochs=1,
        batch_size=3,
        lr=1e-3,
        use_background_noise=False,
        use_spec_augment=False,
        use_pos_weight=False,
    )

    train_call = dataset_calls[0]
    assert train_call[0] == "train"
    assert train_call[1].keywords["augment"] is False
    assert train_call[2] == 0.0
    assert loss_weights == [1.0]
    assert result_names == [
        ("cnn_no_background_noise_no_specaugment_no_pos_weight", "val"),
        ("cnn_no_background_noise_no_specaugment_no_pos_weight", "test"),
    ]
    assert (tmp_path / "model_no_background_noise_no_specaugment_no_pos_weight.pt").is_file()


def test_cli_forwards_ablation_flags(monkeypatch):
    calls = []
    monkeypatch.setattr("sys.argv", [
        "main.py", "train", "--epochs", "2", "--no-background-noise",
        "--no-specaugment", "--no-pos-weight",
    ])
    monkeypatch.setattr(training, "train", lambda *args, **kwargs: calls.append((args, kwargs)))

    entrypoint.main()

    assert calls == [((2, config.BATCH_SIZE, config.LEARNING_RATE), {
        "use_background_noise": False,
        "use_spec_augment": False,
        "use_pos_weight": False,
    })]