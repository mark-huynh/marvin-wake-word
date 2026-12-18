"""Train the CNN.

Run with: python src/main.py train
"""

from functools import partial

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import config
import metrics
import utils
from dataset import SpeechCommandsBinary
from features import cnn_input
from model import WakeWordCNN


def pos_weight(labels) -> float:
    """Return n_negative / n_positive for BCEWithLogitsLoss (about 47.9 for "marvin")."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    n_positive = int(labels.sum())
    if labels.size == 0 or n_positive == 0:
        raise ValueError("labels must contain at least one positive example")
    return float((labels.size - n_positive) / n_positive)


def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores = []
    labels = []
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs.to(device)).squeeze(1)
            scores.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(targets.numpy())
    if not scores:
        raise ValueError("cannot evaluate an empty dataset")
    return np.concatenate(labels), np.concatenate(scores)


def train(
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    use_background_noise: bool = True,
    use_spec_augment: bool = True,
    use_pos_weight: bool = True,
) -> None:
    """Train WakeWordCNN and report results.

    1. utils.set_seed(); build SpeechCommandsBinary("train", transform=partial(cnn_input,
       augment=True), noise_prob=config.NOISE_PROB) and an un-augmented "val" set.
    2. Train with BCEWithLogitsLoss(pos_weight=...), keeping the epoch with the best
       validation PR-AUC.
    3. Choose the threshold on val with metrics.frr_at_far, then save the model with
       utils.save_checkpoint(model, config.CHECKPOINT_PATH, threshold).
    4. Score val and test and call metrics.write_results("cnn", split, ...) for each.
    """
    utils.set_seed()
    device = utils.get_device()

    disabled = []
    if not use_background_noise:
        disabled.append("no_background_noise")
    if not use_spec_augment:
        disabled.append("no_specaugment")
    if not use_pos_weight:
        disabled.append("no_pos_weight")
    run_name = "cnn" if not disabled else f"cnn_{'_'.join(disabled)}"
    checkpoint_path = config.CHECKPOINT_PATH
    if disabled:
        checkpoint_path = checkpoint_path.with_name(
            f"{checkpoint_path.stem}_{'_'.join(disabled)}{checkpoint_path.suffix}"
        )

    train_set = SpeechCommandsBinary(
        "train",
        transform=partial(cnn_input, augment=use_spec_augment),
        noise_prob=config.NOISE_PROB if use_background_noise else 0.0,
        snr_db=config.SNR_DB,
    )
    val_set = SpeechCommandsBinary("val", transform=cnn_input)
    test_set = SpeechCommandsBinary("test", transform=cnn_input)
    loader_options = {
        "batch_size": batch_size,
        "num_workers": config.NUM_WORKERS,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)
    test_loader = DataLoader(test_set, shuffle=False, **loader_options)

    model = WakeWordCNN().to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight(train_set.labels) if use_pos_weight else 1.0,
            device=device,
        )
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_pr_auc = float("-inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", unit="batch", leave=False)
        for inputs, targets in progress:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs).squeeze(1)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * targets.size(0)
            n_seen += targets.size(0)
            progress.set_postfix(loss=f"{total_loss / n_seen:.4f}")

        val_labels, val_scores = _predict(model, val_loader, device)
        val_summary = metrics.summarize(val_labels, val_scores, threshold=0.5)
        val_pr_auc = float(val_summary["pr_auc"])
        mean_loss = total_loss / n_seen if n_seen else float("nan")
        print(f"Epoch {epoch}/{epochs}: loss={mean_loss:.4f}, val PR-AUC={val_pr_auc:.4f}")
        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None:
        raise ValueError("training requires at least one epoch and a non-empty training set")
    model.load_state_dict(best_state)

    val_labels, val_scores = _predict(model, val_loader, device)
    _, threshold = metrics.frr_at_far(val_labels, val_scores, config.TARGET_FAR)
    model_kwargs = {"n_mels": config.N_MELS, "n_frames": config.N_FRAMES}
    utils.save_checkpoint(model, checkpoint_path, threshold, model_kwargs)
    print(f"Checkpoint saved to {checkpoint_path}")

    for split, loader in (("val", val_loader), ("test", test_loader)):
        labels, scores = _predict(model, loader, device)
        output_dir = metrics.write_results(run_name, split, labels, scores, threshold)
        print(f"{split}: results saved to {output_dir}")
    print(f"Validation-selected threshold: {threshold:.6f}")
