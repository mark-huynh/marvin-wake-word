"""Train the CNN.

Run with: python src/main.py train
"""

import config


def pos_weight(labels) -> float:
    """Return n_negative / n_positive for BCEWithLogitsLoss (about 47.9 for "marvin")."""
    raise NotImplementedError


def train(
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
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
    raise NotImplementedError
