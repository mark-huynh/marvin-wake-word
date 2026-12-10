"""Train the CNN.

Usage: python -m marvin.train --epochs 30
"""

import argparse

from marvin import config


def pos_weight(labels) -> float:
    """Return n_negative / n_positive for BCEWithLogitsLoss (about 49 for "marvin")."""
    raise NotImplementedError


def train(epochs: int, batch_size: int, lr: float) -> None:
    """Train WakeWordCNN, keep the checkpoint with the best validation PR-AUC, and save it to CHECKPOINT_DIR."""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
