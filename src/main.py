"""Entry point.

Usage (from the repository root):
    python src/main.py download   # fetch Speech Commands v2 (~2.4 GB) into data/
    python src/main.py train      # train the CNN; writes checkpoints/ and results/cnn/
    python src/main.py svm        # MFCC + RBF SVM baseline (svm/marvin_svm.py); prints test metrics

Run the demo with: python demo/demo.py
"""

import argparse

import config


def main() -> None:
    parser = argparse.ArgumentParser(description='Wake word detection for "marvin".')
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="download and extract the dataset into data/")
    train_cmd = commands.add_parser("train", help="train the CNN (defaults from src/config.py)")
    train_cmd.add_argument("--epochs", type=int, default=config.EPOCHS)
    train_cmd.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    train_cmd.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    train_cmd.add_argument(
        "--no-background-noise",
        dest="use_background_noise",
        action="store_false",
        help="disable background-noise mixing for an ablation run",
    )
    train_cmd.add_argument(
        "--no-specaugment",
        dest="use_spec_augment",
        action="store_false",
        help="disable SpecAugment for an ablation run",
    )
    train_cmd.add_argument(
        "--no-pos-weight",
        dest="use_pos_weight",
        action="store_false",
        help="use an unweighted loss for an ablation run",
    )
    commands.add_parser("svm", help="run the MFCC + SVM baseline")
    args = parser.parse_args()

    if args.command == "download":
        from dataset import download_dataset

        download_dataset()
    elif args.command == "train":
        from train import train

        train(
            args.epochs,
            args.batch_size,
            args.lr,
            use_background_noise=args.use_background_noise,
            use_spec_augment=args.use_spec_augment,
            use_pos_weight=args.use_pos_weight,
        )
    elif args.command == "svm":
        from svm_baseline import run

        run()


if __name__ == "__main__":
    main()
