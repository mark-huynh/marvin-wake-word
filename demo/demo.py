"""Demo: detect "marvin" in the sample clips in demo/samples/ with the trained CNN.

Usage (from the repository root):
    python demo/demo.py [--checkpoint PATH] [--out PATH]

Loads checkpoints/wakeword_cnn_no_specaugment.pt, scores every clip listed in
demo/samples/labels.csv, prints a table, and writes the predictions to
results/demo_predictions.csv. Download the checkpoint using the link in README.md.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import config  # noqa: E402
from dataset import load_audio, pad_or_trim  # noqa: E402
from features import cnn_input  # noqa: E402
from utils import fetch_pretrained, load_model  # noqa: E402

SAMPLES_DIR = config.DEMO_DIR / "samples"
DEFAULT_OUT = config.RESULTS_DIR / "demo_predictions.csv"


def predict(model: torch.nn.Module, threshold: float, samples: list[dict]) -> list[dict]:
    """Return one row per sample with P("marvin"), the decision, and whether it was correct."""
    batch = torch.stack([cnn_input(pad_or_trim(load_audio(SAMPLES_DIR / s["file"]))) for s in samples])
    with torch.no_grad():
        probs = torch.sigmoid(model(batch)).reshape(-1).tolist()
    rows = []
    for sample, prob in zip(samples, probs):
        detected = prob >= threshold
        rows.append({
            "file": sample["file"],
            "word": sample["word"],
            "p_marvin": round(prob, 4),
            "detected": detected,
            "correct": detected == (sample["word"] == config.TARGET_WORD),
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=config.DEMO_CHECKPOINT_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    model, threshold = load_model(fetch_pretrained(args.checkpoint))
    with open(SAMPLES_DIR / "labels.csv", newline="") as f:
        samples = list(csv.DictReader(f))
    rows = predict(model, threshold, samples)

    print(f"Threshold: {threshold:.3f}\n")
    print(f"{'file':<16}{'word':<9}{'P(marvin)':>10}  {'detected':<9}{'correct'}")
    for r in rows:
        print(f"{r['file']:<16}{r['word']:<9}{r['p_marvin']:>10.3f}  {str(r['detected']):<9}{r['correct']}")
    print(f"\n{sum(r['correct'] for r in rows)}/{len(rows)} correct")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
