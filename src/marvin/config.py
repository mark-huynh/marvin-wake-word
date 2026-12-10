"""Shared constants. Change values here rather than hard-coding them in modules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "speech_commands_v0.02"
CHECKPOINT_DIR = ROOT / "checkpoints"

TARGET_WORD = "marvin"
SEED = 0

# Audio
SAMPLE_RATE = 16_000
CLIP_SAMPLES = SAMPLE_RATE  # 1 second

# Features: 25 ms window, 10 ms hop, centered frames -> 40 x 101 log-mel spectrogram
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 40
N_FRAMES = CLIP_SAMPLES // HOP_LENGTH + 1  # 101
N_MFCC = 13

# Evaluation targets from the proposal
TARGET_FRR = 0.05
TARGET_FAR = 0.05
