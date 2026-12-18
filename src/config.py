"""Shared constants and hyperparameters.

Every data, training, and evaluation setting lives here so results can be reproduced.
Change values here rather than hard-coding them in other modules, and keep them in
sync with the numbers reported in README.md and the slides.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "speech_commands_v0.02"
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "wakeword_cnn.pt"
DEMO_CHECKPOINT_PATH = CHECKPOINT_DIR / "wakeword_cnn_no_specaugment.pt"
RESULTS_DIR = ROOT / "results"
DEMO_DIR = ROOT / "demo"

# Direct-download URL of the trained CNN checkpoint (e.g. a Hugging Face Hub "resolve"
# link). demo/demo.py downloads it when CHECKPOINT_PATH is missing. Fill in after
# uploading the final model.
PRETRAINED_URL: str | None = None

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

# Augmentation, applied to the training split only
NOISE_PROB = 0.5  # chance of mixing a background-noise recording into a clip
SNR_DB = (5.0, 20.0)  # signal-to-noise ratio range for that noise
FREQ_MASK = 8  # SpecAugment: max mel bins per frequency mask
TIME_MASK = 20  # SpecAugment: max frames per time mask
NUM_MASKS = 2  # SpecAugment: masks of each kind

# CNN training
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_WORKERS = 2

# Evaluation targets from the proposal
TARGET_FRR = 0.05
TARGET_FAR = 0.05
