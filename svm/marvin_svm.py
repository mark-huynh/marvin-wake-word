"""
Minimal "marvin" wake-word detector: MFCC features + RBF-kernel SVM.

Question it answers: does this 1-second clip contain the word "marvin"?

Dataset: Google Speech Commands v2, extracted so that DATA_DIR contains
    marvin/  yes/  no/  ...  _background_noise_/  validation_list.txt  testing_list.txt

Train + evaluate:   python marvin_svm.py --data /path/to/speech_commands_v0.02
Classify one clip:  python marvin_svm.py --predict some_clip.wav

Settings come from the experiments in EXPERIMENTS.md (Optuna search, E5).

Needs only: numpy, scipy, scikit-learn
"""
import argparse
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SR = 16000            # Speech Commands clips are 16 kHz mono, at most 1 s long
WAKE_WORD = "marvin"
N_SEGMENTS = 8        # time segments pooled per clip -> 8 x 39 x 2 = 624 features
C = 200               # SVM soft-margin penalty (anything from ~5 to ~700 does as well)
GAMMA_MULT = 0.8      # RBF width: gamma = GAMMA_MULT / n_features (1.0 = sklearn "scale")
NEG_PER_POS = 5       # random non-marvin train clips per marvin clip
MINING_ROUNDS = 2     # hard negative mining: refit with the most marvin-like negatives...
MINING_ADD = 2000     # ...this many per round, taken from the unused train clips
SEED = 0
MODEL_PATH = "marvin_svm.joblib"


# --------------------------------------------------------------------------
# Features: MFCC + deltas, pooled over N time segments -> fixed-length vector
# --------------------------------------------------------------------------
def mel_filterbank(n_fft=512, n_mels=40, sr=SR):
    """Triangular filters spaced evenly on the mel scale, shape (n_mels, n_fft//2+1)."""
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    hz = mel_to_hz(np.linspace(0, hz_to_mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, left:center] = (np.arange(left, center) - left) / max(center - left, 1)
        fb[m - 1, center:right] = (right - np.arange(center, right)) / max(right - center, 1)
    return fb


MEL_FB = mel_filterbank()


def mfcc(signal, n_mfcc=13, win=400, hop=160, n_fft=512):
    """MFCCs of shape (frames, n_mfcc): 25 ms Hamming frames every 10 ms, 40 mel bands."""
    signal = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])   # pre-emphasis
    n_frames = 1 + (len(signal) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = signal[idx] * np.hamming(win)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2 / n_fft
    log_mel = np.log(power @ MEL_FB.T + 1e-10)
    return dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def featurize(signal, n_segments=N_SEGMENTS, n_mfcc=13):
    """1 s of audio -> n_segments x 39 coefficients x (mean, std) numbers."""
    signal = np.pad(signal, (0, max(0, SR - len(signal))))[:SR]      # pad/trim to 1 s
    c = mfcc(signal, n_mfcc=n_mfcc)
    c -= c.mean(axis=0)                     # cepstral mean normalisation (mic/loudness)
    d1 = np.gradient(c, axis=0)             # delta: how each coefficient is changing
    d2 = np.gradient(d1, axis=0)            # delta-delta
    feats = np.hstack([c, d1, d2])          # (98 frames, 39)
    segments = np.array_split(feats, n_segments, axis=0)   # keeps rough sound order
    return np.concatenate([np.r_[s.mean(0), s.std(0)] for s in segments])


def load_wav(path):
    sr, x = wavfile.read(path)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    return x.astype(np.float32) / 32768.0


# --------------------------------------------------------------------------
# Data: official speaker-disjoint split from validation_list / testing_list
# --------------------------------------------------------------------------
def split_files(root):
    read = lambda name: set((root / name).read_text().split())
    val, test = read("validation_list.txt"), read("testing_list.txt")
    splits = {"train": [], "val": [], "test": []}
    for wav in sorted(root.glob("*/*.wav")):
        word = wav.parent.name
        if word.startswith("_"):            # _background_noise_ handled separately
            continue
        rel = f"{word}/{wav.name}"
        split = "val" if rel in val else "test" if rel in test else "train"
        splits[split].append((wav, word))
    return splits


def background_chunks(root, hop=SR // 2):
    """1 s slices of the long noise recordings, used as extra 'not marvin' examples."""
    for wav in sorted((root / "_background_noise_").glob("*.wav")):
        try:
            x = load_wav(wav)
        except ValueError as e:
            print("  skipping", e)
            continue
        for start in range(0, len(x) - SR, hop):
            yield x[start:start + SR]


def build(items):
    """Features for every clip (float32 keeps the ~85k train clips at ~200 MB)."""
    X = np.array([featurize(load_wav(path)) for path, _ in items], dtype=np.float32)
    y = np.array([word == WAKE_WORD for _, word in items], dtype=int)
    return X, y


def fit(X, y):
    model = make_pipeline(
        StandardScaler(),                   # RBF uses distances, so put features on one scale
        SVC(kernel="rbf", C=C, gamma=GAMMA_MULT / X.shape[1], class_weight="balanced"),
    )
    return model.fit(X, y)


# --------------------------------------------------------------------------
# Train with hard negative mining, pick the threshold on val, evaluate on test
# --------------------------------------------------------------------------
def train(root):
    splits = split_files(root)
    print(f"Extracting features: {len(splits['train'])} train, {len(splits['val'])} val, "
          f"{len(splits['test'])} test clips (a few minutes) ...")
    X_all, y_all = build(splits["train"])   # every train clip: the pool for mining
    X_val, y_val = build(splits["val"])     # val and test use every clip, so marvin is
    X_te, y_te = build(splits["test"])      # as rare as it would be in real use
    bg = np.array([featurize(chunk) for chunk in background_chunks(root)], dtype=np.float32)

    # Start: all marvins, NEG_PER_POS random other words each, background-noise slices.
    pos, neg = np.where(y_all == 1)[0], np.where(y_all == 0)[0]
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(neg, min(len(neg), NEG_PER_POS * len(pos)), replace=False)
    X_tr = np.vstack([X_all[pos], X_all[chosen], bg])
    y_tr = np.r_[np.ones(len(pos), dtype=int), np.zeros(len(chosen) + len(bg), dtype=int)]
    model = fit(X_tr, y_tr)
    print(f"round 0: {len(pos)} marvin / {len(y_tr) - len(pos)} other "
          f"(incl. {len(bg)} background slices)")

    # Hard negative mining: random negatives are mostly easy (silence, unlike words).
    # Add the unused negatives the model finds most marvin-like, and refit.
    pool = np.setdiff1d(neg, chosen)
    for r in range(1, MINING_ROUNDS + 1):
        scores = model.decision_function(X_all[pool])
        hard = pool[np.argsort(scores)[::-1][:MINING_ADD]]
        print(f"round {r}: {(scores > 0).sum()} of {len(pool)} unused negatives "
              f"score as marvin; adding the top {len(hard)}")
        X_tr, y_tr = np.vstack([X_tr, X_all[hard]]), np.r_[y_tr, np.zeros(len(hard), dtype=int)]
        pool = np.setdiff1d(pool, hard)
        model = fit(X_tr, y_tr)
    print(f"final model: {len(y_tr)} training clips, {model[-1].n_support_.sum()} support vectors")

    # Mining shifts the scores, so 0 is no longer the best cut-off: choose the
    # threshold that maximises F1 on the validation split.
    s_val = model.decision_function(X_val)
    p, r, thr = precision_recall_curve(y_val, s_val)
    f1 = 2 * p * r / (p + r + 1e-12)
    threshold = float(thr[f1[:-1].argmax()])
    print(f"val AP {average_precision_score(y_val, s_val):.3f}   "
          f"threshold {threshold:+.2f} (val F1 {f1[:-1].max():.3f})")

    print("\nTest set results:")
    s_te = model.decision_function(X_te)
    pred = (s_te > threshold).astype(int)
    print(f"test AP {average_precision_score(y_te, s_te):.3f}")
    print(classification_report(y_te, pred, target_names=["other", WAKE_WORD], digits=3))
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    print(f"marvin clips detected: {tp}/{tp + fn}   "
          f"false triggers: {fp}/{fp + tn} non-marvin clips")
    print(f"accuracy {(tp + tn) / len(y_te):.2%}   "
          f"(always answering 'not marvin' would score {(fp + tn) / len(y_te):.2%})")
    fooled = Counter(w for (_, w), q in zip(splits["test"], pred) if q and w != WAKE_WORD)
    print("words most often mistaken for marvin:", fooled.most_common(5))

    joblib.dump({"model": model, "threshold": threshold, "n_segments": N_SEGMENTS}, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")


def predict(path):
    saved = joblib.load(MODEL_PATH)
    x = featurize(load_wav(path), saved["n_segments"])
    score = saved["model"].decision_function(x[None])[0]
    verdict = "MARVIN" if score > saved["threshold"] else "not marvin"
    print(f"{path}: {verdict}  (score {score:+.2f}, threshold {saved['threshold']:+.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="extracted Speech Commands v2 folder")
    ap.add_argument("--predict", type=Path, help="classify one 16 kHz wav with the saved model")
    args = ap.parse_args()
    if args.predict:
        predict(args.predict)
    elif args.data:
        train(args.data)
    else:
        ap.print_help()
