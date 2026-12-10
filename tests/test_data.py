import numpy as np
import pytest
import soundfile as sf
import torch

from marvin import config
from marvin.data import (
    SpeechCommandsBinary,
    load_manifest,
    load_split,
    mix_background_noise,
    pad_or_trim,
)
from marvin.features import cnn_input

SR = config.SAMPLE_RATE


def _write(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, SR, subtype="PCM_16")


@pytest.fixture
def tiny_root(tmp_path):
    """Five clips: yes/c (train) duplicates yes/d (test); marvin/b is short."""
    rng = np.random.default_rng(0)
    clip = lambda n: (rng.uniform(-0.5, 0.5, n) * 32767).astype(np.int16)
    dup = clip(SR)
    _write(tmp_path / "marvin" / "a_nohash_0.wav", clip(SR))
    _write(tmp_path / "marvin" / "b_nohash_0.wav", clip(SR // 2))
    _write(tmp_path / "yes" / "c_nohash_0.wav", dup)
    _write(tmp_path / "yes" / "d_nohash_0.wav", dup)
    _write(tmp_path / "yes" / "e_nohash_0.wav", clip(SR))
    _write(tmp_path / "_background_noise_" / "noise.wav", clip(3 * SR))
    (tmp_path / "validation_list.txt").write_text("yes/e_nohash_0.wav\n")
    (tmp_path / "testing_list.txt").write_text("marvin/b_nohash_0.wav\nyes/d_nohash_0.wav\n")
    return tmp_path


def test_splits_drop_train_copy_of_test_duplicate(tiny_root):
    names = lambda split: [(p.name, y) for p, y in load_split(split, tiny_root)]
    assert names("train") == [("a_nohash_0.wav", 1)]
    assert names("val") == [("e_nohash_0.wav", 0)]
    assert names("test") == [("b_nohash_0.wav", 1), ("d_nohash_0.wav", 0)]
    assert (tiny_root / "manifest.csv").exists()
    assert sum(r["duplicate"] for r in load_manifest(tiny_root)) == 1


def test_pad_or_trim():
    short = pad_or_trim(torch.ones(10), length=16)
    assert short.shape == (16,) and short[:10].eq(1).all() and short[10:].eq(0).all()
    assert pad_or_trim(torch.arange(20.0), length=16).equal(torch.arange(16.0))


def test_dataset_returns_cnn_input_and_float_label(tiny_root):
    ds = SpeechCommandsBinary("test", transform=cnn_input, noise_prob=1.0, root=tiny_root)
    x, y = ds[0]
    assert x.shape == (1, config.N_MELS, config.N_FRAMES)
    assert y.dtype == torch.float32 and y.item() == 1.0
    assert ds.labels == [1, 0]


def test_mix_background_noise_hits_requested_snr():
    torch.manual_seed(0)
    signal = torch.randn(SR)
    noise = torch.randn(3 * SR)
    mixed = mix_background_noise(signal, [noise], snr_db=(10.0, 10.0))
    snr = 10 * torch.log10(signal.pow(2).mean() / (mixed - signal).pow(2).mean())
    assert snr.item() == pytest.approx(10.0, abs=1e-3)
