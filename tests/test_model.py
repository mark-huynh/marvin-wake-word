import pytest
import torch

import config
from model import WakeWordCNN
from train import pos_weight


def test_wake_word_cnn_returns_one_logit_per_clip():
    model = WakeWordCNN()
    output = model(torch.randn(3, 1, config.N_MELS, config.N_FRAMES))
    assert output.shape == (3, 1)
    assert torch.isfinite(output).all()


def test_wake_word_cnn_rejects_wrong_input_shape():
    model = WakeWordCNN()
    with pytest.raises(ValueError, match="expected input shape"):
        model(torch.randn(2, config.N_MELS, config.N_FRAMES))


def test_pos_weight_is_negative_to_positive_ratio():
    assert pos_weight([1] + [0] * 48) == pytest.approx(48.0)


def test_pos_weight_requires_positive_examples():
    with pytest.raises(ValueError, match="at least one positive"):
        pos_weight([0, 0])