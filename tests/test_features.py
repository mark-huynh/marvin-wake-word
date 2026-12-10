import torch

from marvin import config
from marvin.features import cnn_input, log_mel, mfcc, spec_augment


def test_feature_shapes_match_config():
    batch = torch.randn(2, config.CLIP_SAMPLES)
    assert log_mel(batch).shape == (2, config.N_MELS, config.N_FRAMES)
    assert mfcc(batch[0]).shape == (config.N_MFCC, config.N_FRAMES)
    assert cnn_input(batch).shape == (2, 1, config.N_MELS, config.N_FRAMES)


def test_spec_augment_masks_with_mean_and_leaves_input_untouched():
    torch.manual_seed(0)
    spec = log_mel(torch.randn(config.CLIP_SAMPLES))
    original = spec.clone()
    out = spec_augment(spec, freq_mask=10, time_mask=30)
    assert spec.equal(original)
    masked = out != spec
    assert masked.any()
    assert torch.allclose(out[masked], spec.mean().expand(int(masked.sum())))
