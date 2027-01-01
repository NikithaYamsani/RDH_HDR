import numpy as np
import torch

from model.cnnp import CNNP
from model.icnnp_style import ICNNPStyle, repository_complexity_target
from experiments.train_icnnp_style import make_training_sample


def test_feature_tap_matches_existing_cnnp_and_head_shape():
    torch.manual_seed(7)
    backbone = CNNP().eval()
    model = ICNNPStyle(backbone).eval()
    images = torch.randn(1, 1, 32, 34)

    with torch.no_grad():
        expected_prediction = backbone(images)
        prediction, features = model.forward_with_features(images)
        scores = model(images)

    assert torch.equal(prediction, expected_prediction)
    assert features.shape == (1, 32, 30, 32)
    assert scores.shape == (1, 1, 30, 32)
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert any(parameter.requires_grad for parameter in model.complexity_head.parameters())


def test_repository_complexity_target_matches_scalar_definition():
    image = np.random.default_rng(42).integers(0, 256, size=(11, 13), dtype=np.uint8)
    target = repository_complexity_target(image)
    expected = np.empty((9, 11), dtype=np.float32)

    for row in range(1, image.shape[0] - 1):
        for col in range(1, image.shape[1] - 1):
            values = (
                abs(int(image[row, col - 1]) - int(image[row - 1, col]))
                + abs(int(image[row - 1, col]) - int(image[row, col + 1]))
                + abs(int(image[row, col + 1]) - int(image[row + 1, col]))
                + abs(int(image[row + 1, col]) - int(image[row, col - 1]))
            )
            expected[row - 1, col - 1] = values / 4.0

    np.testing.assert_array_equal(target, expected)


def test_training_sample_uses_both_parities_and_rotates_pass_one_consistently():
    crop = np.arange(128 * 128, dtype=np.uint16).reshape(128, 128) % 256
    crop = crop.astype(np.uint8)

    samples = [
        make_training_sample(crop, (14, 22), pass_number)
        for pass_number in (0, 1)
    ]
    center_rows = np.arange(1, 127) + 14
    center_cols = np.arange(1, 127) + 22
    for pass_number, (source, target, mask) in enumerate(samples):
        assert source.shape == (1, 128, 128)
        assert target.shape == (1, 126, 126)
        assert mask.shape == (1, 126, 126)
        assert mask.dtype == np.bool_
        assert int(mask.sum()) == 126 * 126 // 2
        expected_mask = (
            (center_rows[:, None] + center_cols[None, :]) & 1
        ) == pass_number
        if pass_number == 1:
            expected_mask = np.rot90(expected_mask, k=3)
        np.testing.assert_array_equal(mask[0], expected_mask)
    assert not np.array_equal(samples[0][0], samples[1][0])
