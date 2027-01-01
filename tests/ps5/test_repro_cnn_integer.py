import numpy as np

from experiments import repro_cnn


def test_without_integer_flag_keeps_float_runner(monkeypatch):
    calls = []

    def float_runner(args):
        calls.append(("float", args.quick, args.integer))
        return 17

    def integer_runner(args):
        calls.append(("integer", args.quick, args.integer))
        return 23

    monkeypatch.setattr(repro_cnn, "_run_float_experiment", float_runner)
    monkeypatch.setattr(repro_cnn, "run_integer_experiment", integer_runner)

    assert repro_cnn.main(["--quick"]) == 17
    assert calls == [("float", True, False)]


def test_integer_flag_selects_integer_runner(monkeypatch):
    calls = []
    monkeypatch.setattr(
        repro_cnn,
        "_run_float_experiment",
        lambda args: calls.append("float"),
    )
    monkeypatch.setattr(
        repro_cnn,
        "run_integer_experiment",
        lambda args: calls.append(("integer", args.integer)),
    )

    assert repro_cnn.main(["--integer", "--quick"]) is None
    assert calls == [("integer", True)]


def test_numpy_tiled_predictions_match_full_for_both_passes():
    from src.ps5 import int_cnn_numpy

    image = np.random.default_rng(42).integers(
        0,
        256,
        size=(35, 38),
        dtype=np.uint8,
    )
    weights = int_cnn_numpy.load_integer_weights()
    for pass_number in (0, 1):
        expected = int_cnn_numpy.predict_int64(
            image,
            pass_number,
            weights,
        )
        for tile_size in (64, 128):
            actual = int_cnn_numpy.predict_int64_tiled(
                image,
                pass_number,
                weights,
                tile_shape=(tile_size, tile_size),
            )
            np.testing.assert_array_equal(actual, expected)
