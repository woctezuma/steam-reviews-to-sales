import numpy as np

from utils.mapie_utils import get_prediction_bounds, invert_prediction_bounds


def test_get_prediction_bounds_supports_batched_arrays():
    ypred = np.array([1.0, 2.0])
    ystd = np.array([0.5, 0.25])

    p_lower, p_upper = get_prediction_bounds(ypred, ystd)

    np.testing.assert_allclose(p_lower, [0.5, 1.75])
    np.testing.assert_allclose(p_upper, [1.5, 2.25])


def test_get_prediction_bounds_clamps_to_positive():
    ypred = np.array([-1.0, 5.0])
    ystd = np.array([2.0, 10.0])

    p_lower, p_upper = get_prediction_bounds(ypred, ystd)

    assert np.all(p_lower > 0)
    assert np.all(p_upper > 0)
    np.testing.assert_allclose(p_upper, [1.0, 15.0])


def test_invert_prediction_bounds_supports_batched_arrays():
    X = np.array([100.0, 200.0])

    p_lower, p_upper = invert_prediction_bounds(
        X,
        np.array([0.5, 0.25]),
        np.array([0.25, 0.125]),
    )

    np.testing.assert_allclose(p_lower, [200.0, 800.0])
    np.testing.assert_allclose(p_upper, [400.0, 1600.0])
