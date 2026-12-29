import numpy as np
from matplotlib import pyplot as plt

from utils.benchmark_utils import PWLModel, benchmark_models


class FakeCurve:
    def predict(self, X):
        return 2 * np.asarray(X) + 1


def test_pwl_model_reverses_input_and_target_log_transforms():
    model = PWLModel(
        FakeCurve(),
        apply_log_to_input=True,
        apply_log_to_target=True,
    )
    X = np.array([[0.0], [1.0], [3.0]])

    predictions = model.predict(X)

    expected = np.expm1(2 * np.log1p(X) + 1).reshape(-1)
    np.testing.assert_allclose(predictions, expected)


def test_benchmark_models_without_intercept(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    X = np.arange(20).reshape(-1, 1).astype(float)
    y = 2 * X.squeeze()

    model = benchmark_models(X, y, fit_intercept=False, num_segments_pwl=1)

    predictions = model.predict(X)
    assert predictions.shape == (20,)
    assert np.all(np.isfinite(predictions))
