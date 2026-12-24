import numpy as np
import pandas as pd

from utils import fit_utils


def test_run_1d_fit_forwards_log_input_and_explicit_test_data(monkeypatch):
    captured = {}

    def fake_fit(X, y, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(fit_utils, "fit_linear_model", fake_fit)
    monkeypatch.setattr(fit_utils, "check_test_apps", lambda *args, **kwargs: None)
    monkeypatch.setattr(fit_utils, "benchmark_models", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        fit_utils,
        "predict_with_mapie",
        lambda model, X: (np.zeros(len(X)), np.zeros(len(X))),
    )
    monkeypatch.setattr(fit_utils, "plot_predictions", lambda *args, **kwargs: None)
    monkeypatch.setattr(fit_utils.plt, "show", lambda: None)

    train_df = pd.DataFrame({"total_reviews": [1, 2], "sales": [2, 4]})
    test_df = pd.DataFrame({"total_reviews": [3], "sales": [6]})

    fit_utils.run_1d_fit(
        train_df,
        apply_log_to_input=True,
        verbose=False,
        test_df=test_df,
    )

    assert captured["apply_log_to_input"] is True
    assert captured["X_test"]["total_reviews"].tolist() == [3]
    assert captured["y_test"].tolist() == [6]
