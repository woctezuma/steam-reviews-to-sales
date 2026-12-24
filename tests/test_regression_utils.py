import numpy as np
import pandas as pd
import pytest

from utils.regression_utils import fit_linear_model


def test_explicit_test_set_is_used_for_evaluation(capsys):
    X_train = pd.DataFrame({"total_reviews": [1, 2, 3, 4]})
    y_train = pd.Series([2, 4, 6, 8])
    X_test = pd.DataFrame({"total_reviews": [5, 6]})
    y_test = pd.Series([100, 100])

    model = fit_linear_model(
        X_train,
        y_train,
        specific_base_estimator_name="linear",
        apply_train_test_split=True,
        verbose=False,
        X_test=X_test,
        y_test=y_test,
    )

    np.testing.assert_allclose(model.predict(X_test), [10, 12])
    assert "[test] R²" in capsys.readouterr().out


def test_log_input_is_applied_inside_the_pipeline():
    X = pd.DataFrame({"total_reviews": np.arange(20)})
    y = pd.Series(1 + 2 * np.log1p(X["total_reviews"]))
    X_test = pd.DataFrame({"total_reviews": [20, 21]})

    model = fit_linear_model(
        X,
        y,
        specific_base_estimator_name="linear",
        apply_train_test_split=False,
        apply_log_to_input=True,
        verbose=False,
    )

    np.testing.assert_allclose(
        model.predict(X_test),
        1 + 2 * np.log1p(X_test["total_reviews"]),
    )


def test_test_features_and_target_must_be_provided_together():
    X = pd.DataFrame({"total_reviews": [1, 2]})
    y = pd.Series([2, 4])

    with pytest.raises(ValueError, match="provided together"):
        fit_linear_model(X, y, verbose=False, X_test=X)
