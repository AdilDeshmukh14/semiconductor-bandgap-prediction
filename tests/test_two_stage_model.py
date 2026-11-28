import numpy as np
import pytest

from semiconductor_bandgap_prediction.two_stage_model import (
    CLASSIFIER_CONFIG,
    classification_metrics,
    combine_predictions,
    positive_training_indices,
)


class RecordingRegressor:
    def __init__(self):
        self.rows_seen = None

    def predict(self, X):
        self.rows_seen = len(X)
        return np.full(len(X), 1.25)


def test_stage_two_training_indices_use_only_positive_training_targets():
    y_train = np.array([0.0, 0.4, 0.0, 2.2])
    assert positive_training_indices(y_train).tolist() == [1, 3]
    with pytest.raises(ValueError, match="no positive"):
        positive_training_indices(np.zeros(4))


def test_combined_prediction_uses_regression_only_for_classified_positive_rows():
    X_test = np.arange(12, dtype=float).reshape(4, 3)
    regressor = RecordingRegressor()
    combined, stage2 = combine_predictions(np.array([0, 1, 0, 1]), X_test, regressor)
    assert regressor.rows_seen == 2
    assert combined.tolist() == [0.0, 1.25, 0.0, 1.25]
    assert np.isnan(stage2[[0, 2]]).all()
    assert stage2[[1, 3]].tolist() == [1.25, 1.25]


def test_classifier_threshold_is_fixed_and_confusion_counts_are_explicit():
    actual = np.array([0, 0, 1, 1], dtype=np.int8)
    probability = np.array([0.2, 0.7, 0.6, 0.4])
    metrics = classification_metrics(actual, probability)
    assert CLASSIFIER_CONFIG["decision_threshold"] == 0.5
    assert (metrics["true_zero"], metrics["false_positive"], metrics["false_negative"], metrics["true_positive"]) == (1, 1, 1, 1)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision_positive"] == pytest.approx(0.5)
    assert metrics["recall_positive"] == pytest.approx(0.5)
    assert metrics["f1_positive"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.5)


def test_combiner_rejects_invalid_classifier_or_regression_predictions():
    with pytest.raises(ValueError, match="binary"):
        combine_predictions(np.array([0, 2]), np.zeros((2, 1)), RecordingRegressor())

    class BadRegressor:
        def predict(self, X):
            return np.full(len(X), np.nan)

    with pytest.raises(ValueError, match="non-finite"):
        combine_predictions(np.array([1, 0]), np.zeros((2, 1)), BadRegressor())
