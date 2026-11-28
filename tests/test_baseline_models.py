import numpy as np
import pandas as pd
import pytest

from semiconductor_bandgap_prediction import baseline_models as baselines


def test_sensitivity_feature_set_excludes_exact_gsbandgap_statistics():
    excluded = [
        f"magpie__MagpieData {stat} GSbandgap"
        for stat in ("minimum", "maximum", "range", "mean", "avg_dev", "mode")
    ]
    all_features = [f"feature_{i}" for i in range(140)] + excluded
    sets, actual_excluded = baselines.build_feature_sets(all_features)
    assert sets["full_146"] == all_features
    assert sets["without_magpie_gsbandgap_140"] == all_features[:140]
    assert actual_excluded == excluded


def test_fold_isolation_rejects_overlap_and_accepts_exhaustive_partition():
    baselines.validate_fold_positions([0, 2], [1, 3], 4)
    with pytest.raises(ValueError, match="overlap"):
        baselines.validate_fold_positions([0, 1, 2], [2, 3], 4)


def test_official_sample_ids_map_to_zero_based_positions():
    assert baselines.sample_ids_to_positions(
        ["mb-mp-gap-000001", "mb-mp-gap-000004"], row_count=4
    ) == [0, 3]
    with pytest.raises(ValueError, match="outside"):
        baselines.sample_ids_to_positions(["mb-mp-gap-000005"], row_count=4)


def test_ridge_preprocessor_fits_on_training_rows_only():
    X_train = np.array([[0.0, 10.0], [2.0, 14.0]])
    y_train = np.array([1.0, 2.0])
    X_test = np.array([[1000.0, -1000.0]])
    estimator = baselines.build_estimator("ridge")
    estimator.fit(X_train, y_train)
    scaler = estimator.named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))
    assert not np.allclose(scaler.mean_, np.vstack([X_train, X_test]).mean(axis=0))


def test_fold_and_pooled_metric_aggregation():
    per_fold = pd.DataFrame([
        {"model": "dummy_mean", "feature_set": "full_146", "fold": "fold_0", "mae": 1.0, "rmse": 1.0, "r2": 0.5},
        {"model": "dummy_mean", "feature_set": "full_146", "fold": "fold_1", "mae": 3.0, "rmse": 3.0, "r2": 0.9},
    ])
    predictions = pd.DataFrame({
        "model": ["dummy_mean"] * 2,
        "feature_set": ["full_146"] * 2,
        "y_true": [1.0, 3.0],
        "y_pred": [0.0, 1.0],
    })
    summary = baselines.summarize_metrics(per_fold, predictions)[0]
    assert summary["mae_fold_mean"] == 2.0
    assert summary["mae_fold_std_ddof0"] == 1.0
    assert summary["mae_pooled"] == 1.5
    assert summary["pooled_rows"] == 2
