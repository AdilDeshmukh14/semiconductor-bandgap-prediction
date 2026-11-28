import numpy as np
import pandas as pd
import pytest

from semiconductor_bandgap_prediction.model_interpretation import (
    add_error_strata,
    residual_summary,
    validate_fold_labels,
    validate_oof_frame,
)


def _tiny_oof():
    return pd.DataFrame({
        "model": ["random_forest"] * 4,
        "feature_set": ["full_146"] * 4,
        "dataset_row_position": [0, 1, 2, 3],
        "sample_id": [f"mb-mp-gap-{i:06d}" for i in range(1, 5)],
        "y_true": [0.0, 0.25, 1.0, 2.0],
        "y_pred": [0.1, 0.5, 0.8, 2.5],
    })


def test_oof_alignment_verifies_rows_ids_and_targets():
    frame = _tiny_oof()
    targets = frame[["sample_id", "y_true"]].rename(columns={"y_true": "gap pbe"})
    validate_oof_frame(frame, targets, "full_146", row_count=4)
    bad_ids = targets.copy()
    bad_ids.loc[0, "sample_id"] = "mb-mp-gap-000004"
    with pytest.raises(ValueError, match="sample IDs"):
        validate_oof_frame(frame, bad_ids, "full_146", row_count=4)
    bad_targets = targets.copy()
    bad_targets.loc[0, "gap pbe"] = 2.0
    with pytest.raises(ValueError, match="targets"):
        validate_oof_frame(frame, bad_targets, "full_146", row_count=4)


def test_oof_validation_rejects_nonfinite_predictions():
    frame = _tiny_oof()
    frame.loc[2, "y_pred"] = np.nan
    targets = frame[["sample_id", "y_true"]].rename(columns={"y_true": "gap pbe"})
    with pytest.raises(ValueError, match="non-finite"):
        validate_oof_frame(frame, targets, "full_146", row_count=4)


def test_saved_fold_labels_match_verified_assignments():
    validate_fold_labels(["fold_0", "fold_1"], ["fold_0", "fold_1"])
    with pytest.raises(ValueError, match="fold labels"):
        validate_fold_labels(["fold_1", "fold_0"], ["fold_0", "fold_1"])


def test_residual_sign_and_error_summary_are_explicit():
    frame = _tiny_oof()
    stats = residual_summary(frame)
    assert stats["mae"] == pytest.approx(0.2625)
    assert stats["mean_residual_pred_minus_actual"] == pytest.approx(0.1625)
    assert stats["overprediction_fraction"] == pytest.approx(0.75)
    strata = add_error_strata(frame)
    assert strata.target_range.tolist() == ["zero", "(0, 0.5]", "(0.5, 1]", "(1, 2]"]
    assert strata.absolute_error.tolist() == pytest.approx([0.1, 0.25, 0.2, 0.5])
