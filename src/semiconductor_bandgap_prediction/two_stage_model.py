"""Fixed two-stage classification/regression experiment for Matbench mp_gap."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .baseline_models import (
    RANDOM_SEED,
    audit_and_load,
    build_estimator,
    calculate_metrics,
)
from .chemical_generalization import validate_group_folds, validate_sample_alignment
from .data_acquisition import EXPECTED_ROWS, TARGET, sha256
from .feature_engineering import DEFAULT_OUTPUT_DIR as FEATURE_DIR

REPORT_DIR = Path("reports/two_stage_model")
GROUPED_DIR = Path("reports/chemical_generalization")
RANDOM_DIR = Path("reports/baseline_models")
CLASSIFIER_CONFIG: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 20,
    "min_samples_leaf": 2,
    "max_features": 0.5,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
    "decision_threshold": 0.5,
}


def build_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(**{k: v for k, v in CLASSIFIER_CONFIG.items() if k != "decision_threshold"})


def positive_training_indices(y_train: np.ndarray) -> np.ndarray:
    """Select only positive-gap training rows for stage-two regression."""
    indices = np.flatnonzero(np.asarray(y_train, dtype=np.float64) > 0.0)
    if not len(indices):
        raise ValueError("Stage-two training fold contains no positive-gap records")
    return indices


def combine_predictions(
    classifier_prediction: np.ndarray,
    X_test: np.ndarray,
    regressor: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Emit exact zero for predicted-zero rows; regress only where classifier predicts positive."""
    labels = np.asarray(classifier_prediction, dtype=np.int8).reshape(-1)
    if not np.isin(labels, (0, 1)).all() or len(labels) != len(X_test):
        raise ValueError("Classifier labels must be aligned binary predictions")
    combined = np.zeros(len(labels), dtype=np.float64)
    regression_prediction = np.full(len(labels), np.nan, dtype=np.float64)
    positive_mask = labels == 1
    if positive_mask.any():
        predicted_positive = np.asarray(regressor.predict(X_test[positive_mask]), dtype=np.float64).reshape(-1)
        if len(predicted_positive) != int(positive_mask.sum()) or not np.isfinite(predicted_positive).all():
            raise ValueError("Stage-two regressor returned wrong-length or non-finite predictions")
        regression_prediction[positive_mask] = predicted_positive
        combined[positive_mask] = predicted_positive
    if not np.isfinite(combined).all():
        raise ValueError("Combined prediction contains non-finite values")
    return combined, regression_prediction


def classification_metrics(y_true: np.ndarray, positive_probability: np.ndarray) -> dict[str, Any]:
    """Fixed-threshold classification metrics and explicit [zero, positive] confusion counts."""
    actual = np.asarray(y_true, dtype=np.int8).reshape(-1)
    probability = np.asarray(positive_probability, dtype=np.float64).reshape(-1)
    if len(actual) != len(probability) or not len(actual):
        raise ValueError("Classification labels and probabilities must have equal nonzero length")
    if not np.isin(actual, (0, 1)).all() or not np.isfinite(probability).all():
        raise ValueError("Classification metrics require binary targets and finite probabilities")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Positive-class probabilities must lie in [0, 1]")
    predicted = (probability >= CLASSIFIER_CONFIG["decision_threshold"]).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_positive": float(precision_score(actual, predicted, zero_division=0)),
        "recall_positive": float(recall_score(actual, predicted, zero_division=0)),
        "f1_positive": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)) if np.unique(actual).size == 2 else None,
        "true_zero": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "predicted_zero": int(np.count_nonzero(predicted == 0)),
        "predicted_positive": int(np.count_nonzero(predicted == 1)),
    }


def _versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scikit-learn", "matminer", "pymatgen", "scipy")
    return {name: importlib.metadata.version(name) for name in packages}


def _validate_prediction_reference(
    reference: pd.DataFrame,
    targets: pd.DataFrame,
    feature_set: str,
    expected_folds: list[str],
    fold_column: str,
) -> None:
    reference = reference[(reference.model == "random_forest") & (reference.feature_set == feature_set)]
    if len(reference) != len(targets):
        raise ValueError(f"Single-stage reference has an incomplete row set for {feature_set}")
    if reference.dataset_row_position.tolist() != list(range(len(targets))):
        raise ValueError("Single-stage OOF reference rows are reordered or duplicated")
    if reference.sample_id.tolist() != targets.sample_id.tolist():
        raise ValueError("Single-stage OOF reference sample IDs do not align")
    if not np.allclose(reference.y_true.to_numpy(), targets[TARGET].to_numpy(), atol=1e-12, rtol=0):
        raise ValueError("Single-stage OOF targets do not match saved target artifact")
    if not np.isfinite(reference.y_pred.to_numpy(dtype=np.float64)).all():
        raise ValueError("Single-stage OOF reference has non-finite predictions")
    if reference[fold_column].tolist() != expected_folds:
        raise ValueError("Single-stage OOF fold labels differ from verified assignments")


def run_two_stage_experiment(
    *,
    feature_dir: Path = FEATURE_DIR,
    raw_dir: Path = Path("data/raw/matbench_mp_gap"),
    report_dir: Path = REPORT_DIR,
) -> dict[str, Any]:
    started = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()
    report_dir.mkdir(parents=True, exist_ok=True)
    audit = audit_and_load(feature_dir, raw_dir)
    targets = audit["targets"]
    features = audit["features"]
    y = audit["y"]
    y_class = (y > 0.0).astype(np.int8)
    sample_ids = audit["sample_ids"]
    row_positions = np.arange(EXPECTED_ROWS, dtype=np.int64)
    group_path = GROUPED_DIR / "chemical_system_groups.csv.gz"
    group_table = pd.read_csv(group_path)
    if group_table.dataset_row_position.to_list() != row_positions.tolist():
        raise ValueError("Chemical-system groups are reordered or incomplete")
    if group_table.sample_id.tolist() != sample_ids:
        raise ValueError("Chemical-system group IDs do not align with features/targets")
    groups = group_table.chemical_system.tolist()
    group_folds = group_table.test_fold.str.removeprefix("fold_").astype(np.int8).to_numpy()
    validate_group_folds(groups, group_folds)

    direct_random = pd.read_csv(RANDOM_DIR / "pooled_oof_predictions.csv.gz")
    direct_grouped = pd.read_csv(GROUPED_DIR / "pooled_oof_predictions.csv.gz")
    expected_random_labels = [f"fold_{int(idx)}" for idx in audit["fold_membership"]]
    expected_grouped_labels = [f"fold_{int(idx)}" for idx in group_folds]

    protocols: dict[str, dict[str, Any]] = {
        "chemical_system_grouped": {
            "folds": {
                f"fold_{fold}": {
                    "train_positions": np.flatnonzero(group_folds != fold),
                    "test_positions": np.flatnonzero(group_folds == fold),
                }
                for fold in range(5)
            },
            "fold_membership": group_folds,
            "group_labels": groups,
            "reference": direct_grouped,
            "reference_fold_labels": expected_grouped_labels,
            "reference_fold_column": "test_fold",
        },
        "official_matbench": {
            "folds": audit["folds"],
            "fold_membership": audit["fold_membership"],
            "group_labels": None,
            "reference": direct_random,
            "reference_fold_labels": expected_random_labels,
            "reference_fold_column": "fold",
        },
    }

    all_predictions: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    classification_fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    classification_summary_rows: list[dict[str, Any]] = []
    train_test_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for protocol, split_info in protocols.items():
        for feature_set, columns in audit["feature_sets"].items():
            reference = split_info["reference"]
            for fold_name in (f"fold_{i}" for i in range(5)):
                train_pos = split_info["folds"][fold_name]["train_positions"]
                test_pos = split_info["folds"][fold_name]["test_positions"]
                if len(set(train_pos) & set(test_pos)) or len(train_pos) + len(test_pos) != EXPECTED_ROWS:
                    raise ValueError(f"Invalid train/test row partition in {protocol}/{fold_name}")
                if split_info["group_labels"] is not None:
                    train_groups = {groups[int(i)] for i in train_pos}
                    test_groups = {groups[int(i)] for i in test_pos}
                    if train_groups & test_groups:
                        raise ValueError(f"Chemical-system leakage in {fold_name}")
                _validate_prediction_reference(
                    reference, targets, feature_set,
                    split_info["reference_fold_labels"], split_info["reference_fold_column"],
                )

            X = features[columns].to_numpy(dtype=np.float64, copy=True)
            oof_probability = np.full(EXPECTED_ROWS, np.nan, dtype=np.float64)
            oof_class_prediction = np.full(EXPECTED_ROWS, -1, dtype=np.int8)
            oof_combined = np.full(EXPECTED_ROWS, np.nan, dtype=np.float64)
            oof_stage2 = np.full(EXPECTED_ROWS, np.nan, dtype=np.float64)
            reference = reference[(reference.model == "random_forest") & (reference.feature_set == feature_set)]
            direct_pred = reference.y_pred.to_numpy(dtype=np.float64)

            for fold_name in (f"fold_{i}" for i in range(5)):
                train_pos = split_info["folds"][fold_name]["train_positions"]
                test_pos = split_info["folds"][fold_name]["test_positions"]
                y_train = y[train_pos]
                positive_idx = positive_training_indices(y_train)
                classifier = build_classifier()
                regressor = build_estimator("random_forest")
                fit_start = time.perf_counter()
                try:
                    classifier.fit(X[train_pos], (y_train > 0).astype(np.int8))
                    positive_probability = classifier.predict_proba(X[test_pos])[:, 1]
                    class_prediction = (positive_probability >= CLASSIFIER_CONFIG["decision_threshold"]).astype(np.int8)
                    regressor.fit(X[train_pos[positive_idx]], y_train[positive_idx])
                    combined, stage2 = combine_predictions(class_prediction, X[test_pos], regressor)
                    if np.isfinite(oof_probability[test_pos]).any() or np.isfinite(oof_combined[test_pos]).any():
                        raise ValueError("Duplicate out-of-fold prediction assignment")
                    oof_probability[test_pos] = positive_probability
                    oof_class_prediction[test_pos] = class_prediction
                    oof_combined[test_pos] = combined
                    oof_stage2[test_pos] = stage2
                    class_metric = classification_metrics(y_class[test_pos], positive_probability)
                    regression_metric = calculate_metrics(y[test_pos], combined)
                    reference_metric = calculate_metrics(y[test_pos], direct_pred[test_pos])
                    classification_fold_rows.append({
                        "protocol": protocol, "feature_set": feature_set, "fold": fold_name,
                        "train_rows": len(train_pos), "test_rows": len(test_pos),
                        "train_zero_rows": int(np.count_nonzero(y_train == 0)),
                        "train_positive_rows": len(positive_idx),
                        "test_zero_rows": int(np.count_nonzero(y[test_pos] == 0)),
                        "test_positive_rows": int(np.count_nonzero(y[test_pos] > 0)),
                        **class_metric,
                    })
                    fold_rows.append({
                        "protocol": protocol, "feature_set": feature_set, "fold": fold_name,
                        "train_rows": len(train_pos), "test_rows": len(test_pos),
                        "stage2_train_positive_rows": len(positive_idx),
                        "stage2_test_used_rows": int(np.count_nonzero(class_prediction == 1)),
                        "stage2_test_not_used_rows": int(np.count_nonzero(class_prediction == 0)),
                        "fit_runtime_seconds": round(time.perf_counter() - fit_start, 3),
                        "two_stage_mae": regression_metric["mae"],
                        "two_stage_rmse": regression_metric["rmse"],
                        "two_stage_r2": regression_metric["r2"],
                        "single_stage_mae": reference_metric["mae"],
                        "single_stage_rmse": reference_metric["rmse"],
                        "single_stage_r2": reference_metric["r2"],
                    })
                    train_test_rows.append({
                        "protocol": protocol, "feature_set": feature_set, "fold": fold_name,
                        "train_rows": len(train_pos), "train_zero_rows": int(np.count_nonzero(y_train == 0)),
                        "train_positive_rows": len(positive_idx),
                        "test_rows": len(test_pos), "test_zero_rows": int(np.count_nonzero(y[test_pos] == 0)),
                        "test_positive_rows": int(np.count_nonzero(y[test_pos] > 0)),
                        "predicted_zero_rows": int(np.count_nonzero(class_prediction == 0)),
                        "predicted_positive_rows": int(np.count_nonzero(class_prediction == 1)),
                    })
                except Exception as exc:
                    failures.append({
                        "protocol": protocol, "feature_set": feature_set, "fold": fold_name,
                        "stage": "fit_or_predict", "error_type": type(exc).__name__, "error": str(exc),
                    })
                    pd.DataFrame(failures).to_csv(report_dir / "fit_failures.csv", index=False)
                    raise RuntimeError(f"Two-stage fit failed in {protocol}/{feature_set}/{fold_name}") from exc
                finally:
                    del classifier, regressor
                    gc.collect()

            if not np.isfinite(oof_probability).all() or np.any(oof_class_prediction < 0) or not np.isfinite(oof_combined).all():
                raise ValueError(f"Incomplete or non-finite OOF predictions: {protocol}/{feature_set}")
            if np.any(oof_combined[oof_class_prediction == 0] != 0.0):
                raise ValueError("Predicted-zero class records must have exact 0 eV combined predictions")
            oof_ids = [f"mb-mp-gap-{i + 1:06d}" for i in range(EXPECTED_ROWS)]
            predictions = pd.DataFrame({
                "protocol": protocol, "feature_set": feature_set,
                "dataset_row_position": row_positions, "sample_id": oof_ids,
                "fold": [f"fold_{int(idx)}" for idx in split_info["fold_membership"]],
                "chemical_system": groups,
                "y_true": y, "class_true": y_class,
                "positive_probability": oof_probability,
                "class_prediction": oof_class_prediction,
                "stage2_regression_prediction": oof_stage2,
                "two_stage_prediction": oof_combined,
                "single_stage_rf_prediction": direct_pred,
            })
            all_predictions.append(predictions)
            cls = classification_metrics(y_class, oof_probability)
            two_stage_metrics = calculate_metrics(y, oof_combined)
            single_metrics = calculate_metrics(y, direct_pred)
            cls_folds = pd.DataFrame([
                row for row in classification_fold_rows
                if row["protocol"] == protocol and row["feature_set"] == feature_set
            ])
            reg_folds = pd.DataFrame([
                row for row in fold_rows if row["protocol"] == protocol and row["feature_set"] == feature_set
            ])
            summary_rows.append({
                "protocol": protocol, "feature_set": feature_set,
                "two_stage_pooled_mae": two_stage_metrics["mae"],
                "two_stage_pooled_rmse": two_stage_metrics["rmse"],
                "two_stage_pooled_r2": two_stage_metrics["r2"],
                "two_stage_fold_mae_mean": float(reg_folds.two_stage_mae.mean()),
                "two_stage_fold_mae_std_ddof0": float(reg_folds.two_stage_mae.std(ddof=0)),
                "two_stage_fold_rmse_mean": float(reg_folds.two_stage_rmse.mean()),
                "two_stage_fold_rmse_std_ddof0": float(reg_folds.two_stage_rmse.std(ddof=0)),
                "two_stage_fold_r2_mean": float(reg_folds.two_stage_r2.mean()),
                "two_stage_fold_r2_std_ddof0": float(reg_folds.two_stage_r2.std(ddof=0)),
                "single_stage_pooled_mae": single_metrics["mae"],
                "single_stage_pooled_rmse": single_metrics["rmse"],
                "single_stage_pooled_r2": single_metrics["r2"],
                "mae_change_two_stage_minus_single": two_stage_metrics["mae"] - single_metrics["mae"],
                "rmse_change_two_stage_minus_single": two_stage_metrics["rmse"] - single_metrics["rmse"],
                "r2_change_two_stage_minus_single": two_stage_metrics["r2"] - single_metrics["r2"],
                "predicted_zero_fraction": float(np.mean(oof_class_prediction == 0)),
                "true_zero_fraction": float(np.mean(y_class == 0)),
            })
            classification_summary_rows.append({
                "protocol": protocol, "feature_set": feature_set,
                **{f"pooled_{key}": val for key, val in cls.items()},
                "fold_accuracy_mean": float(cls_folds.accuracy.mean()),
                "fold_accuracy_std_ddof0": float(cls_folds.accuracy.std(ddof=0)),
                "fold_precision_mean": float(cls_folds.precision_positive.mean()),
                "fold_precision_std_ddof0": float(cls_folds.precision_positive.std(ddof=0)),
                "fold_recall_mean": float(cls_folds.recall_positive.mean()),
                "fold_recall_std_ddof0": float(cls_folds.recall_positive.std(ddof=0)),
                "fold_f1_mean": float(cls_folds.f1_positive.mean()),
                "fold_f1_std_ddof0": float(cls_folds.f1_positive.std(ddof=0)),
                "fold_roc_auc_mean": float(cls_folds.roc_auc.mean()),
                "fold_roc_auc_std_ddof0": float(cls_folds.roc_auc.std(ddof=0)),
            })
            del X
            gc.collect()

    prediction_frame = pd.concat(all_predictions, ignore_index=True)
    if len(prediction_frame) != 4 * EXPECTED_ROWS or prediction_frame.duplicated(
        ["protocol", "feature_set", "dataset_row_position"]
    ).any():
        raise ValueError("Pooled two-stage output has missing or duplicate sample rows")
    for _, part in prediction_frame.groupby(["protocol", "feature_set"], sort=False):
        validate_sample_alignment(part.sample_id.tolist(), part.dataset_row_position.to_numpy())
        if not np.allclose(part.y_true.to_numpy(), y, atol=1e-12, rtol=0):
            raise ValueError("Two-stage pooled output target order is misaligned")

    outputs = {
        "fold_metrics.csv": pd.DataFrame(fold_rows),
        "classification_fold_metrics.csv": pd.DataFrame(classification_fold_rows),
        "classification_summary.csv": pd.DataFrame(classification_summary_rows),
        "model_summary.csv": pd.DataFrame(summary_rows),
        "train_test_class_counts.csv": pd.DataFrame(train_test_rows),
        "pooled_oof_predictions.csv.gz": prediction_frame,
        "fit_failures.csv": pd.DataFrame(failures, columns=["protocol", "feature_set", "fold", "stage", "error_type", "error"]),
    }
    for name, frame in outputs.items():
        frame.to_csv(
            report_dir / name, index=False,
            compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None,
        )

    metadata = {
        "status": "complete", "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "rows": EXPECTED_ROWS, "target": TARGET,
        "target_classes": {
            "zero_gap": int(np.count_nonzero(y == 0)),
            "positive_gap": int(np.count_nonzero(y > 0)),
            "zero_gap_fraction": float(np.mean(y == 0)),
            "positive_gap_fraction": float(np.mean(y > 0)),
        },
        "classifier_configuration": CLASSIFIER_CONFIG,
        "regressor_configuration": {
            "n_estimators": 100, "max_depth": 20, "min_samples_leaf": 2,
            "max_features": 0.5, "n_jobs": -1, "random_state": RANDOM_SEED,
        },
        "threshold": {"value": 0.5, "source": "fixed before evaluation; sklearn positive-class probability threshold"},
        "stage2_training_rule": "Only training-fold records with gap pbe > 0 are used; membership is never based on test labels.",
        "stage2_prediction_rule": "Regressor predicts only test rows classified positive; classified-zero rows receive exact 0 eV.",
        "protocols": {
            "chemical_system_grouped": "existing five GroupKFold assignments; group isolation revalidated",
            "official_matbench": "existing five official folds; unchanged",
        },
        "feature_sets": {name: len(cols) for name, cols in audit["feature_sets"].items()},
        "excluded_sensitivity_features": audit["excluded_gsbandgap_features"],
        "fold_counts": {
            protocol: {
                name: {"train": len(split["train_positions"]), "test": len(split["test_positions"])}
                for name, split in info["folds"].items()
            }
            for protocol, info in protocols.items()
        },
        "fit_failures": failures,
        "input_hashes": {
            "features": sha256(feature_dir / "composition_features.csv.gz"),
            "targets": sha256(feature_dir / "targets.csv.gz"),
            "raw_dataset": sha256(raw_dir / "matbench_mp_gap.json.gz"),
            "official_folds": sha256(raw_dir / "matbench_v0.1_validation.json"),
            "chemical_system_groups": sha256(group_path),
            "random_fold_predictions": sha256(RANDOM_DIR / "pooled_oof_predictions.csv.gz"),
            "grouped_predictions": sha256(GROUPED_DIR / "pooled_oof_predictions.csv.gz"),
        },
        "package_versions": _versions(),
        "preprocessing": "No learned preprocessing used; models consume fixed float features.",
        "test_labels_used_for_training_or_stage_selection": False,
        "memory": {
            "feature_frame_deep_bytes": int(features.memory_usage(index=True, deep=True).sum()),
            "peak_working_set_bytes": None,
            "note": "No peak watermark captured; folds are trained sequentially and feature matrices are released between sets.",
        },
        "limitations": [
            "Zero PBE gap is treated as a distinct class although zero can reflect computational/labeling conventions, not necessarily a physically sharp material class.",
            "Threshold is fixed at 0.5 and not optimized; classification false negatives become exact-zero regression outputs.",
            "The two-stage approach uses the same composition descriptors and cannot add structural information.",
            "Grouped and official fold protocols estimate different generalization settings.",
        ],
    }
    metadata["runtime_minutes"] = round(metadata["runtime_seconds"] / 60, 3)
    _write_report(report_dir, metadata, pd.DataFrame(summary_rows), pd.DataFrame(classification_summary_rows),
                  pd.DataFrame(fold_rows), pd.DataFrame(classification_fold_rows), pd.DataFrame(train_test_rows))
    metadata["outputs"] = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in report_dir.iterdir() if path.is_file() and path.name != "evaluation_metadata.json"
    }
    (report_dir / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _write_report(
    report_dir: Path,
    metadata: dict[str, Any],
    summary: pd.DataFrame,
    class_summary: pd.DataFrame,
    folds: pd.DataFrame,
    class_folds: pd.DataFrame,
    counts: pd.DataFrame,
) -> None:
    mae_improved = bool((summary.mae_change_two_stage_minus_single < 0).all())
    rmse_worsened = bool((summary.rmse_change_two_stage_minus_single > 0).all())
    r2_worsened = bool((summary.r2_change_two_stage_minus_single < 0).all())
    lines = [
        "# Two-stage zero-gap classification and positive-gap regression", "",
        "## Experimental question and safeguards", "",
        "This experiment tests whether classifying exact-zero versus positive PBE gaps before regression improves continuous prediction. It is exploratory and uses only the saved Matbench feature matrix/targets and existing folds. The threshold was fixed at 0.5 before evaluation. Stage two is fit only on positive-gap training-fold records; test labels never determine stage-two membership. Rows classified as zero receive exactly 0 eV; rows classified positive are passed to the positive-only regressor.", "",
        f"Dataset contains {metadata['rows']:,} records: {metadata['target_classes']['zero_gap']:,} zero ({metadata['target_classes']['zero_gap_fraction']:.2%}) and {metadata['target_classes']['positive_gap']:,} positive ({metadata['target_classes']['positive_gap_fraction']:.2%}). Accuracy therefore should be read with precision/recall/F1 and the confusion matrix.", "",
        "Classifier: `RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2, max_features=0.5, class_weight='balanced', n_jobs=-1, random_state=42)`. Decision threshold: fixed 0.5. Regressor: the existing fixed Random Forest configuration (`n_estimators=100, max_depth=20, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=42`). Models have no learned preprocessing; all fits use training fold data only.", "",
        "Two protocols are reported: existing chemical-system GroupKFold as primary and existing official Matbench folds as secondary. Neither fold assignment was modified. Single-stage results are the saved RF OOF predictions from the matching protocol and feature set.", "",
        "## Classification metrics", "",
        "Confusion counts use actual class as rows and predicted class as columns, ordered `[zero, positive]`; each cell reports true zeros, false positives, false negatives, true positives. Fold metrics are in `classification_fold_metrics.csv`.", "",
        "| Protocol | Features | Accuracy | Precision+ | Recall+ | F1+ | ROC-AUC | TN | FP | FN | TP |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in class_summary.iterrows():
        lines.append(f"| {row.protocol} | {row.feature_set} | {row.pooled_accuracy:.4f} | {row.pooled_precision_positive:.4f} | {row.pooled_recall_positive:.4f} | {row.pooled_f1_positive:.4f} | {row.pooled_roc_auc:.4f} | {int(row.pooled_true_zero)} | {int(row.pooled_false_positive)} | {int(row.pooled_false_negative)} | {int(row.pooled_true_positive)} |")
    lines += ["", "## Combined continuous prediction versus single-stage RF", "", "Pooled metrics use one OOF prediction per record. Fold means and population SDs (ddof=0) are in `model_summary.csv`; detailed fold comparisons are in `fold_metrics.csv`. Negative MAE/RMSE change means the two-stage result improves on direct regression.", "", "| Protocol | Features | Two-stage MAE | Single RF MAE | Delta MAE | Two-stage RMSE | Single RF RMSE | Delta RMSE | Two-stage R2 | Single RF R2 | Delta R2 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, row in summary.iterrows():
        lines.append(f"| {row.protocol} | {row.feature_set} | {row.two_stage_pooled_mae:.4f} | {row.single_stage_pooled_mae:.4f} | {row.mae_change_two_stage_minus_single:+.4f} | {row.two_stage_pooled_rmse:.4f} | {row.single_stage_pooled_rmse:.4f} | {row.rmse_change_two_stage_minus_single:+.4f} | {row.two_stage_pooled_r2:.4f} | {row.single_stage_pooled_r2:.4f} | {row.r2_change_two_stage_minus_single:+.4f} |")
    lines += ["", "## Fold-level continuous scores", "", "| Protocol | Features | Fold | Test rows | Stage-2 train positives | Stage-2 test rows used | Two-stage MAE / RMSE / R2 | Single-stage MAE / RMSE / R2 |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, row in folds.iterrows():
        lines.append(f"| {row.protocol} | {row.feature_set} | {row.fold} | {int(row.test_rows):,} | {int(row.stage2_train_positive_rows):,} | {int(row.stage2_test_used_rows):,} | {row.two_stage_mae:.4f} / {row.two_stage_rmse:.4f} / {row.two_stage_r2:.4f} | {row.single_stage_mae:.4f} / {row.single_stage_rmse:.4f} / {row.single_stage_r2:.4f} |")
    lines += ["", "## Fold class composition", "", "| Protocol | Features | Fold | Train zero / positive | Test zero / positive | Predicted zero / positive |", "|---|---|---|---:|---:|---:|"]
    for _, row in counts.iterrows():
        lines.append(f"| {row.protocol} | {row.feature_set} | {row.fold} | {int(row.train_zero_rows):,} / {int(row.train_positive_rows):,} | {int(row.test_zero_rows):,} / {int(row.test_positive_rows):,} | {int(row.predicted_zero_rows):,} / {int(row.predicted_positive_rows):,} |")
    lines += ["", "## Interpretation and limitations", "", "A useful hurdle model must improve the combined continuous scores, not merely classify the zero class. False negatives force a positive true gap to exactly zero; false positives route zero-gap records to regression. The exact-zero category is a modeling convention for PBE labels and may not represent a physically sharp binary distinction. Class weights and the fixed threshold affect this tradeoff; neither was tuned on held-out data.", "", "## Recommendation", "", ("The two-stage design lowers MAE in every protocol/feature combination, but it also increases RMSE and lowers R2 in every combination. This is a mixed tradeoff, not a general improvement. Keep direct RF as the default unless exact-zero decisions or MAE are the primary operational objective; this fixed experiment does not justify replacing direct regression broadly." if mae_improved and rmse_worsened and r2_worsened else "The results are mixed across protocols or metrics; do not claim a general advantage without a predeclared application-specific loss function and further validation."), "", "No feature/target/fold files were modified. See `evaluation_metadata.json` for hashes, package versions, configurations, class prevalence, and run status. Predictions retain every sample ID and provide both classifier and combined-stage outputs.", ""]
    (report_dir / "two_stage_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/matbench_mp_gap"))
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    print(json.dumps(run_two_stage_experiment(
        feature_dir=args.feature_dir, raw_dir=args.raw_dir, report_dir=args.report_dir
    ), indent=2))


if __name__ == "__main__":
    main()
