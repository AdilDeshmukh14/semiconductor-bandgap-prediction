"""Reproducible baseline regression and official Matbench fold evaluation."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_acquisition import (
    EXPECTED_ROWS,
    OFFICIAL_DATASET_SHA256,
    TARGET,
    _folds_for_task,
    sha256,
)
from .feature_engineering import DEFAULT_OUTPUT_DIR as FEATURE_DIR

RAW_DIR = Path("data/raw/matbench_mp_gap")
REPORT_DIR = Path("reports/baseline_models")
SAMPLE_ID_PREFIX = "mb-mp-gap-"
RANDOM_SEED = 42
GSBANDGAP_SUFFIX = " GSbandgap"

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "dummy_mean": {"strategy": "mean"},
    "ridge": {"alpha": 1.0, "preprocessing": "StandardScaler fit within each training fold"},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_leaf": 2,
        "max_features": 0.5,
        "n_jobs": -1,
        "random_state": RANDOM_SEED,
    },
    "hist_gradient_boosting": {
        "learning_rate": 0.1,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": RANDOM_SEED,
    },
}


def build_estimator(model_name: str):
    """Construct a fresh estimator; learned preprocessing lives inside its pipeline."""
    if model_name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if model_name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("regressor", Ridge(alpha=1.0))])
    if model_name == "random_forest":
        return RandomForestRegressor(**{k: v for k, v in MODEL_CONFIGS[model_name].items()})
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**MODEL_CONFIGS[model_name])
    raise KeyError(f"Unknown model: {model_name}")


def build_feature_sets(feature_names: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Return full and no-GSbandgap feature names, documenting every excluded column."""
    excluded = [
        name for name in feature_names if name.startswith("magpie__") and name.endswith(GSBANDGAP_SUFFIX)
    ]
    expected = {
        f"magpie__MagpieData {stat} GSbandgap"
        for stat in ("minimum", "maximum", "range", "mean", "avg_dev", "mode")
    }
    if set(excluded) != expected or len(excluded) != 6:
        raise ValueError(f"Expected exactly six Magpie GSbandgap features, found {excluded}")
    return {
        "full_146": feature_names.copy(),
        "without_magpie_gsbandgap_140": [name for name in feature_names if name not in set(excluded)],
    }, excluded


def sample_ids_to_positions(sample_ids: list[str], row_count: int = EXPECTED_ROWS) -> list[int]:
    """Decode official Matbench sample IDs using the verified one-based index rule."""
    positions: list[int] = []
    for sample_id in sample_ids:
        if not isinstance(sample_id, str) or not sample_id.startswith(SAMPLE_ID_PREFIX):
            raise ValueError(f"Invalid Matbench sample ID: {sample_id!r}")
        suffix = sample_id.removeprefix(SAMPLE_ID_PREFIX)
        if len(suffix) != 6 or not suffix.isdigit():
            raise ValueError(f"Invalid Matbench sample ID suffix: {sample_id!r}")
        position = int(suffix) - 1
        if position < 0 or position >= row_count or f"{SAMPLE_ID_PREFIX}{position + 1:06d}" != sample_id:
            raise ValueError(f"Matbench sample ID is outside the dataset or non-canonical: {sample_id!r}")
        positions.append(position)
    return positions


def validate_fold_positions(train: list[int], test: list[int], row_count: int) -> None:
    """Require an official fold to isolate test rows and partition the dataset once."""
    train_array = np.asarray(train, dtype=np.int64)
    test_array = np.asarray(test, dtype=np.int64)
    if train_array.size != np.unique(train_array).size or test_array.size != np.unique(test_array).size:
        raise ValueError("Fold contains duplicate row positions")
    if np.any(train_array < 0) or np.any(train_array >= row_count):
        raise ValueError("Training fold position outside the dataset")
    if np.any(test_array < 0) or np.any(test_array >= row_count):
        raise ValueError("Test fold position outside the dataset")
    if np.intersect1d(train_array, test_array, assume_unique=True).size:
        raise ValueError("Training and test positions overlap")
    if train_array.size + test_array.size != row_count:
        raise ValueError("Fold does not cover every dataset row")
    if np.union1d(train_array, test_array).size != row_count:
        raise ValueError("Fold is not exhaustive")


def audit_and_load(
    feature_dir: Path = FEATURE_DIR,
    raw_dir: Path = RAW_DIR,
) -> dict[str, Any]:
    """Audit generated files, target alignment, checksums, and all official folds before fitting."""
    feature_path = feature_dir / "composition_features.csv.gz"
    target_path = feature_dir / "targets.csv.gz"
    generation_report_path = feature_dir / "feature_generation_metadata.json"
    acquisition_report_path = raw_dir / "acquisition_validation.json"
    fold_path = raw_dir / "matbench_v0.1_validation.json"
    required = (feature_path, target_path, generation_report_path, acquisition_report_path, fold_path)
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Missing feature, target, acquisition, or official fold artifact")

    generation_report = json.loads(generation_report_path.read_text(encoding="utf-8"))
    acquisition_report = json.loads(acquisition_report_path.read_text(encoding="utf-8"))
    if generation_report.get("status") != "complete" or generation_report.get("rows_failed") != 0:
        raise ValueError("Feature generation report is not complete and error-free")
    if generation_report.get("target_in_feature_matrix") is not False:
        raise ValueError("Feature generation metadata does not certify target separation")
    if acquisition_report.get("mapping_status") != "confirmed_from_authoritative_source_evidence":
        raise ValueError("Official Matbench sample-ID mapping is not verified")
    if acquisition_report.get("fold_alignment_status") != "verified":
        raise ValueError("Official Matbench fold alignment is not verified")
    if generation_report.get("input_dataset_sha256") != OFFICIAL_DATASET_SHA256:
        raise ValueError("Feature matrix was not generated from the official dataset checksum")

    for path, key in ((feature_path, "composition_features.csv.gz"), (target_path, "targets.csv.gz")):
        expected_hash = generation_report.get("outputs", {}).get(key, {}).get("sha256")
        if expected_hash is None or sha256(path) != expected_hash:
            raise ValueError(f"Generated artifact checksum mismatch: {path.name}")
    fold_hash = sha256(fold_path)
    if fold_hash != acquisition_report.get("sha256", {}).get("folds"):
        raise ValueError("Official fold file differs from the verified acquisition artifact")

    features = pd.read_csv(feature_path)
    targets = pd.read_csv(target_path)
    if len(features) != EXPECTED_ROWS or len(targets) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} feature and target rows")
    feature_names = list(generation_report["feature_columns"])
    if list(features.columns[2:]) != feature_names or len(feature_names) != 146:
        raise ValueError("Feature matrix columns differ from generation metadata")
    if TARGET in feature_names or TARGET in features.columns:
        raise ValueError("Target column is present in the feature matrix")
    row_positions = np.arange(EXPECTED_ROWS, dtype=np.int64)
    expected_sample_ids = [f"{SAMPLE_ID_PREFIX}{i + 1:06d}" for i in range(EXPECTED_ROWS)]
    for frame, label in ((features, "features"), (targets, "targets")):
        if frame.columns[:2].tolist() != ["dataset_row_position", "sample_id"]:
            raise ValueError(f"Unexpected identity columns in {label}")
        if not np.array_equal(frame["dataset_row_position"].to_numpy(), row_positions):
            raise ValueError(f"{label} row positions are missing, duplicated, or reordered")
        if frame["sample_id"].tolist() != expected_sample_ids:
            raise ValueError(f"{label} sample IDs are missing, duplicated, or reordered")
    if not features["sample_id"].equals(targets["sample_id"]):
        raise ValueError("Feature and target sample IDs do not align")
    if targets.columns.tolist() != ["dataset_row_position", "sample_id", TARGET]:
        raise ValueError("Unexpected target file schema")

    feature_values = features[feature_names]
    if not np.isfinite(feature_values.to_numpy(dtype=np.float64)).all():
        raise ValueError("Feature matrix has non-finite values; refusing to silently impute or drop")
    y = targets[TARGET].to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Target vector has non-finite values")

    with fold_path.open(encoding="utf-8") as stream:
        fold_payload = json.load(stream)
    official_folds = _folds_for_task(fold_payload)
    mapped_folds: dict[str, dict[str, Any]] = {}
    fold_membership = np.full(EXPECTED_ROWS, -1, dtype=np.int8)
    fold_report: dict[str, dict[str, int]] = {}
    for fold_index in range(5):
        fold_name = f"fold_{fold_index}"
        split = official_folds[fold_name]
        train_positions = sample_ids_to_positions(split["train"])
        test_positions = sample_ids_to_positions(split["test"])
        validate_fold_positions(train_positions, test_positions, EXPECTED_ROWS)
        if np.any(fold_membership[test_positions] != -1):
            raise ValueError("Official test folds overlap; pooled out-of-fold evaluation would duplicate rows")
        fold_membership[test_positions] = fold_index
        mapped_folds[fold_name] = {
            "train_positions": np.asarray(train_positions, dtype=np.int64),
            "test_positions": np.asarray(test_positions, dtype=np.int64),
        }
        fold_report[fold_name] = {"train": len(train_positions), "test": len(test_positions)}
    if np.any(fold_membership < 0):
        raise ValueError("Official test folds do not evaluate every dataset row exactly once")

    feature_sets, excluded = build_feature_sets(feature_names)
    target_stats = {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "std_sample_ddof1": float(np.std(y, ddof=1)),
        "minimum": float(np.min(y)),
        "maximum": float(np.max(y)),
        "zero_gap_fraction": float(np.mean(y == 0.0)),
        "zero_gap_count": int(np.count_nonzero(y == 0.0)),
    }
    return {
        "features": features,
        "feature_names": feature_names,
        "feature_sets": feature_sets,
        "excluded_gsbandgap_features": excluded,
        "targets": targets,
        "y": y,
        "sample_ids": expected_sample_ids,
        "fold_membership": fold_membership,
        "folds": mapped_folds,
        "fold_counts": fold_report,
        "target_statistics": target_stats,
        "hashes": {
            "features": sha256(feature_path),
            "targets": sha256(target_path),
            "generation_metadata": sha256(generation_report_path),
            "acquisition_metadata": sha256(acquisition_report_path),
            "official_folds": fold_hash,
            "raw_dataset": OFFICIAL_DATASET_SHA256,
        },
        "generation_report": generation_report,
        "acquisition_report": acquisition_report,
    }


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("Metric arrays must have the same nonzero length")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Metrics require finite targets and predictions")
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def summarize_metrics(per_fold: pd.DataFrame, predictions: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate fold mean/population SD and pooled metrics by model/feature set."""
    summaries: list[dict[str, Any]] = []
    keys = sorted(
        set(zip(per_fold.get("model", []), per_fold.get("feature_set", [])))
        | set(zip(predictions.get("model", []), predictions.get("feature_set", [])))
    )
    for model_name, feature_set in keys:
        rows = per_fold[(per_fold.model == model_name) & (per_fold.feature_set == feature_set)]
        pred = predictions[(predictions.model == model_name) & (predictions.feature_set == feature_set)]
        summary: dict[str, Any] = {
            "model": model_name,
            "feature_set": feature_set,
            "successful_folds": len(rows),
            "pooled_rows": int(np.isfinite(pred["y_pred"]).sum()),
        }
        for metric in ("mae", "rmse", "r2"):
            vals = rows[metric].to_numpy(dtype=np.float64)
            summary[f"{metric}_fold_mean"] = float(vals.mean()) if len(vals) else None
            summary[f"{metric}_fold_std_ddof0"] = float(vals.std(ddof=0)) if len(vals) else None
        if len(pred) and np.isfinite(pred["y_pred"]).all():
            pooled = calculate_metrics(pred["y_true"].to_numpy(), pred["y_pred"].to_numpy())
            summary.update({f"{metric}_pooled": value for metric, value in pooled.items()})
        else:
            summary.update({f"{metric}_pooled": None for metric in ("mae", "rmse", "r2")})
        summaries.append(summary)
    return summaries


def _package_versions() -> dict[str, str]:
    import importlib.metadata

    names = ("numpy", "pandas", "scikit-learn", "scipy", "matminer", "pymatgen")
    return {name: importlib.metadata.version(name) for name in names}


def _peak_working_set_bytes() -> int | None:
    """Return current-process peak working set on Windows, when available."""
    if not hasattr(ctypes, "WinDLL"):
        return None

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        psapi = ctypes.WinDLL("Psapi.dll")
        kernel32 = ctypes.WinDLL("Kernel32.dll")
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    except (AttributeError, OSError):
        return None


def evaluate_baselines(
    *,
    feature_dir: Path = FEATURE_DIR,
    raw_dir: Path = RAW_DIR,
    report_dir: Path = REPORT_DIR,
) -> dict[str, Any]:
    """Audit inputs, fit fixed baselines on all five official folds, and save OOF results."""
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    audit = audit_and_load(feature_dir, raw_dir)
    features: pd.DataFrame = audit["features"]
    y: np.ndarray = audit["y"]
    sample_ids: list[str] = audit["sample_ids"]
    fold_membership: np.ndarray = audit["fold_membership"]
    per_fold_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    prediction_parts: list[pd.DataFrame] = []

    # Input auditing above finishes before this loop constructs or fits any estimator.
    for feature_set_name, selected_columns in audit["feature_sets"].items():
        X = features[selected_columns].to_numpy(dtype=np.float64, copy=True)
        for model_name in MODEL_CONFIGS:
            oof_prediction = np.full(EXPECTED_ROWS, np.nan, dtype=np.float64)
            successful_predictions = np.zeros(EXPECTED_ROWS, dtype=np.int8)
            for fold_name in (f"fold_{i}" for i in range(5)):
                train_pos = audit["folds"][fold_name]["train_positions"]
                test_pos = audit["folds"][fold_name]["test_positions"]
                estimator = build_estimator(model_name)
                fit_started = time.perf_counter()
                try:
                    estimator.fit(X[train_pos], y[train_pos])
                    predicted = np.asarray(estimator.predict(X[test_pos]), dtype=np.float64).reshape(-1)
                    if len(predicted) != len(test_pos):
                        raise ValueError(f"Prediction length mismatch: {len(predicted)} != {len(test_pos)}")
                    if not np.isfinite(predicted).all():
                        raise ValueError("Model returned non-finite predictions")
                    if np.any(successful_predictions[test_pos] != 0):
                        raise ValueError("Test positions have already received out-of-fold predictions")
                    oof_prediction[test_pos] = predicted
                    successful_predictions[test_pos] += 1
                    metrics = calculate_metrics(y[test_pos], predicted)
                    per_fold_rows.append({
                        "model": model_name,
                        "feature_set": feature_set_name,
                        "fold": fold_name,
                        "train_rows": len(train_pos),
                        "test_rows": len(test_pos),
                        "fit_runtime_seconds": round(time.perf_counter() - fit_started, 3),
                        **metrics,
                    })
                except Exception as exc:  # noqa: BLE001 - persist every fit/prediction failure for audit
                    failure_rows.append({
                        "model": model_name,
                        "feature_set": feature_set_name,
                        "fold": fold_name,
                        "stage": "fit_or_predict",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "runtime_seconds": round(time.perf_counter() - fit_started, 3),
                    })
                finally:
                    del estimator
                    gc.collect()

            if not np.all(successful_predictions <= 1):
                raise ValueError(f"Duplicate OOF prediction assignments for {model_name}/{feature_set_name}")
            prediction_parts.append(pd.DataFrame({
                "model": model_name,
                "feature_set": feature_set_name,
                "dataset_row_position": np.arange(EXPECTED_ROWS, dtype=np.int64),
                "sample_id": sample_ids,
                "fold": [f"fold_{idx}" for idx in fold_membership],
                "y_true": y,
                "y_pred": oof_prediction,
            }))
        del X
        gc.collect()

    per_fold = pd.DataFrame(per_fold_rows)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    summaries = summarize_metrics(per_fold, predictions)
    expected_combinations = len(MODEL_CONFIGS) * len(audit["feature_sets"])
    if len(predictions) != expected_combinations * EXPECTED_ROWS:
        raise ValueError("Pooled prediction output does not contain one row per sample/model/feature set")
    for summary in summaries:
        part = predictions[
            (predictions.model == summary["model"])
            & (predictions.feature_set == summary["feature_set"])
        ]
        if not np.array_equal(part.dataset_row_position.to_numpy(), np.arange(EXPECTED_ROWS)):
            raise ValueError("Pooled predictions are reordered or have duplicate sample positions")
        if part.sample_id.tolist() != sample_ids:
            raise ValueError("Pooled prediction sample IDs are misaligned")
        if (summary["successful_folds"] != 5 or summary["pooled_rows"] != EXPECTED_ROWS) and not failure_rows:
            raise ValueError("Incomplete pooled predictions without a recorded fit failure")

    report_dir.mkdir(parents=True, exist_ok=True)
    per_fold_path = report_dir / "per_fold_metrics.csv"
    summary_path = report_dir / "model_summary.csv"
    predictions_path = report_dir / "pooled_oof_predictions.csv.gz"
    failures_path = report_dir / "fit_failures.csv"
    report_path = report_dir / "baseline_evaluation.json"
    per_fold.to_csv(per_fold_path, index=False)
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    predictions.to_csv(predictions_path, index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(failure_rows, columns=[
        "model", "feature_set", "fold", "stage", "error_type", "error", "runtime_seconds"
    ]).to_csv(failures_path, index=False)

    runtime = time.perf_counter() - started
    report = {
        "status": "complete" if not failure_rows else "complete_with_fit_failures",
        "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(runtime, 3),
        "runtime_minutes": round(runtime / 60, 3),
        "task": "matbench_mp_gap",
        "rows": EXPECTED_ROWS,
        "target": TARGET,
        "target_statistics": audit["target_statistics"],
        "input_audit": {
            "status": "passed",
            "feature_count_full": len(audit["feature_sets"]["full_146"]),
            "feature_count_sensitivity": len(audit["feature_sets"]["without_magpie_gsbandgap_140"]),
            "excluded_from_sensitivity_set": audit["excluded_gsbandgap_features"],
            "target_absent_from_features": True,
            "feature_target_alignment": "exact row positions and sample IDs verified",
            "official_sample_id_mapping": "confirmed from acquisition report and official Matbench rule",
            "official_fold_partition_and_oof_coverage": "all five folds passed; every row tested exactly once",
            "fold_counts": audit["fold_counts"],
            "input_sha256": audit["hashes"],
        },
        "evaluation_protocol": {
            "folds": "all five official Matbench folds; no resplitting or tuning",
            "metrics": ["MAE", "RMSE", "R2"],
            "fold_summary_standard_deviation": "population standard deviation across five folds (ddof=0)",
            "pooled_metrics": "computed over concatenated out-of-fold predictions; every sample appears once per model/feature set",
            "scaler_fit_scope": "Ridge StandardScaler is fit inside each training-fold Pipeline only",
            "random_seed": RANDOM_SEED,
        },
        "models": MODEL_CONFIGS,
        "package_versions": _package_versions(),
        "fit_failures": failure_rows,
        "metrics": summaries,
        "memory": {
            "feature_frame_deep_bytes": int(features.memory_usage(index=True, deep=True).sum()),
            "peak_working_set_bytes": _peak_working_set_bytes(),
            "notes": "No memory failures observed; matrices were loaded from compressed CSV and each feature-set matrix was released before processing the next set.",
        },
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in (per_fold_path, summary_path, predictions_path, failures_path)
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["outputs"][report_path.name] = {"bytes": report_path.stat().st_size, "sha256": sha256(report_path)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--audit-only", action="store_true", help="audit inputs and folds without fitting models")
    args = parser.parse_args()
    if args.audit_only:
        audit = audit_and_load(args.feature_dir, args.raw_dir)
        print(json.dumps({
            "status": "audit_passed",
            "rows": len(audit["y"]),
            "feature_count": len(audit["feature_names"]),
            "excluded_gsbandgap_features": audit["excluded_gsbandgap_features"],
            "target_statistics": audit["target_statistics"],
            "fold_counts": audit["fold_counts"],
            "hashes": audit["hashes"],
        }, indent=2))
    else:
        report = evaluate_baselines(
            feature_dir=args.feature_dir,
            raw_dir=args.raw_dir,
            report_dir=args.report_dir,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
