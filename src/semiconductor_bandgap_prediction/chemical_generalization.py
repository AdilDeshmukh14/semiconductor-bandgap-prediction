"""Chemical-system grouped cross-validation for Matbench mp_gap."""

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
from pymatgen.core import Structure
from sklearn.model_selection import GroupKFold

from .baseline_models import (
    MODEL_CONFIGS,
    audit_and_load,
    build_estimator,
    calculate_metrics,
)
from .baseline_models import (
    REPORT_DIR as RANDOM_REPORT_DIR,
)
from .data_acquisition import EXPECTED_ROWS, TARGET, sha256
from .feature_engineering import DEFAULT_RAW_DIR, iter_split_json_records

REPORT_DIR = Path("reports/chemical_generalization")
SIZE_BINS = ((1, 1, "singleton"), (2, 4, "2-4"), (5, 9, "5-9"), (10, None, "10+"))


def chemical_system_from_structure(payload: dict[str, Any]) -> str:
    """Return sorted unique element symbols from a serialized crystal structure."""
    structure = Structure.from_dict(payload)
    symbols = sorted({element.symbol for element in structure.composition.elements})
    if not symbols:
        raise ValueError("Structure has no elements")
    return "-".join(symbols)


def derive_chemical_systems(raw_path: Path, *, limit: int | None = None) -> list[str]:
    """Derive one target-blind chemical-system key per raw dataset row, in source order."""
    groups: list[str] = []
    for position, row in enumerate(iter_split_json_records(raw_path)):
        if limit is not None and position >= limit:
            break
        if len(row) != 2:
            raise ValueError(f"Unexpected raw row schema at position {position}: {len(row)} columns")
        groups.append(chemical_system_from_structure(row[0]))
    return groups


def assign_group_folds(groups: list[str], n_splits: int = 5) -> np.ndarray:
    """Use deterministic GroupKFold to balance row counts without consulting targets."""
    if len(groups) < n_splits or len(set(groups)) < n_splits:
        raise ValueError("Need at least n_splits records and unique chemical systems")
    assignments = np.full(len(groups), -1, dtype=np.int8)
    splitter = GroupKFold(n_splits=n_splits)
    placeholder = np.zeros((len(groups), 1), dtype=np.uint8)
    for fold, (_, test_pos) in enumerate(splitter.split(placeholder, groups=groups)):
        if np.any(assignments[test_pos] != -1):
            raise ValueError("A row was assigned to multiple test folds")
        assignments[test_pos] = fold
    if np.any(assignments < 0):
        raise ValueError("Some rows were not assigned to a test fold")
    return assignments


def validate_group_folds(groups: list[str], assignments: np.ndarray, n_splits: int = 5) -> None:
    """Require exhaustive sample coverage and zero chemical-system leakage per fold."""
    if len(groups) != len(assignments) or np.any(assignments < 0) or np.any(assignments >= n_splits):
        raise ValueError("Fold assignments do not cover all valid sample positions")
    for fold in range(n_splits):
        test = assignments == fold
        train = ~test
        if not test.any() or not train.any():
            raise ValueError(f"Fold {fold} has an empty partition")
        if set(np.asarray(groups, dtype=object)[train]) & set(np.asarray(groups, dtype=object)[test]):
            raise ValueError(f"Chemical-system leakage in fold {fold}")


def validate_sample_alignment(sample_ids: list[str], row_positions: np.ndarray) -> None:
    """Check the official one-based, zero-padded ID against every zero-based row position."""
    positions = np.asarray(row_positions, dtype=np.int64)
    if len(sample_ids) != len(positions) or not np.array_equal(positions, np.arange(len(positions))):
        raise ValueError("Sample IDs and row-position values are incomplete or reordered")
    expected = [f"mb-mp-gap-{position + 1:06d}" for position in positions]
    if sample_ids != expected:
        raise ValueError("Sample IDs do not match the official row-position mapping")


def _bin_name(size: int) -> str:
    for low, high, label in SIZE_BINS:
        if size >= low and (high is None or size <= high):
            return label
    raise ValueError(f"No chemical-system size bin for size {size}")


def _package_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scikit-learn", "pymatgen", "matminer", "scipy")
    return {name: importlib.metadata.version(name) for name in names}


def evaluate_chemical_generalization(
    *,
    feature_dir: Path,
    raw_dir: Path = DEFAULT_RAW_DIR,
    report_dir: Path = REPORT_DIR,
    random_report_dir: Path = RANDOM_REPORT_DIR,
) -> dict[str, Any]:
    started_utc = datetime.now(UTC).isoformat()
    timer = time.perf_counter()
    audit = audit_and_load(feature_dir, raw_dir)
    raw_path = raw_dir / "matbench_mp_gap.json.gz"
    groups = derive_chemical_systems(raw_path)
    if len(groups) != EXPECTED_ROWS:
        raise ValueError(f"Derived {len(groups)} groups; expected {EXPECTED_ROWS}")
    assignments = assign_group_folds(groups)
    validate_group_folds(groups, assignments)
    group_sizes = pd.Series(groups).value_counts(sort=False)
    group_size_by_row = np.fromiter((int(group_sizes[group]) for group in groups), dtype=np.int32)
    size_bin_by_row = np.asarray([_bin_name(size) for size in group_size_by_row], dtype=object)

    report_dir.mkdir(parents=True, exist_ok=True)
    ids = audit["sample_ids"]
    validate_sample_alignment(ids, np.arange(EXPECTED_ROWS, dtype=np.int64))
    group_assignments = pd.DataFrame({
        "dataset_row_position": np.arange(EXPECTED_ROWS, dtype=np.int64),
        "sample_id": ids,
        "chemical_system": groups,
        "chemical_system_size": group_size_by_row,
        "group_size_bin": size_bin_by_row,
        "test_fold": [f"fold_{int(fold)}" for fold in assignments],
    })
    group_assignment_path = report_dir / "chemical_system_groups.csv.gz"
    group_assignments.to_csv(group_assignment_path, index=False, compression={"method": "gzip", "mtime": 0})

    features = audit["features"]
    y = audit["y"]
    feature_sets = audit["feature_sets"]
    per_fold: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    subgroup_rows: list[dict[str, Any]] = []
    fit_failures: list[dict[str, Any]] = []
    for feature_set, columns in feature_sets.items():
        X = features[columns].to_numpy(dtype=np.float64, copy=True)
        for model_name in MODEL_CONFIGS:
            oof = np.full(EXPECTED_ROWS, np.nan, dtype=np.float64)
            for fold in range(5):
                test_pos = np.flatnonzero(assignments == fold)
                train_pos = np.flatnonzero(assignments != fold)
                if set(np.asarray(groups, dtype=object)[train_pos]) & set(np.asarray(groups, dtype=object)[test_pos]):
                    raise ValueError(f"Group leakage detected immediately before fitting fold {fold}")
                estimator = build_estimator(model_name)
                fit_start = time.perf_counter()
                try:
                    estimator.fit(X[train_pos], y[train_pos])
                    prediction = np.asarray(estimator.predict(X[test_pos]), dtype=np.float64).reshape(-1)
                    if len(prediction) != len(test_pos) or not np.isfinite(prediction).all():
                        raise ValueError("Prediction length mismatch or non-finite prediction")
                    if np.isfinite(oof[test_pos]).any():
                        raise ValueError("Duplicate OOF prediction assignment")
                    oof[test_pos] = prediction
                    per_fold.append({
                        "model": model_name,
                        "feature_set": feature_set,
                        "fold": f"fold_{fold}",
                        "train_rows": len(train_pos),
                        "test_rows": len(test_pos),
                        "train_groups": len(set(np.asarray(groups, dtype=object)[train_pos])),
                        "test_groups": len(set(np.asarray(groups, dtype=object)[test_pos])),
                        "zero_gap_test_rows": int(np.count_nonzero(y[test_pos] == 0)),
                        "fit_runtime_seconds": round(time.perf_counter() - fit_start, 3),
                        **calculate_metrics(y[test_pos], prediction),
                    })
                except Exception as exc:  # noqa: BLE001 - failures are recorded in the audit outputs
                    fit_failures.append({
                        "model": model_name, "feature_set": feature_set, "fold": f"fold_{fold}",
                        "stage": "fit_or_predict", "error_type": type(exc).__name__, "error": str(exc),
                    })
                finally:
                    del estimator
                    gc.collect()
            predictions.append(pd.DataFrame({
                "model": model_name,
                "feature_set": feature_set,
                "dataset_row_position": np.arange(EXPECTED_ROWS, dtype=np.int64),
                "sample_id": ids,
                "chemical_system": groups,
                "chemical_system_size": group_size_by_row,
                "group_size_bin": size_bin_by_row,
                "test_fold": [f"fold_{int(fold)}" for fold in assignments],
                "y_true": y,
                "y_pred": oof,
            }))
            pred_frame = predictions[-1]
            for stratum, mask in (
                ("zero_gap", y == 0),
                ("positive_gap", y > 0),
                *((label, size_bin_by_row == label) for _, _, label in SIZE_BINS),
            ):
                valid = mask & np.isfinite(oof)
                if valid.any():
                    stratum_metrics = calculate_metrics(y[valid], oof[valid])
                    if np.unique(y[valid]).size < 2:
                        stratum_metrics["r2"] = None
                    subgroup_rows.append({
                        "model": model_name, "feature_set": feature_set,
                        "stratum": stratum, "rows": int(valid.sum()),
                        "unique_groups": int(pred_frame.loc[valid, "chemical_system"].nunique()),
                        **stratum_metrics,
                    })
        del X
        gc.collect()

    per_fold_frame = pd.DataFrame(per_fold)
    oof_frame = pd.concat(predictions, ignore_index=True)
    if len(oof_frame) != 8 * EXPECTED_ROWS or oof_frame.duplicated(["model", "feature_set", "dataset_row_position"]).any():
        raise ValueError("OOF rows are incomplete or duplicated")
    for _, part in oof_frame.groupby(["model", "feature_set"], sort=False):
        if not np.array_equal(part["dataset_row_position"].to_numpy(), np.arange(EXPECTED_ROWS)):
            raise ValueError("OOF sample order/alignment mismatch")

    group_distribution = group_sizes.value_counts().sort_index()
    fold_distribution = []
    for fold in range(5):
        mask = assignments == fold
        fold_distribution.append({
            "fold": f"fold_{fold}", "test_rows": int(mask.sum()),
            "test_groups": len(set(np.asarray(groups, dtype=object)[mask])),
            "zero_gap_rows": int(np.count_nonzero(y[mask])),
            "zero_gap_fraction": float(np.mean(y[mask] == 0)),
            "positive_gap_rows": int(np.count_nonzero(y[mask] > 0)),
            "mean_group_size": float(group_size_by_row[mask].mean()),
        })

    random_summary = pd.read_csv(random_report_dir / "model_summary.csv")
    grouped_summary: list[dict[str, Any]] = []
    for (model_name, feature_set), part in oof_frame.groupby(["model", "feature_set"], sort=False):
        fold_part = per_fold_frame[(per_fold_frame.model == model_name) & (per_fold_frame.feature_set == feature_set)]
        finite = np.isfinite(part.y_pred.to_numpy())
        metrics = calculate_metrics(part.y_true.to_numpy()[finite], part.y_pred.to_numpy()[finite]) if finite.any() else {"mae": None, "rmse": None, "r2": None}
        random_row = random_summary[(random_summary.model == model_name) & (random_summary.feature_set == feature_set)].iloc[0]
        grouped_summary.append({
            "model": model_name, "feature_set": feature_set,
            "successful_folds": len(fold_part), "pooled_rows": int(finite.sum()),
            **{f"{key}_fold_mean": float(fold_part[key].mean()) for key in ("mae", "rmse", "r2")},
            **{f"{key}_fold_std_ddof0": float(fold_part[key].std(ddof=0)) for key in ("mae", "rmse", "r2")},
            **{f"{key}_pooled": value for key, value in metrics.items()},
            **{f"{key}_random_pooled": float(random_row[f"{key}_pooled"]) for key in ("mae", "rmse", "r2")},
        })

    paths = {
        "per_fold_metrics.csv": pd.DataFrame(per_fold),
        "grouped_model_summary.csv": pd.DataFrame(grouped_summary),
        "pooled_oof_predictions.csv.gz": oof_frame,
        "chemical_system_group_metrics.csv": pd.DataFrame(subgroup_rows),
        "chemical_system_groups.csv.gz": group_assignments,
        "fit_failures.csv": pd.DataFrame(fit_failures, columns=["model", "feature_set", "fold", "stage", "error_type", "error"]),
    }
    for filename, frame in paths.items():
        frame.to_csv(report_dir / filename, index=False, compression={"method": "gzip", "mtime": 0} if filename.endswith(".gz") else None)
    runtime = time.perf_counter() - timer
    metadata = {
        "status": "complete" if not fit_failures else "complete_with_fit_failures",
        "started_utc": started_utc, "completed_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(runtime, 3), "runtime_minutes": round(runtime / 60, 3),
        "rows": EXPECTED_ROWS, "target": TARGET,
        "group_definition": "sorted unique element symbols present in each original crystal structure; hyphen-joined; target-blind",
        "group_count": len(group_sizes),
        "group_size_distribution_records_by_group_size": {str(int(k)): int(v) for k, v in group_distribution.items()},
        "group_size_quantiles": {str(q): float(group_sizes.quantile(q)) for q in (0, .25, .5, .75, .9, .99, 1)},
        "group_size_max": int(group_sizes.max()),
        "fold_strategy": "sklearn GroupKFold(n_splits=5), deterministic default; balances sample counts by assigning whole groups; no target supplied",
        "fold_distribution": fold_distribution,
        "group_isolation": "verified for every fold",
        "sample_alignment": "verified row positions and IDs against audited feature/target inputs",
        "target_statistics": audit["target_statistics"],
        "features": {"full": 146, "without_magpie_gsbandgap": 140, "excluded": audit["excluded_gsbandgap_features"]},
        "models": MODEL_CONFIGS,
        "package_versions": _package_versions(),
        "input_hashes": audit["hashes"],
        "raw_dataset_sha256": sha256(raw_path),
        "fit_failures": fit_failures,
        "memory": {"feature_frame_deep_bytes": int(features.memory_usage(index=True, deep=True).sum()), "peak_working_set_bytes": None},
        "outputs": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in report_dir.iterdir() if path.is_file()},
        "limitations": [
            "Chemical system is a coarse element-presence grouping and does not separate polymorphs or oxidation states.",
            "GroupKFold balances record counts but large groups constrain exact fold balance.",
            "Group size strata use record-level metrics; uncertainty intervals across independent systems are not estimated.",
            "This is a distinct evaluation protocol; official Matbench random folds remain unchanged.",
        ],
    }
    metadata_path = report_dir / "evaluation_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    metadata["outputs"][metadata_path.name] = {"bytes": metadata_path.stat().st_size, "sha256": sha256(metadata_path)}
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=Path("data/processed/matbench_mp_gap"))
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--random-report-dir", type=Path, default=RANDOM_REPORT_DIR)
    parser.add_argument("--smoke-test", action="store_true", help="derive groups for the first 64 source records only")
    args = parser.parse_args()
    if args.smoke_test:
        groups = derive_chemical_systems(args.raw_dir / "matbench_mp_gap.json.gz", limit=64)
        print(json.dumps({"rows": len(groups), "unique_groups": len(set(groups)), "first": groups[0], "last": groups[-1]}))
    else:
        result = evaluate_chemical_generalization(
            feature_dir=args.feature_dir, raw_dir=args.raw_dir,
            report_dir=args.report_dir, random_report_dir=args.random_report_dir,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
