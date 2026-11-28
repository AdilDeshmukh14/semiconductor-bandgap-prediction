"""Acquire and validate the official Matbench v0.1 mp_gap benchmark inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

TASK = "matbench_mp_gap"
TARGET = "gap pbe"
EXPECTED_ROWS = 106_113
MATBENCH_REF = "v0.6"
OFFICIAL_DATASET_SHA256 = "58b65746bd88329986ed66031a2ac1369c7c522f7bc9f9081528e07097c2c057"
DATA_URL = "https://ml.materialsproject.org/projects/matbench_mp_gap.json.gz"
METADATA_BASE = "https://raw.githubusercontent.com/materialsproject/matbench/v0.6/matbench/"
FILES = {
    "dataset": (DATA_URL, "matbench_mp_gap.json.gz"),
    "task_metadata": (METADATA_BASE + "matbench_v0.1_dataset_metadata.json", "matbench_v0.1_dataset_metadata.json"),
    "folds": (METADATA_BASE + "matbench_v0.1_validation.json", "matbench_v0.1_validation.json"),
}
ID_COLUMNS = ("id", "material_id", "material_id_mp", "mp-id")


class DataValidationError(ValueError):
    """Raised when downloaded inputs do not match the official task contract."""


def _canonical_value(value: Any) -> Any:
    """Return a deterministic, JSON-safe representation of nested dataset values."""
    if isinstance(value, dict):
        return {str(key): _canonical_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, set):
        items = [_canonical_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    if hasattr(value, "item"):
        return _canonical_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": repr(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"__type__": type(value).__qualname__, "__repr__": repr(value)}


def _canonical_record_key(row: tuple[Any, ...]) -> str:
    return json.dumps(_canonical_value(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _fold_row_positions(values: list[Any], row_count: int, fold_name: str) -> list[int]:
    """Map official Matbench sample IDs (or integer test indices) to row positions."""
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return values
    positions: list[int] = []
    for value in values:
        if not isinstance(value, str):
            raise DataValidationError(f"{fold_name} contains mixed or unsupported sample identifiers")
        match = re.fullmatch(r"mb-mp-gap-(\d{6})", value)
        if match is None:
            raise DataValidationError(f"{fold_name} contains unrecognized Matbench sample ID {value!r}")
        positions.append(int(match.group(1)) - 1)
    if any(position < 0 or position >= row_count for position in positions):
        raise DataValidationError(f"{fold_name} contains a Matbench sample ID outside the dataset row range")
    return positions


def _duplicate_record_count(frame: pd.DataFrame) -> int:
    """Count excess duplicate rows without hashing mutable nested cells."""
    seen: set[str] = set()
    duplicates = 0
    for row in frame.itertuples(index=False, name=None):
        key = _canonical_record_key(row)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, destination: Path) -> None:
    """Download an official artifact atomically, without replacing good files on failure."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "semiconductor-bandgap-prediction/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def read_dataset(path: Path) -> pd.DataFrame:
    """Read Matbench's compressed JSON payload while retaining its published row order."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if isinstance(payload, list):
        frame = pd.DataFrame.from_records(payload)
    elif isinstance(payload, dict) and "data" in payload and "columns" in payload:
        frame = pd.DataFrame(payload["data"], columns=payload["columns"])
        if "index" in payload:
            frame.index = payload["index"]
    elif isinstance(payload, dict):
        frame = pd.DataFrame.from_dict(payload)
    else:
        raise DataValidationError(f"Unsupported official dataset JSON payload: {type(payload).__name__}")
    return frame


def _folds_for_task(payload: dict[str, Any]) -> dict[str, Any]:
    splits = payload.get("splits", payload)
    task_folds = splits.get(TASK)
    if not isinstance(task_folds, dict) or len(task_folds) != 5:
        raise DataValidationError(f"Official validation metadata must contain five folds for {TASK}")
    expected = {f"fold_{i}" for i in range(5)}
    if set(task_folds) != expected:
        raise DataValidationError(f"Unexpected fold names: {sorted(task_folds)}")
    return task_folds


def validate(frame: pd.DataFrame, metadata: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    """Check identity, schema, data quality, material IDs, and all official fold indices."""
    task_meta = metadata.get(TASK)
    if not isinstance(task_meta, dict) or task_meta.get("target") != TARGET:
        raise DataValidationError(f"Task metadata does not identify {TASK} target {TARGET!r}")
    if task_meta.get("n_samples") != EXPECTED_ROWS or task_meta.get("unit") != "eV":
        raise DataValidationError("Official task metadata has unexpected sample count or unit")
    if frame.shape[0] != EXPECTED_ROWS:
        raise DataValidationError(f"Expected {EXPECTED_ROWS} rows, found {frame.shape[0]}")
    if TARGET not in frame.columns:
        raise DataValidationError(f"Missing target column {TARGET!r}; found {list(frame.columns)}")
    if frame.columns.duplicated().any():
        raise DataValidationError("Dataset contains duplicate column names")
    missing = frame.isna().sum()
    if int(missing.sum()):
        raise DataValidationError(f"Dataset has missing cells: {missing[missing > 0].to_dict()}")
    duplicate_records = _duplicate_record_count(frame)
    if duplicate_records:
        raise DataValidationError(
            f"Dataset contains {duplicate_records} duplicate records (excess rows by canonical full-record comparison)"
        )
    id_column = next((column for column in ID_COLUMNS if column in frame.columns), None)
    material_ids = frame[id_column].astype(str) if id_column is not None else None
    if material_ids is not None and (material_ids.duplicated().any() or material_ids.str.strip().eq("").any()):
        raise DataValidationError("Material identifiers are blank or duplicated")

    folds = _folds_for_task(validation)
    uses_sample_ids = any(
        isinstance(value, str)
        for split in folds.values()
        for part in (split.get("train", []), split.get("test", []))
        for value in part
    )
    if uses_sample_ids and not frame.index.equals(pd.RangeIndex(len(frame))):
        raise DataValidationError("Matbench sample IDs require the dataset's sequential serialized row index")
    all_indices: set[int] = set(range(len(frame)))
    fold_report: dict[str, dict[str, int]] = {}
    for fold_name in (f"fold_{i}" for i in range(5)):
        split = folds[fold_name]
        train = split.get("train")
        test = split.get("test")
        if not isinstance(train, list) or not isinstance(test, list):
            raise DataValidationError(f"{fold_name} must provide train and test index lists")
        train_ids = _fold_row_positions(train, len(frame), fold_name)
        test_ids = _fold_row_positions(test, len(frame), fold_name)
        train_set, test_set = set(train_ids), set(test_ids)
        if len(train_set) != len(train_ids) or len(test_set) != len(test_ids):
            raise DataValidationError(f"{fold_name} contains duplicate row indices")
        if train_set & test_set or train_set | test_set != all_indices:
            raise DataValidationError(f"{fold_name} does not partition every dataset row exactly once")
        fold_report[fold_name] = {"train": len(train_ids), "test": len(test_ids)}

    return {
        "task": TASK,
        "target": TARGET,
        "shape": [int(frame.shape[0]), int(frame.shape[1])],
        "columns": list(frame.columns),
        "id_column": id_column,
        "unique_material_ids": int(material_ids.nunique()) if material_ids is not None else None,
        "row_identity": "material identifier" if id_column is not None else "published dataset row position (no material ID column supplied)",
        "missing_cells": 0,
        "duplicate_records": duplicate_records,
        "duplicate_detection": "deterministic canonical JSON of every full record; nested mappings are key-sorted and sequences retain order",
        "folds": fold_report,
        "all_rows_covered_per_fold": True,
        "fold_id_mapping": "Official mb-mp-gap-NNNNNN IDs map by one-based suffix to zero-based dataset row positions; serialized dataset index is sequential.",
    }


def acquire(data_dir: Path, *, download: bool) -> dict[str, Any]:
    paths = {key: data_dir / filename for key, (_, filename) in FILES.items()}
    if download:
        for key, (url, _) in FILES.items():
            fetch(url, paths[key])
    absent = [str(path) for path in paths.values() if not path.exists()]
    if absent:
        raise FileNotFoundError("Missing acquisition inputs; run with --download: " + ", ".join(absent))
    with paths["task_metadata"].open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    with paths["folds"].open(encoding="utf-8") as stream:
        validation = json.load(stream)
    frame = read_dataset(paths["dataset"])
    report = validate(frame, metadata, validation)
    id_column = report["id_column"]
    row_map_path = data_dir / "row_material_ids.csv"
    if id_column is not None:
        pd.DataFrame({"dataset_row_position": range(len(frame)), "material_id": frame[id_column]}).to_csv(
            row_map_path, index=False
        )
    else:
        # This official dump contains no material IDs; preserve an explicit positional map.
        row_map_path = data_dir / "row_positions.csv"
        pd.DataFrame({"dataset_row_position": range(len(frame)), "source_index": frame.index}).to_csv(
            row_map_path, index=False
        )
    report.update({
        "matbench_release": MATBENCH_REF,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {key: url for key, (url, _) in FILES.items()},
        "sha256": {key: sha256(path) for key, path in paths.items()},
        "row_identity_map_sha256": sha256(row_map_path),
        "fold_index_interpretation": "Matbench v0.6 creates mb-mp-gap-NNNNNN from original dataframe index + 1, zero-padded to six digits; source row order is preserved.",
        "preprocessing": "None; original published record order and all targets, including zero gaps, retained.",
    })
    sequential_index = frame.index.equals(pd.RangeIndex(len(frame)))
    dataset_hash_matches = report["sha256"]["dataset"] == OFFICIAL_DATASET_SHA256
    mapping_confirmed = sequential_index and dataset_hash_matches
    sample_ids = [f"mb-mp-gap-{i + 1:06d}" for i in (0, len(frame) - 1)]
    task_folds = _folds_for_task(validation)
    random_sample_ids = random.Random(406).sample(
        sorted({sample_id for split in task_folds.values() for part in ("train", "test") for sample_id in part}),
        8,
    )
    fold_sample_ids: list[str] = []
    for fold_name in (f"fold_{i}" for i in range(5)):
        test_ids = task_folds[fold_name]["test"]
        fold_sample_ids.extend((test_ids[0], test_ids[len(test_ids) // 2], test_ids[-1]))
    sample_ids.extend(fold_sample_ids)
    sample_ids.extend(random_sample_ids)
    sample_checks = []
    for sample_id in dict.fromkeys(sample_ids):
        position = _fold_row_positions([sample_id], len(frame), "mapping audit")[0]
        sample_checks.append({
            "sample_id": sample_id,
            "dataset_row_position": position,
            "serialized_dataframe_index": int(frame.index[position]),
            "matches_rule": int(frame.index[position]) + 1 == int(sample_id.rsplit("-", 1)[1]),
        })
    checks_by_id = {check["sample_id"]: check for check in sample_checks}
    report.update({
        "mapping_status": "confirmed_from_authoritative_source_evidence" if mapping_confirmed else "unverified",
        "fold_alignment_status": "verified" if mapping_confirmed else "unverified",
        "mapping_audit": {
            "rule": "Matbench v0.6 creates each sample ID from the original dataframe index + 1, zero-padded to six digits, then uses those IDs as the dataframe index.",
            "authoritative_matbench_source": "https://raw.githubusercontent.com/materialsproject/matbench/v0.6/matbench/data_ops.py",
            "matbench_fold_lookup_source": "https://raw.githubusercontent.com/materialsproject/matbench/v0.6/matbench/task.py",
            "official_dataset_metadata_source": "https://raw.githubusercontent.com/hackingmaterials/matminer/main/src/matminer/datasets/dataset_metadata.json",
            "official_dataset_metadata_sha256": OFFICIAL_DATASET_SHA256,
            "downloaded_dataset_sha256_matches_official_metadata": dataset_hash_matches,
            "matminer_split_json_io_source": "https://raw.githubusercontent.com/hackingmaterials/matminer/main/src/matminer/utils/io.py",
            "serialization_evidence": "Matminer writes orient=split JSON from dataframe.to_dict(orient=split), documents that split preserves index dtype, and reconstructs the dataframe from its stored index and data. The local dataset SHA-256 is compared with the official Matminer metadata hash.",
            "downloaded_serialized_index": {
                "count": len(frame),
                "first": int(frame.index[0]),
                "last": int(frame.index[-1]),
                "strictly_sequential": sequential_index,
            },
            "boundary_sample_ids": {
                "first": sample_checks[0],
                "last": sample_checks[1],
            },
            "sampled_fold_id_checks": [checks_by_id[sample_id] for sample_id in dict.fromkeys(fold_sample_ids)],
            "seeded_random_fold_id_checks": [checks_by_id[sample_id] for sample_id in random_sample_ids],
            "all_five_official_folds": report["folds"],
            "remaining_limitations": "No material IDs are present; mapping is established by the exact official dataset checksum, preserved serialized dataframe index/order, and Matbench v0.6 index-based ID-generation rule, not by a separate material-ID crosswalk." if mapping_confirmed else "The downloaded artifact checksum or serialized index does not match the official Matminer source contract; sample-to-row mapping and full benchmark fold alignment are unverified.",
        },
    })
    report_path = data_dir / "acquisition_validation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/matbench_mp_gap"))
    parser.add_argument("--download", action="store_true", help="download the official data and v0.1 metadata")
    args = parser.parse_args()
    report = acquire(args.data_dir, download=args.download)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
