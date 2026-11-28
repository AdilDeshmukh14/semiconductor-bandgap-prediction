"""Reproducible streaming composition-feature generation for Matbench mp_gap."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital
from matminer.featurizers.conversions import StructureToComposition
from pymatgen.core import Structure

from .data_acquisition import EXPECTED_ROWS, OFFICIAL_DATASET_SHA256, TARGET, sha256

DEFAULT_RAW_DIR = Path("data/raw/matbench_mp_gap")
DEFAULT_OUTPUT_DIR = Path("data/processed/matbench_mp_gap")
GENERATOR_VERSION = "1"
SAMPLE_ID_PREFIX = "mb-mp-gap-"


@dataclass
class FeatureGroup:
    name: str
    featurizer: Any
    labels: list[str]


class FeatureGenerationError(ValueError):
    """A structure could not be converted into the requested feature vector."""

    def __init__(self, stage: str, message: str):
        self.stage = stage
        super().__init__(message)


def make_feature_groups() -> list[FeatureGroup]:
    """Construct the requested Matminer feature sets with explicit settings."""
    featurizers = [
        ("magpie", ElementProperty.from_preset("magpie", impute_nan=True)),
        ("stoichiometry", Stoichiometry()),
        ("valence_orbital", ValenceOrbital(impute_nan=True)),
    ]
    return [FeatureGroup(name, featurizer, featurizer.feature_labels()) for name, featurizer in featurizers]


def feature_columns(groups: list[FeatureGroup]) -> list[str]:
    """Return namespaced output labels and reject accidental collisions."""
    columns = [f"{group.name}__{label}" for group in groups for label in group.labels]
    if len(columns) != len(set(columns)):
        raise ValueError("Feature labels are not unique")
    if any(TARGET in label for label in columns):
        raise ValueError("Target column leaked into the feature labels")
    return columns


def featurize_structure(
    structure_payload: Any,
    converter: StructureToComposition,
    groups: list[FeatureGroup],
) -> list[float]:
    """Convert one structure to composition and compute all requested descriptors."""
    try:
        structure = structure_payload if isinstance(structure_payload, Structure) else Structure.from_dict(structure_payload)
    except Exception as exc:
        raise FeatureGenerationError("structure_decode", f"{type(exc).__name__}: {exc}") from exc
    try:
        composition = converter.featurize(structure)[0]
    except Exception as exc:
        raise FeatureGenerationError("structure_to_composition", f"{type(exc).__name__}: {exc}") from exc

    values: list[float] = []
    for group in groups:
        try:
            vector = group.featurizer.featurize(composition)
            if len(vector) != len(group.labels):
                raise ValueError(f"expected {len(group.labels)} values, got {len(vector)}")
            values.extend(float(value) if value is not None else math.nan for value in vector)
        except Exception as exc:
            raise FeatureGenerationError(group.name, f"{type(exc).__name__}: {exc}") from exc
    return values


def _featurize_or_missing(
    structure_payload: Any,
    converter: StructureToComposition,
    groups: list[FeatureGroup],
) -> tuple[list[float], dict[str, str] | None]:
    try:
        return featurize_structure(structure_payload, converter, groups), None
    except FeatureGenerationError as exc:
        return [math.nan] * sum(len(group.labels) for group in groups), {
            "stage": exc.stage,
            "reason": str(exc),
        }


def iter_split_json_records(path: Path, *, chunk_size: int = 1 << 20) -> Iterator[list[Any]]:
    """Stream row arrays from Matminer/pandas orient=split JSON without loading all rows."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        buffer = stream.read(chunk_size)
        marker = '"data"'
        while marker not in buffer:
            more = stream.read(chunk_size)
            if not more:
                raise ValueError("JSON payload has no data field")
            buffer += more
        position = buffer.index(marker) + len(marker)
        while True:
            colon = buffer.find(":", position)
            if colon < 0:
                more = stream.read(chunk_size)
                if not more:
                    raise ValueError("Malformed JSON data field")
                buffer = buffer[position:] + more
                position = 0
                continue
            position = colon + 1
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position < len(buffer):
                break
            buffer = buffer[position:] + stream.read(chunk_size)
            position = 0
        if buffer[position] != "[":
            raise ValueError("JSON data field is not a row array")
        position += 1

        while True:
            while position < len(buffer) and (buffer[position].isspace() or buffer[position] == ","):
                position += 1
            if position >= len(buffer):
                more = stream.read(chunk_size)
                if not more:
                    raise ValueError("JSON data array ended unexpectedly")
                buffer = buffer[position:] + more
                position = 0
                continue
            if buffer[position] == "]":
                return
            try:
                record, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as exc:
                more = stream.read(chunk_size)
                if not more:
                    raise ValueError("Malformed or truncated row in JSON data array") from exc
                buffer = buffer[position:] + more
                position = 0
                continue
            if not isinstance(record, list):
                raise TypeError(f"Expected row array, got {type(record).__name__}")
            yield record
            if position > chunk_size:
                buffer = buffer[position:] + stream.read(chunk_size)
                position = 0


def _gzip_text_writer(path: Path) -> tuple[TextIO, Any]:
    """Open deterministic gzip text output (fixed gzip timestamp)."""
    raw = path.open("wb")
    compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    text = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
    return text, raw


def _close_gzip_text_writer(writer_and_file: tuple[TextIO, Any]) -> None:
    writer, raw = writer_and_file
    try:
        writer.close()
    finally:
        raw.close()


def _package_versions() -> dict[str, str]:
    packages = ("matminer", "pymatgen", "numpy", "pandas", "scipy", "scikit-learn", "monty")
    return {package: importlib.metadata.version(package) for package in packages}


def _configuration(groups: list[FeatureGroup], columns: list[str]) -> dict[str, Any]:
    return {
        "generator_version": GENERATOR_VERSION,
        "structure_conversion": "Matminer StructureToComposition(reduce=False)",
        "feature_groups": [
            {
                "name": group.name,
                "featurizer": type(group.featurizer).__name__,
                "settings": (
                    {"preset": "magpie", "impute_nan": True}
                    if group.name == "magpie"
                    else {"p_list": list(group.featurizer.p_list), "num_atoms": group.featurizer.num_atoms}
                    if group.name == "stoichiometry"
                    else {"orbitals": list(group.featurizer.orbitals), "props": list(group.featurizer.props), "impute_nan": True}
                ),
                "feature_count": len(group.labels),
                "features": [f"{group.name}__{label}" for label in group.labels],
            }
            for group in groups
        ],
        "feature_columns": columns,
        "target_excluded_from_feature_matrix": True,
        "target_column": TARGET,
    }


def _fingerprint(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _cache_is_valid(metadata_path: Path, output_dir: Path, fingerprint: str) -> dict[str, Any] | None:
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("configuration_fingerprint") != fingerprint:
            return None
        for name, info in metadata.get("outputs", {}).items():
            path = output_dir / name
            if not path.exists() or sha256(path) != info.get("sha256"):
                return None
        if len(metadata.get("outputs", {})) != 3:
            return None
        return metadata
    except (OSError, ValueError, TypeError):
        return None


def _input_contract(raw_dir: Path) -> tuple[Path, dict[str, Any]]:
    dataset_path = raw_dir / "matbench_mp_gap.json.gz"
    validation_path = raw_dir / "acquisition_validation.json"
    row_map_path = raw_dir / "row_positions.csv"
    if not all(path.exists() for path in (dataset_path, validation_path, row_map_path)):
        raise FileNotFoundError("Expected downloaded dataset, acquisition report, and row_positions.csv")
    report = json.loads(validation_path.read_text(encoding="utf-8"))
    if report.get("mapping_status") != "confirmed_from_authoritative_source_evidence":
        raise ValueError("Official sample-ID to row-position mapping is not confirmed")
    if report.get("fold_alignment_status") != "verified":
        raise ValueError("Official fold alignment is not verified")
    actual_hash = sha256(dataset_path)
    if actual_hash != OFFICIAL_DATASET_SHA256 or report.get("sha256", {}).get("dataset") != actual_hash:
        raise ValueError("Downloaded dataset checksum does not match its verified acquisition report")
    if sha256(row_map_path) != report.get("row_identity_map_sha256"):
        raise ValueError("Verified dataset row-position map checksum mismatch")
    return dataset_path, report


def smoke_test(raw_dir: Path = DEFAULT_RAW_DIR, *, rows: int = 64) -> dict[str, Any]:
    """Run a small actual-data feature smoke test; write no artifacts."""
    dataset_path, acquisition_report = _input_contract(raw_dir)
    groups = make_feature_groups()
    columns = feature_columns(groups)
    converter = StructureToComposition(reduce=False)
    started = time.perf_counter()
    count = 0
    missing_cells = 0
    formulas: list[str] = []
    for position, record in enumerate(iter_split_json_records(dataset_path)):
        if position >= rows:
            break
        if len(record) != 2:
            raise ValueError(f"Dataset row {position} does not contain structure and target")
        values = featurize_structure(record[0], converter, groups)
        missing_cells += sum(math.isnan(value) for value in values)
        formulas.append(StructureToComposition(reduce=False).featurize(Structure.from_dict(record[0]))[0].reduced_formula)
        count += 1
    if count != rows:
        raise ValueError(f"Smoke test expected {rows} rows, featurized {count}")
    if len(columns) != 146 or TARGET in columns:
        raise ValueError("Unexpected feature schema or target leakage")
    return {
        "status": "passed",
        "rows": count,
        "feature_count": len(columns),
        "missing_feature_cells": missing_cells,
        "target_excluded": TARGET not in columns,
        "sample_formulas": formulas,
        "input_dataset_sha256": acquisition_report["sha256"]["dataset"],
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }


def generate_features(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    batch_size: int = 1024,
    force: bool = False,
) -> dict[str, Any]:
    """Generate all composition descriptors, preserving every source row and target separately."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    dataset_path, _ = _input_contract(raw_dir)
    groups = make_feature_groups()
    columns = feature_columns(groups)
    config = _configuration(groups, columns)
    input_fingerprint = {
        "dataset_sha256": sha256(dataset_path),
        "row_map_sha256": sha256(raw_dir / "row_positions.csv"),
        "acquisition_report_sha256": sha256(raw_dir / "acquisition_validation.json"),
        "packages": _package_versions(),
        "configuration": config,
    }
    config_fingerprint = _fingerprint(input_fingerprint)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "feature_generation_metadata.json"
    if not force:
        cached = _cache_is_valid(metadata_path, output_dir, config_fingerprint)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

    feature_path = output_dir / "composition_features.csv.gz"
    target_path = output_dir / "targets.csv.gz"
    failure_path = output_dir / "featurization_failures.csv.gz"
    temp_paths = [path.with_suffix(path.suffix + ".partial") for path in (feature_path, target_path, failure_path)]
    converter = StructureToComposition(reduce=False)
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    processed = 0
    successful = 0
    failures = 0
    zero_gap_count = 0
    missing_counts = [0] * len(columns)
    failure_stage_counts: dict[str, int] = {}
    feature_batch: list[list[Any]] = []
    target_batch: list[list[Any]] = []

    feature_writer = _gzip_text_writer(temp_paths[0])
    target_writer = _gzip_text_writer(temp_paths[1])
    failure_writer = _gzip_text_writer(temp_paths[2])
    feature_csv = csv.writer(feature_writer[0])
    target_csv = csv.writer(target_writer[0])
    failure_csv = csv.writer(failure_writer[0])
    feature_csv.writerow(["dataset_row_position", "sample_id", *columns])
    target_csv.writerow(["dataset_row_position", "sample_id", TARGET])
    failure_csv.writerow(["dataset_row_position", "sample_id", "stage", "reason"])
    try:
        for position, record in enumerate(iter_split_json_records(dataset_path)):
            if position >= EXPECTED_ROWS:
                raise ValueError(f"Dataset contains more than {EXPECTED_ROWS} rows")
            if len(record) != 2:
                raise ValueError(f"Dataset row {position} does not contain structure and target")
            sample_id = f"{SAMPLE_ID_PREFIX}{position + 1:06d}"
            try:
                target = float(record[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid target at dataset row {position}: {record[1]!r}") from exc
            values, error = _featurize_or_missing(record[0], converter, groups)
            if error is None:
                successful += 1
            else:
                failures += 1
                failure_stage_counts[error["stage"]] = failure_stage_counts.get(error["stage"], 0) + 1
                failure_csv.writerow([position, sample_id, error["stage"], error["reason"]])
            missing_counts = [old + int(math.isnan(value)) for old, value in zip(missing_counts, values)]
            feature_batch.append([position, sample_id, *values])
            target_batch.append([position, sample_id, target])
            zero_gap_count += int(target == 0.0)
            processed += 1
            if len(feature_batch) >= batch_size:
                feature_csv.writerows(feature_batch)
                target_csv.writerows(target_batch)
                feature_batch.clear()
                target_batch.clear()
        if feature_batch:
            feature_csv.writerows(feature_batch)
            target_csv.writerows(target_batch)
        if processed != EXPECTED_ROWS:
            raise ValueError(f"Expected {EXPECTED_ROWS} source rows, processed {processed}")
    except Exception as processing_error:
        for writer in (feature_writer, target_writer, failure_writer):
            try:
                _close_gzip_text_writer(writer)
            except (OSError, ValueError, zlib.error) as close_error:
                processing_error.add_note(f"Could not finalize temporary output: {close_error}")
        for path in temp_paths:
            path.unlink(missing_ok=True)
        raise
    else:
        for writer in (feature_writer, target_writer, failure_writer):
            _close_gzip_text_writer(writer)

    for temporary, final in zip(temp_paths, (feature_path, target_path, failure_path)):
        temporary.replace(final)

    elapsed = time.perf_counter() - started
    output_files = (feature_path, target_path, failure_path)
    metadata = {
        "status": "complete" if failures == 0 else "complete_with_failed_rows_preserved_as_missing",
        "cache_hit": False,
        "task": "matbench_mp_gap",
        "input_dataset": str(dataset_path),
        "input_dataset_sha256": input_fingerprint["dataset_sha256"],
        "verified_row_map_sha256": input_fingerprint["row_map_sha256"],
        "acquisition_validation_sha256": input_fingerprint["acquisition_report_sha256"],
        "matbench_sample_id_rule": "mb-mp-gap-{dataset_row_position + 1:06d}",
        "row_order_preserved": True,
        "rows_expected": EXPECTED_ROWS,
        "rows_processed": processed,
        "rows_successfully_featurized": successful,
        "rows_failed": failures,
        "failure_counts_by_stage": failure_stage_counts,
        "zero_gap_records_retained": zero_gap_count,
        "input_target_column": TARGET,
        "target_in_feature_matrix": False,
        "target_saved_separately": True,
        "missing_feature_values_total": int(sum(missing_counts)),
        "missing_feature_values_by_feature": {name: int(value) for name, value in zip(columns, missing_counts)},
        "feature_columns": columns,
        "feature_dtypes": {name: "float64" for name in columns},
        "identity_dtypes": {"dataset_row_position": "int64", "sample_id": "string"},
        "target_dtype": "float64",
        "configuration": config,
        "configuration_fingerprint": config_fingerprint,
        "package_versions": input_fingerprint["packages"],
        "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(elapsed, 3),
        "runtime_minutes": round(elapsed / 60, 3),
        "batch_size": batch_size,
        "memory_strategy": "Stream compressed JSON rows; hold only one row plus bounded output batches in memory.",
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in output_files
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--smoke-test", action="store_true", help="test on the first 64 actual rows without saving features")
    parser.add_argument("--rows", type=int, default=64, help="row count for --smoke-test")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--force", action="store_true", help="regenerate even when matching outputs are cached")
    args = parser.parse_args()
    if args.smoke_test:
        result = smoke_test(args.raw_dir, rows=args.rows)
    else:
        result = generate_features(args.raw_dir, args.output_dir, batch_size=args.batch_size, force=args.force)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
