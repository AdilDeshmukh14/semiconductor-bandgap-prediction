import csv
import gzip
import json

import pandas as pd
from pymatgen.core import Lattice, Structure

from semiconductor_bandgap_prediction import feature_engineering as engineering


def make_structure():
    return Structure(Lattice.cubic(5.6), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def test_requested_composition_features_and_target_separation():
    groups = engineering.make_feature_groups()
    columns = engineering.feature_columns(groups)
    values = engineering.featurize_structure(
        make_structure().as_dict(), engineering.StructureToComposition(reduce=False), groups
    )
    assert [len(group.labels) for group in groups] == [132, 6, 8]
    assert len(columns) == len(values) == 146
    assert len(columns) == len(set(columns))
    assert not any("gap pbe" in column for column in columns)


def test_generation_preserves_rows_targets_and_failed_records(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    raw_dir.mkdir()
    source = raw_dir / "matbench_mp_gap.json.gz"
    payload = {
        "index": [0, 1, 2],
        "columns": ["structure", "gap pbe"],
        "data": [[make_structure().as_dict(), 0.0], [make_structure().as_dict(), 0.8], [{"invalid": True}, 1.4]],
    }
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream)
    row_map = raw_dir / "row_positions.csv"
    with row_map.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_row_position", "source_index"])
        writer.writerows([[i, i] for i in range(3)])
    acquisition = {
        "mapping_status": "confirmed_from_authoritative_source_evidence",
        "fold_alignment_status": "verified",
        "sha256": {"dataset": engineering.sha256(source)},
        "row_identity_map_sha256": engineering.sha256(row_map),
    }
    (raw_dir / "acquisition_validation.json").write_text(json.dumps(acquisition), encoding="utf-8")
    monkeypatch.setattr(engineering, "EXPECTED_ROWS", 3)
    monkeypatch.setattr(engineering, "OFFICIAL_DATASET_SHA256", engineering.sha256(source))

    report = engineering.generate_features(raw_dir, output_dir, batch_size=2)
    assert report["rows_processed"] == 3
    assert report["rows_successfully_featurized"] == 2
    assert report["rows_failed"] == 1
    assert report["zero_gap_records_retained"] == 1

    features_path = output_dir / "composition_features.csv.gz"
    targets_path = output_dir / "targets.csv.gz"
    failures_path = output_dir / "featurization_failures.csv.gz"
    features = pd.read_csv(features_path)
    targets = pd.read_csv(targets_path)
    failures = pd.read_csv(failures_path)
    assert features["dataset_row_position"].tolist() == [0, 1, 2]
    assert features["sample_id"].tolist() == [f"mb-mp-gap-{i:06d}" for i in (1, 2, 3)]
    assert "gap pbe" not in features.columns
    assert targets["gap pbe"].tolist() == [0.0, 0.8, 1.4]
    assert failures[["dataset_row_position", "stage"]].values.tolist() == [[2, "structure_decode"]]
    assert features.iloc[2, 2:].isna().all()
    assert report["missing_feature_values_total"] == 146

    monkeypatch.setattr(engineering, "featurize_structure", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache miss")))
    cached = engineering.generate_features(raw_dir, output_dir, batch_size=2)
    assert cached["cache_hit"] is True
