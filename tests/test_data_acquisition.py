import pandas as pd
import pytest

from semiconductor_bandgap_prediction import data_acquisition as acquisition


def fixture_inputs(monkeypatch):
    monkeypatch.setattr(acquisition, "EXPECTED_ROWS", 6)
    frame = pd.DataFrame({"id": [f"mp-{i}" for i in range(6)], "gap pbe": [0, 0.1, 0.2, 0.3, 0.4, 0.5]})
    metadata = {acquisition.TASK: {"target": "gap pbe", "n_samples": 6, "unit": "eV"}}
    folds = {"splits": {acquisition.TASK: {
        f"fold_{i}": {"train": [j for j in range(6) if j != i], "test": [i]}
        for i in range(5)
    }}}
    # The synthetic task has six records, so each held-out row cycles through five rows.
    for i in range(5):
        folds["splits"][acquisition.TASK][f"fold_{i}"]["test"] = [i, 5]
        folds["splits"][acquisition.TASK][f"fold_{i}"]["train"] = [j for j in range(6) if j not in (i, 5)]
    return frame, metadata, folds


def test_validates_identity_quality_ids_and_all_fold_partitions(monkeypatch):
    frame, metadata, folds = fixture_inputs(monkeypatch)
    report = acquisition.validate(frame, metadata, folds)
    assert report["shape"] == [6, 2]
    assert report["target"] == "gap pbe"
    assert report["id_column"] == "id"
    assert report["unique_material_ids"] == 6
    assert report["folds"]["fold_0"] == {"train": 4, "test": 2}
    assert report["all_rows_covered_per_fold"]
    assert frame["gap pbe"].min() == 0  # zero-gap records are retained


def test_canonical_duplicate_detection_handles_nested_values():
    frame = pd.DataFrame({
        "structure": [
            {"sites": [{"species": [{"element": "Si", "occu": 1}]}], "lattice": {"a": 5}},
            {"lattice": {"a": 5}, "sites": [{"species": [{"occu": 1, "element": "Si"}]}]},
            {"lattice": {"a": 6}, "sites": [{"species": [{"element": "Si", "occu": 1}]}]},
        ],
        "gap pbe": [1.0, 1.0, 1.0],
    })
    assert acquisition._duplicate_record_count(frame) == 1


def test_distinct_nested_records_are_not_duplicates():
    frame = pd.DataFrame({
        "structure": [{"sites": [{"element": "Si"}]}, {"sites": [{"element": "Ge"}]}],
        "gap pbe": [1.0, 1.0],
    })
    assert acquisition._duplicate_record_count(frame) == 0


def test_official_matbench_sample_ids_map_to_one_based_row_positions():
    assert acquisition._fold_row_positions(["mb-mp-gap-000001", "mb-mp-gap-000006"], 6, "fold_0") == [0, 5]
    with pytest.raises(acquisition.DataValidationError, match="outside the dataset row range"):
        acquisition._fold_row_positions(["mb-mp-gap-000007"], 6, "fold_0")


def test_validation_rejects_genuine_duplicate_records_with_count(monkeypatch):
    frame, metadata, folds = fixture_inputs(monkeypatch)
    frame.loc[1] = frame.loc[0]
    with pytest.raises(acquisition.DataValidationError, match="1 duplicate records"):
        acquisition.validate(frame, metadata, folds)


@pytest.mark.parametrize("mutation", ["missing", "duplicate_id", "bad_partition", "wrong_target"])
def test_rejects_integrity_or_fold_alignment_errors(monkeypatch, mutation):
    frame, metadata, folds = fixture_inputs(monkeypatch)
    if mutation == "missing":
        frame.loc[0, "gap pbe"] = None
    elif mutation == "duplicate_id":
        frame.loc[1, "id"] = frame.loc[0, "id"]
    elif mutation == "bad_partition":
        folds["splits"][acquisition.TASK]["fold_0"]["test"] = [0]
    else:
        metadata[acquisition.TASK]["target"] = "different target"
    with pytest.raises(acquisition.DataValidationError):
        acquisition.validate(frame, metadata, folds)
