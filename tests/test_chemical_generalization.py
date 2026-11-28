import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from semiconductor_bandgap_prediction.chemical_generalization import (
    assign_group_folds,
    calculate_metrics,
    chemical_system_from_structure,
    validate_group_folds,
    validate_sample_alignment,
)


def test_chemical_system_is_sorted_unique_elements_from_structure():
    structure = Structure(
        Lattice.cubic(4.0), ["O", "Al", "Al"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]
    )
    assert chemical_system_from_structure(structure.as_dict()) == "Al-O"


def test_groupkfold_is_complete_and_isolates_each_chemical_system():
    groups = ["A-B"] * 5 + ["C-D"] * 4 + ["E"] * 3 + ["F-G"] * 2 + ["H-I"]
    assignments = assign_group_folds(groups)
    assert assignments.shape == (len(groups),)
    assert set(assignments) == set(range(5))
    validate_group_folds(groups, assignments)


def test_group_validation_rejects_system_leakage():
    with pytest.raises(ValueError, match="leakage"):
        validate_group_folds(["A", "A", "B", "C", "D"], np.array([0, 1, 2, 3, 4]))


def test_sample_id_and_position_alignment_is_checked():
    ids = [f"mb-mp-gap-{index:06d}" for index in range(1, 5)]
    validate_sample_alignment(ids, np.arange(4))
    with pytest.raises(ValueError, match="row-position"):
        validate_sample_alignment(ids, np.array([1, 0, 2, 3]))
    with pytest.raises(ValueError, match="official"):
        validate_sample_alignment([*ids[:-1], "mb-mp-gap-000009"], np.arange(4))


def test_metric_calculation_matches_known_values_and_rejects_nonfinite():
    actual = np.array([0.0, 1.0, 2.0])
    predicted = np.array([0.0, 2.0, 2.0])
    metrics = calculate_metrics(actual, predicted)
    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["rmse"] == pytest.approx(1 / np.sqrt(3))
    assert metrics["r2"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="finite"):
        calculate_metrics(actual, np.array([0.0, np.nan, 2.0]))
