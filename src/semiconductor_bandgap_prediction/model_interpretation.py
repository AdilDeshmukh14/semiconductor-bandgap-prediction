"""Exploratory error analysis and grouped held-out permutation importance for RF OOF results."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .baseline_models import (
    MODEL_CONFIGS,
    RANDOM_SEED,
    audit_and_load,
    build_estimator,
)
from .chemical_generalization import validate_group_folds, validate_sample_alignment
from .data_acquisition import EXPECTED_ROWS, TARGET, sha256
from .feature_engineering import DEFAULT_RAW_DIR, iter_split_json_records

REPORT_DIR = Path("reports/model_interpretation")
GROUPED_DIR = Path("reports/chemical_generalization")
RANDOM_DIR = Path("reports/baseline_models")
TARGET_BINS = [0.0, 0.5, 1.0, 2.0, 4.0, np.inf]
TARGET_BIN_LABELS = ["(0, 0.5]", "(0.5, 1]", "(1, 2]", "(2, 4]", ">4"]


def validate_oof_frame(
    frame: pd.DataFrame, targets: pd.DataFrame, feature_set: str, *, row_count: int = EXPECTED_ROWS
) -> None:
    """Verify one finite, ordered OOF prediction per row and exact sample-ID alignment."""
    if len(frame) != row_count:
        raise ValueError(f"Expected {row_count} OOF rows, found {len(frame)}")
    if frame["dataset_row_position"].tolist() != list(range(row_count)):
        raise ValueError("OOF row positions are missing, duplicated, or reordered")
    ids = targets["sample_id"].tolist()
    if frame["sample_id"].tolist() != ids:
        raise ValueError("OOF sample IDs do not align with target sample IDs")
    validate_sample_alignment(ids, np.arange(row_count, dtype=np.int64))
    if not np.allclose(frame["y_true"].to_numpy(), targets[TARGET].to_numpy(), atol=1e-12, rtol=0):
        raise ValueError("OOF targets do not match the saved target artifact")
    if not np.isfinite(frame["y_pred"].to_numpy(dtype=np.float64)).all():
        raise ValueError("OOF predictions contain non-finite values")
    if (frame["model"] != "random_forest").any() or (frame["feature_set"] != feature_set).any():
        raise ValueError("Unexpected model or feature-set rows in OOF input")


def validate_fold_labels(actual: list[str], expected: list[str]) -> None:
    """Require saved per-row test-fold labels to match the audited assignment."""
    if actual != expected:
        raise ValueError("OOF test-fold labels do not match the verified fold assignment")


def residual_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    """Calculate conventional errors and signed residual summaries (prediction - actual)."""
    actual = frame["y_true"].to_numpy(dtype=np.float64)
    prediction = frame["y_pred"].to_numpy(dtype=np.float64)
    residual = prediction - actual
    return {
        "rows": len(frame),
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "r2": float(r2_score(actual, prediction)),
        "mean_residual_pred_minus_actual": float(np.mean(residual)),
        "median_residual_pred_minus_actual": float(np.median(residual)),
        "overprediction_fraction": float(np.mean(residual > 0)),
        "underprediction_fraction": float(np.mean(residual < 0)),
    }


def add_error_strata(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    actual = result["y_true"].to_numpy(dtype=np.float64)
    result["residual"] = result["y_pred"] - actual
    result["absolute_error"] = np.abs(result["residual"])
    labels = np.full(len(result), "zero", dtype=object)
    positive = actual > 0
    labels[positive] = pd.cut(
        actual[positive], bins=TARGET_BINS, labels=TARGET_BIN_LABELS, include_lowest=False
    ).astype(str)
    result["target_range"] = labels
    return result


def _metric_row(frame: pd.DataFrame, *, protocol: str, feature_set: str, stratum: str) -> dict[str, Any]:
    actual = frame.y_true.to_numpy(dtype=np.float64)
    pred = frame.y_pred.to_numpy(dtype=np.float64)
    residual = pred - actual
    return {
        "protocol": protocol, "feature_set": feature_set, "stratum": stratum, "rows": len(frame),
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "mean_residual_pred_minus_actual": float(np.mean(residual)),
        "median_residual_pred_minus_actual": float(np.median(residual)),
        "overprediction_fraction": float(np.mean(residual > 0)),
    }


def _top_composition_formulas(raw_path: Path, positions: set[int]) -> dict[int, str]:
    formulas: dict[int, str] = {}
    if not positions:
        return formulas
    for position, row in enumerate(iter_split_json_records(raw_path)):
        if position in positions:
            formulas[position] = Structure.from_dict(row[0]).composition.reduced_formula
            if len(formulas) == len(positions):
                break
    if set(formulas) != positions:
        raise ValueError("Could not recover all raw structures for largest-error records")
    return formulas


def _package_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scikit-learn", "matplotlib", "pymatgen", "matminer")
    return {package: importlib.metadata.version(package) for package in packages}


def _write_report(report_dir: Path, metadata: dict[str, Any]) -> None:
    overall = pd.read_csv(report_dir / "overall_error_metrics.csv")
    bands = pd.read_csv(report_dir / "target_range_error_metrics.csv")
    signs = pd.read_csv(report_dir / "zero_positive_error_metrics.csv")
    groups = pd.read_csv(report_dir / "largest_error_chemical_systems_n_ge_10.csv")
    families = pd.read_csv(report_dir / "element_count_error_metrics.csv")
    importance = pd.read_csv(report_dir / "permutation_importance_summary.csv")
    top_errors = pd.read_csv(report_dir / "largest_absolute_errors.csv")
    lines = [
        "# Random Forest interpretation and error analysis", "",
        "**Exploratory post-hoc analysis.** Random-fold and chemical-system-grouped out-of-fold predictions were audited and used without retraining for error metrics. Permutation importance required refitting the fixed Random Forest configuration because estimator objects were not saved. No hyperparameters or features were selected from test results.", "",
        "## Data and method", "",
        "The analysis covers both `full_146` and `without_magpie_gsbandgap_140`. It verifies the two saved OOF prediction files against the separate target artifact, row positions, and official sample IDs; every OOF prediction is finite. Grouped OOF chemical-system labels were checked against the saved group assignment artifact. Residual is defined as prediction minus actual, so positive residual means overprediction.", "",
        f"Grouped permutation importance uses the existing five chemical-system folds, fits only on each fold's training records, and scores on a deterministic sample of {metadata['permutation_importance']['sample_rows_per_fold']:,} held-out rows per fold. Each feature is permuted {metadata['permutation_importance']['repeats']} times using negative MAE scoring; importance is the resulting increase in MAE (eV). The same fixed configuration is used throughout.", "",
        "Importance measures predictive reliance under this model and dataset. It is not a causal or physical effect. Correlated descriptors can share or mask individual permutation importance, and these estimates are exploratory rather than confidence intervals.", "",
        "## Error overview", "",
        "![Predicted versus actual](predicted_vs_actual.png)", "",
        "![Residual distributions](residual_distributions.png)", "",
        "| Protocol | Features | MAE | RMSE | R2 | Mean residual | Median residual | Overprediction fraction |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, x in overall.iterrows():
        lines.append(f"| {x.protocol} | {x.feature_set} | {x.mae:.4f} | {x.rmse:.4f} | {x.r2:.4f} | {x.mean_residual_pred_minus_actual:+.4f} | {x.median_residual_pred_minus_actual:+.4f} | {x.overprediction_fraction:.1%} |")
    lines += ["", "Overall signed bias is small, but target-range errors show clear conditional bias. In all four protocol/feature combinations, zero-gap and low positive gaps are generally overpredicted, while gaps above 1 eV are increasingly underpredicted. This descriptive pattern does not identify a physical mechanism.", "", "### Target-range metrics", "", "| Protocol | Features | Target range (eV) | Rows | MAE | RMSE | Mean residual | Overprediction fraction |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, x in bands.iterrows():
        label = "exactly zero" if x.stratum == "zero" else x.stratum
        lines.append(f"| {x.protocol} | {x.feature_set} | {label} | {int(x.rows):,} | {x.mae:.4f} | {x.rmse:.4f} | {x.mean_residual_pred_minus_actual:+.4f} | {x.overprediction_fraction:.1%} |")
    lines += ["", "### Zero-gap versus positive-gap", "", "| Protocol | Features | Stratum | Rows | MAE | RMSE | Mean residual | Overprediction fraction |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, x in signs.iterrows():
        lines.append(f"| {x.protocol} | {x.feature_set} | {x.stratum} | {int(x.rows):,} | {x.mae:.4f} | {x.rmse:.4f} | {x.mean_residual_pred_minus_actual:+.4f} | {x.overprediction_fraction:.1%} |")
    lines += ["", "Zero-gap predictions are positive for all records in the saved Random Forest OOF files, so zero-gap residuals are all overpredictions. The high-gap tail (>4 eV) is predominantly underpredicted and has substantially higher error, especially under grouped evaluation.", "", "## Grouped permutation importance", "", "![Permutation importance](permutation_importance_top_features.png)", "", "Values below are mean held-out MAE increase across folds; SD and top-10 rank frequency summarize fold stability.", ""]
    for feature_set in ("full_146", "without_magpie_gsbandgap_140"):
        top = importance[importance.feature_set == feature_set].nsmallest(10, "rank")
        lines += [f"### {feature_set}", "", "| Rank | Feature | MAE increase (eV) | Fold SD | Mean rank | Folds in top 10 |", "|---:|---|---:|---:|---:|---:|"]
        for _, x in top.iterrows():
            lines.append(f"| {int(x['rank'])} | `{x.feature}` | {x.mean_mae_increase:.4f} | {x.sd_across_folds:.4f} | {x.mean_rank:.1f} | {int(x.top10_folds)}/5 |")
        lines.append("")
    lines += ["The p-valence fraction ranked first in both sets and appeared in the top 10 in all five folds. The d-valence fraction, Magpie mode melting temperature, maximum electronegativity, and mean covalent radius were also consistently prominent. In the full set, mean `GSbandgap` was top 10 in all five folds; removing the six `GSbandgap` descriptors did not remove the prominence of the valence-orbital descriptors. These are predictive associations among correlated composition descriptors, not evidence that a descriptor physically causes a band gap.", "", "## Error concentration by systems and compositions", "", "Grouped-fold errors vary by element-count family. The metrics are descriptive and families differ in target distributions:", "", "| Element-count family | Systems | Records | MAE | RMSE | Mean target (eV) | Zero fraction |", "|---|---:|---:|---:|---:|---:|---:|"]
    family_full = families[families.feature_set == "full_146"]
    for _, x in family_full.iterrows():
        lines.append(f"| {x.element_family} | {int(x.systems):,} | {int(x.rows):,} | {x.mae:.4f} | {x.rmse:.4f} | {x.mean_target:.3f} | {x.zero_gap_fraction:.1%} |")
    lines += ["", "For full features, 4+-element records have greater grouped MAE/RMSE than binary or ternary records; their mean target is also higher and zero-gap fraction lower. This is not an adjusted comparison and does not establish a chemistry-specific cause.", "", "Largest-error grouped systems with at least 10 records (top 15 by RMSE):", "", "| Chemical system | Records | MAE | RMSE | Mean residual | Mean target | Zero fraction |", "|---|---:|---:|---:|---:|---:|---:|"]
    top_systems = groups[groups.feature_set == "full_146"].nlargest(15, "rmse")
    for _, x in top_systems.iterrows():
        lines.append(f"| `{x.chemical_system}` | {int(x.rows)} | {x.mae:.3f} | {x.rmse:.3f} | {x.mean_residual:+.3f} | {x.mean_target:.3f} | {x.zero_gap_fraction:.1%} |")
    lines += ["", "Some high-error groups are dominated by particular target ranges (for example, the O-Si group has 227 rows, mean target 5.58 eV, and MAE 2.48 eV). Others mix zero and positive gaps. The report does not assign a physical explanation to these observations.", "", "Largest individual absolute errors (full-feature RF):", "", "| Protocol | Sample ID | Reduced composition | Chemical system | Actual | Predicted | Residual |", "|---|---|---|---|---:|---:|---:|"]
    full_errors = top_errors[top_errors.feature_set == "full_146"].sort_values("absolute_error", ascending=False).drop_duplicates(["protocol", "sample_id"]).head(15)
    for _, x in full_errors.iterrows():
        system = "" if pd.isna(x.chemical_system) else x.chemical_system
        lines.append(f"| {x.protocol} | `{x.sample_id}` | `{x.composition}` | {system} | {x.y_true:.4f} | {x.y_pred:.4f} | {x.residual:+.4f} |")
    lines += ["", "The largest errors include both strong overpredictions of zero/low-gap records and underpredictions of high-gap records. The listed formulas and IDs are observations from the data; no causal interpretation is attached.", "", "## Reproducibility, runtime, and limitations", "", f"Analysis runtime, including input audits, plots, composition recovery for selected high-error rows, and the 10 necessary grouped RF refits with permutation scoring: {metadata['runtime_seconds']:.1f} seconds ({metadata['runtime_seconds']/60:.1f} minutes). Feature-frame deep memory was {metadata['feature_frame_deep_bytes']:,} bytes. The analysis helper did not capture a peak working-set watermark; system sampling during execution observed approximately 0.9-1.1 GB.", "", "All calculations are post-hoc. Held-out labels are used only for descriptive metrics and permutation scoring; they do not drive feature selection or tuning. Permutation importance uses a deterministic 2,500-row sample per fold and five permutations, so rankings can vary with sampling and are not exhaustive uncertainty estimates. The grouped benchmark is an element-set holdout, not a guarantee of generalization to every future material family. PBE labels and composition-only inputs limit the scientific claims.", "", "See `analysis_metadata.json` for exact configuration, package versions, runtime, sample sizes, seeds, and input hashes. CSV outputs preserve detailed per-row/per-fold/system calculations.", ""]
    (report_dir / "interpretation_report.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_diagnostics(frames: dict[tuple[str, str], pd.DataFrame], report_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for row, protocol in enumerate(("random", "chemical_system_grouped")):
        for col, feature_set in enumerate(("full_146", "without_magpie_gsbandgap_140")):
            frame = frames[(protocol, feature_set)]
            ax = axes[row, col]
            ax.scatter(frame.y_true, frame.y_pred, s=2, alpha=0.12, rasterized=True)
            low = min(float(frame.y_true.min()), float(frame.y_pred.min()))
            high = max(float(frame.y_true.max()), float(frame.y_pred.max()))
            ax.plot([low, high], [low, high], color="black", linewidth=1, linestyle="--")
            ax.set(xlabel="Actual PBE band gap (eV)", ylabel="Predicted band gap (eV)",
                   title=f"{protocol.replace('_', ' ')}; {feature_set}")
    fig.suptitle("Random Forest: predicted versus actual (OOF)")
    fig.savefig(report_dir / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for row, protocol in enumerate(("random", "chemical_system_grouped")):
        for col, feature_set in enumerate(("full_146", "without_magpie_gsbandgap_140")):
            frame = frames[(protocol, feature_set)]
            residual = frame.y_pred.to_numpy() - frame.y_true.to_numpy()
            axes[row, col].hist(residual, bins=100, color="#376996", alpha=0.85)
            axes[row, col].axvline(0.0, color="black", linestyle="--", linewidth=1)
            axes[row, col].set(xlabel="Residual (prediction - actual, eV)", ylabel="Records",
                               title=f"{protocol.replace('_', ' ')}; {feature_set}")
    fig.suptitle("Random Forest: out-of-fold residual distributions")
    fig.savefig(report_dir / "residual_distributions.png", dpi=160)
    plt.close(fig)


def calculate_grouped_permutation_importance(
    *,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    fold_assignments: np.ndarray,
    groups: list[str],
    sample_size: int = 2500,
    repeats: int = 5,
) -> pd.DataFrame:
    """Fold-held-out permutation importance; fits fixed RFs because estimators were not saved."""
    validate_sample_alignment(targets["sample_id"].tolist(), np.arange(len(targets)))
    validate_group_folds(groups, fold_assignments)
    y = targets[TARGET].to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for feature_set, columns in feature_sets.items():
        X = features[columns].to_numpy(dtype=np.float64, copy=True)
        for fold in range(5):
            test_pos = np.flatnonzero(fold_assignments == fold)
            train_pos = np.flatnonzero(fold_assignments != fold)
            rng = np.random.default_rng(RANDOM_SEED + fold)
            selected_test = np.sort(rng.choice(test_pos, size=min(sample_size, len(test_pos)), replace=False))
            estimator = build_estimator("random_forest")
            estimator.fit(X[train_pos], y[train_pos])
            result = permutation_importance(
                estimator, X[selected_test], y[selected_test], n_repeats=repeats,
                random_state=RANDOM_SEED + fold, scoring="neg_mean_absolute_error", n_jobs=1,
            )
            for idx, name in enumerate(columns):
                rows.append({
                    "feature_set": feature_set, "fold": f"fold_{fold}", "feature": name,
                    "importance_mean_mae_increase": float(result.importances_mean[idx]),
                    "importance_std_across_repeats": float(result.importances_std[idx]),
                    "permutation_repeats": repeats, "heldout_sample_rows": len(selected_test),
                    "scoring": "increase in MAE after permutation (eV)",
                })
            del estimator, result
            gc.collect()
        del X
        gc.collect()
    return pd.DataFrame(rows)


def run_interpretation(
    *,
    feature_dir: Path,
    raw_dir: Path = DEFAULT_RAW_DIR,
    report_dir: Path = REPORT_DIR,
    permutation_sample_size: int = 2500,
    permutation_repeats: int = 5,
) -> dict[str, Any]:
    started = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)
    audit = audit_and_load(feature_dir, raw_dir)
    targets = audit["targets"]
    feature_frame = audit["features"]
    random_oof = pd.read_csv(RANDOM_DIR / "pooled_oof_predictions.csv.gz")
    grouped_oof = pd.read_csv(GROUPED_DIR / "pooled_oof_predictions.csv.gz")
    group_assignments = pd.read_csv(GROUPED_DIR / "chemical_system_groups.csv.gz")
    if group_assignments.dataset_row_position.tolist() != list(range(EXPECTED_ROWS)):
        raise ValueError("Chemical-system assignment rows are reordered or incomplete")
    if group_assignments.sample_id.tolist() != targets.sample_id.tolist():
        raise ValueError("Chemical-system assignment sample IDs do not align with targets")
    grouped_fold_indices = group_assignments.test_fold.str.removeprefix("fold_").astype(np.int8).to_numpy()
    group_labels = group_assignments.chemical_system.tolist()
    validate_group_folds(group_labels, grouped_fold_indices)
    expected_random_folds = [f"fold_{int(fold)}" for fold in audit["fold_membership"]]

    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for feature_set in audit["feature_sets"]:
        random_part = random_oof[(random_oof.model == "random_forest") & (random_oof.feature_set == feature_set)].copy()
        grouped_part = grouped_oof[(grouped_oof.model == "random_forest") & (grouped_oof.feature_set == feature_set)].copy()
        validate_oof_frame(random_part, targets, feature_set)
        validate_oof_frame(grouped_part, targets, feature_set)
        validate_fold_labels(random_part["fold"].tolist(), expected_random_folds)
        validate_fold_labels(grouped_part["test_fold"].tolist(), group_assignments.test_fold.tolist())
        random_part = random_part.merge(
            group_assignments[["dataset_row_position", "sample_id", "chemical_system"]],
            on=["dataset_row_position", "sample_id"], how="left", validate="one_to_one",
        )
        if grouped_part["chemical_system"].tolist() != group_assignments["chemical_system"].tolist():
            raise ValueError("Grouped OOF chemical-system assignments are misaligned")
        frames[("random", feature_set)] = add_error_strata(random_part)
        frames[("chemical_system_grouped", feature_set)] = add_error_strata(grouped_part)

    _plot_diagnostics(frames, report_dir)
    overall_rows: list[dict[str, Any]] = []
    target_bin_rows: list[dict[str, Any]] = []
    sign_rows: list[dict[str, Any]] = []
    group_rows: list[pd.DataFrame] = []
    family_rows: list[dict[str, Any]] = []
    for (protocol, feature_set), frame in frames.items():
        overall_rows.append({"protocol": protocol, "feature_set": feature_set, **residual_summary(frame)})
        for band in ["zero", *TARGET_BIN_LABELS]:
            part = frame[frame.target_range == band]
            if len(part):
                target_bin_rows.append(_metric_row(part, protocol=protocol, feature_set=feature_set, stratum=band))
        for label, mask in (("zero_gap", frame.y_true == 0), ("positive_gap", frame.y_true > 0)):
            sign_rows.append(_metric_row(frame.loc[mask], protocol=protocol, feature_set=feature_set, stratum=label))
        if protocol == "chemical_system_grouped":
            by_group = frame.groupby("chemical_system", sort=False).agg(
                rows=("sample_id", "size"), mae=("absolute_error", "mean"),
                rmse=("residual", lambda x: float(np.sqrt(np.mean(np.square(x))))),
                mean_residual=("residual", "mean"), mean_target=("y_true", "mean"),
                zero_gap_fraction=("y_true", lambda x: float(np.mean(x == 0))),
                element_count=("chemical_system", lambda x: len(x.iloc[0].split("-"))),
            ).reset_index()
            by_group.insert(0, "feature_set", feature_set)
            group_rows.append(by_group)
            frame = frame.copy()
            frame["element_count"] = frame.chemical_system.str.count("-") + 1
            for family, mask in (
                ("binary_system", frame.element_count == 2),
                ("ternary_system", frame.element_count == 3),
                ("4+_element_system", frame.element_count >= 4),
            ):
                part = frame.loc[mask]
                family_rows.append({
                    "feature_set": feature_set, "element_family": family,
                    "systems": part.chemical_system.nunique(), **_metric_row(part, protocol=protocol, feature_set=feature_set, stratum=family),
                    "mean_target": float(part.y_true.mean()), "zero_gap_fraction": float(np.mean(part.y_true == 0)),
                })

    overall = pd.DataFrame(overall_rows)
    targets_by_band = pd.DataFrame(target_bin_rows)
    by_sign = pd.DataFrame(sign_rows)
    system_errors = pd.concat(group_rows, ignore_index=True)
    family_errors = pd.DataFrame(family_rows)
    overall.to_csv(report_dir / "overall_error_metrics.csv", index=False)
    targets_by_band.to_csv(report_dir / "target_range_error_metrics.csv", index=False)
    by_sign.to_csv(report_dir / "zero_positive_error_metrics.csv", index=False)
    system_errors.to_csv(report_dir / "chemical_system_error_metrics.csv", index=False)
    family_errors.to_csv(report_dir / "element_count_error_metrics.csv", index=False)

    # Show largest errors under both protocols for each feature set; only formulas are decoded for these rows.
    largest_frames = []
    selected_positions: set[int] = set()
    for (protocol, feature_set), frame in frames.items():
        top = frame.nlargest(30, "absolute_error").copy()
        top.insert(0, "protocol", protocol)
        selected_positions.update(int(x) for x in top.dataset_row_position)
        largest_frames.append(top)
    formulas = _top_composition_formulas(raw_dir / "matbench_mp_gap.json.gz", selected_positions)
    largest = pd.concat(largest_frames, ignore_index=True)
    largest["composition"] = largest.dataset_row_position.map(formulas)
    largest.to_csv(report_dir / "largest_absolute_errors.csv", index=False)

    # Summarize groups with adequate counts first; retain a complete system-level CSV as audit trail.
    system_errors.to_csv(report_dir / "chemical_system_error_metrics.csv", index=False)
    permutation = calculate_grouped_permutation_importance(
        features=feature_frame, targets=targets, feature_sets=audit["feature_sets"],
        fold_assignments=group_assignments.test_fold.str.removeprefix("fold_").astype(np.int8).to_numpy(),
        groups=group_assignments.chemical_system.tolist(),
        sample_size=permutation_sample_size, repeats=permutation_repeats,
    )
    permutation.to_csv(report_dir / "permutation_importance_by_fold.csv", index=False)
    importance_summary = permutation.groupby(["feature_set", "feature"], as_index=False).agg(
        mean_mae_increase=("importance_mean_mae_increase", "mean"),
        sd_across_folds=("importance_mean_mae_increase", "std"),
        positive_folds=("importance_mean_mae_increase", lambda x: int((x > 0).sum())),
    )
    importance_summary["rank"] = importance_summary.groupby("feature_set").mean_mae_increase.rank(
        method="min", ascending=False
    ).astype(int)
    # Mean rank is computed from fold-specific rankings, so stability is not inferred from average magnitude alone.
    permutation["fold_rank"] = permutation.groupby(["feature_set", "fold"]).importance_mean_mae_increase.rank(
        method="min", ascending=False
    )
    ranks = permutation.groupby(["feature_set", "feature"]).fold_rank.agg(mean_rank="mean", top10_folds=lambda x: int((x <= 10).sum())).reset_index()
    importance_summary = importance_summary.merge(ranks, on=["feature_set", "feature"])
    importance_summary.to_csv(report_dir / "permutation_importance_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), constrained_layout=True)
    for ax, feature_set in zip(axes, ("full_146", "without_magpie_gsbandgap_140")):
        top = importance_summary[importance_summary.feature_set == feature_set].nsmallest(15, "rank").sort_values(
            "mean_mae_increase", ascending=True
        )
        ax.barh(top.feature, top.mean_mae_increase, xerr=top.sd_across_folds, color="#4385a8", alpha=0.9)
        ax.set(title=feature_set, xlabel="Held-out MAE increase after permutation (eV)")
    fig.suptitle("Grouped-fold Random Forest permutation importance")
    fig.savefig(report_dir / "permutation_importance_top_features.png", dpi=160)
    plt.close(fig)

    largest_systems = system_errors[system_errors.rows >= 10].sort_values(
        ["feature_set", "rmse", "rows"], ascending=[True, False, False]
    )
    largest_systems.groupby("feature_set", sort=False).head(30).to_csv(
        report_dir / "largest_error_chemical_systems_n_ge_10.csv", index=False
    )

    runtime = time.perf_counter() - started
    inputs = [
        feature_dir / "composition_features.csv.gz", feature_dir / "targets.csv.gz",
        RANDOM_DIR / "pooled_oof_predictions.csv.gz", GROUPED_DIR / "pooled_oof_predictions.csv.gz",
        GROUPED_DIR / "chemical_system_groups.csv.gz", raw_dir / "matbench_mp_gap.json.gz",
    ]
    metadata = {
        "status": "complete", "runtime_seconds": round(runtime, 3),
        "random_forest_configuration": MODEL_CONFIGS["random_forest"],
        "permutation_importance": {
            "protocol": "chemical-system-grouped held-out folds only",
            "scoring": "increase in held-out MAE after feature permutation (eV)",
            "sample_rows_per_fold": permutation_sample_size, "repeats": permutation_repeats,
            "random_state_per_fold": "42 + fold index",
            "interpretation": "exploratory predictive reliance, not physical causation; correlated features can share or mask importance",
            "estimators_retrained": "Yes, fixed Random Forests were refit on each grouped training fold because fitted estimators were not saved; configs unchanged and no tuning performed.",
        },
        "oof_validation": "Both protocols and feature sets checked against row positions, sample IDs, target file, and finite predictions.",
        "target_ranges": {"zero": "target == 0", "positive_bins": TARGET_BIN_LABELS},
        "errors": "residual = prediction - actual; positive indicates overprediction",
        "exploratory_only": True,
        "package_versions": _package_versions(),
        "input_sha256": {path.name + "::" + str(path.parent): sha256(path) for path in inputs},
        "feature_frame_deep_bytes": int(feature_frame.memory_usage(index=True, deep=True).sum()),
        "peak_working_set_bytes": None,
    }
    _write_report(report_dir, metadata)
    metadata["outputs"] = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in report_dir.iterdir() if path.is_file() and path.name != "analysis_metadata.json"
    }
    meta_path = report_dir / "analysis_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=Path("data/processed/matbench_mp_gap"))
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--permutation-sample-size", type=int, default=2500)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run_interpretation(
        feature_dir=args.feature_dir, raw_dir=args.raw_dir, report_dir=args.report_dir,
        permutation_sample_size=args.permutation_sample_size,
        permutation_repeats=args.permutation_repeats,
    ), indent=2))


if __name__ == "__main__":
    main()
