# Composition-Based Prediction of Matbench PBE Band Gaps

This repository evaluates composition-only machine-learning models for the Matbench `mp_gap` task. The target is the dataset's **PBE-calculated band gap (`gap pbe`, eV)**, not an experimental optical measurement. The models use composition-derived descriptors and omit crystal geometry.

## Results at a glance

The validated dataset contains 106,113 structure-target records. All 46,151 zero-gap records were retained. Four fixed regression baselines were evaluated on the five official Matbench folds and on a separate five-fold chemical-system GroupKFold split.

| Evaluation | Primary model | Pooled MAE (eV) | RMSE (eV) | R² |
|---|---|---:|---:|---:|
| Official Matbench folds | Direct Random Forest | 0.3417 | 0.6026 | 0.8580 |
| Held-out element combinations | Direct Random Forest | 0.4376 | 0.7193 | 0.7976 |

Chemical-system grouping holds out combinations of elements. It does not necessarily hold out each element individually. The two-stage classifier/positive-only regressor achieved lower MAE, but higher RMSE and lower R² than direct RF under both protocols; direct RF is the primary balanced-regression result. These metrics describe prediction of PBE labels and are not experimental validation.

## Final research report

Read the [consolidated research report](reports/final_research_report/final_research_report.md) for the six milestones, methods, full comparisons, limitations, reproducibility instructions, and verified bibliography. A concise [CV project summary](reports/final_research_report/cv_summary.md) is also available.

Detailed historical outputs are preserved in:

- [Baseline evaluation](reports/baseline_models/baseline_results.md)
- [Two-stage experiment](reports/two_stage_model/two_stage_results.md)

Compact aggregate metrics, checksums, and run metadata are included beside the reports. Raw/processed datasets, exact fold assignments, per-record OOF predictions, named chemical-system examples, detailed error examples, and record-level diagnostic plots remain local and are excluded from version control; pipeline commands can regenerate them. Detailed system-level and interpretation reports are withheld pending confirmation of the applicable dataset redistribution terms.

## Licensing and data access

The project's original code is licensed under the [MIT License](LICENSE). This license applies only to original code authored for this project. Matbench and Materials Project datasets, third-party code, and other third-party materials remain subject to their own licenses and terms; they are not relicensed under MIT. Raw and processed datasets are not included in this repository. Materials Project states that its data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); review the [Materials Project terms of use](https://materialsproject.org/about/terms) before repackaging or publicly redistributing its data. Please cite Matbench and Materials Project as described in the final report. No redistribution rights to third-party materials are granted by this project's MIT license.

## Reproduce the pipeline

Use 64-bit Python 3.12 on Windows. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.data_acquisition --download
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.feature_engineering
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.baseline_models
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.chemical_generalization
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.model_interpretation
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.two_stage_model
```

Dataset download requires network access. The four evaluation commands regenerate their existing report folders; copy those folders or use a distinct `--report-dir` before rerunning if you need to preserve the current historical outputs. The source files and exact configuration are in `src/semiconductor_bandgap_prediction/`; dependency ranges and Python compatibility are declared in `pyproject.toml`. Metadata records resolved package versions and checksums, but the environment is not fully pinned in a lockfile.

## Data and methods

Features are 132 Magpie `ElementProperty` statistics, six `Stoichiometry` p-norms, and eight `ValenceOrbital` values. A 140-column sensitivity set excludes the six Magpie `GSbandgap` statistics. Fixed baselines are training mean, scaled Ridge, Random Forest, and HistGradientBoosting. No hyperparameter tuning was performed. Zero-gap records were retained throughout.

For details on dataset provenance and model configuration, see the final report and milestone artifacts. This project does not claim publication, peer review, experimental accuracy, or experimental validation.
