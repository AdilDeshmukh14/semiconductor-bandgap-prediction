# Composition-Based Prediction of Matbench PBE Band Gaps

## Executive summary

This project evaluates how well fixed composition-derived descriptors predict the band-gap labels in Matbench `mp_gap`. The target is the dataset's **PBE-calculated band gap (`gap pbe`, eV)**. It is not an experimental optical gap, and the reported scores do not establish experimental accuracy.

The validated dataset contains 106,113 structure-target records, including 46,151 zero-gap records (43.49%). Each structure was converted to composition and represented by 146 descriptors. Four fixed regression baselines were assessed using the five official Matbench folds; chemical-system GroupKFold evaluation, Random Forest error and feature analysis, and a two-stage zero/positive experiment followed.

Direct Random Forest (RF) had the strongest overall continuous performance among the fixed baselines. Its pooled out-of-fold (OOF) MAE/RMSE/R² were 0.3417 eV / 0.6026 eV / 0.8580 on official folds and 0.4376 eV / 0.7193 eV / 0.7976 under chemical-system grouping. Grouped evaluation is more difficult and is the more relevant estimate here when the intended deployment includes element combinations absent from training. The two-stage RF is a reasonable alternative if lower average absolute error or explicit zero classification is prioritized, but it has higher RMSE and lower R² than direct RF in both protocols. No models were tuned and no new model or dataset was introduced during this consolidation.

## 1. Research question and scope

The question is whether composition descriptors alone can predict Matbench `mp_gap` labels, and how performance changes when test records come from chemical systems absent from training. The input structures are reduced to composition; crystal geometry, atomic coordinates, and structure topology are not model inputs. All evaluations are supervised prediction against the dataset's PBE labels.

The official Matbench folds provide the standard benchmark comparison. The separate grouped split places every record with the same sorted element set in one fold. This tests held-out **element combinations**. It does **not** guarantee that every individual element is absent from training: a test system such as A-B can contain elements A and B that appear in other training systems. Nor does an element-set grouping distinguish polymorphs, oxidation states, or stoichiometries sharing the same element set.

## 2. Dataset and features

The acquired task is `matbench_mp_gap`, with 106,113 structure-target rows and five official folds. Acquisition validation checks schema, row order, IDs, duplicates, and fold assignment. The target ranges from 0 to 9.7212 eV (mean 1.2146, median 0.2738); 43.49% of records have exactly zero target. No zero-gap rows were removed.

The feature pipeline converts each structure to composition and generates 146 values: 132 Magpie `ElementProperty` statistics, six `Stoichiometry` p-norms, and eight `ValenceOrbital` average/fraction features. A 140-feature sensitivity set removes the six Magpie `GSbandgap` statistics. In Magpie, `GSbandgap` is an elemental lookup-table property: the DFT band-gap energy of an element's 0 K ground-state structure, sourced from OQMD. `ElementProperty` then computes composition-weighted statistics (minimum, maximum, range, mean, average deviation, and mode) over the constituent elements. These are not the Matbench compound-level `gap pbe` labels, and the target column itself is kept separately from the feature matrix. However, the descriptor family introduces pre-existing DFT band-gap information about the constituent elements, so the full-feature model should be interpreted as using that prior elemental information. The 140-feature ablation tests sensitivity to those six inputs; it does not prove absence of all target-related information, establish causality, or show that the descriptors are leakage. All records were featurized without reported failure or missing values.

## 3. Evaluation design

Four fixed regressors were evaluated: training-mean `DummyRegressor`, standardized Ridge (`alpha=1`), Random Forest (100 trees, depth 20, leaf minimum 2, `max_features=0.5`, seed 42), and `HistGradientBoostingRegressor` (learning rate 0.1, 200 iterations, 31 leaves, leaf minimum 30, L2 1.0, no early stopping, seed 42). Ridge scaling is fit within each training fold. No hyperparameter search was conducted. Both feature sets use the same model configurations.

For official evaluation, the five Matbench partitions are preserved. For grouped evaluation, the key is the sorted unique element symbols from each composition and scikit-learn `GroupKFold(n_splits=5)` assigns complete groups to held-out folds without using targets. The evaluation artifacts confirm no group or sample-ID overlap and one OOF prediction per row. Test folds contain 21,222 or 21,223 records. Pooled metrics are calculated across the complete OOF vectors; fold summaries use the population standard deviation (ddof=0). MAE and RMSE are in eV.

The two-stage experiment uses the same existing fold assignments and features. A balanced RF classifier predicts zero versus positive PBE target at a fixed probability threshold of 0.5. A positive-only RF regressor is trained using positive-target training records only; test labels do not determine stage-two membership. Classified-zero test records are assigned exactly 0 eV. The threshold was fixed before evaluation and not optimized.

## 4. Results

### 4.1 Fixed baseline comparison

Pooled OOF results for the full 146-feature set are below; values are from `reports/baseline_models/model_summary.csv`.

| Model | Official MAE (eV) | Official RMSE (eV) | Official R² | Grouped MAE (eV) | Grouped RMSE (eV) | Grouped R² |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 1.3272 | 1.5990 | -0.0000 | 1.3272 | 1.5990 | -0.0001 |
| Ridge | 0.8559 | 1.1210 | 0.5085 | 0.8643 | 1.1312 | 0.4995 |
| HistGradientBoosting | 0.4435 | 0.6965 | 0.8102 | 0.4904 | 0.7543 | 0.7774 |
| Random Forest | **0.3417** | **0.6026** | **0.8580** | **0.4376** | **0.7193** | **0.7976** |

The 140-feature RF sensitivity result was 0.3442/0.6050 eV MAE/RMSE and R² 0.8568 on official folds; grouped results were 0.4401/0.7194 eV and R² 0.7976. Removing the six `GSbandgap` features slightly worsened official RF metrics but left grouped metrics nearly unchanged. Because the other descriptors were computed from the same compositions and this is not a causal test, this comparison should not be interpreted as evidence of descriptor causality or leakage.

### 4.2 Generalization to held-out element combinations

For full-feature RF, grouped performance changed from the official-fold pooled MAE 0.3417 eV, RMSE 0.6026 eV, R² 0.8580 to grouped MAE 0.4376 eV, RMSE 0.7193 eV, R² 0.7976. This degradation is consistent with the increased difficulty of predicting records whose exact element combination did not occur in training. It does not measure generalization to entirely novel elements, and it does not establish performance outside this dataset's chemistry and label-generation process.

There are 39,619 distinct element-set groups. Group sizes are highly skewed: 23,139 systems are singletons; the largest group has 1,499 records. Test row counts are well balanced, but group counts are not the optimization target. In the grouped RF error summaries, zero-gap records have MAE 0.2367 eV, while positive-gap records have MAE 0.5922 eV. Records with targets above 4 eV have higher error and are generally underpredicted. These are descriptive strata and are affected by target distributions.

### 4.3 RF interpretation and error analysis

Interpretation used saved RF OOF predictions, checked against IDs and targets, for both protocols and feature sets. The full-feature RF's mean residual (prediction minus target) was +0.0068 eV on official folds and +0.0041 eV grouped, but average residual hides substantial subgroup errors. Since target-zero rows received positive direct-RF predictions, all zero rows were overpredicted. High-gap examples were often underpredicted. Grouped errors increased for the four-or-more-element family (MAE 0.6034 eV) compared with binaries (0.2454 eV) and ternaries (0.3488 eV); these groups have different target distributions, so the contrast is not adjusted for composition or target range.

Grouped held-out permutation importance ranked the fraction of p-valence electrons highest in both descriptor sets; fraction of d-valence electrons, Magpie mode melting temperature, maximum electronegativity, and mean covalent radius also ranked highly. Permutation importance is predictive reliance under this fitted model and split. Correlated descriptors can share or mask importance, so these rankings are neither causal nor a physical explanation. The saved plots and error tables are in `reports/model_interpretation/`.

### 4.4 Two-stage classification and regression

The full-feature grouped classifier achieved accuracy 0.8915, positive-class precision 0.8825, recall 0.9320, F1 0.9066, and ROC-AUC 0.9534. On official folds ROC-AUC was 0.9624. These classification scores do not by themselves show improved continuous predictions.

| Protocol | Method | MAE (eV) | RMSE (eV) | R² |
|---|---|---:|---:|---:|
| Grouped | Direct RF | 0.4376 | **0.7193** | **0.7976** |
| Grouped | Two-stage RF | **0.4235** | 0.7508 | 0.7795 |
| Official | Direct RF | 0.3417 | **0.6026** | **0.8580** |
| Official | Two-stage RF | **0.3269** | 0.6327 | 0.8434 |

The two-stage approach lowers MAE by about 0.014–0.015 eV across the full-feature protocols but raises RMSE by about 0.030–0.032 eV and lowers R². Direct RF therefore remains the primary model for balanced continuous prediction: it has the best RMSE and R² of the two options, and is the strongest fixed baseline overall. The two-stage model is an alternative where reducing average absolute error or making an explicit zero/positive decision has higher priority and the larger-error tail is acceptable. Neither result is universally superior across metrics.

## 5. Consolidated milestone record

1. **Dataset acquisition and validation:** acquired and validated 106,113 `matbench_mp_gap` records, target schema, row mapping, and five official folds; retained all records.
2. **Composition feature engineering:** generated the 146-column matrix with no recorded failures or missing values; preserved a six-column `GSbandgap`-removed sensitivity matrix definition.
3. **Four-model baselines:** compared mean, Ridge, Random Forest, and HistGradientBoosting under official folds for both descriptor sets; fixed RF led the comparison.
4. **Chemical-system grouped evaluation:** evaluated the same fixed models under five-fold element-set GroupKFold and quantified the generalization gap.
5. **RF interpretation and error analysis:** validated OOF outputs and summarized residuals, target/chemistry strata, largest errors, grouped permutation importance, and plots.
6. **Two-stage experiment:** evaluated zero/positive classification followed by positive-only RF regression using existing folds; found a MAE versus RMSE/R² tradeoff.

This consolidated report is the public summary of the evaluated protocols and aggregate results. Detailed per-fold and per-record outputs are retained locally and are not included in the public repository.

## 6. Limitations

- Labels are PBE-calculated values from Matbench, not experimental band-gap measurements. No experimental validation was performed.
- Composition-only descriptors omit geometry, coordination, polymorphism, defects, and other structure-specific information.
- Element-set GroupKFold tests unseen combinations of elements, not necessarily unseen elements, and is a particular split definition rather than a universal deployment guarantee.
- Results are from fixed configurations with no tuning or uncertainty intervals across independent chemical systems. Fold standard deviations summarize five folds, not a full uncertainty analysis.
- The dataset has many zero targets and a broad, skewed positive tail. MAE, RMSE, and R² emphasize different error behavior; the largest target range has larger errors.
- The 140-feature ablation removes only six descriptors; it is not proof that all target-related prior information or descriptor dependence is absent.
- Permutation importance is exploratory, uses 2,500 sampled rows per fold and five repeats, and can be affected by feature correlation.
- The two-stage classifier uses a fixed 0.5 threshold and class weighting. False negatives are forced to zero in the combined prediction; no threshold or class-cost optimization was performed.
- Reproduction depends on access to the published Matbench source artifacts and compatible package versions. Metadata records versions and hashes, but there is no single fully locked environment file.

## 7. Conclusion

Within this fixed composition-only study, Random Forest provided the strongest baseline performance for predicting Matbench PBE gap labels. Testing on held-out element combinations reduced performance relative to standard Matbench folds, which demonstrates why evaluation protocol matters. RF errors were higher for positive and high-gap strata; feature-importance rankings identify predictive descriptor reliance but not physical causes. The two-stage model offers lower MAE and stronger explicit classification behavior at the cost of higher RMSE and lower R². These findings support direct RF as the primary model for balanced regression and the two-stage setup as a metric- or decision-specific alternative. They do not support claims of experimental accuracy, publication, peer review, or validated materials discovery.

## 8. Reproduction

From the repository root in PowerShell, using 64-bit Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q

# Download and validate official Matbench input artifacts (requires network access)
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.data_acquisition --download

# Generate the full cached descriptor and target files
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.feature_engineering

# Re-run the six research stages; these write into the historical report folders.
# Preserve/copy those folders first if you need to retain current results.
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.baseline_models
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.chemical_generalization
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.model_interpretation
.\.venv\Scripts\python.exe -m semiconductor_bandgap_prediction.two_stage_model
```

The four evaluation commands are included for full pipeline reproducibility and regenerate their own report directories. They are not required to read the saved results. To avoid replacing an existing historical run, first copy its report folder or pass a distinct `--report-dir` where that option is available. Raw and processed data are stored under `data/` and may be ignored by Git; redownload/recompute them when absent. The saved metadata records input/output SHA-256 hashes, fold checks, model configuration, package versions, and runtimes.

## 9. Repository reports and artifacts

- [Acquisition and feature code](../../src/semiconductor_bandgap_prediction/)
- Official-fold baseline comparisons, grouped evaluation, error analysis, and two-stage results are summarized in this report.
- Detailed chemical-system, interpretation, and record-level diagnostic artifacts are not included in the public file set.

## References

1. Dunn, A., Wang, Q., Ganose, A., Dopp, D. & Jain, A. “Benchmarking materials property prediction methods: the Matbench test set and Automatminer reference algorithm.” *npj Computational Materials* 6, 138 (2020). [https://doi.org/10.1038/s41524-020-00406-3](https://doi.org/10.1038/s41524-020-00406-3). Dataset, benchmark, and fold provenance.
2. Ward, L., Agrawal, A., Choudhary, A. & Wolverton, C. “A general-purpose machine learning framework for predicting properties of inorganic materials.” *npj Computational Materials* 2, 16028 (2016). [https://doi.org/10.1038/npjcompumats.2016.28](https://doi.org/10.1038/npjcompumats.2016.28). Magpie composition descriptors.
3. Ward, L. et al. “Matminer: An open source toolkit for materials data mining.” *Computational Materials Science* 152, 60–69 (2018). [https://doi.org/10.1016/j.commatsci.2018.05.018](https://doi.org/10.1016/j.commatsci.2018.05.018). Materials featurization toolkit.
4. Horton, M. K. et al. “Accelerated data-driven materials science with the Materials Project.” *Nature Materials* 24, 1522–1532 (2025). [https://doi.org/10.1038/s41563-025-02272-0](https://doi.org/10.1038/s41563-025-02272-0). Materials Project data and platform attribution.

Bibliographic details were checked against publisher and official Materials Project/Matbench records. No additional scientific citation is needed to substantiate project-specific results; those are cited to the saved artifacts above.
