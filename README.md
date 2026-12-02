# Predicting Band Gaps from Chemical Composition

This project explores a simple question: how well can machine-learning models estimate a material's band gap when they only know which elements are present and their proportions?

I used the Matbench `mp_gap` dataset and composition-based features from matminer. The target is the PBE-calculated band gap in the dataset (`gap pbe`, in eV), not an experimental measurement.

## What I tried

- Loaded and checked the 106,113 records in Matbench `mp_gap`.
- Converted each crystal structure to its chemical composition.
- Generated 146 composition features using Magpie, Stoichiometry and ValenceOrbital.
- Compared a mean baseline, Ridge Regression, Random Forest and HistGradientBoosting.
- Evaluated the models using the official Matbench folds.
- Ran a second evaluation where records with the same set of elements were kept in the same fold.
- Looked at Random Forest errors and feature importance.
- Tried a two-stage model: first classify zero-gap vs positive-gap records, then predict the positive gap.

I kept the zero-gap records in the dataset. I also compared the full feature set with a 140-feature version that leaves out the six Magpie `GSbandgap` descriptors.

## Results

Random Forest performed best among the fixed regression models I tested.

| Evaluation | MAE (eV) | RMSE (eV) | R² |
|---|---:|---:|---:|
| Official Matbench folds | 0.3417 | 0.6026 | 0.8580 |
| Held-out element combinations | 0.4376 | 0.7193 | 0.7976 |

The second split is harder: a test record's exact combination of elements is not present in the training fold. It does not mean every element in the test set is completely new to the model.

The two-stage model reduced MAE a little, but its RMSE was higher and its R² was lower than direct Random Forest. So I kept direct Random Forest as the main result rather than calling the two-stage model an overall improvement.

## What I learned / limitations

- Composition features can be useful, but they do not describe crystal geometry or distinguish different structures with the same composition.
- Performance drops when the model is tested on element combinations it did not see during training.
- The target is calculated using PBE. These results should not be read as experimental band-gap accuracy.
- The `GSbandgap` features contain elemental ground-state band-gap information. They are not the compound-level target, but I tested the model without them to see how sensitive the results were.
- I used fixed model settings rather than doing a hyperparameter search. The results are a baseline study, not a claim that these are the best possible models.

## Running the project

Use 64-bit Python 3.11 or 3.12. From the repository root:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
python -m pytest -q
```

Download the source data and run the pipeline in this order:

```bash
python -m semiconductor_bandgap_prediction.data_acquisition --download
python -m semiconductor_bandgap_prediction.feature_engineering
python -m semiconductor_bandgap_prediction.baseline_models
python -m semiconductor_bandgap_prediction.chemical_generalization
python -m semiconductor_bandgap_prediction.model_interpretation
python -m semiconductor_bandgap_prediction.two_stage_model
```

The data download needs an internet connection. The pipeline writes generated data and reports locally; these files are not all tracked in Git. Check the scripts' command-line options before rerunning if you want to keep existing report outputs.

## More detail

The [research report](reports/final_research_report/final_research_report.md) has the model comparisons, evaluation setup, error analysis and references. A shorter [project summary for a CV](reports/final_research_report/cv_summary.md) is also available.

## Data and references

The project uses the Matbench `mp_gap` benchmark. Please refer to the Matbench paper and dataset documentation when using or comparing these results:

- Dunn et al., [Benchmarking materials property prediction methods: the Matbench test set and Automatminer reference algorithm](https://doi.org/10.1038/s41524-020-00406-3), 2020.
- Ward et al., [A general-purpose machine learning framework for predicting properties of inorganic materials](https://doi.org/10.1038/npjcompumats.2016.28), 2016.
- Ward et al., [Matminer: An open source toolkit for materials data mining](https://doi.org/10.1016/j.commatsci.2018.05.018), 2018.

The original code in this repository is licensed under MIT. Dataset and third-party materials remain under their respective terms; the code license does not relicense them.
