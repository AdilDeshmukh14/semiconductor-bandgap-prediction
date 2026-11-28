# CV project summary

**Composition-Based Prediction of Semiconductor Band Gaps (Matbench `mp_gap`)** - Built a reproducible pipeline to featurize 106,113 materials with 146 composition descriptors and evaluate four regression baselines across official and chemical-system-grouped folds. Random Forest achieved pooled MAE/RMSE of 0.3417/0.6026 eV on official folds and 0.4376/0.7193 eV on held-out element combinations. Compared a two-stage zero/positive-gap RF and analyzed out-of-fold errors and permutation importance. Targets are PBE-calculated labels; no experimental validation was performed.
