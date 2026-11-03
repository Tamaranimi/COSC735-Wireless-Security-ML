# COSC 735 — Resource-Efficient ML for Evil Twin and Rogue AP Detection

This repository contains the reproducibility code for the COSC 735 final research paper:

**Resource-Efficient Machine Learning for Real-Time Evil Twin and Rogue Access Point Detection in Wireless Networks**

## Study design

- Dataset: AWID3
- Classes: `Normal`, `Evil_Twin`, `RogueAP`
- Final source-aware split: 162,162 train / 17,044 validation / 33,068 test
- No `SourceFile` overlap across partitions
- Full encoded representation: 252 features
- Reduced representation: 28 features (88.89% reduction)
- Models: Random Forest, KNN, CNN
- Final evaluation: frozen held-out test set

## Repository structure

- `src/01_source_aware_split.py` — recreates the final source-aware split from the combined dataset and manifest.
- `src/02_prepare_features.py` — applies the documented V3 preprocessing and builds the 252-feature encoded representation.
- `src/03_select_features.py` — Random-Forest importance selection to the smallest subset reaching 95% cumulative importance.
- `src/04_train_rf_knn.py` — trains full/reduced Random Forest and KNN models.
- `src/05_train_cnn.py` — trains full/reduced 1D CNN models using the documented architecture and class weighting.
- `src/06_evaluate_final_test.py` — frozen test evaluation with repeated inference timing, classification metrics, FPR, and confusion matrices.
- `src/07_create_figures.py` — creates the three final paper figures.
- `split_manifest.json` — exact source-file group membership for train/validation/test.
- `results/` — selected-feature list and final held-out test result table.

## Data

The AWID3 dataset is not redistributed in this repository. Obtain AWID3 from its official source. The scripts expect a combined file named:

`AWID3_EvilTwin_RogueAP_WithSource.csv`

with the original AWID3 columns plus `SourceFile` and `Label`.

## Reproduction order

```bash
python src/01_source_aware_split.py
python src/02_prepare_features.py
python src/03_select_features.py
python src/04_train_rf_knn.py
python src/05_train_cnn.py
python src/06_evaluate_final_test.py
python src/07_create_figures.py
```

## Final reported results

The frozen results are preserved in `results/AWID3_FINAL_TEST_RESULTS.csv`. No model or feature tuning should be performed after viewing the held-out test results.
