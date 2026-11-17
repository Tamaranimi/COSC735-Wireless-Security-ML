# COSC 735 — Resource-Efficient ML for Evil Twin and Rogue AP Detection

This repository contains the reproducibility code, results, and research-paper materials for the COSC 735 final research project:

**Resource-Efficient Machine Learning for Real-Time Evil Twin and Rogue Access Point Detection in Wireless Networks**

## Final Research Paper

The final paper is available here:

- [COSC735 Final Paper (PDF)](paper/COSC735_Final_Paper.pdf)

The `paper/` directory contains the manuscript source, bibliography, reproducible figures and tables, CSV result files, and supporting scripts used to reproduce the paper assets.

### Paper Package

- `paper/main.tex` — LaTeX manuscript source
- `paper/references.bib` — bibliography used by the manuscript
- `paper/figures/` — generated PDF and PNG versions of the final figures
- `paper/tables/` — generated LaTeX tables used in the manuscript
- `paper/results/` — CSV source files for tables, figures, split summaries, selected features, and confusion matrices
- `paper/scripts/generate_figures.py` — regenerates the final figures from saved CSV results
- `paper/scripts/generate_tables.py` — regenerates the LaTeX tables from saved CSV results
- `paper/README.md` — paper-specific reproducibility information

## Study Design

- Dataset: AWID3
- Classes: `Normal`, `Evil_Twin`, `RogueAP`
- Final source-aware split: 162,162 train / 17,044 validation / 33,068 test
- No `SourceFile` overlap across partitions
- Full encoded representation: 252 features
- Reduced representation: 28 features
- Feature reduction: 88.89%
- Models: Random Forest, KNN, CNN
- Final evaluation: frozen held-out test set

## Repository Structure

- `src/01_source_aware_split.py` — recreates the final source-aware split
- `src/02_prepare_features.py` — applies the documented V3 preprocessing
- `src/03_select_features.py` — performs Random Forest feature selection
- `src/04_train_rf_knn.py` — trains full and reduced RF and KNN models
- `src/05_train_cnn.py` — trains full and reduced CNN models
- `src/06_evaluate_final_test.py` — performs frozen held-out test evaluation
- `src/07_create_figures.py` — creates the final experiment figures
- `split_manifest.json` — exact source-file membership for train, validation, and test
- `results/` — selected features and final held-out test results
- `paper/` — final paper, LaTeX source, figures, tables, CSVs, and supporting scripts

## Data

The AWID3 dataset is not redistributed in this repository.

The scripts expect a combined file named:

`AWID3_EvilTwin_RogueAP_WithSource.csv`

with the original AWID3 columns plus `SourceFile` and `Label`.

## Reproduction Order

```bash
python src/01_source_aware_split.py
python src/02_prepare_features.py
python src/03_select_features.py
python src/04_train_rf_knn.py
python src/05_train_cnn.py
python src/06_evaluate_final_test.py
python src/07_create_figures.py