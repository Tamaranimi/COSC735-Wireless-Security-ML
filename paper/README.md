# Paper artifact folder

Upload this entire `paper/` folder into the existing COSC735-Wireless-Security-ML repository. It is designed not to replace the repository's root README or source-code folders.

# COSC 735 - Resource-Efficient ML for Evil Twin and Rogue AP Detection

This folder is a GitHub-ready, regenerable paper artifact for the COSC 735 wireless-security research project.

## What is reproducible

- `results/final_test_results.csv` - frozen held-out metrics for all 6 model configurations
- `results/split_summary.csv` - source-aware split counts
- `results/confusion_matrices.csv` - all 6 frozen confusion matrices
- `results/selected_features.csv` - 28-feature reduced representation
- `scripts/generate_figures.py` - regenerates all publication figures as vector PDF + PNG
- `scripts/generate_tables.py` - regenerates LaTeX tables from CSV
- `paper/main.tex` - single-column academic preprint manuscript
- `paper/references.bib` - BibTeX references

The AWID3 dataset is **not redistributed**.

## Regenerate figures and tables

```bash
python -m pip install -r requirements.txt
python build.py
```

Generated files appear under `figures/` and `tables/`.

## Compile the paper

From the `paper/` directory:

```bash
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

The manuscript follows the Pattern Recognition project-paper style: US Letter, single-column preprint layout, numbered sections, booktabs tables, vector figures, and BibTeX references. No AI-disclosure section is included.

## Frozen-result rule

The held-out test results are frozen. Regeneration scripts only recreate presentation artifacts from the saved result files; they do not retune models or modify test results.
