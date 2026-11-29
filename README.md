# COSC 735 — Resource-Efficient ML for Evil Twin and Rogue AP Detection

**Resource-Efficient Machine Learning for Real-Time Evil Twin and Rogue Access Point Detection in Wireless Networks**

## Study design and archived evidence

AWID3; Normal, Evil_Twin, RogueAP. Source-aware split (seed 121): 162,162 training, 17,044 validation, 33,068 test rows; no SourceFile overlap. RF, KNN and CNN were evaluated with 252 encoded features and a frozen 28-feature subset (88.89% reduction). A subsequent sensitivity experiment removed six timing/counter predictors, leaving 22 features (91.27% reduction relative to 252). This reused the same test partition and is not external validation.

`results/` holds archived primary metrics, the original ranked feature list, and the three ablation evidence files. Do not overwrite these files. `split_manifest.json` records source membership. `environment.txt` describes the observed November 29 environment, not a proven historical environment or tested lock.

## Data prerequisite

AWID3 is not redistributed. Obtain the original data from its provider. Supply the combined CSV `AWID3_EvilTwin_RogueAP_WithSource.csv` used for this study, preserving original columns, row order, exact source identifiers from `split_manifest.json`, and labels Normal, Evil_Twin, RogueAP. The split script checks row and class counts. The archive does not contain the original combination/extraction script or raw capture data; constructing the identical combined CSV from scratch remains an unverified prerequisite. Do not substitute a random split.

## Reproduce experiments

From repository root, install the general dependencies in an appropriate Python environment (`python -m pip install -r requirements.txt`). Consult the official PyTorch installation instructions for a CPU build. Exact installation from scratch has not been tested.

```powershell
python src/reproduce.py --data AWID3_EvilTwin_RogueAP_WithSource.csv --name frozen_run_01 --ablation
```

The runner copies the input into a new ignored `runs/frozen_run_01/` directory and runs scripts 01–08 in order. It refuses to reuse an existing run name. Outputs, models and generated figures stay in that directory. Omit `--ablation` to run only the six primary configurations. This is a new training/evaluation run, not a guarantee of identical metrics or timings.

For a separate dynamic feature-selection experiment:

```powershell
python src/reproduce.py --data AWID3_EvilTwin_RogueAP_WithSource.csv --name dynamic_run_01 --mode dynamic
```

Script 03 defaults to the archived 28 feature names in rank order; it maps them onto the newly encoded matrix and fails if names are missing. Historical importance values are not newly fitted. Dynamic mode retains the original training-only RF ranking and 95% cumulative threshold. A later selector run was documented as yielding 30 features; its cause has not been established. Dynamic outputs must not be substituted for the published 28-feature results. Script 08 independently reconstructs the frozen 28 and removes the six specified predictors. The runner does not combine dynamic mode with ablation.

Scripts 01–08 cover source splitting, preprocessing, selection, RF/KNN training, CNN training, evaluation, figures and ablation. Run through the runner rather than invoking scripts directly. New outputs require independent comparison with archived evidence; latency is hardware and execution dependent.

## Paper artifacts

- [Revised final paper (PDF)](paper/COSC735_Final_Paper.pdf) — authoritative fixed-layout manuscript, 27 pages.
- [Synchronized Word manuscript](paper/COSC735_Synchronized.docx) — editable text/equations and high-resolution table/figure images.
- [Manuscript source and instructions](paper/README.md) — APA author–date bibliography, all 13 regenerable vector PDFs, archived evidence and build scripts.
- [Literature audit](paper/LITERATURE_AUDIT.md) — publication-record verification and limitations.

The frozen-mode verification on November 29, 2026 completed all eight scripts and evaluated nine configurations; four confusion matrices matched exactly. The original results remain authoritative. See Appendix H. No dataset or trained models are redistributed.
