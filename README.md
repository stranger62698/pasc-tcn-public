# PASC-TCN

Public reproducibility repository for the Physics-Aware Spatial-Consistency Temporal Convolutional Network used in InSAR deformation-pattern recognition.

This is a fresh public export. Private documentation, patent disclosure files, private Git history, full raw datasets, trained weights, release archives, and the 755,780-row prediction table are intentionally excluded.

## Included

- Model, preprocessing, simulation, training, evaluation, ablation, transfer-learning, inference, and figure-generation code.
- Compact experiment summaries, publication figures, editable SVG/PDF exports, 600 dpi PNG/TIFF exports, and figure source tables.
- M1 pretraining and M3/M4 transfer-learning history/confusion-matrix source CSV files.
- Environment and workflow entry scripts.

## Main reported results

- PASC-TCN five-seed Accuracy: 93.92% ± 0.79%.
- PASC-TCN five-seed Macro-F1: 93.79% ± 0.81%.
- Fixed-seed M4 test Accuracy: 92.35%.
- Fixed-seed M4 test Macro-F1: 92.26%.

## Quick start

    python -m pip install -r requirements.txt
    python scripts/verify_paper_workflow_figures.py

Training and full-area inference require the authorized datasets listed in DATA.md. After placing them at the documented relative paths:

    python scripts/verify_installation.py
    python scripts/run_paper_workflow_figures.py
    python scripts/run_reproducible_experiments.py
    python scripts/run_full_area_prediction.py

PowerShell wrappers are also provided at the repository root.

## Repository layout

- code/: core research and plotting code.
- scripts/: portable workflow and verification entry points.
- data/: compact audit metadata only; large CSV files are excluded.
- results/: compact summaries and paper figures; weights and full prediction CSV are excluded.
- PUBLIC_WORKFLOW.md: public end-to-end workflow and reproducibility boundary.
- DATA.md: required dataset contract.

## Public-export boundary

This repository contains no docs directory and no private disclosure documents. Public visibility does not by itself grant reuse rights; no open-source license has been selected for this export.
