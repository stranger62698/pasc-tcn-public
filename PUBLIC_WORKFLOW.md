# Public workflow

## 1. Prepare the environment

    python -m pip install -r requirements.txt

## 2. Place authorized datasets

Follow DATA.md. Large datasets and trained weights are deliberately not committed.

## 3. Verify included paper figures

    python scripts/verify_paper_workflow_figures.py

## 4. Regenerate paper workflow figures

    python scripts/run_paper_workflow_figures.py

## 5. Re-run training experiments

    python scripts/run_reproducible_experiments.py

## 6. Re-run 755,780-point inference

    python scripts/run_full_area_prediction.py

The full-area output is a model prediction rather than an independently labeled accuracy dataset. Accuracy claims must be based on the fixed labeled test set.

## Public/private boundary

This clean repository history intentionally excludes private documentation and patent-disclosure material. The public export contains research code, compact numerical evidence, and publication figures only.
