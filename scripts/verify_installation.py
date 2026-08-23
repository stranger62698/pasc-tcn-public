"""Check Python dependencies, data availability, and GPU support."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["numpy", "pandas", "matplotlib", "scipy", "sklearn", "torch", "openpyxl", "zstandard", "tifffile"]
REQUIRED = [
    "data/real6_near300_per_class_sg_verified_deduplicated.csv",
    "data/SG_simulated_insar_20000_physics_v3.csv",
    "data/simulated_insar_20000_physics_v3_raw.csv",
]
FULL_INFERENCE = [
    "data/SG_Filtered_subsidence_candidates_full_755780.csv",
    "results/04_m1_m4/M2_M3_M4_fixed_real_split.csv",
    "results/04_m1_m4/fraction_1.00_M4.pth",
]

PAPER_FIGURES = [
    "data/Filtered_subsidence_candidates_pre_sg_755780.csv",
    "results/04_m1_m4/M1_source_pretrain_history.csv",
    "results/04_m1_m4/M1_confusion_matrix.csv",
    "results/04_m1_m4/fraction_1.00_M3_history.csv",
    "results/04_m1_m4/fraction_1.00_M4_history.csv",
    "results/02_baseline_comparison/patent_main_per_class_summary.csv",
    "results/02_baseline_comparison/experiment_config.json",
]
def main() -> None:
    print("Python", sys.version.split()[0])
    failed = False
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            print(f"OK  {name} {getattr(module, '__version__', '')}")
        except Exception as exc:
            failed = True
            print(f"ERR {name}: {exc}")

    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))

    for label, paths in (("training", REQUIRED), ("paper figures", PAPER_FIGURES), ("full inference", FULL_INFERENCE)):
        missing = [path for path in paths if not (ROOT / path).is_file()]
        print(f"{label}: {'ready' if not missing else 'missing files'}")
        failed = failed or bool(missing)
        for path in missing:
            print("  -", path)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
