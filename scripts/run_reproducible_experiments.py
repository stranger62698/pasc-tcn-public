"""Cross-platform entry point for the published PASC-TCN experiments."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / "code" / script), *args]
    print("\n>", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    real_csv = "data/real6_near300_per_class_sg_verified_deduplicated.csv"
    run(
        "run_spatial_physics_tcn_patent_prototype.py",
        "--real-csv", real_csv,
        "--output-dir", "results/02_baseline_comparison",
        "--variants", "BiLSTM", "TCN", "Transformer", "SpatialPhysicsTCN",
        "--seeds", "768", "1660", "1907", "1621", "1925",
    )
    run(
        "run_spatial_physics_tcn_patent_prototype.py",
        "--real-csv", real_csv,
        "--output-dir", "results/03_component_ablation",
        "--variants", "TCN", "PhysicsTCN", "SpatialPhysicsTCN",
        "--seeds", "768", "1660", "1907", "1621", "1925",
    )
    run("run_pasc_tcn_m1_m4_ablation.py")
    run("run_spatial_physics_transfer_learning_curve.py")
    run("plot_pasc_tcn_convergence_speed_quality.py")
    run("run_pasc_tcn_three_seed_all_sizes.py")


if __name__ == "__main__":
    main()
