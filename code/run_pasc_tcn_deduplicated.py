"""Recommended entry point using the coordinate-deduplicated real dataset."""

import sys
from pathlib import Path

import run_spatial_physics_tcn_leakage_safe as leakage_safe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REAL_CSV = PROJECT_ROOT / "data" / "real6_near300_per_class_sg_verified_deduplicated.csv"


if __name__ == "__main__":
    if "--real-csv" not in sys.argv:
        sys.argv.extend(["--real-csv", str(DEFAULT_REAL_CSV)])
    leakage_safe.prototype.main()
