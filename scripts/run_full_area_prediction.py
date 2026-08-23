"""Cross-platform entry point for full-area PASC-TCN inference."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=2_048)
    parser.add_argument("--low-confidence", type=float, default=0.60)
    args = parser.parse_args()

    command = [
        sys.executable,
        str(ROOT / "code" / "predict_pasc_tcn_full_area.py"),
        "--full-csv", "data/SG_Filtered_subsidence_candidates_full_755780.csv",
        "--real-csv", "data/real6_near300_per_class_sg_verified_deduplicated.csv",
        "--split-csv", "results/04_m1_m4/M2_M3_M4_fixed_real_split.csv",
        "--checkpoint", "results/04_m1_m4/fraction_1.00_M4.pth",
        "--output-dir", "results/08_full_area_prediction",
        "--chunk-size", str(args.chunk_size),
        "--batch-size", str(args.batch_size),
        "--low-confidence", str(args.low_confidence),
        "--expected-rows", "755780",
    ]
    print(">", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
