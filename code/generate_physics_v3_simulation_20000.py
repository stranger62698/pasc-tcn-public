# -*- coding: utf-8 -*-
"""Generate 20,000 physically interpretable InSAR samples (physics_v3).

This version preserves the original five physical pattern definitions. It uses
independent Gaussian observation noise only (sigma=5 mm), reduces boundary
samples to 15%, smooths piecewise velocity transitions, and broadens the
physically interpretable function families for accelerating/decelerating curves.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
LEGACY_DIR = SCRIPT_DIR
LEGACY_PATH = SCRIPT_DIR / "2moni_rule_based_v2.py"
sys.path.insert(0, str(LEGACY_DIR))

spec = importlib.util.spec_from_file_location("legacy_physics_simulator", LEGACY_PATH)
legacy = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(legacy)


def normalized_exponential_deceleration(x: np.ndarray, beta: float) -> np.ndarray:
    return (1.0 - np.exp(-beta * x)) / (1.0 - np.exp(-beta))


def normalized_log_deceleration(x: np.ndarray, beta: float) -> np.ndarray:
    return np.log1p(beta * x) / np.log1p(beta)


def normalized_hyperbolic_deceleration(x: np.ndarray, c: float) -> np.ndarray:
    return x / (c + (1.0 - c) * x)


def normalized_exponential_acceleration(x: np.ndarray, beta: float) -> np.ndarray:
    return (np.exp(beta * x) - 1.0) / (np.exp(beta) - 1.0)


def smooth_piecewise_trend(length: int, breakpoints: list[int], slopes_mm_yr: list[float],
                           transition_widths: list[int], offsets: list[float] | None = None) -> np.ndarray:
    """Integrate a smoothly changing velocity field with interpretable regimes."""
    if offsets is None:
        offsets = [0.0] * len(breakpoints)
    t = np.arange(length, dtype=float)
    velocity = np.full(length, legacy.mmyr_to_step_slope(slopes_mm_yr[0]), dtype=float)
    for index, breakpoint in enumerate(breakpoints):
        width = max(3, int(transition_widths[index]))
        scale = max(width / 4.0, 0.75)
        transition = 1.0 / (1.0 + np.exp(-(t - breakpoint) / scale))
        delta = legacy.mmyr_to_step_slope(slopes_mm_yr[index + 1] - slopes_mm_yr[index])
        velocity += delta * transition
    trend = np.cumsum(velocity)
    for breakpoint, width, offset in zip(breakpoints, transition_widths, offsets):
        scale = max(width / 4.0, 0.75)
        trend += offset / (1.0 + np.exp(-(t - breakpoint) / scale))
    return trend - trend[0]


class PhysicsV3Simulator(legacy.InSARDataSimulator):
    def __init__(self, length: int = 248, seed: int = 42):
        super().__init__(T=length, noise_std=5.0, overlap_ratio=0.15, seed=seed)

    def generate_stable(self, boundary=None):
        is_boundary = self._use_boundary_sample(boundary)
        if is_boundary:
            slope = np.random.choice([-1.0, 1.0]) * np.random.uniform(0.8, 3.0)
            subtype = "boundary_weak_linear_drift"
            overlap = "Linear"
            rule = "near-stable weak persistent drift; independent Gaussian noise sigma=5 mm"
        else:
            slope = np.random.uniform(-1.0, 1.0)
            subtype = "near_zero_trend"
            overlap = ""
            rule = "near-zero physical trend; no colored or low-frequency noise component"
        trend = legacy.mmyr_to_step_slope(slope) * self.time_steps
        noisy, clean = self._add_noise(trend)
        meta = legacy.describe_trend(clean, 0, "Stable", subtype, rule=rule)
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap)

    def generate_linear(self, boundary=None):
        is_boundary = self._use_boundary_sample(boundary)
        x = np.linspace(0.0, 1.0, self.T)
        if is_boundary:
            subtype = np.random.choice(
                ["boundary_near_stable", "boundary_weak_accel", "boundary_weak_decel"],
                p=[0.50, 0.25, 0.25],
            )
            if subtype == "boundary_near_stable":
                slope = np.random.uniform(-4.0, -1.3)
                trend = legacy.mmyr_to_step_slope(slope) * self.time_steps
                overlap = "Stable"
            else:
                slope = np.random.uniform(-16.0, -5.0)
                base = legacy.mmyr_to_step_slope(slope) * self.time_steps
                amplitude = np.random.uniform(3.0, 10.0)
                if subtype == "boundary_weak_accel":
                    trend = base - amplitude * x ** 2
                    overlap = "Accelerating"
                else:
                    trend = base - amplitude * normalized_exponential_deceleration(x, 1.2)
                    overlap = "Decelerating"
            rule = "mostly linear with weak physically interpretable neighboring-class curvature"
        else:
            subtype = np.random.choice(["mild_linear", "moderate_linear", "strong_linear"], p=[0.35, 0.45, 0.20])
            ranges = {
                "mild_linear": (-8.0, -3.0),
                "moderate_linear": (-20.0, -8.0),
                "strong_linear": (-40.0, -20.0),
            }
            slope = np.random.uniform(*ranges[subtype])
            trend = legacy.mmyr_to_step_slope(slope) * self.time_steps
            overlap = ""
            rule = "constant negative settlement rate; no breakpoint and no curvature"
        noisy, clean = self._add_noise(trend)
        meta = legacy.describe_trend(clean, 1, "Linear", subtype, rule=rule)
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap)

    def generate_piecewise_linear(self, boundary=None):
        is_boundary = self._use_boundary_sample(boundary)
        if is_boundary:
            subtype = np.random.choice(
                ["boundary_delayed_drop_plateau", "boundary_two_stage_plateau", "boundary_smooth_consolidation"],
                p=[0.40, 0.30, 0.30],
            )
            overlap = "Decelerating"
            if subtype == "boundary_delayed_drop_plateau":
                b1 = np.random.randint(int(0.35 * self.T), int(0.55 * self.T))
                b2 = np.random.randint(int(0.65 * self.T), int(0.82 * self.T))
                breaks, slopes = [b1, b2], [np.random.uniform(-2, 0.8), np.random.uniform(-40, -18), np.random.uniform(-3, 1)]
            elif subtype == "boundary_two_stage_plateau":
                b1 = np.random.randint(int(0.28 * self.T), int(0.43 * self.T))
                b2 = np.random.randint(int(0.55 * self.T), int(0.70 * self.T))
                b3 = np.random.randint(int(0.76 * self.T), int(0.88 * self.T))
                breaks, slopes = [b1, b2, b3], [np.random.uniform(-3, 1), np.random.uniform(-32, -15), np.random.uniform(-8, -1), np.random.uniform(-3, 1)]
            else:
                b1 = np.random.randint(int(0.28 * self.T), int(0.55 * self.T))
                breaks, slopes = [b1], [np.random.uniform(-28, -12), np.random.uniform(-6, 0.5)]
            widths = [np.random.randint(7, 13) for _ in breaks]
            offsets = [np.random.uniform(-1.5, 1.5) for _ in breaks]
            trend = smooth_piecewise_trend(self.T, breaks, slopes, widths, offsets)
            rule = "staged loading/settlement with smooth 7-12 acquisition velocity transitions"
        else:
            subtype = np.random.choice(
                ["stable_to_subsidence", "subsidence_to_stable", "slow_to_fast", "fast_to_slow", "three_stage", "pause_then_resume"],
                p=[0.18, 0.20, 0.20, 0.17, 0.13, 0.12],
            )
            overlap = ""
            if subtype == "three_stage":
                b1 = np.random.randint(int(0.22 * self.T), int(0.38 * self.T))
                b2 = np.random.randint(int(0.62 * self.T), int(0.82 * self.T))
                breaks, slopes = [b1, b2], [np.random.uniform(-3, 0.5), np.random.uniform(-30, -12), np.random.uniform(-5, 0.5)]
            elif subtype == "pause_then_resume":
                b1 = np.random.randint(int(0.25 * self.T), int(0.42 * self.T))
                b2 = np.random.randint(int(0.58 * self.T), int(0.75 * self.T))
                breaks, slopes = [b1, b2], [np.random.uniform(-24, -10), np.random.uniform(-2, 0.5), np.random.uniform(-28, -12)]
            else:
                b1 = np.random.randint(int(0.30 * self.T), int(0.72 * self.T))
                breaks = [b1]
                if subtype == "stable_to_subsidence":
                    slopes = [np.random.uniform(-1, 1), np.random.uniform(-28, -8)]
                elif subtype == "subsidence_to_stable":
                    slopes = [np.random.uniform(-30, -8), np.random.uniform(-2, 1)]
                elif subtype == "slow_to_fast":
                    first = np.random.uniform(-8, -3)
                    slopes = [first, first - np.random.uniform(10, 25)]
                else:
                    slopes = [np.random.uniform(-35, -15), np.random.uniform(-7, -1.5)]
            widths = [np.random.randint(3, 10) for _ in breaks]
            offsets = [np.random.uniform(-2, 2) for _ in breaks]
            trend = smooth_piecewise_trend(self.T, breaks, slopes, widths, offsets)
            rule = "piecewise physical regimes with smooth 3-9 acquisition velocity transitions"
        noisy, clean = self._add_noise(trend)
        meta = legacy.describe_trend(
            clean, 2, "Piecewise", subtype,
            break1=breaks[0], break2=breaks[-1] if len(breaks) > 1 else -1, rule=rule,
        )
        meta["Transition_Widths"] = ";".join(str(value) for value in widths)
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap)

    def generate_decelerating_subsidence(self, boundary=None):
        is_boundary = self._use_boundary_sample(boundary)
        x = np.linspace(0.0, 1.0, self.T)
        amplitude = np.random.uniform(35.0, 180.0)
        if is_boundary:
            beta = np.random.uniform(3.5, 7.0)
            delay = np.random.uniform(0.06, 0.18)
            xx = np.clip((x - delay) / (1.0 - delay), 0.0, 1.0)
            shape = normalized_exponential_deceleration(xx, beta)
            subtype = "boundary_delayed_sharp_consolidation"
            overlap = "Piecewise"
            rule = "delayed but continuous consolidation approaching a plateau"
        else:
            subtype = np.random.choice(["exponential_consolidation", "logarithmic_consolidation", "hyperbolic_consolidation"], p=[0.45, 0.30, 0.25])
            if subtype == "exponential_consolidation":
                beta = np.random.uniform(1.2, 4.5)
                shape = normalized_exponential_deceleration(x, beta)
            elif subtype == "logarithmic_consolidation":
                beta = np.random.uniform(2.0, 12.0)
                shape = normalized_log_deceleration(x, beta)
            else:
                c = np.random.uniform(0.18, 0.62)
                shape = normalized_hyperbolic_deceleration(x, c)
            overlap = ""
            rule = "continuous decreasing settlement rate from a physical consolidation family"
        trend = -amplitude * shape
        if np.random.rand() < 0.20:
            trend += legacy.mmyr_to_step_slope(np.random.uniform(-2.0, 0.0)) * self.time_steps
        noisy, clean = self._add_noise(trend)
        meta = legacy.describe_trend(clean, 3, "Decelerating", subtype, rule=rule)
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap)

    def generate_accelerating_subsidence(self, boundary=None):
        is_boundary = self._use_boundary_sample(boundary)
        x = np.linspace(0.0, 1.0, self.T)
        amplitude = np.random.uniform(35.0, 180.0)
        if is_boundary:
            subtype = np.random.choice(["boundary_weak_exponential", "boundary_weak_power"], p=[0.55, 0.45])
            if subtype == "boundary_weak_exponential":
                beta = np.random.uniform(0.5, 1.5)
                shape = normalized_exponential_acceleration(x, beta)
            else:
                exponent = np.random.uniform(1.08, 1.35)
                shape = x ** exponent
            overlap = "Linear"
            rule = "weak continuous acceleration close to a linear settlement process"
        else:
            subtype = np.random.choice(["exponential_acceleration", "power_acceleration", "delayed_acceleration"], p=[0.40, 0.35, 0.25])
            if subtype == "exponential_acceleration":
                beta = np.random.uniform(1.0, 3.5)
                shape = normalized_exponential_acceleration(x, beta)
            elif subtype == "power_acceleration":
                exponent = np.random.uniform(1.35, 3.0)
                shape = x ** exponent
            else:
                delay = np.random.uniform(0.08, 0.28)
                exponent = np.random.uniform(1.4, 2.8)
                xx = np.clip((x - delay) / (1.0 - delay), 0.0, 1.0)
                shape = xx ** exponent
            overlap = ""
            rule = "continuous increasing settlement rate from exponential, power or delayed-onset family"
        trend = -amplitude * shape
        if np.random.rand() < 0.25:
            trend += legacy.mmyr_to_step_slope(np.random.uniform(-4.0, -1.0)) * self.time_steps
        noisy, clean = self._add_noise(trend)
        meta = legacy.describe_trend(clean, 4, "Accelerating", subtype, rule=rule)
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap)


def save_preview(raw: pd.DataFrame, sg: pd.DataFrame, output: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    date_columns = [column for column in raw.columns if str(column).startswith("D")]
    fig, axes = plt.subplots(5, 3, figsize=(10.0, 12.0), constrained_layout=True)
    for class_id, class_name in enumerate(["Stable", "Linear", "Piecewise", "Decelerating", "Accelerating"]):
        indices = raw.index[raw["Label_ID"] == class_id].to_numpy()
        choices = rng.choice(indices, size=3, replace=False)
        for column, row_index in enumerate(choices):
            ax = axes[class_id, column]
            ax.plot(raw.loc[row_index, date_columns].to_numpy(float), color="#8C8C8C", lw=0.7, alpha=0.75, label="Raw")
            ax.plot(sg.loc[row_index, date_columns].to_numpy(float), color="#0072B2", lw=1.4, label="SG")
            ax.set_title(f"{class_name} | {raw.loc[row_index, 'Subtype']}", fontsize=8)
            ax.grid(axis="y", color="#E0E0E0", lw=0.5)
            if class_id == 4:
                ax.set_xlabel("Time index")
            if column == 0:
                ax.set_ylabel("Deformation (mm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.savefig(output, dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-output", default=str(PROJECT_ROOT / "data" / "simulated_insar_20000_physics_v3_raw.csv"))
    parser.add_argument("--sg-output", default=str(PROJECT_ROOT / "data" / "SG_simulated_insar_20000_physics_v3.csv"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "output" / "step13_physics_v3_simulation_20000"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.total_samples % 5 != 0:
        raise ValueError("total-samples must be divisible by five")
    raw_output = Path(args.raw_output).resolve()
    sg_output = Path(args.sg_output).resolve()
    output_dir = Path(args.output_dir).resolve()
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    simulator = PhysicsV3Simulator(length=248, seed=args.seed)
    raw = legacy.export_simulated_data_to_csv(
        simulator, total_samples=args.total_samples, start_date="2017-03-22", output_file=str(raw_output)
    )
    date_columns = [column for column in raw.columns if str(column).startswith("D")]
    filtered = savgol_filter(raw[date_columns].to_numpy(float), window_length=9, polyorder=3, axis=1, mode="interp")
    keep_meta = [column for column in ["Label_Name", "Label_ID", "Subtype", "Boundary_Sample", "Overlap_With"] if column in raw]
    sg = pd.concat([
        raw[keep_meta].reset_index(drop=True),
        pd.DataFrame(np.round(filtered, 2), columns=date_columns),
    ], axis=1)
    sg.to_csv(sg_output, index=False, encoding="utf-8-sig")
    save_preview(raw, sg, output_dir / "physics_v3_raw_vs_sg_preview.png", args.seed)
    config = {
        "version": "physics_v3",
        "total_samples": args.total_samples,
        "samples_per_class": args.total_samples // 5,
        "noise": "independent Gaussian white noise",
        "noise_sigma_mm": 5.0,
        "boundary_ratio": 0.15,
        "sequence_length": 248,
        "sg_window": 9,
        "sg_polyorder": 3,
        "seed": args.seed,
        "raw_output": str(raw_output),
        "sg_output": str(sg_output),
    }
    (output_dir / "physics_v3_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
