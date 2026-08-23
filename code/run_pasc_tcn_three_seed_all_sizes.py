# -*- coding: utf-8 -*-
"""Three-seed paired M3/M4 experiment for every real-training subset size.

The real validation and test sets are fixed. For each experiment seed, the
seed controls the nested stratified training subsets, model initialization,
and data-loader order. M3 and M4 are paired within the same seed and subset.
The simulated source checkpoint is fixed so the experiment isolates variation
in real-data subset selection and real-stage optimization.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_spatial_physics_tcn_patent_prototype as model_lib
import run_spatial_physics_transfer_learning_curve as curve_lib


FRACTIONS = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
DEFAULT_SEEDS = [1521, 2521, 3521]
COLORS = {"M3": "#0072B2", "M4": "#D55E00"}
LABELS = {
    "M3": "M3 真实样本直接训练",
    "M4": "M4 模拟预训练+真实微调",
}


def set_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def save_figure(fig, output_dir, stem):
    for extension in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.035}
        if extension == "png":
            kwargs["dpi"] = 600
        fig.savefig(output_dir / f"{stem}.{extension}", **kwargs)
    plt.close(fig)


def convergence_metrics(history):
    history = history.sort_values("Epoch")
    best_value = float(history["Val_Macro_F1"].max())
    best_row = history.loc[history["Val_Macro_F1"].idxmax()]
    threshold = 0.95 * best_value
    reached = history.loc[history["Val_Macro_F1"] >= threshold, "Epoch"]
    first10 = history[history["Epoch"] <= 10]
    return {
        "Recorded_Epochs": int(history["Epoch"].max()),
        "Best_Epoch": int(best_row["Epoch"]),
        "Best_Val_Macro_F1": best_value,
        "Epoch_to_95pct_of_Best": float(reached.iloc[0]),
        "Mean_Val_Macro_F1_First10": float(
            first10["Val_Macro_F1"].mean()
        ),
        "Mean_Train_Loss_First10": float(first10["Train_Loss"].mean()),
    }


def summarize_runs(runs):
    rows = []
    for (fraction, train_size, strategy), frame in runs.groupby(
        ["Train_Fraction", "Train_Size", "Strategy"]
    ):
        rows.append(
            {
                "Train_Fraction": fraction,
                "Train_Size": int(train_size),
                "Strategy": strategy,
                "N_Seeds": len(frame),
                "Accuracy_mean": frame["Accuracy"].mean(),
                "Accuracy_std": frame["Accuracy"].std(ddof=1),
                "Macro_F1_mean": frame["Macro_F1"].mean(),
                "Macro_F1_std": frame["Macro_F1"].std(ddof=1),
                "Best_Epoch_mean": frame["Best_Epoch"].mean(),
                "Best_Epoch_std": frame["Best_Epoch"].std(ddof=1),
                "Training_Time_s_mean": frame["Training_Time_s"].mean(),
                "Training_Time_s_std": frame["Training_Time_s"].std(ddof=1),
            }
        )
    return pd.DataFrame(rows).sort_values(["Train_Size", "Strategy"])


def summarize_convergence(convergence):
    rows = []
    for (fraction, train_size, strategy), frame in convergence.groupby(
        ["Train_Fraction", "Train_Size", "Strategy"]
    ):
        rows.append(
            {
                "Train_Fraction": fraction,
                "Train_Size": int(train_size),
                "Strategy": strategy,
                "N_Seeds": len(frame),
                "Early10_Macro_F1_mean": frame[
                    "Mean_Val_Macro_F1_First10"
                ].mean(),
                "Early10_Macro_F1_std": frame[
                    "Mean_Val_Macro_F1_First10"
                ].std(ddof=1),
                "Epoch95_mean": frame["Epoch_to_95pct_of_Best"].mean(),
                "Epoch95_std": frame["Epoch_to_95pct_of_Best"].std(ddof=1),
                "Best_Val_Macro_F1_mean": frame[
                    "Best_Val_Macro_F1"
                ].mean(),
                "Best_Val_Macro_F1_std": frame[
                    "Best_Val_Macro_F1"
                ].std(ddof=1),
                "Recorded_Epochs_mean": frame["Recorded_Epochs"].mean(),
                "Recorded_Epochs_std": frame["Recorded_Epochs"].std(ddof=1),
            }
        )
    return pd.DataFrame(rows).sort_values(["Train_Size", "Strategy"])


def paired_deltas(runs):
    pivot = runs.pivot(
        index=["Experiment_Seed", "Train_Fraction", "Train_Size"],
        columns="Strategy",
        values=["Accuracy", "Macro_F1"],
    )
    result = pivot.reset_index()[
        ["Experiment_Seed", "Train_Fraction", "Train_Size"]
    ].copy()
    result["M4_minus_M3_Accuracy_pp"] = (
        pivot["Accuracy"]["M4"].to_numpy()
        - pivot["Accuracy"]["M3"].to_numpy()
    ) * 100
    result["M4_minus_M3_Macro_F1_pp"] = (
        pivot["Macro_F1"]["M4"].to_numpy()
        - pivot["Macro_F1"]["M3"].to_numpy()
    ) * 100
    return result.sort_values(["Train_Size", "Experiment_Seed"])


def summarize_deltas(deltas):
    rows = []
    for (fraction, train_size), frame in deltas.groupby(
        ["Train_Fraction", "Train_Size"]
    ):
        rows.append(
            {
                "Train_Fraction": fraction,
                "Train_Size": int(train_size),
                "N_Seeds": len(frame),
                "Accuracy_Delta_pp_mean": frame[
                    "M4_minus_M3_Accuracy_pp"
                ].mean(),
                "Accuracy_Delta_pp_std": frame[
                    "M4_minus_M3_Accuracy_pp"
                ].std(ddof=1),
                "Macro_F1_Delta_pp_mean": frame[
                    "M4_minus_M3_Macro_F1_pp"
                ].mean(),
                "Macro_F1_Delta_pp_std": frame[
                    "M4_minus_M3_Macro_F1_pp"
                ].std(ddof=1),
                "M4_Wins": int(
                    (frame["M4_minus_M3_Macro_F1_pp"] > 0).sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("Train_Size")


def plot_speed_quality(summary, convergence_summary, output_dir):
    early = convergence_summary.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Early10_Macro_F1_mean",
    )
    early_std = convergence_summary.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Early10_Macro_F1_std",
    )
    speed = convergence_summary.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Epoch95_mean",
    )
    speed_std = convergence_summary.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Epoch95_std",
    )
    test = summary.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Macro_F1_mean",
    )
    test_std = summary.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Macro_F1_std",
    )

    sizes = early.index.to_numpy()
    x = np.arange(len(sizes))
    width = 0.34
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), constrained_layout=True)

    for offset, strategy in [(-width / 2, "M3"), (width / 2, "M4")]:
        axes[0].bar(
            x + offset,
            early[strategy].to_numpy() * 100,
            width,
            color=COLORS[strategy],
            label=LABELS[strategy],
            yerr=early_std[strategy].to_numpy() * 100,
            capsize=3,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
        )
        axes[1].bar(
            x + offset,
            speed[strategy].to_numpy(),
            width,
            color=COLORS[strategy],
            yerr=speed_std[strategy].to_numpy(),
            capsize=3,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
        )
        axes[2].errorbar(
            test.index,
            test[strategy].to_numpy() * 100,
            yerr=test_std[strategy].to_numpy() * 100,
            marker="o" if strategy == "M3" else "s",
            linewidth=2,
            color=COLORS[strategy],
            capsize=3,
            elinewidth=0.9,
            label=LABELS[strategy],
        )

    axes[0].set_ylim(20, 98)
    axes[0].set_ylabel("前10轮平均验证Macro-F1 (%)")
    axes[0].set_title("a  早期学习效率")
    axes[1].set_ylabel("达到自身最佳值95%所需轮次")
    axes[1].set_title("b  收敛速度")
    axes[2].set_ylim(65, 96)
    axes[2].set_ylabel("固定测试集 Macro-F1 (%)")
    axes[2].set_title("c  收敛后的泛化效果")

    labels = [str(size) for size in sizes]
    for panel in axes[:2]:
        panel.set_xticks(x, labels)
    for panel in axes:
        panel.set_xlabel("真实训练样本数")
        panel.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.85)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=2,
    )
    fig.suptitle(
        "PASC-TCN三随机种子平均收敛速度与泛化效果",
        y=1.14,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.025,
        "误差线表示三个配对随机种子的标准差；验证集与测试集始终固定",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    save_figure(
        fig,
        output_dir,
        "PASC_TCN_M3_M4_convergence_speed_and_quality_three_seed",
    )


def averaged_best_so_far(history_frames):
    max_epoch = max(int(frame["Epoch"].max()) for frame in history_frames)
    epoch_index = pd.Index(np.arange(1, max_epoch + 1), name="Epoch")
    aligned = []
    for frame in history_frames:
        values = (
            frame.sort_values("Epoch")
            .set_index("Epoch")["Val_Macro_F1"]
            .cummax()
            .reindex(epoch_index)
            .ffill()
        )
        aligned.append(values.to_numpy())
    matrix = np.vstack(aligned)
    return (
        epoch_index.to_numpy(),
        matrix.mean(axis=0) * 100,
        matrix.std(axis=0, ddof=1) * 100,
    )


def plot_average_convergence(histories, train_sizes, output_dir, seeds):
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8))
    for panel, fraction in zip(axes.flat, FRACTIONS):
        for strategy in ["M3", "M4"]:
            frames = [
                histories[(seed, fraction, strategy)]
                for seed in seeds
            ]
            epochs, mean, std = averaged_best_so_far(frames)
            panel.plot(
                epochs,
                mean,
                color=COLORS[strategy],
                linewidth=2,
                label=LABELS[strategy],
            )
            panel.fill_between(
                epochs,
                mean - std,
                mean + std,
                color=COLORS[strategy],
                alpha=0.14,
                linewidth=0,
            )
        panel.axhline(90, color="#999999", linestyle="--", linewidth=0.75)
        panel.set_ylim(25, 98)
        panel.set_xlabel("训练轮次")
        panel.set_ylabel("最佳至今验证Macro-F1 (%)")
        panel.set_title(f"{fraction:.0%}训练子集（n={train_sizes[fraction]}）")
        panel.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.85)

    note_axis = axes.flat[-1]
    note_axis.axis("off")
    note_axis.text(
        0.06,
        0.72,
        "图示说明",
        transform=note_axis.transAxes,
        ha="left",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#333333",
    )
    note_axis.text(
        0.06,
        0.52,
        "实线：三个随机种子的均值\n"
        "阴影：±1个标准差\n"
        "早停后：以该次最佳值水平延伸用于对齐",
        transform=note_axis.transAxes,
        ha="left",
        va="center",
        fontsize=9.5,
        linespacing=1.55,
        color="#555555",
    )
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
    )
    fig.suptitle(
        "PASC-TCN三随机种子平均收敛曲线",
        y=0.995,
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    save_figure(
        fig,
        output_dir,
        "PASC_TCN_M3_M4_convergence_all_sizes_three_seed",
    )


def publish_latest(output_dir):
    latest_dir = PROJECT_ROOT / "results" / "05_sample_size_convergence"
    mappings = {
        "PASC_TCN_M3_M4_convergence_speed_and_quality_three_seed":
            "PASC_TCN_M3_M4_convergence_speed_and_quality",
        "PASC_TCN_M3_M4_convergence_all_sizes_three_seed":
            "SpatialPhysicsTCN_M3_M4_convergence_all_sizes",
    }
    for source_stem, target_stem in mappings.items():
        for extension in ["png", "pdf", "svg"]:
            shutil.copy2(
                output_dir / f"{source_stem}.{extension}",
                latest_dir / f"{target_stem}.{extension}",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real-csv",
        default=str(
            PROJECT_ROOT
            / "data"
            / "real6_near300_per_class_sg_verified_deduplicated.csv"
        ),
    )
    parser.add_argument(
        "--source-checkpoint",
        default=str(
            PROJECT_ROOT
            / "results"
            / "05_sample_size_convergence"
            / "source_temporal_physics_pretrained.pth"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT / "results" / "07_m3_m4_three_seed_all_sizes"
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lambda-physics", type=float, default=0.12)
    parser.add_argument("--lambda-spatial", type=float, default=0.06)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--radius-m", type=float, default=500.0)
    parser.add_argument("--distance-scale-m", type=float, default=180.0)
    args = parser.parse_args()

    if len(args.seeds) != 3:
        raise ValueError("This experiment requires exactly three seeds.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = model_lib.load_real_data(Path(args.real_csv))
    train_pool, validation_indices, test_indices = model_lib.split_random(
        data.labels
    )
    physics, _, _ = model_lib.robust_scale_physics(data.physics, train_pool)
    source_state = torch.load(
        Path(args.source_checkpoint),
        map_location="cpu",
        weights_only=True,
    )

    split = np.full(len(data.labels), "unused", dtype=object)
    split[train_pool] = "training_pool"
    split[validation_indices] = "validation"
    split[test_indices] = "test"
    pd.DataFrame(
        {
            "Row_Index": np.arange(len(data.labels)),
            "fid": data.frame["fid"],
            "Label": data.labels,
            "Split": split,
        }
    ).to_csv(
        output_dir / "fixed_validation_test_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    run_rows = []
    convergence_rows = []
    class_frames = []
    histories = {}
    train_sizes = {}

    for seed in args.seeds:
        curve_lib.SEED = seed
        subsets = curve_lib.nested_stratified_subsets(
            train_pool,
            data.labels,
            FRACTIONS,
            seed,
        )
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        for fraction in FRACTIONS:
            train_indices = subsets[fraction]
            train_sizes[fraction] = len(train_indices)
            for strategy in ["M3", "M4"]:
                print(
                    f"\n=== seed={seed}; fraction={fraction:.0%}; "
                    f"n={len(train_indices)}; {strategy}; device={device} ==="
                )
                row, per_class, _ = curve_lib.fit_real_node(
                    data,
                    physics,
                    train_indices,
                    validation_indices,
                    test_indices,
                    strategy,
                    source_state,
                    args,
                    device,
                    seed_dir,
                    f"fraction_{fraction:.2f}",
                )
                row["Experiment_Seed"] = seed
                run_rows.append(row)
                per_class["Experiment_Seed"] = seed
                class_frames.append(per_class)

                history_path = (
                    seed_dir
                    / f"fraction_{fraction:.2f}_{strategy}_history.csv"
                )
                history = pd.read_csv(history_path)
                histories[(seed, fraction, strategy)] = history
                convergence_rows.append(
                    {
                        "Experiment_Seed": seed,
                        "Train_Fraction": fraction,
                        "Train_Size": len(train_indices),
                        "Strategy": strategy,
                        **convergence_metrics(history),
                    }
                )
                print(
                    f"Accuracy={row['Accuracy'] * 100:.2f}%, "
                    f"Macro-F1={row['Macro_F1'] * 100:.2f}%"
                )

    runs = pd.DataFrame(run_rows).sort_values(
        ["Train_Size", "Experiment_Seed", "Strategy"]
    )
    convergence = pd.DataFrame(convergence_rows).sort_values(
        ["Train_Size", "Experiment_Seed", "Strategy"]
    )
    per_class = pd.concat(class_frames, ignore_index=True)
    summary = summarize_runs(runs)
    convergence_summary = summarize_convergence(convergence)
    deltas = paired_deltas(runs)
    delta_summary = summarize_deltas(deltas)

    runs.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    convergence.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_convergence_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )
    convergence_summary.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_convergence_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    deltas.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_paired_deltas.csv",
        index=False,
        encoding="utf-8-sig",
    )
    delta_summary.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_delta_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_class.to_csv(
        output_dir / "PASC_TCN_M3_M4_three_seed_per_class.csv",
        index=False,
        encoding="utf-8-sig",
    )

    set_style()
    plot_speed_quality(summary, convergence_summary, output_dir)
    plot_average_convergence(histories, train_sizes, output_dir, args.seeds)
    publish_latest(output_dir)

    config = {
        "experiment_seeds": args.seeds,
        "fixed_split_seed": model_lib.FIXED_SPLIT_SEED,
        "fractions": FRACTIONS,
        "train_sizes": {
            f"{fraction:.0%}": int(train_sizes[fraction])
            for fraction in FRACTIONS
        },
        "fixed_training_pool_rows": int(len(train_pool)),
        "fixed_validation_rows": int(len(validation_indices)),
        "fixed_test_rows": int(len(test_indices)),
        "source_checkpoint": str(Path(args.source_checkpoint)),
        "important": (
            "Each seed controls the nested training subset, model "
            "initialization, and loader order. M3 and M4 are paired within "
            "the same seed. The validation/test split and source checkpoint "
            "remain fixed."
        ),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\nSummary:\n", summary.to_string(index=False))
    print("\nPaired delta summary:\n", delta_summary.to_string(index=False))


if __name__ == "__main__":
    main()
