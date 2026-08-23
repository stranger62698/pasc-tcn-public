# -*- coding: utf-8 -*-
"""Plot PASC-TCN convergence speed, best validation score, and test quality."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "05_sample_size_convergence"
FRACTIONS = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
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


def save_figure(fig, stem):
    for extension in ["png", "pdf", "svg"]:
        kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0.035,
        }
        if extension == "png":
            kwargs["dpi"] = 600
        fig.savefig(RESULTS / f"{stem}.{extension}", **kwargs)
    plt.close(fig)


def load_histories():
    frames = []
    for fraction in FRACTIONS:
        for strategy in ["M3", "M4"]:
            path = RESULTS / f"fraction_{fraction:.2f}_{strategy}_history.csv"
            frame = pd.read_csv(path)
            frame["Fraction"] = fraction
            frame["Strategy"] = strategy
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def first_epoch_at_or_above(frame, threshold):
    reached = frame.loc[frame["Val_Macro_F1"] >= threshold, "Epoch"]
    return float(reached.iloc[0]) if len(reached) else np.nan


def calculate_metrics(histories, train_sizes):
    rows = []
    for (fraction, strategy), frame in histories.groupby(["Fraction", "Strategy"]):
        frame = frame.sort_values("Epoch")
        best_index = frame["Val_Macro_F1"].idxmax()
        best_value = float(frame.loc[best_index, "Val_Macro_F1"])
        first10 = frame[frame["Epoch"] <= 10]
        rows.append(
            {
                "Fraction": fraction,
                "Train_Size": int(train_sizes[fraction]),
                "Strategy": strategy,
                "Recorded_Epochs": int(frame["Epoch"].max()),
                "Stop_Reason": "Early stopping",
                "Best_Epoch": int(frame.loc[best_index, "Epoch"]),
                "Best_Val_Macro_F1": best_value,
                "Epoch_to_95pct_of_Best": first_epoch_at_or_above(
                    frame,
                    0.95 * best_value,
                ),
                "Mean_Val_Macro_F1_First10": first10["Val_Macro_F1"].mean(),
                "Mean_Train_Loss_First10": first10["Train_Loss"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["Train_Size", "Strategy"])


def plot_convergence_all_sizes(histories, train_sizes):
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8))
    for panel, fraction in zip(axes.flat, FRACTIONS):
        subset = histories[histories["Fraction"] == fraction]
        max_epoch = int(subset["Epoch"].max())
        for strategy in ["M3", "M4"]:
            rows = subset[subset["Strategy"] == strategy].sort_values("Epoch")
            values = rows["Val_Macro_F1"] * 100
            panel.plot(
                rows["Epoch"],
                values,
                color=COLORS[strategy],
                linewidth=2,
                label=LABELS[strategy],
            )
            best_index = values.idxmax()
            best_epoch = int(rows.loc[best_index, "Epoch"])
            best_value = float(values.loc[best_index])
            panel.scatter(
                best_epoch,
                best_value,
                color=COLORS[strategy],
                marker="*",
                s=70,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )
            panel.annotate(
                f"{best_value:.1f}%",
                (best_epoch, best_value),
                xytext=(0, 7 if strategy == "M4" else -12),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=COLORS[strategy],
            )
            last_epoch = int(rows["Epoch"].iloc[-1])
            last_value = float(values.iloc[-1])
            panel.scatter(
                last_epoch,
                last_value,
                color=COLORS[strategy],
                marker="x",
                s=26,
                linewidth=1.0,
                zorder=4,
            )

        panel.axhline(90, color="#999999", linestyle="--", linewidth=0.75)
        panel.set_xlim(1, max_epoch + max(2, int(max_epoch * 0.03)))
        panel.set_ylim(30, 98)
        panel.set_xlabel("训练轮次")
        panel.set_ylabel("验证集 Macro-F1 (%)")
        panel.set_title(f"{fraction:.0%}训练子集（n={train_sizes[fraction]}）")
        panel.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.85)

    axes.flat[-1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=2,
    )
    fig.suptitle(
        "PASC-TCN不同真实样本量下M3与M4收敛速度及最佳效果",
        y=0.992,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.875,
        "★为最佳验证Macro-F1，×为早停终点；曲线长度不同是早停轮次不同",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.84])
    save_figure(fig, "SpatialPhysicsTCN_M3_M4_convergence_all_sizes")


def plot_speed_and_quality(metrics, curve):
    pivot_early = metrics.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Mean_Val_Macro_F1_First10",
    )
    pivot_speed = metrics.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Epoch_to_95pct_of_Best",
    )
    pivot_test = curve.pivot(
        index="Train_Size",
        columns="Strategy",
        values="Macro_F1",
    )
    sizes = pivot_early.index.to_numpy()
    x = np.arange(len(sizes))
    width = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    for offset, strategy in [(-width / 2, "M3"), (width / 2, "M4")]:
        axes[0].bar(
            x + offset,
            pivot_early[strategy].to_numpy() * 100,
            width,
            color=COLORS[strategy],
            label=LABELS[strategy],
        )
        axes[1].bar(
            x + offset,
            pivot_speed[strategy].to_numpy(),
            width,
            color=COLORS[strategy],
        )
        axes[2].plot(
            pivot_test.index,
            pivot_test[strategy].to_numpy() * 100,
            marker="o" if strategy == "M3" else "s",
            linewidth=2,
            color=COLORS[strategy],
            label=LABELS[strategy],
        )

    axes[0].set_ylim(25, 95)
    axes[0].set_ylabel("前10轮平均验证Macro-F1 (%)")
    axes[0].set_title("a  早期学习效率")
    axes[1].set_ylabel("达到自身最佳值95%所需轮次")
    axes[1].set_title("b  收敛速度")
    axes[2].set_ylim(65, 96)
    axes[2].set_ylabel("固定测试集 Macro-F1 (%)")
    axes[2].set_title("c  收敛后的泛化效果")
    for panel in axes[:2]:
        panel.set_xticks(x, sizes)
    for panel in axes:
        panel.set_xlabel("真实训练样本数")
        panel.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.85)
    axes[0].legend(loc="lower right")
    save_figure(fig, "PASC_TCN_M3_M4_convergence_speed_and_quality")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    set_style()
    histories = load_histories()
    curve = pd.read_csv(RESULTS / "SpatialPhysicsTCN_M3_M4_learning_curve.csv")
    train_sizes = (
        curve[["Train_Fraction", "Train_Size"]]
        .drop_duplicates()
        .set_index("Train_Fraction")["Train_Size"]
        .to_dict()
    )
    metrics = calculate_metrics(histories, train_sizes)
    metrics.to_csv(
        RESULTS / "PASC_TCN_convergence_speed_quality_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    plot_convergence_all_sizes(histories, train_sizes)
    plot_speed_and_quality(metrics, curve)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
