# -*- coding: utf-8 -*-
"""Publication-style plotting helpers for the InSAR workflow."""

import os
from typing import Iterable, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt


CLASS_NAMES_EN = ["Stable", "Linear", "Piecewise", "Decelerating", "Accelerating", "Undefined"]
CLASS_NAMES_ZH = ["稳定", "线性", "分段", "减速", "加速", "未定义"]
CLASS_ZH = dict(zip(CLASS_NAMES_EN, CLASS_NAMES_ZH))
CLASS_ZH.update({str(i): name for i, name in enumerate(CLASS_NAMES_ZH)})

STRATEGY_ZH = {
    "M1": "M1 模拟训练-模拟测试",
    "M2": "M2 模拟训练-真实测试",
    "M3": "M3 真实训练-真实测试",
    "M4": "M4 迁移微调",
}

METRIC_ZH = {
    "Accuracy": "准确率",
    "Kappa": "Kappa",
    "Precision": "精确率",
    "Recall": "召回率",
    "F1": "F1",
    "Precision_macro": "宏平均精确率",
    "Recall_macro": "宏平均召回率",
    "F1_macro": "宏平均 F1",
}

PALETTE = {
    "blue": "#4A6FA5",
    "blue_dark": "#2F4B7C",
    "teal": "#5AA6A6",
    "green": "#8DBB6A",
    "rose": "#C97979",
    "violet": "#8E7DBE",
    "gold": "#D7A84F",
    "gray": "#6F6F6F",
    "light_gray": "#D9D9D9",
    "black": "#2B2B2B",
}

MODEL_COLORS = {
    "TCN": PALETTE["blue_dark"],
    "BiLSTM": PALETTE["teal"],
    "Transformer": PALETTE["violet"],
    "ROCKET": PALETTE["gold"],
    "XGBoost-Phys": PALETTE["green"],
    "ResNet1D": PALETTE["rose"],
    "InceptionTime": PALETTE["blue"],
}

STRATEGY_COLORS = {
    # High-contrast, color-vision-deficiency-friendly qualitative colors.
    "M1": "#0072B2",  # deep blue
    "M2": "#E69F00",  # orange
    "M3": "#009E73",  # bluish green
    "M4": "#984EA3",  # vivid purple, highlighted transfer method
}

STRATEGY_LINESTYLES = {
    "M1": "-",
    "M2": "--",
    "M3": "-.",
    "M4": ":",
}

STRATEGY_MARKERS = {
    "M1": "o",
    "M2": "s",
    "M3": "^",
    "M4": "D",
}


def apply_figure_style(font_size: float = 8.5, axes_linewidth: float = 0.8) -> None:
    """Apply Chinese-journal, Nature-like matplotlib defaults."""
    mpl.rcParams.update({
        "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.serif": ["Times New Roman"],
        "font.sans-serif": ["Times New Roman", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": font_size,
        "axes.titlesize": font_size + 1.5,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "legend.fontsize": font_size - 0.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": axes_linewidth,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def zh_class(label) -> str:
    return CLASS_ZH.get(str(label), CLASS_ZH.get(label, str(label)))


def zh_strategy(strategy: str) -> str:
    return STRATEGY_ZH.get(str(strategy), str(strategy))


def zh_metric(metric: str) -> str:
    return METRIC_ZH.get(str(metric), str(metric))


def style_axes(ax, grid_axis: Optional[str] = "y") -> None:
    ax.spines["left"].set_color(PALETTE["black"])
    ax.spines["bottom"].set_color(PALETTE["black"])
    ax.tick_params(axis="both", colors=PALETTE["black"], length=3, width=0.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E6E6E6", linewidth=0.6, linestyle="-", zorder=0)


def save_figure(fig, path_base: str, dpi: int = 600, formats: Iterable[str] = ("png",)) -> None:
    root, ext = os.path.splitext(path_base)
    base = root if ext.lower() in {".svg", ".pdf", ".png", ".tif", ".tiff"} else path_base
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{base}.{fmt}", dpi=dpi if fmt.lower() == "png" else None, bbox_inches="tight")


apply_figure_style()
