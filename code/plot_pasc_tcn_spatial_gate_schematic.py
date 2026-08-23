# -*- coding: utf-8 -*-
"""Draw the PASC-TCN reliable spatial-neighborhood and gated-fusion schematic."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "results" / "09_method_schematic"

INK = "#25313B"
MUTED = "#60717D"
GRID = "#D6DEE3"
PALE = "#F5F8FA"
BLUE = "#377EB8"
BLUE_LIGHT = "#D9EAF4"
TEAL = "#009E73"
TEAL_LIGHT = "#DDF3EC"
ORANGE = "#E69F00"
ORANGE_LIGHT = "#FBEBCB"
GRAY = "#AAB4BB"
GRAY_LIGHT = "#EEF1F3"


def setup_style():
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial",
        "DejaVu Sans",
    ]
    installed = {font.name for font in mpl.font_manager.fontManager.ttflist}
    family = next((name for name in preferred if name in installed), "DejaVu Sans")
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 10,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def rounded_box(
    axis,
    x,
    y,
    width,
    height,
    text,
    facecolor=PALE,
    edgecolor=GRID,
    fontsize=9.5,
    textcolor=INK,
    linewidth=1.0,
    weight="normal",
    pad=0.012,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad={pad},rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        transform=axis.transAxes,
        clip_on=False,
    )
    axis.add_patch(patch)
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=textcolor,
        fontweight=weight,
        linespacing=1.35,
    )
    return patch


def arrow(axis, start, end, color=MUTED, linewidth=1.25, style="-|>", dashed=False):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=11,
        linewidth=linewidth,
        color=color,
        linestyle="--" if dashed else "-",
        transform=axis.transAxes,
        clip_on=False,
        shrinkA=2,
        shrinkB=2,
    )
    axis.add_patch(patch)
    return patch


def panel_heading(axis, letter, title):
    axis.text(
        0.0,
        0.99,
        letter,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    axis.text(
        0.075,
        0.99,
        title,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )


def draw_neighborhood(axis):
    panel_heading(axis, "a", "训练参考点邻域检索")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect("equal")
    axis.axis("off")

    center = (0.48, 0.51)
    radius = 0.29
    axis.add_patch(
        Circle(
            center,
            radius,
            transform=axis.transAxes,
            facecolor=BLUE_LIGHT,
            edgecolor=BLUE,
            linewidth=1.2,
            linestyle=(0, (4, 3)),
            alpha=0.36,
        )
    )

    trusted = [
        ((0.31, 0.66), 0.92),
        ((0.58, 0.70), 0.84),
        ((0.68, 0.54), 0.72),
        ((0.35, 0.40), 0.61),
        ((0.54, 0.32), 0.47),
        ((0.24, 0.50), 0.31),
    ]
    weak = [((0.70, 0.37), 0.17), ((0.44, 0.76), 0.14)]
    outside = [(0.15, 0.76), (0.80, 0.73), (0.82, 0.25)]

    for point, weight in trusted + weak:
        axis.plot(
            [center[0], point[0]],
            [center[1], point[1]],
            transform=axis.transAxes,
            color=BLUE if weight >= 0.3 else GRAY,
            linewidth=0.7 + 2.1 * weight,
            alpha=0.28 + 0.58 * weight,
            solid_capstyle="round",
            zorder=1,
        )
        axis.scatter(
            *point,
            transform=axis.transAxes,
            s=52 if weight >= 0.3 else 42,
            color=BLUE if weight >= 0.3 else GRAY,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )

    for point in outside:
        axis.scatter(
            *point,
            transform=axis.transAxes,
            s=48,
            color=GRAY_LIGHT,
            edgecolor=GRAY,
            linewidth=0.9,
            zorder=2,
        )
        axis.plot(
            [point[0] - 0.012, point[0] + 0.012],
            [point[1] - 0.012, point[1] + 0.012],
            transform=axis.transAxes,
            color=GRAY,
            linewidth=1.0,
            zorder=3,
        )
        axis.plot(
            [point[0] - 0.012, point[0] + 0.012],
            [point[1] + 0.012, point[1] - 0.012],
            transform=axis.transAxes,
            color=GRAY,
            linewidth=1.0,
            zorder=3,
        )

    axis.scatter(
        *center,
        transform=axis.transAxes,
        s=175,
        color=TEAL,
        edgecolor="white",
        linewidth=1.5,
        zorder=5,
    )
    axis.text(
        center[0],
        center[1] - 0.075,
        "中心点  $i$",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color=TEAL,
    )
    axis.text(
        0.68,
        0.77,
        "$r=500\\,\\mathrm{m}$",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        color=BLUE,
    )

    rounded_box(
        axis,
        0.08,
        0.08,
        0.84,
        0.13,
        "参考库仅由训练样本构成\n剔除自身，半径内最多保留 $k=8$ 个邻居",
        facecolor=GRAY_LIGHT,
        edgecolor=GRID,
        fontsize=9.3,
    )
    axis.text(
        0.50,
        0.015,
        "防止验证/测试点信息进入邻域参考库",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.8,
        color=MUTED,
    )


def draw_weighting(axis):
    panel_heading(axis, "b", "多因素权重与空间可靠性")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    rounded_box(
        axis,
        0.03,
        0.69,
        0.27,
        0.14,
        "距离衰减\n$d_{ij}$",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=9.5,
    )
    rounded_box(
        axis,
        0.03,
        0.48,
        0.27,
        0.14,
        "时序相似\n$s_{ij}$",
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        fontsize=9.5,
    )
    rounded_box(
        axis,
        0.03,
        0.27,
        0.27,
        0.14,
        "相干性\n$q_i,\\ q_j$",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=9.5,
    )

    rounded_box(
        axis,
        0.39,
        0.32,
        0.57,
        0.48,
        "邻居原始权重\n"
        "$\\widetilde{w}_{ij}=\\exp[-\\frac{1}{2}(\\frac{d_{ij}}{180})^2]$\n"
        "$\\quad\\cdot(0.15+0.85s_{ij})\\sqrt{q_iq_j}$\n\n"
        "$d_{ij}>500\\,\\mathrm{m}\\Rightarrow\\widetilde{w}_{ij}=0$\n"
        "$\\alpha_{ij}=\\widetilde{w}_{ij}/\\sum_j\\widetilde{w}_{ij}$",
        facecolor=PALE,
        edgecolor=GRID,
        fontsize=9.1,
        linewidth=1.1,
    )
    arrow(axis, (0.30, 0.76), (0.39, 0.69), color=BLUE)
    arrow(axis, (0.30, 0.55), (0.39, 0.57), color=TEAL)
    arrow(axis, (0.30, 0.34), (0.39, 0.45), color=ORANGE)

    rounded_box(
        axis,
        0.08,
        0.08,
        0.84,
        0.14,
        "空间可靠性与邻域上下文\n"
        "$\\rho_i=1-\\exp[-\\frac{\\sum_j\\widetilde{w}_{ij}}{0.35k}]$"
        "$\\qquad c_i=\\sum_j\\alpha_{ij}z_j$",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=9.2,
        linewidth=1.1,
    )
    arrow(axis, (0.68, 0.32), (0.55, 0.22), color=ORANGE)


def draw_gate(axis):
    panel_heading(axis, "c", "可靠性约束门控融合")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    rounded_box(
        axis,
        0.03,
        0.69,
        0.25,
        0.13,
        "中心表征\n$z_i\\in\\mathbb{R}^{128}$",
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        fontsize=9.5,
    )
    rounded_box(
        axis,
        0.03,
        0.49,
        0.25,
        0.13,
        "邻域上下文\n$c_i$",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=9.5,
    )
    rounded_box(
        axis,
        0.03,
        0.29,
        0.25,
        0.13,
        "空间可靠性\n$\\rho_i\\in[0,1]$",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=9.5,
    )

    rounded_box(
        axis,
        0.37,
        0.47,
        0.29,
        0.30,
        "128维门控向量\n"
        "$\\delta_i=|c_i-z_i|$\n"
        "$g_i=\\rho_i\\,\\sigma($\n"
        "$\\mathrm{MLP}[z_i,c_i,\\delta_i,\\rho_i])$",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=8.8,
        linewidth=1.2,
    )
    for y_start, y_end, color in [
        (0.755, 0.70, TEAL),
        (0.555, 0.61, BLUE),
        (0.355, 0.52, ORANGE),
    ]:
        arrow(axis, (0.28, y_start), (0.37, y_end), color=color)

    rounded_box(
        axis,
        0.73,
        0.54,
        0.24,
        0.19,
        "融合表征\n"
        "$z_i^{*}=\\mathrm{LN}[$\n"
        "$z_i+g_i\\odot(c_i-z_i)]$",
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        fontsize=9.1,
        linewidth=1.2,
    )
    arrow(axis, (0.66, 0.62), (0.73, 0.63), color=TEAL, linewidth=1.5)

    rounded_box(
        axis,
        0.73,
        0.29,
        0.24,
        0.13,
        "六类形变模式\n分类概率",
        facecolor=PALE,
        edgecolor=INK,
        fontsize=9.2,
        linewidth=1.0,
        weight="bold",
    )
    arrow(axis, (0.85, 0.54), (0.85, 0.42), color=INK)

    axis.plot(
        [0.04, 0.16],
        [0.14, 0.14],
        transform=axis.transAxes,
        color=TEAL,
        linewidth=4,
        solid_capstyle="round",
    )
    axis.text(
        0.19,
        0.14,
        "$\\rho_i$高、邻域一致：开放门控，增强空间信息",
        transform=axis.transAxes,
        ha="left",
        va="center",
        fontsize=8.8,
        color=INK,
    )
    axis.plot(
        [0.04, 0.16],
        [0.07, 0.07],
        transform=axis.transAxes,
        color=GRAY,
        linewidth=4,
        solid_capstyle="round",
    )
    axis.text(
        0.19,
        0.07,
        "$\\rho_i$低或边界点：$g_i\\approx0$，保留中心判断",
        transform=axis.transAxes,
        ha="left",
        va="center",
        fontsize=8.8,
        color=INK,
    )


def save_figure(fig, stem):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    common = {"bbox_inches": "tight", "pad_inches": 0.04}
    fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=600, **common)
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf", **common)
    fig.savefig(OUTPUT_DIR / f"{stem}.svg", **common)


def main():
    setup_style()
    fig = plt.figure(figsize=(13.6, 5.4))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.03, 1.08, 1.18],
        left=0.03,
        right=0.985,
        bottom=0.07,
        top=0.86,
        wspace=0.08,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]

    draw_neighborhood(axes[0])
    draw_weighting(axes[1])
    draw_gate(axes[2])

    for x in [0.346, 0.674]:
        fig.add_artist(
            Line2D(
                [x, x],
                [0.09, 0.84],
                transform=fig.transFigure,
                color="#E5EAED",
                linewidth=0.9,
            )
        )

    fig.suptitle(
        "PASC-TCN可靠空间邻域构建与门控融合",
        x=0.5,
        y=0.965,
        fontsize=16,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.5,
        0.91,
        "训练参考点检索  →  距离–时序–相干性联合加权  →  可靠性控制的空间信息注入",
        ha="center",
        va="center",
        fontsize=10.5,
        color=MUTED,
    )
    save_figure(fig, "PASC_TCN_reliable_spatial_neighborhood_and_gated_fusion")
    plt.close(fig)


if __name__ == "__main__":
    main()
