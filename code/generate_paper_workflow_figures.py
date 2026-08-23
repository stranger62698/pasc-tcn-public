# -*- coding: utf-8 -*-
"""Generate the missing paper workflow figures from the final fyw0822 data.

This script does not retrain any model. It redraws the publication figures from
versioned raw/SG data and the formal M1/M3/M4 history/confusion-matrix CSVs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import tifffile
from generate_baseline_radar_figures import build_baseline_radar_figures

# Editable text in SVG/PDF and consistent journal typography.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "Microsoft YaHei", "Arial", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "10_paper_workflow_figures"

CLASS_EN_5 = ["Stable", "Linear", "Piecewise", "Decelerating", "Accelerating"]
CLASS_EN_6 = CLASS_EN_5 + ["Undefined"]
CLASS_ZH = {
    "Stable": "稳定型", "Linear": "线性型", "Piecewise": "分段型",
    "Decelerating": "减速型", "Accelerating": "加速型", "Undefined": "未定义型",
}
CLASS_COLORS = {
    "Stable": "#607D8B", "Linear": "#3775BA", "Piecewise": "#9A4D8E",
    "Decelerating": "#42949E", "Accelerating": "#B64342", "Undefined": "#8F8F8F",
}
NEUTRAL = "#767676"
RAW_COLOR = "#A8A8A8"
SG_COLOR = "#0F4D92"
M3_COLOR = "#009E73"
M4_COLOR = "#984EA3"


def apply_style() -> None:
    mpl.rcParams.update({
        "font.size": 7.2,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def add_panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", ha="left", va="bottom", color="#272727")


def style_axes(ax, grid_axis: str | None = "y") -> None:
    ax.spines["left"].set_color("#4D4D4D")
    ax.spines["bottom"].set_color("#4D4D4D")
    ax.tick_params(length=2.5, width=0.65, colors="#4D4D4D")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E7E7E7", linewidth=0.5, zorder=0)


def save_figure(fig, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for suffix in ("svg", "pdf", "png"):
        path = base.with_suffix(f".{suffix}")
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.035}
        if suffix == "png":
            kwargs["dpi"] = 600
        fig.savefig(path, **kwargs)
        saved.append(path)
    # Convert the already-rendered 600 dpi PNG to TIFF inside the Python backend.
    # This avoids a Windows native crash in Matplotlib's direct TIFF writer.
    png_path = base.with_suffix(".png")
    tiff_path = base.with_suffix(".tiff")
    with Image.open(png_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    tifffile.imwrite(
        tiff_path, rgb, photometric="rgb", compression="deflate",
        resolution=(600, 600), resolutionunit="INCH", metadata=None,
    )
    saved.append(tiff_path)
    plt.close(fig)
    return saved


def parse_dates(columns: list[str]) -> pd.DatetimeIndex:
    return pd.to_datetime([str(column)[1:9] for column in columns], format="%Y%m%d")


def date_columns(columns) -> list[str]:
    return [str(column) for column in columns if str(column).startswith("D") and len(str(column)) >= 9]


def select_simulation_rows(raw: pd.DataFrame, dates: list[str], per_class: int = 3) -> pd.DataFrame:
    rows = []
    targets = np.linspace(0.2, 0.8, per_class)
    for class_id, class_name in enumerate(CLASS_EN_5):
        group = raw.loc[raw["Label_ID"] == class_id].copy()
        if "Boundary_Sample" in group:
            boundary = group["Boundary_Sample"].astype(str).str.lower().isin({"true", "1", "yes"})
            non_boundary = group.loc[~boundary]
            if len(non_boundary) >= per_class:
                group = non_boundary
        values = group[dates].to_numpy(float)
        endpoint = values[:, -1] - values[:, 0]
        roughness = np.nanmedian(np.abs(np.diff(values, n=2, axis=1)), axis=1)
        score = np.abs(endpoint) + 0.15 * roughness
        order = np.argsort(score, kind="mergesort")
        used: set[int] = set()
        for rank, quantile in enumerate(targets, start=1):
            position = int(round(quantile * (len(order) - 1)))
            row_index = int(group.index[order[position]])
            while row_index in used and position + 1 < len(order):
                position += 1
                row_index = int(group.index[order[position]])
            used.add(row_index)
            rows.append({
                "class_id": class_id,
                "class_name": class_name,
                "representative_rank": rank,
                "row_index": row_index,
                "subtype": str(raw.loc[row_index, "Subtype"]),
                "endpoint_mm": float(endpoint[order[position]]),
                "roughness_mm": float(roughness[order[position]]),
                "selection_rule": "non-boundary 20/50/80% quantiles of |endpoint| + 0.15*roughness",
            })
    return pd.DataFrame(rows)


def build_simulation_figure(raw_path: Path, sg_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(raw_path, low_memory=False)
    sg = pd.read_csv(sg_path)
    dates = date_columns(raw.columns)
    if date_columns(sg.columns) != dates or len(raw) != len(sg):
        raise RuntimeError("Simulation raw/SG tables are not row-aligned")
    selection = select_simulation_rows(raw, dates)
    selection.to_csv(output_dir / "simulation_selection.csv", index=False, encoding="utf-8-sig")

    x_dates = parse_dates(dates)
    source_rows = []
    fig, axes = plt.subplots(5, 3, figsize=(7.2, 8.7), sharex=True, constrained_layout=True)
    for panel_index, selected in selection.reset_index(drop=True).iterrows():
        row = int(selected["class_id"])
        col = int(selected["representative_rank"]) - 1
        row_index = int(selected["row_index"])
        ax = axes[row, col]
        raw_values = raw.loc[row_index, dates].to_numpy(float)
        sg_values = sg.loc[row_index, dates].to_numpy(float)
        ax.scatter(x_dates, raw_values, s=2.2, color=RAW_COLOR, alpha=0.52,
                   rasterized=True, label="含噪模拟观测" if panel_index == 0 else None)
        ax.plot(x_dates, sg_values, color=CLASS_COLORS[selected["class_name"]],
                linewidth=1.15, label="SG序列" if panel_index == 0 else None)
        ax.set_title(f"{selected['subtype']}", fontsize=6.6, pad=2.0)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        style_axes(ax)
        if col == 0:
            ax.set_ylabel(f"{CLASS_ZH[selected['class_name']]}\n形变 (mm)")
        if row == 4:
            ax.set_xlabel("时间")
        for data_type, values in (("raw", raw_values), ("sg", sg_values)):
            for date, value in zip(x_dates, values):
                source_rows.append({
                    "class_id": row,
                    "class_name": selected["class_name"],
                    "representative_rank": col + 1,
                    "row_index": row_index,
                    "subtype": selected["subtype"],
                    "data_type": data_type,
                    "date": date.strftime("%Y-%m-%d"),
                    "displacement_mm": float(value),
                })
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle("物理规则模拟数据：五类形变模式与SG处理", fontsize=9.2, fontweight="bold")
    pd.DataFrame(source_rows).to_csv(output_dir / "simulation_examples_source_data.csv", index=False, encoding="utf-8-sig")
    files = save_figure(fig, output_dir / "Fig_S2_simulation_generation_and_sg")
    return {"figure": "Fig_S2", "files": [path.relative_to(PROJECT_ROOT).as_posix() for path in files], "n": len(raw), "panels": 15}


def load_raw_rows_for_labeled_fids(raw_path: Path, labeled_fids: set[int]) -> tuple[pd.DataFrame, list[str]]:
    header = pd.read_csv(raw_path, nrows=0)
    dates = date_columns(header.columns)
    usecols = ["fid"] + dates
    selected_chunks = []
    for chunk in pd.read_csv(raw_path, usecols=usecols, chunksize=40000, low_memory=False):
        fid_numeric = pd.to_numeric(chunk["fid"], errors="coerce").astype("Int64")
        mask = fid_numeric.isin(labeled_fids)
        if mask.any():
            matched = chunk.loc[mask].copy()
            matched["fid"] = fid_numeric.loc[mask].astype(int)
            selected_chunks.append(matched)
    if not selected_chunks:
        raise RuntimeError("No labeled fid was found in the pre-SG table")
    selected = pd.concat(selected_chunks, ignore_index=True).drop_duplicates("fid", keep="first")
    return selected, dates


def select_real_representatives(raw_selected: pd.DataFrame, labeled: pd.DataFrame,
                                raw_dates: list[str]) -> pd.DataFrame:
    labels = labeled[["fid", "Label"]].copy()
    labels["fid"] = pd.to_numeric(labels["fid"], errors="raise").astype(int)
    merged = raw_selected.merge(labels, on="fid", how="inner", validate="one_to_one")
    values = merged[raw_dates].to_numpy(float)
    merged["endpoint_abs_mm"] = np.abs(values[:, -1] - values[:, 0])
    merged["roughness_mm"] = np.nanmedian(np.abs(np.diff(values, n=2, axis=1)), axis=1)
    rows = []
    for class_id, class_name in enumerate(CLASS_EN_6):
        group = merged.loc[merged["Label"] == class_id].copy()
        if group.empty:
            raise RuntimeError(f"No pre-SG rows for class {class_id}")
        endpoint_scale = max(float(group["endpoint_abs_mm"].median()), 1.0)
        roughness_scale = max(float(group["roughness_mm"].median()), 1e-6)
        score = (
            np.abs(group["endpoint_abs_mm"] - group["endpoint_abs_mm"].median()) / endpoint_scale
            + np.abs(group["roughness_mm"] - group["roughness_mm"].median()) / roughness_scale
        )
        chosen_index = score.sort_values(kind="mergesort").index[0]
        chosen = group.loc[chosen_index]
        rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "fid": int(chosen["fid"]),
            "endpoint_abs_mm": float(chosen["endpoint_abs_mm"]),
            "roughness_mm": float(chosen["roughness_mm"]),
            "selection_rule": "closest to within-class median endpoint magnitude and second-difference roughness",
        })
    return pd.DataFrame(rows)


def build_real_sg_figure(raw_path: Path, labeled_sg_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    labeled = pd.read_csv(labeled_sg_path)
    labeled["fid"] = pd.to_numeric(labeled["fid"], errors="raise").astype(int)
    labeled_fids = set(labeled["fid"].tolist())
    raw_selected, raw_dates = load_raw_rows_for_labeled_fids(raw_path, labeled_fids)
    selection = select_real_representatives(raw_selected, labeled, raw_dates)
    selection.to_csv(output_dir / "real_sg_selection.csv", index=False, encoding="utf-8-sig")

    sg_dates = date_columns(labeled.columns)
    raw_x = parse_dates(raw_dates)
    sg_x = parse_dates(sg_dates)
    source_rows = []
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.4), constrained_layout=True)
    for class_id, ax in enumerate(axes.flat):
        chosen = selection.loc[selection["class_id"] == class_id].iloc[0]
        fid = int(chosen["fid"])
        raw_row = raw_selected.loc[raw_selected["fid"] == fid].iloc[0]
        sg_row = labeled.loc[labeled["fid"] == fid].iloc[0]
        raw_values = raw_row[raw_dates].to_numpy(float)
        sg_values = sg_row[sg_dates].to_numpy(float)
        class_name = chosen["class_name"]
        ax.scatter(raw_x, raw_values, s=4.0, color=RAW_COLOR, alpha=0.62,
                   rasterized=True, label="原始观测")
        ax.plot(sg_x, sg_values, linewidth=1.35, color=CLASS_COLORS[class_name], label="SG滤波")
        ax.set_title(f"{CLASS_ZH[class_name]}  ·  fid={fid}", pad=3.0)
        ax.set_ylabel("形变 (mm)")
        ax.set_xlabel("时间")
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        style_axes(ax)
        add_panel_label(ax, chr(ord("a") + class_id))
        if class_id == 0:
            ax.legend(loc="best")
        for data_type, dates, values in (("raw", raw_x, raw_values), ("sg", sg_x, sg_values)):
            for date, value in zip(dates, values):
                source_rows.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "fid": fid,
                    "data_type": data_type,
                    "date": date.strftime("%Y-%m-%d"),
                    "displacement_mm": float(value),
                })
    fig.suptitle("真实监测序列的Savitzky–Golay滤波效果（window=9, order=3）",
                 fontsize=9.2, fontweight="bold")
    pd.DataFrame(source_rows).to_csv(output_dir / "real_sg_effect_source_data.csv", index=False, encoding="utf-8-sig")
    files = save_figure(fig, output_dir / "Fig_S3_real_sg_effect")
    return {"figure": "Fig_S3", "files": [path.relative_to(PROJECT_ROOT).as_posix() for path in files], "labeled_n": len(labeled), "panels": 6}


def confusion_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, float]:
    counts = pd.read_csv(path, index_col=0)
    matrix = counts.to_numpy(float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
    accuracy = float(np.trace(matrix) / matrix.sum())
    return counts, normalized, accuracy


def add_confusion_colorbar(fig, image, axes) -> mpl.colorbar.Colorbar:
    """Add a publication-style row-recall colorbar to a confusion matrix."""
    colorbar = fig.colorbar(
        image,
        ax=axes,
        ticks=np.arange(0, 101, 20),
        fraction=0.046,
        pad=0.04,
        shrink=0.96,
        aspect=28,
    )
    colorbar.set_label("行归一化召回率（%）", rotation=270, labelpad=11)
    colorbar.ax.tick_params(length=3.0, width=0.75, direction="out", colors="#272727")
    colorbar.outline.set_visible(True)
    colorbar.outline.set_linewidth(0.85)
    colorbar.outline.set_edgecolor("#1F1F1F")
    return colorbar


def draw_confusion(
    ax,
    counts: pd.DataFrame,
    normalized: np.ndarray,
    title: str,
    panel_label: str | None = None,
    show_colorbar: bool = True,
):
    """Draw counts and row-normalized recall with a framed matrix and colorbar."""
    percentages = normalized * 100.0
    image = ax.imshow(
        percentages,
        cmap="Blues",
        vmin=0,
        vmax=100,
        aspect="equal",
        interpolation="nearest",
    )
    labels = [CLASS_ZH.get(str(label), str(label)) for label in counts.index]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, pad=5.0, fontweight="bold")

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            value = int(counts.iloc[i, j])
            pct = percentages[i, j]
            color = "white" if pct >= 55.0 else "#171717"
            ax.text(
                j,
                i,
                f"{value}\n{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=6.1 if counts.shape[0] == 6 else 6.5,
                color=color,
                linespacing=1.18,
            )

    # Keep a complete frame around the matrix, matching the established project style.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.85)
        spine.set_color("#1F1F1F")
    ax.tick_params(
        axis="both",
        which="major",
        length=3.0,
        width=0.75,
        direction="out",
        color="#1F1F1F",
        labelcolor="#272727",
    )
    ax.set_xlim(-0.5, counts.shape[1] - 0.5)
    ax.set_ylim(counts.shape[0] - 0.5, -0.5)

    if show_colorbar:
        add_confusion_colorbar(ax.figure, image, ax)
    if panel_label:
        add_panel_label(ax, panel_label)
    return image


def draw_single_history(ax_loss, ax_f1, history: pd.DataFrame, label: str,
                        color: str, panel_labels: tuple[str, str] | None = None) -> None:
    epochs = history["Epoch"].to_numpy()
    ax_loss.plot(epochs, history["Train_Loss"], color=color, linewidth=1.45, label="训练损失")
    if "Val_Loss" in history:
        ax_loss.plot(epochs, history["Val_Loss"], color=RAW_COLOR, linewidth=1.25,
                     linestyle="--", label="验证损失")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title(f"{label}训练损失")
    ax_loss.legend()
    style_axes(ax_loss)

    best_index = history["Val_Macro_F1"].idxmax()
    best_epoch = int(history.loc[best_index, "Epoch"])
    best_f1 = float(history.loc[best_index, "Val_Macro_F1"])
    ax_f1.plot(epochs, history["Val_Macro_F1"], color=color, linewidth=1.45)
    ax_f1.scatter([best_epoch], [best_f1], s=18, color="#B64342", zorder=4)
    ax_f1.annotate(f"best={best_f1:.3f}\nepoch {best_epoch}", xy=(best_epoch, best_f1),
                   xytext=(4, -22), textcoords="offset points", fontsize=6.2,
                   arrowprops={"arrowstyle": "-", "color": "#767676", "lw": 0.6})
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("验证Macro-F1")
    ax_f1.set_ylim(max(0.0, float(history["Val_Macro_F1"].min()) - 0.08), 1.01)
    ax_f1.set_title(f"{label}验证性能")
    style_axes(ax_f1)
    if panel_labels:
        add_panel_label(ax_loss, panel_labels[0])
        add_panel_label(ax_f1, panel_labels[1])


def build_pretrain_figures(history_path: Path, cm_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(history_path)
    counts, normalized, accuracy = confusion_data(cm_path)
    history.to_csv(output_dir / "M1_pretraining_curve_source_data.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(output_dir / "M1_confusion_matrix_counts.csv", encoding="utf-8-sig")
    pd.DataFrame(normalized, index=counts.index, columns=counts.columns).to_csv(
        output_dir / "M1_confusion_matrix_row_normalized.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), constrained_layout=True)
    draw_single_history(axes[0], axes[1], history, "M1源域预训练", SG_COLOR, ("a", "b"))
    curve_files = save_figure(fig, output_dir / "Fig_S4a_M1_pretraining_curves")

    fig, ax = plt.subplots(figsize=(5.10, 4.20), constrained_layout=True)
    draw_confusion(ax, counts, normalized, f"M1模拟测试混淆矩阵  ·  Accuracy={accuracy:.3f}")
    cm_files = save_figure(fig, output_dir / "Fig_S4b_M1_pretraining_confusion_matrix")

    fig = plt.figure(figsize=(7.2, 5.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.35])
    ax_loss = fig.add_subplot(grid[0, 0])
    ax_f1 = fig.add_subplot(grid[0, 1])
    ax_cm = fig.add_subplot(grid[1, :])
    draw_single_history(ax_loss, ax_f1, history, "M1源域预训练", SG_COLOR, ("a", "b"))
    draw_confusion(ax_cm, counts, normalized, f"M1模拟测试（n={int(counts.to_numpy().sum())}, Accuracy={accuracy:.3f}）", "c")
    fig.suptitle("PASC-TCN源域预训练收敛与模拟测试性能", fontsize=9.2, fontweight="bold")
    combined_files = save_figure(fig, output_dir / "Fig_S4_M1_pretraining_combined")
    return {"figure": "Fig_S4", "files": [p.relative_to(PROJECT_ROOT).as_posix() for p in curve_files + cm_files + combined_files],
            "best_epoch": int(history.loc[history["Val_Macro_F1"].idxmax(), "Epoch"]), "test_accuracy": accuracy}


def draw_transfer_histories(ax_loss, ax_f1, m3: pd.DataFrame, m4: pd.DataFrame) -> None:
    for history, label, color in ((m3, "M3 直接训练", M3_COLOR), (m4, "M4 迁移微调", M4_COLOR)):
        ax_loss.plot(history["Epoch"], history["Train_Loss"], color=color, linewidth=1.35, label=label)
        ax_f1.plot(history["Epoch"], history["Val_Macro_F1"], color=color, linewidth=1.35, label=label)
        best_index = history["Val_Macro_F1"].idxmax()
        best_epoch = int(history.loc[best_index, "Epoch"])
        best_value = float(history.loc[best_index, "Val_Macro_F1"])
        ax_f1.scatter([best_epoch], [best_value], color=color, edgecolor="white", linewidth=0.5, s=22, zorder=4)
        ax_f1.annotate(f"{label.split()[0]} {best_value:.3f}", (best_epoch, best_value),
                       xytext=(3, 4 if label.startswith("M4") else -12), textcoords="offset points", fontsize=6.1)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("训练Loss")
    ax_loss.set_title("真实域训练损失")
    ax_loss.legend()
    style_axes(ax_loss)
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("验证Macro-F1")
    ax_f1.set_title("真实域验证性能")
    ax_f1.set_ylim(0.45, 0.98)
    ax_f1.legend()
    style_axes(ax_f1)


def build_transfer_figures(m3_history_path: Path, m4_history_path: Path,
                           m3_cm_path: Path, m4_cm_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    m3 = pd.read_csv(m3_history_path)
    m4 = pd.read_csv(m4_history_path)
    histories = pd.concat([m3.assign(strategy="M3"), m4.assign(strategy="M4")], ignore_index=True)
    histories.to_csv(output_dir / "M3_M4_learning_curves_source_data.csv", index=False, encoding="utf-8-sig")
    m3_counts, m3_norm, m3_accuracy = confusion_data(m3_cm_path)
    m4_counts, m4_norm, m4_accuracy = confusion_data(m4_cm_path)
    for strategy, counts, normalized in (("M3", m3_counts, m3_norm), ("M4", m4_counts, m4_norm)):
        counts.to_csv(output_dir / f"{strategy}_confusion_matrix_counts.csv", encoding="utf-8-sig")
        pd.DataFrame(normalized, index=counts.index, columns=counts.columns).to_csv(
            output_dir / f"{strategy}_confusion_matrix_row_normalized.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    draw_transfer_histories(axes[0], axes[1], m3, m4)
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    curve_files = save_figure(fig, output_dir / "Fig_S5a_M3_M4_learning_curves")

    separate_cm_files = []
    for strategy, counts, normalized, accuracy, color in (
        ("M3", m3_counts, m3_norm, m3_accuracy, M3_COLOR),
        ("M4", m4_counts, m4_norm, m4_accuracy, M4_COLOR),
    ):
        fig, ax = plt.subplots(figsize=(5.35, 4.45), constrained_layout=True)
        draw_confusion(ax, counts, normalized, f"{strategy}真实测试混淆矩阵  ·  Accuracy={accuracy:.3f}")
        separate_cm_files.extend(save_figure(fig, output_dir / f"Fig_S5{strategy}_confusion_matrix"))

    fig = plt.figure(figsize=(7.6, 6.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.72, 1.28])
    ax_loss = fig.add_subplot(grid[0, 0])
    ax_f1 = fig.add_subplot(grid[0, 1])
    ax_m3 = fig.add_subplot(grid[1, 0])
    ax_m4 = fig.add_subplot(grid[1, 1])
    draw_transfer_histories(ax_loss, ax_f1, m3, m4)
    add_panel_label(ax_loss, "a")
    add_panel_label(ax_f1, "b")
    draw_confusion(
        ax_m3, m3_counts, m3_norm,
        f"M3测试（n=523, Accuracy={m3_accuracy:.3f}）", "c", show_colorbar=False,
    )
    shared_image = draw_confusion(
        ax_m4, m4_counts, m4_norm,
        f"M4测试（n=523, Accuracy={m4_accuracy:.3f}）", "d", show_colorbar=False,
    )
    add_confusion_colorbar(fig, shared_image, [ax_m3, ax_m4])
    fig.suptitle("PASC-TCN直接训练与迁移微调的收敛和真实测试性能", fontsize=9.2, fontweight="bold")
    combined_files = save_figure(fig, output_dir / "Fig_S5_M3_M4_transfer_combined")

    summary = pd.DataFrame([
        {"strategy": "M3", "epochs": len(m3), "best_epoch": int(m3.loc[m3["Val_Macro_F1"].idxmax(), "Epoch"]),
         "best_val_macro_f1": float(m3["Val_Macro_F1"].max()), "test_accuracy": m3_accuracy, "test_n": int(m3_counts.to_numpy().sum())},
        {"strategy": "M4", "epochs": len(m4), "best_epoch": int(m4.loc[m4["Val_Macro_F1"].idxmax(), "Epoch"]),
         "best_val_macro_f1": float(m4["Val_Macro_F1"].max()), "test_accuracy": m4_accuracy, "test_n": int(m4_counts.to_numpy().sum())},
    ])
    summary.to_csv(output_dir / "M3_M4_figure_metrics_summary.csv", index=False, encoding="utf-8-sig")
    return {"figure": "Fig_S5", "files": [p.relative_to(PROJECT_ROOT).as_posix() for p in curve_files + separate_cm_files + combined_files],
            "m3_test_accuracy": m3_accuracy, "m4_test_accuracy": m4_accuracy}


def write_readme(output_root: Path) -> None:
    text = """# 论文流程图件（fyw0822正式口径）

本目录由 `code/generate_paper_workflow_figures.py` 自动生成，不重新训练模型。

- `step02_simulation/`：20000条physics_v3模拟数据的五类代表序列与SG结果。
- `step03_sg/`：六类真实标注序列的SG处理前后对比。
- `step04_pretrain/`：M1源域预训练曲线与模拟测试混淆矩阵。
- `step05_transfer/`：M3直接训练与M4迁移微调的训练曲线和真实测试混淆矩阵。
- `step06_baseline_radar/`：TCN、BiLSTM、Transformer与PASC-TCN的六类别Precision、Recall和F1雷达图（不含ROCKET）。

每张图均导出SVG、PDF、600 dpi TIFF和PNG，并附选择表、源数据CSV及行归一化混淆矩阵。所有正式训练图均来自 `results/04_m1_m4/` 的已发布CSV，数值未被修改。代表序列采用确定性中位/分位规则选择，不进行人工挑图。

运行：

```bash
python scripts/run_paper_workflow_figures.py
```
"""
    (output_root / "README.md").write_text(text, encoding="utf-8")


def write_manifest(output_root: Path) -> None:
    rows = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "figure_manifest.csv":
            rows.append({
                "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    pd.DataFrame(rows).to_csv(output_root / "figure_manifest.csv", index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    apply_style()
    args = parse_args()
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    reports = []
    reports.append(build_simulation_figure(
        PROJECT_ROOT / "data" / "simulated_insar_20000_physics_v3_raw.csv",
        PROJECT_ROOT / "data" / "SG_simulated_insar_20000_physics_v3.csv",
        output_root / "step02_simulation",
    ))
    reports.append(build_real_sg_figure(
        PROJECT_ROOT / "data" / "Filtered_subsidence_candidates_pre_sg_755780.csv",
        PROJECT_ROOT / "data" / "real6_near300_per_class_sg_verified_deduplicated.csv",
        output_root / "step03_sg",
    ))
    reports.append(build_pretrain_figures(
        PROJECT_ROOT / "results" / "04_m1_m4" / "M1_source_pretrain_history.csv",
        PROJECT_ROOT / "results" / "04_m1_m4" / "M1_confusion_matrix.csv",
        output_root / "step04_pretrain",
    ))
    reports.append(build_transfer_figures(
        PROJECT_ROOT / "results" / "04_m1_m4" / "fraction_1.00_M3_history.csv",
        PROJECT_ROOT / "results" / "04_m1_m4" / "fraction_1.00_M4_history.csv",
        PROJECT_ROOT / "results" / "04_m1_m4" / "fraction_1.00_M3_confusion_matrix.csv",
        PROJECT_ROOT / "results" / "04_m1_m4" / "fraction_1.00_M4_confusion_matrix.csv",
        output_root / "step05_transfer",
    ))
    reports.append(build_baseline_radar_figures(
        PROJECT_ROOT / "results" / "02_baseline_comparison" / "patent_main_per_class_summary.csv",
        PROJECT_ROOT / "results" / "02_baseline_comparison" / "experiment_config.json",
        output_root / "step06_baseline_radar",
    ))
    write_readme(output_root)
    qa = {
        "backend": "Python/matplotlib only",
        "retraining_performed": False,
        "formal_seed": 521,
        "exports": ["svg editable text", "pdf TrueType text", "tiff 600 dpi Deflate", "png 600 dpi"],
        "sg_parameters": {"window_length": 9, "polyorder": 3},
        "representative_selection": "deterministic and recorded in CSV",
        "reports": reports,
    }
    (output_root / "figure_generation_report.json").write_text(
        json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(output_root)
    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
