# -*- coding: utf-8 -*-
"""Generate class-wise baseline radar figures from the formal fyw0822 metrics.

The figures compare TCN, BiLSTM, Transformer, and PASC-TCN only. ROCKET is
intentionally excluded. Values are five-seed means from the fixed real6 split;
standard deviations remain in the exported source-data CSV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import tifffile

# Publication fonts and editable SVG/PDF text.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Noto Sans SC", "Microsoft YaHei", "Arial", "DejaVu Sans", "Liberation Sans"
]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "results" / "02_baseline_comparison" / "patent_main_per_class_summary.csv"
DEFAULT_CONFIG = PROJECT_ROOT / "results" / "02_baseline_comparison" / "experiment_config.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "10_paper_workflow_figures" / "step06_baseline_radar"

CLASS_ORDER = ["Stable", "Linear", "Piecewise", "Decelerating", "Accelerating", "Undefined"]
CLASS_ZH = {
    "Stable": "稳定型",
    "Linear": "线性型",
    "Piecewise": "分段型",
    "Decelerating": "减速型",
    "Accelerating": "加速型",
    "Undefined": "未定义型",
}
MODEL_ORDER = ["TCN", "BiLSTM", "Transformer", "SpatialPhysicsTCN"]
MODEL_LABELS = {
    "TCN": "TCN",
    "BiLSTM": "BiLSTM",
    "Transformer": "Transformer",
    "SpatialPhysicsTCN": "PASC-TCN",
}
MODEL_STYLE = {
    "TCN": {"color": "#4C78A8", "linestyle": "--", "marker": "o", "linewidth": 1.35},
    "BiLSTM": {"color": "#767676", "linestyle": ":", "marker": "s", "linewidth": 1.25},
    "Transformer": {"color": "#59A14F", "linestyle": "-.", "marker": "^", "linewidth": 1.25},
    "SpatialPhysicsTCN": {"color": "#B64342", "linestyle": "-", "marker": "D", "linewidth": 1.9},
}
METRICS = [
    ("Precision", "Precision_mean", "Precision_std", "Fig_S6a_precision_radar"),
    ("Recall", "Recall_mean", "Recall_std", "Fig_S6b_recall_radar"),
    ("F1", "F1_mean", "F1_std", "Fig_S6c_f1_radar"),
]


def apply_style() -> None:
    mpl.rcParams.update({
        "font.size": 7.2,
        "axes.titlesize": 8.2,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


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
    png_path = base.with_suffix(".png")
    tiff_path = base.with_suffix(".tiff")
    with Image.open(png_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    tifffile.imwrite(
        tiff_path,
        rgb,
        photometric="rgb",
        compression="deflate",
        resolution=(600, 600),
        resolutionunit="INCH",
        metadata=None,
    )
    saved.append(tiff_path)
    plt.close(fig)
    return saved


def load_formal_metrics(input_path: Path, config_path: Path) -> tuple[pd.DataFrame, dict]:
    table = pd.read_csv(input_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    required = {
        "Variant", "Variant_CN", "Class",
        "Precision_mean", "Precision_std", "Recall_mean", "Recall_std", "F1_mean", "F1_std",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise RuntimeError(f"Missing metric columns: {missing}")
    expected_keys = {(model, class_name) for model in MODEL_ORDER for class_name in CLASS_ORDER}
    actual_keys = set(zip(table["Variant"], table["Class"]))
    if actual_keys != expected_keys or len(table) != len(expected_keys):
        raise RuntimeError("Formal per-class table is not an exact 4-model x 6-class grid")
    value_columns = [item for metric in METRICS for item in metric[1:3]]
    values = table[value_columns].to_numpy(float)
    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
        raise RuntimeError("Radar metrics must be finite proportions in [0, 1]")
    seeds = [int(seed) for seed in config.get("seeds", [])]
    if len(seeds) != 5:
        raise RuntimeError(f"Expected five formal training seeds, found {seeds}")
    return table, config


def export_source_data(table: pd.DataFrame, config: dict, output_dir: Path) -> tuple[Path, Path]:
    rows = []
    for metric_name, mean_column, std_column, _ in METRICS:
        for class_order, class_name in enumerate(CLASS_ORDER, start=1):
            for model_order, model in enumerate(MODEL_ORDER, start=1):
                row = table.loc[(table["Variant"] == model) & (table["Class"] == class_name)].iloc[0]
                rows.append({
                    "metric": metric_name,
                    "class_order": class_order,
                    "class": class_name,
                    "class_zh": CLASS_ZH[class_name],
                    "model_order": model_order,
                    "variant": model,
                    "model": MODEL_LABELS[model],
                    "mean": float(row[mean_column]),
                    "std": float(row[std_column]),
                    "mean_percent": float(row[mean_column]) * 100.0,
                    "std_percent": float(row[std_column]) * 100.0,
                    "n_training_seeds": len(config["seeds"]),
                    "training_seeds": ";".join(str(seed) for seed in config["seeds"]),
                    "fixed_split_seed": int(config["fixed_split_seed"]),
                })
    source = pd.DataFrame(rows)
    source_path = output_dir / "baseline_radar_source_data.csv"
    source.to_csv(source_path, index=False, encoding="utf-8-sig")
    summary = (
        source.groupby(["metric", "model_order", "model"], as_index=False)["mean"]
        .mean()
        .rename(columns={"mean": "macro_average_of_class_means"})
        .sort_values(["metric", "model_order"])
    )
    summary_path = output_dir / "baseline_radar_macro_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return source_path, summary_path


def radar_geometry() -> tuple[np.ndarray, np.ndarray]:
    angles = np.pi / 2.0 - np.arange(len(CLASS_ORDER)) * 2.0 * np.pi / len(CLASS_ORDER)
    coordinates = np.column_stack([np.cos(angles), np.sin(angles)])
    return angles, coordinates


def draw_radar(ax, table: pd.DataFrame, metric_name: str, mean_column: str,
               class_fontsize: float, tick_fontsize: float, title: str | None = None) -> list:
    _, unit = radar_geometry()
    ax.set_aspect("equal")
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.24, 1.25)
    ax.axis("off")

    closed_unit = np.vstack([unit, unit[0]])
    for radius in np.arange(0.2, 1.01, 0.2):
        polygon = closed_unit * radius
        ax.plot(
            polygon[:, 0], polygon[:, 1],
            color="#686868" if np.isclose(radius, 1.0) else "#D3D7DB",
            linewidth=0.85 if np.isclose(radius, 1.0) else 0.55,
            zorder=1,
        )
    for point in unit:
        ax.plot([0, point[0]], [0, point[1]], color="#D3D7DB", linewidth=0.55, zorder=1)

    tick_angle = np.deg2rad(20.0)
    for radius in np.arange(0.2, 1.01, 0.2):
        ax.text(
            radius * np.cos(tick_angle) + 0.015,
            radius * np.sin(tick_angle) + 0.008,
            f"{int(radius * 100)}%",
            fontsize=tick_fontsize,
            color="#5C5C5C",
            ha="left",
            va="center",
            zorder=7,
        )

    for point, class_name in zip(unit, CLASS_ORDER):
        label_point = point * 1.13
        x, y = label_point
        ha = "center" if abs(x) < 0.18 else ("left" if x > 0 else "right")
        va = "center" if abs(y) < 0.18 else ("bottom" if y > 0 else "top")
        ax.text(x, y, CLASS_ZH[class_name], fontsize=class_fontsize, color="#272727", ha=ha, va=va)

    handles = []
    for model in MODEL_ORDER:
        values = []
        for class_name in CLASS_ORDER:
            row = table.loc[(table["Variant"] == model) & (table["Class"] == class_name)].iloc[0]
            values.append(float(row[mean_column]))
        points = unit * np.asarray(values)[:, None]
        closed = np.vstack([points, points[0]])
        style = MODEL_STYLE[model]
        zorder = 6 if model == "SpatialPhysicsTCN" else 4
        line, = ax.plot(
            closed[:, 0], closed[:, 1],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markersize=4.0 if model == "SpatialPhysicsTCN" else 3.4,
            markerfacecolor="white" if model != "SpatialPhysicsTCN" else style["color"],
            markeredgecolor=style["color"],
            markeredgewidth=0.75,
            label=MODEL_LABELS[model],
            zorder=zorder,
        )
        if model == "SpatialPhysicsTCN":
            ax.fill(closed[:, 0], closed[:, 1], color=style["color"], alpha=0.055, zorder=2)
        handles.append(line)
    if title:
        ax.set_title(title, fontsize=8.3, fontweight="bold", pad=3.5, color="#272727")
    return handles


def build_baseline_radar_figures(input_path: Path = DEFAULT_INPUT,
                                 config_path: Path = DEFAULT_CONFIG,
                                 output_dir: Path = DEFAULT_OUTPUT) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    table, config = load_formal_metrics(input_path, config_path)
    source_path, summary_path = export_source_data(table, config, output_dir)
    figure_files: list[Path] = []

    for metric_name, mean_column, _, base_name in METRICS:
        fig = plt.figure(figsize=(5.55, 4.65))
        ax = fig.add_axes([0.04, 0.075, 0.72, 0.81])
        handles = draw_radar(ax, table, metric_name, mean_column, 9.1, 6.7)
        fig.text(
            0.42, 0.955,
            f"真实六类形变：四模型逐类别{metric_name}对比",
            ha="center", va="top", fontsize=10.4, fontweight="bold", color="#272727",
        )
        fig.legend(handles, [MODEL_LABELS[m] for m in MODEL_ORDER], loc="upper right",
                   bbox_to_anchor=(0.985, 0.83), handlelength=2.5, labelspacing=0.8)
        fig.text(0.42, 0.018, "五随机种子均值；固定0–100%线性尺度", ha="center",
                 fontsize=6.3, color="#686868")
        figure_files.extend(save_figure(fig, output_dir / base_name))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.82))
    fig.subplots_adjust(left=0.025, right=0.985, top=0.72, bottom=0.12, wspace=0.10)
    handles = None
    for panel_label, ax, (metric_name, mean_column, _, _) in zip("abc", axes, METRICS):
        current = draw_radar(ax, table, metric_name, mean_column, 6.3, 5.15, metric_name)
        if handles is None:
            handles = current
        ax.text(-1.22, 1.18, panel_label, fontsize=8.3, fontweight="bold", ha="left", va="top")
    fig.legend(handles, [MODEL_LABELS[m] for m in MODEL_ORDER], loc="upper center",
               bbox_to_anchor=(0.5, 0.985), ncol=4, handlelength=2.6, columnspacing=1.5)
    fig.text(0.5, 0.025, "真实六类形变逐类别性能（五随机种子均值；固定0–100%线性尺度）",
             ha="center", fontsize=6.4, color="#5C5C5C")
    figure_files.extend(save_figure(fig, output_dir / "Fig_S6_baseline_classwise_radar_combined"))

    report = {
        "figure": "Fig_S6",
        "comparison_models": [MODEL_LABELS[m] for m in MODEL_ORDER],
        "excluded_models": ["ROCKET"],
        "classes": CLASS_ORDER,
        "metrics": [metric[0] for metric in METRICS],
        "scale": "linear 0-100% shared across all panels",
        "n_training_seeds": len(config["seeds"]),
        "training_seeds": config["seeds"],
        "fixed_split_seed": config["fixed_split_seed"],
        "formal_source": input_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_data": [
            source_path.relative_to(PROJECT_ROOT).as_posix(),
            summary_path.relative_to(PROJECT_ROOT).as_posix(),
        ],
        "files": [path.relative_to(PROJECT_ROOT).as_posix() for path in figure_files],
        "exports": ["svg editable text", "pdf TrueType text", "png 600 dpi", "tiff 600 dpi Deflate"],
    }
    (output_dir / "radar_generation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def refresh_figure_manifest() -> int:
    figure_root = PROJECT_ROOT / "results" / "10_paper_workflow_figures"
    manifest_path = figure_root / "figure_manifest.csv"
    rows = []
    for path in sorted(figure_root.rglob("*")):
        if path.is_file() and path.name != manifest_path.name:
            rows.append({
                "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    pd.DataFrame(rows).to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    apply_style()
    args = parse_args()
    report = build_baseline_radar_figures(args.input.resolve(), args.config.resolve(), args.output_dir.resolve())
    report["figure_manifest_entries"] = refresh_figure_manifest()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
