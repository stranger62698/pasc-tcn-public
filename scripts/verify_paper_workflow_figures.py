"""Verify paper-workflow figures, source-data traceability, and export metadata."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
FIG_ROOT = ROOT / "results" / "10_paper_workflow_figures"
MANIFEST = FIG_ROOT / "figure_manifest.csv"

FIGURE_BASES = [
    FIG_ROOT / "step02_simulation" / "Fig_S2_simulation_generation_and_sg",
    FIG_ROOT / "step03_sg" / "Fig_S3_real_sg_effect",
    FIG_ROOT / "step04_pretrain" / "Fig_S4a_M1_pretraining_curves",
    FIG_ROOT / "step04_pretrain" / "Fig_S4b_M1_pretraining_confusion_matrix",
    FIG_ROOT / "step04_pretrain" / "Fig_S4_M1_pretraining_combined",
    FIG_ROOT / "step05_transfer" / "Fig_S5a_M3_M4_learning_curves",
    FIG_ROOT / "step05_transfer" / "Fig_S5M3_confusion_matrix",
    FIG_ROOT / "step05_transfer" / "Fig_S5M4_confusion_matrix",
    FIG_ROOT / "step05_transfer" / "Fig_S5_M3_M4_transfer_combined",
    FIG_ROOT / "step06_baseline_radar" / "Fig_S6a_precision_radar",
    FIG_ROOT / "step06_baseline_radar" / "Fig_S6b_recall_radar",
    FIG_ROOT / "step06_baseline_radar" / "Fig_S6c_f1_radar",
    FIG_ROOT / "step06_baseline_radar" / "Fig_S6_baseline_classwise_radar_combined",
]


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def check_manifest() -> int:
    table = pd.read_csv(MANIFEST)
    for row in table.itertuples(index=False):
        path = ROOT / row.relative_path
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(row.size_bytes):
            raise RuntimeError(f"Size mismatch: {row.relative_path}")
        if sha256(path) != row.sha256:
            raise RuntimeError(f"SHA-256 mismatch: {row.relative_path}")
    return len(table)


def check_exports() -> dict:
    stats = {suffix: 0 for suffix in ("svg", "pdf", "png", "tiff")}
    for base in FIGURE_BASES:
        for suffix in stats:
            path = base.with_suffix(f".{suffix}")
            if not path.is_file() or path.stat().st_size <= 0:
                raise RuntimeError(f"Missing or empty export: {path}")
            stats[suffix] += 1
        svg_text = base.with_suffix(".svg").read_text(encoding="utf-8")
        if "<text" not in svg_text:
            raise RuntimeError(f"SVG text is not editable: {base.name}")
        with tifffile.TiffFile(base.with_suffix(".tiff")) as tif:
            page = tif.pages[0]
            x_resolution = page.tags["XResolution"].value
            dpi = x_resolution[0] / x_resolution[1]
            if abs(dpi - 600.0) > 0.01:
                raise RuntimeError(f"TIFF is not 600 dpi: {base.name}")
            if page.compression.name != "DEFLATE":
                raise RuntimeError(f"Unexpected TIFF compression: {base.name}")
    return stats


def check_simulation_sg() -> float:
    source = pd.read_csv(FIG_ROOT / "step02_simulation" / "simulation_examples_source_data.csv")
    maximum = 0.0
    keys = ["class_id", "representative_rank", "row_index"]
    for _, group in source.groupby(keys, sort=True):
        raw = group.loc[group["data_type"] == "raw"].sort_values("date")["displacement_mm"].to_numpy(float)
        sg = group.loc[group["data_type"] == "sg"].sort_values("date")["displacement_mm"].to_numpy(float)
        reconstructed = np.round(savgol_filter(raw, window_length=9, polyorder=3, mode="interp"), 2)
        maximum = max(maximum, float(np.max(np.abs(reconstructed - sg))))
    if maximum > 0.0051:
        raise RuntimeError(f"Simulation SG reconstruction mismatch: {maximum}")
    selection = pd.read_csv(FIG_ROOT / "step02_simulation" / "simulation_selection.csv")
    if selection.groupby("class_id").size().tolist() != [3, 3, 3, 3, 3]:
        raise RuntimeError("Simulation selection is not three rows per class")
    return maximum


def check_real_sg() -> float:
    source = pd.read_csv(FIG_ROOT / "step03_sg" / "real_sg_effect_source_data.csv")
    maximum = 0.0
    for _, group in source.groupby("fid", sort=True):
        raw = group.loc[group["data_type"] == "raw"].copy()
        raw.index = pd.to_datetime(raw["date"])
        raw_series = pd.Series(raw["displacement_mm"].to_numpy(float), index=raw.index).sort_index()
        resampled = raw_series.resample("12D").interpolate(method="linear").bfill().ffill()
        reconstructed = np.round(savgol_filter(resampled.to_numpy(), window_length=9, polyorder=3), 2)
        sg = group.loc[group["data_type"] == "sg"].copy()
        sg.index = pd.to_datetime(sg["date"])
        sg = sg.sort_index()
        if not resampled.index.equals(sg.index):
            raise RuntimeError(f"Real SG date index mismatch for fid={group['fid'].iloc[0]}")
        maximum = max(maximum, float(np.max(np.abs(reconstructed - sg["displacement_mm"].to_numpy(float)))))
    if maximum > 0.0101:
        raise RuntimeError(f"Real SG reconstruction mismatch: {maximum}")
    selection = pd.read_csv(FIG_ROOT / "step03_sg" / "real_sg_selection.csv")
    if sorted(selection["class_id"].astype(int).tolist()) != list(range(6)):
        raise RuntimeError("Real SG selection is not one row per class")
    return maximum


def check_metrics() -> dict:
    summary = pd.read_csv(FIG_ROOT / "step05_transfer" / "M3_M4_figure_metrics_summary.csv").set_index("strategy")
    expected = {"M3": 0.9101338432122371, "M4": 0.9235181644359465}
    for strategy, value in expected.items():
        if not np.isclose(float(summary.loc[strategy, "test_accuracy"]), value, atol=1e-12):
            raise RuntimeError(f"Unexpected {strategy} accuracy")
    m1_counts = pd.read_csv(FIG_ROOT / "step04_pretrain" / "M1_confusion_matrix_counts.csv", index_col=0)
    m1_accuracy = float(np.trace(m1_counts.to_numpy()) / m1_counts.to_numpy().sum())
    if not np.isclose(m1_accuracy, 0.9763333333333334, atol=1e-12):
        raise RuntimeError("Unexpected M1 accuracy")
    return {"M1": m1_accuracy, **expected}


def check_radar_metrics() -> dict:
    formal = pd.read_csv(ROOT / "results" / "02_baseline_comparison" / "patent_main_per_class_summary.csv")
    source = pd.read_csv(FIG_ROOT / "step06_baseline_radar" / "baseline_radar_source_data.csv")
    expected_models = {"TCN", "BiLSTM", "Transformer", "PASC-TCN"}
    if set(source["model"]) != expected_models or "ROCKET" in set(source["model"]):
        raise RuntimeError("Radar comparison model set is incorrect")
    if len(source) != 3 * 6 * 4 or set(source["n_training_seeds"].astype(int)) != {5}:
        raise RuntimeError("Radar source-data dimensions or seed count are incorrect")
    model_to_variant = {"TCN": "TCN", "BiLSTM": "BiLSTM", "Transformer": "Transformer", "PASC-TCN": "SpatialPhysicsTCN"}
    metric_columns = {"Precision": ("Precision_mean", "Precision_std"), "Recall": ("Recall_mean", "Recall_std"), "F1": ("F1_mean", "F1_std")}
    maximum_error = 0.0
    for row in source.itertuples(index=False):
        variant = model_to_variant[row.model]
        formal_row = formal.loc[(formal["Variant"] == variant) & (formal["Class"] == row._2)].iloc[0]
        mean_column, std_column = metric_columns[row.metric]
        maximum_error = max(maximum_error, abs(float(row.mean) - float(formal_row[mean_column])), abs(float(row.std) - float(formal_row[std_column])))
    if maximum_error > 1e-12:
        raise RuntimeError(f"Radar source-data mismatch: {maximum_error}")
    report = json.loads((FIG_ROOT / "step06_baseline_radar" / "radar_generation_report.json").read_text(encoding="utf-8"))
    if report["excluded_models"] != ["ROCKET"] or report["scale"] != "linear 0-100% shared across all panels":
        raise RuntimeError("Radar report does not record the required comparison contract")
    return {"maximum_source_error": maximum_error, "models": sorted(expected_models), "n_training_seeds": 5}

def check_private_paths() -> None:
    for relative in ("README.md", "figure_generation_report.json", "step06_baseline_radar/radar_generation_report.json"):
        text = (FIG_ROOT / relative).read_text(encoding="utf-8")
        if re.search(r"[A-Za-z]:\\", text):
            raise RuntimeError(f"Private absolute path found in {relative}")


def refresh_manifest() -> int:
    rows = []
    for path in sorted(FIG_ROOT.rglob("*")):
        if path.is_file() and path.name != MANIFEST.name:
            rows.append({
                "relative_path": path.relative_to(ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    pd.DataFrame(rows).to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    return len(rows)


def main() -> None:
    manifest_entries_before = check_manifest()
    export_counts = check_exports()
    simulation_max_error = check_simulation_sg()
    real_max_error = check_real_sg()
    metrics = check_metrics()
    radar = check_radar_metrics()
    check_private_paths()
    report = {
        "status": "passed",
        "manifest_entries_checked": manifest_entries_before,
        "export_counts": export_counts,
        "svg_text_editable": True,
        "tiff": {"dpi": 600, "compression": "DEFLATE", "count": export_counts["tiff"]},
        "maximum_simulation_sg_reconstruction_error_mm": simulation_max_error,
        "maximum_real_sg_reconstruction_error_mm": real_max_error,
        "formal_test_accuracy": metrics,
        "baseline_radar": radar,
        "absolute_private_paths_found": False,
    }
    report_path = FIG_ROOT / "figure_verification_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["final_manifest_entries"] = refresh_manifest()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    refresh_manifest()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
