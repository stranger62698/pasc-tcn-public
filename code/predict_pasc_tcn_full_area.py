"""Run PASC-TCN M4 inference for every quality-screened InSAR monitoring point.

The implementation follows the patent disclosure:

1. use the 1,036 real training samples as the only spatial reference set;
2. apply the same row-wise normalization and 13 physical features as training;
3. restore the fixed-seed M4 checkpoint;
4. apply the validation-selected dynamic-class probability calibration;
5. emit velocity, coherence, all SG-filtered time-series fields, raw/calibrated
   labels, six-class probabilities, confidence, spatial reliability, and gate value.

The full CSV is read in chunks so the 755,780-point data set does not need to be
held in memory. Reference-node embeddings are computed once, avoiding repeated
TCN encoding of the same eight neighbors for every query point.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import font_manager
from sklearn.neighbors import NearestNeighbors

import run_spatial_physics_tcn_patent_prototype as model_lib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = model_lib.CLASS_NAMES
CLASS_NAMES_ZH = model_lib.CLASS_NAMES_ZH
CLASS_COLORS = [
    "#76D65B",
    "#E69F00",
    "#0072B2",
    "#F0E442",
    "#D73027",
    "#4D4D4D",
]


def setup_style():
    preferred = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in preferred if name in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def project_lonlat(longitude, latitude, latitude0):
    x = np.asarray(longitude, dtype=np.float64) * 111320.0 * math.cos(
        math.radians(latitude0)
    )
    y = np.asarray(latitude, dtype=np.float64) * 110540.0
    return np.column_stack([x, y]).astype(np.float32)


def prepare_chunk(frame, time_columns, physics_center, physics_scale, latitude0):
    raw = frame[time_columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    row_means = np.nanmean(raw, axis=1, keepdims=True)
    row_means = np.where(np.isfinite(row_means), row_means, 0.0)
    raw = np.where(np.isfinite(raw), raw, row_means)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    normalized = model_lib.rowwise_zscore(raw)
    velocity = (
        pd.to_numeric(frame["Vel"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        if "Vel" in frame.columns
        else np.zeros(len(frame), dtype=np.float32)
    )
    coherence = (
        pd.to_numeric(frame["coherence"], errors="coerce")
        .fillna(0.5)
        .to_numpy(np.float32)
        if "coherence" in frame.columns
        else np.full(len(frame), 0.5, dtype=np.float32)
    )
    coherence = np.clip(coherence, 0.0, 1.0)
    physics_raw = model_lib.extract_physical_features(
        raw,
        time_columns,
        velocity,
        coherence,
    )
    physics = np.clip(
        (physics_raw - physics_center) / physics_scale,
        -8.0,
        8.0,
    ).astype(np.float32)
    coordinates = project_lonlat(frame["xpos"], frame["ypos"], latitude0)
    return normalized, physics, coordinates, coherence


def query_reference_neighbors(
    query_coordinates,
    query_series,
    query_coherence,
    nearest,
    reference_series,
    reference_coherence,
    neighbors,
    radius_m,
    distance_scale_m,
):
    distances_all, indices_all = nearest.kneighbors(query_coordinates)
    has_exact_match = distances_all[:, 0] < 1e-3
    indices = indices_all[:, :neighbors].copy()
    distances = distances_all[:, :neighbors].copy()
    if np.any(has_exact_match):
        indices[has_exact_match] = indices_all[has_exact_match, 1 : neighbors + 1]
        distances[has_exact_match] = distances_all[has_exact_match, 1 : neighbors + 1]

    neighbor_series = reference_series[indices]
    correlation = np.mean(neighbor_series * query_series[:, None, :], axis=2)
    temporal_similarity = np.clip((correlation + 1.0) / 2.0, 0.0, 1.0) ** 2
    spatial_weight = np.exp(-0.5 * (distances / distance_scale_m) ** 2)
    coherence_weight = np.sqrt(
        np.clip(query_coherence[:, None] * reference_coherence[indices], 0.0, 1.0)
    )
    raw_weight = (
        spatial_weight
        * (0.15 + 0.85 * temporal_similarity)
        * coherence_weight
    ).astype(np.float32)
    raw_weight[distances > radius_m] = 0.0
    raw_sum = raw_weight.sum(axis=1, keepdims=True)
    weights = np.divide(
        raw_weight,
        raw_sum,
        out=np.zeros_like(raw_weight),
        where=raw_sum > 0,
    )
    reliability = (
        1.0 - np.exp(-raw_sum[:, 0] / max(neighbors * 0.35, 1e-6))
    ).astype(np.float32)
    return indices.astype(np.int64), weights.astype(np.float32), reliability


def encode_reference_nodes(model, series, physics, device, batch_size):
    node_parts = []
    physics_parts = []
    with torch.inference_mode():
        for start in range(0, len(series), batch_size):
            stop = min(start + batch_size, len(series))
            series_tensor = torch.from_numpy(series[start:stop]).unsqueeze(1).to(device)
            physics_tensor = torch.from_numpy(physics[start:stop]).to(device)
            node, physics_feature = model.encode_node(series_tensor, physics_tensor)
            node_parts.append(node)
            physics_parts.append(physics_feature)
    return torch.cat(node_parts, dim=0), torch.cat(physics_parts, dim=0)


def infer_chunk(
    model,
    series,
    physics,
    neighbor_indices,
    neighbor_weights,
    reliability,
    reference_nodes,
    device,
    batch_size,
):
    probabilities = []
    gate_means = []
    with torch.inference_mode():
        for start in range(0, len(series), batch_size):
            stop = min(start + batch_size, len(series))
            series_tensor = torch.from_numpy(series[start:stop]).unsqueeze(1).to(device)
            physics_tensor = torch.from_numpy(physics[start:stop]).to(device)
            index_tensor = torch.from_numpy(neighbor_indices[start:stop]).to(device)
            weight_tensor = torch.from_numpy(neighbor_weights[start:stop]).to(device)
            reliability_tensor = torch.from_numpy(reliability[start:stop]).to(device)

            node, physics_feature = model.encode_node(series_tensor, physics_tensor)
            neighbor_node = reference_nodes[index_tensor]
            context = torch.sum(weight_tensor.unsqueeze(-1) * neighbor_node, dim=1)
            disagreement = torch.abs(context - node)
            gate_input = torch.cat(
                [node, context, disagreement, reliability_tensor.unsqueeze(1)],
                dim=1,
            )
            gate = model.spatial_gate(gate_input) * reliability_tensor[:, None]
            fused = model.spatial_norm(node + gate * (context - node))
            logits, _ = model.classify_node(fused, physics_feature)
            probabilities.append(F.softmax(logits, dim=1).cpu().numpy())
            gate_means.append(gate.mean(dim=1).cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(gate_means)


def save_class_chart(counts, output_dir):
    setup_style()
    counts = counts.reindex(range(len(CLASS_NAMES)), fill_value=0)
    percentages = counts / max(int(counts.sum()), 1) * 100.0
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    bars = ax.bar(
        CLASS_NAMES_ZH,
        percentages.to_numpy(),
        color=CLASS_COLORS,
        edgecolor="#333333",
        linewidth=0.6,
    )
    ax.set_title("PASC-TCN全量识别类别比例")
    ax.set_xlabel("形变模式")
    ax.set_ylabel("监测点比例（%）")
    ax.set_ylim(0, max(5.0, float(percentages.max()) * 1.18))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value, count in zip(bars, percentages, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ax.get_ylim()[1] * 0.015,
            f"{value:.2f}%\n({int(count):,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"PASC_TCN_full_area_class_proportions.{suffix}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    plt.close(fig)


def write_qgis_vrt(output_dir, csv_path):
    """Create a lightweight QGIS entry point with EPSG:4326 point geometry."""
    vrt_path = output_dir / "PASC_TCN_full_area_with_SG_QGIS.vrt"
    layer_name = csv_path.stem
    vrt = f"""<OGRVRTDataSource>
  <OGRVRTLayer name="{layer_name}">
    <SrcDataSource relativeToVRT="1">{csv_path.name}</SrcDataSource>
    <GeometryType>wkbPoint</GeometryType>
    <LayerSRS>EPSG:4326</LayerSRS>
    <GeometryField encoding="PointFromColumns" x="xpos" y="ypos"/>
  </OGRVRTLayer>
</OGRVRTDataSource>
"""
    vrt_path.write_text(vrt, encoding="utf-8")
    return vrt_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full-csv",
        default=str(
            PROJECT_ROOT
            / "data"
            / "SG_Filtered_subsidence_candidates_full_755780.csv"
        ),
    )
    parser.add_argument(
        "--real-csv",
        default=str(
            PROJECT_ROOT
            / "data"
            / "real6_near300_per_class_sg_verified_deduplicated.csv"
        ),
    )
    parser.add_argument(
        "--split-csv",
        default=str(
            PROJECT_ROOT
            / "results"
            / "04_m1_m4"
            / "M2_M3_M4_fixed_real_split.csv"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            PROJECT_ROOT
            / "results"
            / "04_m1_m4"
            / "fraction_1.00_M4.pth"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "08_full_area_prediction"),
    )
    parser.add_argument("--chunk-size", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--radius-m", type=float, default=500.0)
    parser.add_argument("--distance-scale-m", type=float, default=180.0)
    parser.add_argument("--low-confidence", type=float, default=0.60)
    parser.add_argument(
        "--dynamic-probability-boost",
        type=float,
        default=1.35,
        help=(
            "Validation-selected multiplier for Piecewise, Decelerating, and "
            "Accelerating probabilities. Use 1.0 for uncalibrated inference."
        ),
    )
    parser.add_argument("--expected-rows", type=int, default=755780)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_csv = output_dir / "PASC_TCN_full_area_predictions_755780.csv"
    if prediction_csv.exists():
        prediction_csv.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_data = model_lib.load_real_data(Path(args.real_csv))
    split = pd.read_csv(args.split_csv)
    split.columns = split.columns.str.strip()
    split_column = "Split" if "Split" in split.columns else "split"
    train_indices = pd.to_numeric(
        split.loc[split[split_column].str.lower() == "train", "Row_Index"],
        errors="raise",
    ).to_numpy(np.int64)
    if len(train_indices) != 1036:
        raise ValueError(f"训练参考点应为1036条，实际为{len(train_indices)}条")

    physics, physics_center, physics_scale = model_lib.robust_scale_physics(
        real_data.physics,
        train_indices,
    )
    reference_series = real_data.normalized_series[train_indices]
    reference_physics = physics[train_indices]
    reference_coordinates = real_data.coordinates_m[train_indices]
    reference_coherence = real_data.coherence[train_indices]
    latitude0 = float(np.nanmean(real_data.frame["ypos"]))

    nearest = NearestNeighbors(
        n_neighbors=min(args.neighbors + 1, len(train_indices)),
        algorithm="kd_tree",
        n_jobs=-1,
    ).fit(reference_coordinates)

    model = model_lib.PhysicsTCN(
        physics.shape[1],
        classes=len(CLASS_NAMES),
        use_spatial=True,
    ).to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    reference_nodes, _ = encode_reference_nodes(
        model,
        reference_series,
        reference_physics,
        device,
        args.batch_size,
    )

    full_header = pd.read_csv(args.full_csv, nrows=0)
    full_header.columns = full_header.columns.str.strip()
    missing_time = [column for column in real_data.time_columns if column not in full_header]
    if missing_time:
        raise ValueError(f"全量数据缺少{len(missing_time)}个训练时间列: {missing_time[:5]}")
    required = ["xpos", "ypos"]
    missing_required = [column for column in required if column not in full_header]
    if missing_required:
        raise ValueError(f"全量数据缺少必要字段: {missing_required}")

    class_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    raw_class_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    calibration_changed_count = 0
    confidence_sum = 0.0
    confidence_sq_sum = 0.0
    low_confidence_count = 0
    reliability_sum = 0.0
    gate_sum = 0.0
    processed = 0
    started = time.perf_counter()

    metadata_columns = [
        column
        for column in ["fid", "xpos", "ypos", "Vel", "coherence"]
        if column in full_header
    ]
    output_source_columns = metadata_columns + [
        column for column in real_data.time_columns if column not in metadata_columns
    ]
    reader = pd.read_csv(args.full_csv, chunksize=args.chunk_size)
    for chunk_id, frame in enumerate(reader, start=1):
        frame.columns = frame.columns.str.strip()
        series, chunk_physics, coordinates, coherence = prepare_chunk(
            frame,
            real_data.time_columns,
            physics_center,
            physics_scale,
            latitude0,
        )
        neighbor_indices, neighbor_weights, reliability = query_reference_neighbors(
            coordinates,
            series,
            coherence,
            nearest,
            reference_series,
            reference_coherence,
            args.neighbors,
            args.radius_m,
            args.distance_scale_m,
        )
        probabilities, gate_mean = infer_chunk(
            model,
            series,
            chunk_physics,
            neighbor_indices,
            neighbor_weights,
            reliability,
            reference_nodes,
            device,
            args.batch_size,
        )
        raw_predictions = probabilities.argmax(axis=1)
        raw_confidence = probabilities.max(axis=1)
        calibrated_probabilities = probabilities.copy()
        calibrated_probabilities[:, 2:5] *= args.dynamic_probability_boost
        calibrated_probabilities /= calibrated_probabilities.sum(axis=1, keepdims=True)
        predictions = calibrated_probabilities.argmax(axis=1)
        confidence = calibrated_probabilities.max(axis=1)

        result = frame[output_source_columns].copy()
        result["Raw_Predicted_Label_ID"] = raw_predictions
        result["Raw_Predicted_Label"] = [
            CLASS_NAMES_ZH[index] for index in raw_predictions
        ]
        result["Raw_Confidence"] = np.round(raw_confidence, 6)
        result["Predicted_Label_ID"] = predictions
        result["Predicted_Label"] = [CLASS_NAMES_ZH[index] for index in predictions]
        result["Confidence"] = np.round(confidence, 6)
        result["Calibration_Changed"] = (predictions != raw_predictions).astype(np.int8)
        result["Low_Confidence"] = (confidence < args.low_confidence).astype(np.int8)
        result["Spatial_Reliability"] = np.round(reliability, 6)
        result["Spatial_Gate_Mean"] = np.round(gate_mean, 6)
        for class_id, class_name in enumerate(CLASS_NAMES):
            result[f"Probability_{class_name}"] = np.round(
                calibrated_probabilities[:, class_id],
                6,
            )
        result.to_csv(
            prediction_csv,
            mode="a",
            header=chunk_id == 1,
            index=False,
            encoding="utf-8-sig" if chunk_id == 1 else "utf-8",
        )

        raw_class_counts += np.bincount(raw_predictions, minlength=len(CLASS_NAMES))
        class_counts += np.bincount(predictions, minlength=len(CLASS_NAMES))
        calibration_changed_count += int(np.sum(predictions != raw_predictions))
        confidence_sum += float(confidence.sum())
        confidence_sq_sum += float(np.square(confidence).sum())
        low_confidence_count += int((confidence < args.low_confidence).sum())
        reliability_sum += float(reliability.sum())
        gate_sum += float(gate_mean.sum())
        processed += len(frame)
        elapsed = time.perf_counter() - started
        print(
            f"chunk={chunk_id:03d}, processed={processed:,}, "
            f"elapsed={elapsed / 60:.2f} min"
        )

    if processed != args.expected_rows:
        raise ValueError(
            f"全量结果行数不一致：预期{args.expected_rows}，实际{processed}"
        )

    counts = pd.Series(class_counts, index=np.arange(len(CLASS_NAMES)))
    summary = pd.DataFrame(
        {
            "Class_ID": np.arange(len(CLASS_NAMES)),
            "Class": CLASS_NAMES,
            "Class_CN": CLASS_NAMES_ZH,
            "Raw_Count": raw_class_counts,
            "Raw_Percentage": raw_class_counts / processed * 100.0,
            "Count": class_counts,
            "Percentage": class_counts / processed * 100.0,
        }
    )
    summary.to_csv(
        output_dir / "PASC_TCN_full_area_class_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_class_chart(counts, output_dir)
    qgis_vrt = write_qgis_vrt(output_dir, prediction_csv)

    mean_confidence = confidence_sum / processed
    confidence_variance = max(confidence_sq_sum / processed - mean_confidence**2, 0.0)
    report = {
        "model": "PASC-TCN",
        "training_strategy": "M4 simulated pretraining + real fine-tuning",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "full_input": str(Path(args.full_csv).resolve()),
        "full_rows": processed,
        "time_steps": len(real_data.time_columns),
        "training_reference_rows": int(len(train_indices)),
        "split_seed": model_lib.FIXED_SPLIT_SEED,
        "neighbor_reference_policy": "Only the 1,036 real training samples are used",
        "neighbors": args.neighbors,
        "radius_m": args.radius_m,
        "distance_scale_m": args.distance_scale_m,
        "dynamic_probability_boost": args.dynamic_probability_boost,
        "dynamic_probability_boost_classes": [
            "Piecewise",
            "Decelerating",
            "Accelerating",
        ],
        "calibration_selected_on": "fixed validation split",
        "calibration_changed_rows": calibration_changed_count,
        "calibration_changed_percentage": calibration_changed_count / processed * 100.0,
        "low_confidence_threshold": args.low_confidence,
        "low_confidence_rows": low_confidence_count,
        "low_confidence_percentage": low_confidence_count / processed * 100.0,
        "mean_confidence": mean_confidence,
        "std_confidence": math.sqrt(confidence_variance),
        "mean_spatial_reliability": reliability_sum / processed,
        "mean_spatial_gate": gate_sum / processed,
        "device": str(device),
        "elapsed_seconds": time.perf_counter() - started,
        "output_csv": str(prediction_csv.resolve()),
        "qgis_vrt": str(qgis_vrt.resolve()),
        "sg_time_series_columns": len(real_data.time_columns),
        "physics_scaler_center": physics_center.tolist(),
        "physics_scaler_iqr": physics_scale.tolist(),
        "class_counts": {
            class_name: int(count)
            for class_name, count in zip(CLASS_NAMES, class_counts)
        },
        "raw_class_counts": {
            class_name: int(count)
            for class_name, count in zip(CLASS_NAMES, raw_class_counts)
        },
    }
    (output_dir / "PASC_TCN_full_area_inference_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
