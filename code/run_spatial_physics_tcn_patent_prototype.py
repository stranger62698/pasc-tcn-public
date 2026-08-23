import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import font_manager
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["Stable", "Linear", "Piecewise", "Decelerating", "Accelerating", "Undefined"]
CLASS_NAMES_ZH = ["稳定型", "线性型", "分段型", "减速型", "加速型", "未定义型"]
FIXED_SPLIT_SEED = 521
DEFAULT_SEEDS = [768, 1660, 1907, 1621, 1925]
PATENT_MAIN_VARIANTS = ["BiLSTM", "TCN", "Transformer", "SpatialPhysicsTCN"]
VARIANT_LABELS = {
    "BiLSTM": "BiLSTM",
    "TCN": "TCN",
    "Transformer": "Transformer",
    "PhysicsTCN": "物理特征TCN",
    "SpatialPhysicsTCN": "PASC-TCN",
}
COLORS = {
    "BiLSTM": "#E69F00",
    "TCN": "#0072B2",
    "Transformer": "#CC79A7",
    "PhysicsTCN": "#999999",
    "SpatialPhysicsTCN": "#009E73",
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_style():
    preferred = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in preferred if name in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def find_time_columns(frame):
    columns = [column for column in frame.columns if str(column).startswith("D")]
    return sorted(columns, key=lambda column: pd.to_datetime(str(column)[1:], format="%Y%m%d"))


def rowwise_zscore(values):
    values = values.astype(np.float32, copy=True)
    values[~np.isfinite(values)] = np.nan
    means = np.nanmean(values, axis=1, keepdims=True)
    means = np.where(np.isfinite(means), means, 0.0)
    values = np.where(np.isfinite(values), values, means)
    stds = np.std(values, axis=1, keepdims=True)
    return ((values - means) / (stds + 1e-5)).astype(np.float32)


def lonlat_to_meters(longitude, latitude):
    latitude0 = float(np.nanmean(latitude))
    x = np.asarray(longitude, dtype=np.float64) * 111320.0 * math.cos(math.radians(latitude0))
    y = np.asarray(latitude, dtype=np.float64) * 110540.0
    return np.column_stack([x, y]).astype(np.float32)


def linear_slope(time_years, values):
    centered_time = time_years - np.mean(time_years)
    denominator = np.sum(centered_time**2) + 1e-8
    return np.sum((values - np.mean(values, axis=1, keepdims=True)) * centered_time, axis=1) / denominator


def extract_physical_features(raw_series, time_columns, velocity, coherence):
    dates = pd.to_datetime([column[1:] for column in time_columns], format="%Y%m%d")
    days = (dates - dates[0]).days.to_numpy(dtype=np.float32)
    years = days / 365.25
    duration = max(float(years[-1] - years[0]), 1e-6)
    n = raw_series.shape[1]
    third = max(n // 3, 5)

    total = raw_series[:, -1] - raw_series[:, 0]
    slope = linear_slope(years, raw_series)
    early_slope = linear_slope(years[:third], raw_series[:, :third])
    late_slope = linear_slope(years[-third:], raw_series[:, -third:])
    acceleration = (late_slope - early_slope) / duration

    dt = np.diff(years)
    rate = np.diff(raw_series, axis=1) / np.maximum(dt[None, :], 1e-5)
    rate_jump = np.max(np.abs(np.diff(rate, axis=1)), axis=1)
    curvature_rms = np.sqrt(np.mean(np.diff(rate, axis=1) ** 2, axis=1))

    fitted = raw_series[:, :1] + slope[:, None] * years[None, :]
    linear_residual = np.std(raw_series - fitted, axis=1)
    amplitude = np.max(raw_series, axis=1) - np.min(raw_series, axis=1)
    monotonic_subsidence = np.mean(np.diff(raw_series, axis=1) <= 0, axis=1)
    late_early_ratio = np.abs(late_slope) / (np.abs(early_slope) + 0.5)

    features = np.column_stack(
        [
            total,
            slope,
            early_slope,
            late_slope,
            acceleration,
            rate_jump,
            curvature_rms,
            linear_residual,
            amplitude,
            monotonic_subsidence,
            late_early_ratio,
            velocity,
            coherence,
        ]
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def robust_scale_physics(features, train_indices):
    center = np.median(features[train_indices], axis=0)
    q25 = np.percentile(features[train_indices], 25, axis=0)
    q75 = np.percentile(features[train_indices], 75, axis=0)
    scale = np.maximum(q75 - q25, 1e-5)
    scaled = np.clip((features - center) / scale, -8.0, 8.0).astype(np.float32)
    return scaled, center.astype(np.float32), scale.astype(np.float32)


@dataclass
class PreparedData:
    frame: pd.DataFrame
    raw_series: np.ndarray
    normalized_series: np.ndarray
    physics: np.ndarray
    coordinates_m: np.ndarray
    coherence: np.ndarray
    labels: np.ndarray
    time_columns: list


def load_real_data(path):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    time_columns = find_time_columns(frame)
    required = ["xpos", "ypos", "Label"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"缺少必要字段: {missing}")

    raw_series = frame[time_columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    row_means = np.nanmean(raw_series, axis=1, keepdims=True)
    raw_series = np.where(np.isfinite(raw_series), raw_series, row_means)
    raw_series = np.nan_to_num(raw_series, nan=0.0).astype(np.float32)
    labels = pd.to_numeric(frame["Label"], errors="raise").to_numpy(np.int64)
    coordinates_m = lonlat_to_meters(frame["xpos"], frame["ypos"])
    coherence = (
        pd.to_numeric(frame["coherence"], errors="coerce").fillna(0.5).to_numpy(np.float32)
        if "coherence" in frame.columns
        else np.full(len(frame), 0.5, dtype=np.float32)
    )
    velocity = (
        pd.to_numeric(frame["Vel"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        if "Vel" in frame.columns
        else np.zeros(len(frame), dtype=np.float32)
    )
    physics = extract_physical_features(raw_series, time_columns, velocity, coherence)
    return PreparedData(
        frame=frame,
        raw_series=raw_series,
        normalized_series=rowwise_zscore(raw_series),
        physics=physics,
        coordinates_m=coordinates_m,
        coherence=np.clip(coherence, 0.0, 1.0),
        labels=labels,
        time_columns=time_columns,
    )


def split_random(labels):
    indices = np.arange(len(labels))
    development, test = train_test_split(
        indices,
        test_size=0.30,
        random_state=FIXED_SPLIT_SEED,
        stratify=labels,
    )
    train, validation = train_test_split(
        development,
        test_size=0.15,
        random_state=FIXED_SPLIT_SEED + 10000,
        stratify=labels[development],
    )
    return train, validation, test


def best_group_split(indices, labels, groups, test_size, seed, attempts=256):
    splitter = GroupShuffleSplit(
        n_splits=attempts,
        test_size=test_size,
        random_state=seed,
    )
    target_distribution = np.bincount(labels[indices], minlength=len(CLASS_NAMES))
    target_distribution = target_distribution / target_distribution.sum()
    best = None
    best_score = np.inf
    for left_local, right_local in splitter.split(indices, labels[indices], groups[indices]):
        left = indices[left_local]
        right = indices[right_local]
        counts = np.bincount(labels[right], minlength=len(CLASS_NAMES))
        if np.any(counts == 0):
            continue
        distribution = counts / counts.sum()
        size_error = abs(len(right) / len(indices) - test_size)
        class_error = np.mean(np.abs(distribution - target_distribution))
        score = size_error + 3.0 * class_error
        if score < best_score:
            best = (left, right)
            best_score = score
    if best is None:
        raise RuntimeError("空间分块无法得到包含全部类别的划分，请减小block-size或增加样本。")
    return best


def split_spatial_blocks(data, block_size_m):
    xy = data.coordinates_m
    gx = np.floor((xy[:, 0] - xy[:, 0].min()) / block_size_m).astype(np.int64)
    gy = np.floor((xy[:, 1] - xy[:, 1].min()) / block_size_m).astype(np.int64)
    groups = gx.astype(str) + "_" + gy.astype(str)
    indices = np.arange(len(data.labels))
    development, test = best_group_split(
        indices,
        data.labels,
        groups,
        test_size=0.30,
        seed=FIXED_SPLIT_SEED,
    )
    train, validation = best_group_split(
        development,
        data.labels,
        groups,
        test_size=0.15,
        seed=FIXED_SPLIT_SEED + 10000,
    )
    return train, validation, test, groups


def spatial_diagnostics(data, neighbors=5):
    count = min(neighbors + 1, len(data.labels))
    model = NearestNeighbors(n_neighbors=count).fit(data.coordinates_m)
    distances, neighbor_local = model.kneighbors(data.coordinates_m)
    neighbor_local = neighbor_local[:, 1:]
    distances = distances[:, 1:]
    agreement = data.labels[neighbor_local] == data.labels[:, None]
    class_prior = np.bincount(data.labels, minlength=len(CLASS_NAMES)).astype(float)
    class_prior = class_prior / class_prior.sum()
    rows = [
        {"Indicator": "Samples", "Value": len(data.labels)},
        {
            "Indicator": "Duplicate_coordinate_rows",
            "Value": int(data.frame.duplicated(["xpos", "ypos"], keep=False).sum()),
        },
        {"Indicator": "Median_1NN_distance_m", "Value": float(np.median(distances[:, 0]))},
        {"Indicator": "P90_1NN_distance_m", "Value": float(np.percentile(distances[:, 0], 90))},
        {"Indicator": "1NN_same_label_rate", "Value": float(agreement[:, 0].mean())},
        {"Indicator": f"{neighbors}NN_same_label_rate", "Value": float(agreement.mean())},
        {"Indicator": "Random_prior_agreement", "Value": float(np.sum(class_prior**2))},
    ]
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = data.labels == class_id
        rows.append(
            {
                "Indicator": f"{neighbors}NN_same_label_rate_{class_name}",
                "Value": float(agreement[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def build_neighbor_graph(data, query_indices, reference_indices, k, radius_m, distance_scale_m):
    query_indices = np.asarray(query_indices, dtype=np.int64)
    reference_indices = np.asarray(reference_indices, dtype=np.int64)
    reference_xy = data.coordinates_m[reference_indices]
    count = min(k + 1, len(reference_indices))
    nearest = NearestNeighbors(n_neighbors=count).fit(reference_xy)
    distances, local_neighbors = nearest.kneighbors(data.coordinates_m[query_indices])

    neighbor_indices = np.zeros((len(query_indices), k), dtype=np.int64)
    normalized_weights = np.zeros((len(query_indices), k), dtype=np.float32)
    reliability = np.zeros(len(query_indices), dtype=np.float32)

    for row, query_index in enumerate(query_indices):
        candidates = reference_indices[local_neighbors[row]]
        candidate_distances = distances[row]
        keep = candidates != query_index
        candidates = candidates[keep][:k]
        candidate_distances = candidate_distances[keep][:k]
        if len(candidates) == 0:
            candidates = reference_indices[:1]
            candidate_distances = np.array([radius_m + 1.0])

        fill_count = min(len(candidates), k)
        neighbor_indices[row, :fill_count] = candidates[:fill_count]
        if fill_count < k:
            neighbor_indices[row, fill_count:] = candidates[0]

        center_series = data.normalized_series[query_index]
        neighbor_series = data.normalized_series[candidates[:fill_count]]
        temporal_correlation = np.mean(neighbor_series * center_series[None, :], axis=1)
        temporal_similarity = np.clip((temporal_correlation + 1.0) / 2.0, 0.0, 1.0) ** 2
        spatial_weight = np.exp(-0.5 * (candidate_distances[:fill_count] / distance_scale_m) ** 2)
        coherence_weight = np.sqrt(
            data.coherence[query_index] * data.coherence[candidates[:fill_count]]
        )
        raw_weight = spatial_weight * (0.15 + 0.85 * temporal_similarity) * coherence_weight
        raw_weight[candidate_distances[:fill_count] > radius_m] = 0.0
        raw_sum = float(raw_weight.sum())
        reliability[row] = float(1.0 - np.exp(-raw_sum / max(k * 0.35, 1e-6)))
        if raw_sum > 0:
            normalized_weights[row, :fill_count] = raw_weight / raw_sum

    return neighbor_indices, normalized_weights, reliability


class PointDataset(Dataset):
    def __init__(self, data, indices, physics):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.series = torch.from_numpy(data.normalized_series)
        self.physics = torch.from_numpy(physics)
        self.labels = torch.from_numpy(data.labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        return (
            self.series[index].unsqueeze(0),
            self.physics[index],
            self.labels[index],
            torch.tensor(index, dtype=torch.long),
        )


class SpatialPointDataset(PointDataset):
    def __init__(
        self,
        data,
        indices,
        physics,
        reference_indices,
        k,
        radius_m,
        distance_scale_m,
    ):
        super().__init__(data, indices, physics)
        neighbor_indices, weights, reliability = build_neighbor_graph(
            data,
            self.indices,
            reference_indices,
            k,
            radius_m,
            distance_scale_m,
        )
        self.neighbor_indices = torch.from_numpy(neighbor_indices)
        self.weights = torch.from_numpy(weights)
        self.reliability = torch.from_numpy(reliability)

    def __getitem__(self, item):
        center_series, center_physics, label, index = super().__getitem__(item)
        neighbors = self.neighbor_indices[item]
        return (
            center_series,
            center_physics,
            self.series[neighbors].unsqueeze(1),
            self.physics[neighbors],
            self.weights[item],
            self.reliability[item],
            label,
            index,
        )


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x if self.chomp_size == 0 else x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            output_channels,
            output_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.net = nn.Sequential(
            self.conv1,
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            self.conv2,
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(input_channels, output_channels, 1)
            if input_channels != output_channels
            else nn.Identity()
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.net(x) + self.downsample(x))


class TCNEncoder(nn.Module):
    def __init__(self, channels=(32, 64, 64, 128, 128), kernel_size=5, dropout=0.05):
        super().__init__()
        layers = []
        for index, output_channels in enumerate(channels):
            input_channels = 1 if index == 0 else channels[index - 1]
            layers.append(
                TemporalBlock(
                    input_channels,
                    output_channels,
                    kernel_size,
                    2**index,
                    dropout,
                )
            )
        self.network = nn.Sequential(*layers)
        self.output_size = channels[-1]

    def forward(self, x):
        return self.network(x).mean(dim=2)


class BaselineTCN(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        self.encoder = TCNEncoder()
        self.classifier = nn.Linear(self.encoder.output_size, classes)

    def forward(self, series, physics=None):
        return {"logits": self.classifier(self.encoder(series))}


class BaselineBiLSTM(nn.Module):
    """BiLSTM baseline used in the original sequence-model comparison."""

    def __init__(
        self,
        classes=6,
        hidden_size=64,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_size * 2, classes)

    def forward(self, series, physics=None):
        sequence = series.permute(0, 2, 1)
        encoded, _ = self.encoder(sequence)
        return {"logits": self.classifier(encoded.mean(dim=1))}


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=64, dropout=0.1, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        encoding = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.encoding[:, : x.size(1), :])


class BaselineTransformer(nn.Module):
    """Transformer baseline used in the original four-model comparison."""

    def __init__(
        self,
        classes=6,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()
        self.input_projection = nn.Linear(1, d_model)
        self.position = PositionalEncoding(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, classes)

    def forward(self, series, physics=None):
        sequence = series.permute(0, 2, 1)
        sequence = self.position(self.input_projection(sequence))
        feature = self.encoder(sequence).mean(dim=1)
        return {"logits": self.classifier(feature)}


class PhysicsTCN(nn.Module):
    def __init__(self, physics_size, classes=6, use_spatial=False):
        super().__init__()
        self.use_spatial = use_spatial
        self.encoder = TCNEncoder()
        self.physics_encoder = nn.Sequential(
            nn.Linear(physics_size, 32),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(32, 32),
            nn.GELU(),
        )
        self.node_projector = nn.Sequential(
            nn.Linear(self.encoder.output_size + 32, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.physics_classifier = nn.Linear(32, classes)
        self.classifier = nn.Linear(128, classes)
        self.physics_scale = nn.Parameter(torch.tensor(-1.0))
        if use_spatial:
            self.spatial_gate = nn.Sequential(
                nn.Linear(128 * 3 + 1, 128),
                nn.GELU(),
                nn.Linear(128, 128),
                nn.Sigmoid(),
            )
            self.spatial_norm = nn.LayerNorm(128)

    def encode_node(self, series, physics):
        temporal_feature = self.encoder(series)
        physics_feature = self.physics_encoder(physics)
        node = self.node_projector(torch.cat([temporal_feature, physics_feature], dim=1))
        return node, physics_feature

    def classify_node(self, node, physics_feature):
        scale = torch.sigmoid(self.physics_scale)
        physics_logits = self.physics_classifier(physics_feature)
        logits = self.classifier(node) + scale * physics_logits
        return logits, physics_logits

    def forward(
        self,
        series,
        physics,
        neighbor_series=None,
        neighbor_physics=None,
        neighbor_weights=None,
        reliability=None,
    ):
        node, physics_feature = self.encode_node(series, physics)
        if not self.use_spatial:
            logits, physics_logits = self.classify_node(node, physics_feature)
            return {"logits": logits, "physics_logits": physics_logits}

        batch, neighbors, _, length = neighbor_series.shape
        flat_series = neighbor_series.reshape(batch * neighbors, 1, length)
        flat_physics = neighbor_physics.reshape(batch * neighbors, -1)
        neighbor_node, neighbor_physics_feature = self.encode_node(flat_series, flat_physics)
        neighbor_node = neighbor_node.reshape(batch, neighbors, -1)
        neighbor_physics_feature = neighbor_physics_feature.reshape(batch, neighbors, -1)
        context = torch.sum(neighbor_weights.unsqueeze(-1) * neighbor_node, dim=1)
        disagreement = torch.abs(context - node)
        gate_input = torch.cat(
            [node, context, disagreement, reliability.unsqueeze(1)],
            dim=1,
        )
        gate = self.spatial_gate(gate_input) * reliability[:, None]
        fused = self.spatial_norm(node + gate * (context - node))
        logits, physics_logits = self.classify_node(fused, physics_feature)

        flat_neighbor_logits, _ = self.classify_node(
            neighbor_node.reshape(batch * neighbors, -1),
            neighbor_physics_feature.reshape(batch * neighbors, -1),
        )
        neighbor_logits = flat_neighbor_logits.reshape(batch, neighbors, -1)
        return {
            "logits": logits,
            "physics_logits": physics_logits,
            "neighbor_logits": neighbor_logits,
            "spatial_gate_mean": gate.mean(dim=1),
        }


def spatial_consistency_loss(center_logits, neighbor_logits, weights):
    center_probability = F.softmax(center_logits, dim=1).unsqueeze(1)
    neighbor_probability = F.softmax(neighbor_logits, dim=2)
    mixture = 0.5 * (center_probability + neighbor_probability)
    center_kl = torch.sum(
        center_probability
        * (torch.log(center_probability + 1e-8) - torch.log(mixture + 1e-8)),
        dim=2,
    )
    neighbor_kl = torch.sum(
        neighbor_probability
        * (torch.log(neighbor_probability + 1e-8) - torch.log(mixture + 1e-8)),
        dim=2,
    )
    js = 0.5 * (center_kl + neighbor_kl)
    return torch.sum(weights * js) / (torch.sum(weights) + 1e-8)


def make_model(variant, physics_size):
    if variant == "BiLSTM":
        return BaselineBiLSTM()
    if variant == "TCN":
        return BaselineTCN()
    if variant == "Transformer":
        return BaselineTransformer()
    if variant == "PhysicsTCN":
        return PhysicsTCN(physics_size, use_spatial=False)
    if variant == "SpatialPhysicsTCN":
        return PhysicsTCN(physics_size, use_spatial=True)
    raise ValueError(f"未知模型: {variant}")


def make_loader(dataset, batch_size, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def forward_batch(model, variant, batch, device):
    if variant == "SpatialPhysicsTCN":
        series, physics, neighbor_series, neighbor_physics, weights, reliability, labels, indices = batch
        outputs = model(
            series.to(device),
            physics.to(device),
            neighbor_series.to(device),
            neighbor_physics.to(device),
            weights.to(device),
            reliability.to(device),
        )
        return outputs, labels.to(device), indices, weights.to(device)
    series, physics, labels, indices = batch
    outputs = model(series.to(device), physics.to(device))
    return outputs, labels.to(device), indices, None


def calculate_loss(outputs, labels, variant, lambda_physics, lambda_spatial, weights):
    loss = F.cross_entropy(outputs["logits"], labels)
    if variant in {"PhysicsTCN", "SpatialPhysicsTCN"}:
        loss = loss + lambda_physics * F.cross_entropy(outputs["physics_logits"], labels)
    if variant == "SpatialPhysicsTCN":
        loss = loss + lambda_spatial * spatial_consistency_loss(
            outputs["logits"],
            outputs["neighbor_logits"],
            weights,
        )
    return loss


def evaluate(model, variant, loader, device):
    model.eval()
    labels_all = []
    predictions_all = []
    probabilities_all = []
    indices_all = []
    losses = []
    gates = []
    with torch.no_grad():
        for batch in loader:
            outputs, labels, indices, weights = forward_batch(model, variant, batch, device)
            loss = F.cross_entropy(outputs["logits"], labels)
            probabilities = F.softmax(outputs["logits"], dim=1)
            losses.append(float(loss.item()) * len(labels))
            labels_all.extend(labels.cpu().numpy())
            predictions_all.extend(probabilities.argmax(dim=1).cpu().numpy())
            probabilities_all.extend(probabilities.cpu().numpy())
            indices_all.extend(indices.numpy())
            if "spatial_gate_mean" in outputs:
                gates.extend(outputs["spatial_gate_mean"].cpu().numpy())
    labels_all = np.asarray(labels_all)
    predictions_all = np.asarray(predictions_all)
    probabilities_all = np.asarray(probabilities_all)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels_all,
        predictions_all,
        labels=np.arange(len(CLASS_NAMES)),
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )
    overall = {
        "Loss": sum(losses) / max(len(labels_all), 1),
        "Accuracy": accuracy_score(labels_all, predictions_all),
        "Macro_Precision": macro[0],
        "Macro_Recall": macro[1],
        "Macro_F1": macro[2],
    }
    per_class = pd.DataFrame(
        {
            "Class": CLASS_NAMES,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Support": support,
        }
    )
    prediction_frame = pd.DataFrame(
        {
            "Row_Index": indices_all,
            "True_Label": labels_all,
            "Predicted_Label": predictions_all,
            "Confidence": probabilities_all.max(axis=1),
        }
    )
    gate_mean = float(np.mean(gates)) if gates else np.nan
    return overall, per_class, prediction_frame, confusion_matrix(
        labels_all,
        predictions_all,
        labels=np.arange(len(CLASS_NAMES)),
    ), gate_mean


def train_one(args, data, physics, split, variant, seed, device, output_dir):
    train_indices, validation_indices, test_indices = split
    seed_everything(seed)
    spatial = variant == "SpatialPhysicsTCN"

    if spatial:
        dataset_arguments = {
            "data": data,
            "physics": physics,
            "reference_indices": train_indices,
            "k": args.neighbors,
            "radius_m": args.radius_m,
            "distance_scale_m": args.distance_scale_m,
        }
        train_dataset = SpatialPointDataset(indices=train_indices, **dataset_arguments)
        validation_dataset = SpatialPointDataset(indices=validation_indices, **dataset_arguments)
        test_dataset = SpatialPointDataset(indices=test_indices, **dataset_arguments)
    else:
        train_dataset = PointDataset(data, train_indices, physics)
        validation_dataset = PointDataset(data, validation_indices, physics)
        test_dataset = PointDataset(data, test_indices, physics)

    train_loader = make_loader(train_dataset, args.batch_size, True, seed + 11)
    validation_loader = make_loader(validation_dataset, args.batch_size, False, seed + 12)
    test_loader = make_loader(test_dataset, args.batch_size, False, seed + 13)

    model = make_model(variant, physics.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=6,
        min_lr=2e-6,
    )
    best_state = None
    best_epoch = 0
    best_f1 = -np.inf
    wait = 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        for batch in train_loader:
            outputs, labels, _, weights = forward_batch(model, variant, batch, device)
            loss = calculate_loss(
                outputs,
                labels,
                variant,
                args.lambda_physics,
                args.lambda_spatial,
                weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss += float(loss.item()) * len(labels)
            train_count += len(labels)

        validation, _, _, _, gate_mean = evaluate(model, variant, validation_loader, device)
        scheduler.step(validation["Macro_F1"])
        history.append(
            {
                "Epoch": epoch,
                "Train_Loss": train_loss / max(train_count, 1),
                "Val_Loss": validation["Loss"],
                "Val_Accuracy": validation["Accuracy"],
                "Val_Macro_F1": validation["Macro_F1"],
                "Learning_Rate": optimizer.param_groups[0]["lr"],
                "Spatial_Gate_Mean": gate_mean,
            }
        )
        if validation["Macro_F1"] > best_f1 + 1e-5:
            best_f1 = validation["Macro_F1"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= args.patience:
            break

    training_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    checkpoint = output_dir / f"{variant}_seed{seed}.pth"
    torch.save(best_state, checkpoint)
    pd.DataFrame(history).to_csv(
        output_dir / f"{variant}_seed{seed}_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_start = time.perf_counter()
    overall, per_class, predictions, matrix, gate_mean = evaluate(
        model,
        variant,
        test_loader,
        device,
    )
    test_time = time.perf_counter() - test_start
    overall.update(
        {
            "Variant": variant,
            "Variant_CN": VARIANT_LABELS[variant],
            "Seed": seed,
            "Best_Epoch": best_epoch,
            "Training_Time_s": training_time,
            "Test_Time_s": test_time,
            "Parameters": sum(parameter.numel() for parameter in model.parameters()),
            "Spatial_Gate_Mean": gate_mean,
        }
    )
    per_class.insert(0, "Variant", variant)
    per_class.insert(1, "Variant_CN", VARIANT_LABELS[variant])
    per_class.insert(2, "Seed", seed)
    predictions.insert(0, "Variant", variant)
    predictions.insert(1, "Seed", seed)
    predictions.to_csv(
        output_dir / f"{variant}_seed{seed}_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        output_dir / f"{variant}_seed{seed}_confusion_matrix.csv",
        encoding="utf-8-sig",
    )
    return overall, per_class


def aggregate_results(overall, per_class, output_dir):
    overall_frame = pd.DataFrame(overall)
    class_frame = pd.concat(per_class, ignore_index=True)
    summary = (
        overall_frame.groupby(["Variant", "Variant_CN"], sort=False)[
            ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    class_summary = (
        class_frame.groupby(["Variant", "Variant_CN", "Class"], sort=False)[
            ["Precision", "Recall", "F1"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    class_summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in class_summary.columns
    ]
    overall_frame.to_csv(output_dir / "spatial_physics_runs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "spatial_physics_summary.csv", index=False, encoding="utf-8-sig")
    class_frame.to_csv(
        output_dir / "spatial_physics_per_class_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )
    class_summary.to_csv(
        output_dir / "spatial_physics_per_class_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary[summary["Variant"].isin(PATENT_MAIN_VARIANTS)].to_csv(
        output_dir / "patent_main_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    class_summary[class_summary["Variant"].isin(PATENT_MAIN_VARIANTS)].to_csv(
        output_dir / "patent_main_per_class_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    plot_results(summary, class_summary, output_dir)
    plot_patent_main_results(summary, class_summary, output_dir)
    return summary, class_summary


def plot_results(summary, class_summary, output_dir):
    setup_style()
    order = [variant for variant in VARIANT_LABELS if variant in set(summary["Variant"])]
    labels = [VARIANT_LABELS[variant] for variant in order]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ["Accuracy", "Macro_F1"],
        ["Accuracy", "Macro-F1"],
    ):
        means = [
            summary.loc[summary["Variant"] == variant, f"{metric}_mean"].iloc[0] * 100
            for variant in order
        ]
        errors = [
            (
                summary.loc[summary["Variant"] == variant, f"{metric}_std"].iloc[0] * 100
                if len(summary.loc[summary["Variant"] == variant]) and
                np.isfinite(summary.loc[summary["Variant"] == variant, f"{metric}_std"].iloc[0])
                else 0.0
            )
            for variant in order
        ]
        bars = ax.bar(
            x,
            means,
            yerr=errors,
            capsize=3,
            color=[COLORS[variant] for variant in order],
            width=0.62,
        )
        for bar, value, error in zip(bars, means, errors):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + error + 0.35,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                zorder=5,
            )
        lower = max(40, math.floor((min(means) - 4) / 5) * 5)
        upper = min(101, max(value + error for value, error in zip(means, errors)) + 1.4)
        ax.set_ylim(lower, upper)
        ax.set_xticks(x, labels)
        ax.set_ylabel(f"{title} (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("不同模型总体性能对比", fontweight="bold")
    fig.savefig(
        output_dir / "spatial_physics_overall_comparison.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for variant in order:
        rows = class_summary[class_summary["Variant"] == variant].set_index("Class").loc[CLASS_NAMES]
        means = rows["F1_mean"].to_numpy() * 100
        errors = np.nan_to_num(rows["F1_std"].to_numpy() * 100)
        ax.errorbar(
            np.arange(len(CLASS_NAMES)),
            means,
            yerr=errors,
            marker="o",
            linewidth=2,
            capsize=3,
            color=COLORS[variant],
            label=VARIANT_LABELS[variant],
        )
    ax.set_xticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES_ZH)
    ax.set_ylim(40, 100)
    ax.set_ylabel("F1 (%)")
    ax.set_title("各类别F1对比", fontweight="bold")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
    fig.legend(
        frameon=False,
        ncol=len(order),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.12, top=0.87)
    fig.savefig(
        output_dir / "spatial_physics_per_class_F1.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)


def plot_patent_main_results(summary, class_summary, output_dir):
    setup_style()
    order = [
        variant
        for variant in PATENT_MAIN_VARIANTS
        if variant in set(summary["Variant"])
    ]
    if len(order) < 2:
        return

    labels = [VARIANT_LABELS[variant] for variant in order]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ["Accuracy", "Macro_F1"],
        ["Accuracy", "Macro-F1"],
    ):
        means = [
            summary.loc[summary["Variant"] == variant, f"{metric}_mean"].iloc[0] * 100
            for variant in order
        ]
        errors = [
            np.nan_to_num(
                summary.loc[
                    summary["Variant"] == variant,
                    f"{metric}_std",
                ].iloc[0]
                * 100
            )
            for variant in order
        ]
        bars = ax.bar(
            x,
            means,
            yerr=errors,
            capsize=3,
            color=[COLORS[variant] for variant in order],
            width=0.62,
        )
        for bar, value, error in zip(bars, means, errors):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + error + 0.35,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                zorder=5,
            )
        lower = max(40, math.floor((min(means) - 4) / 5) * 5)
        upper = min(101, max(value + error for value, error in zip(means, errors)) + 1.4)
        ax.set_ylim(lower, upper)
        ax.set_xticks(x, labels)
        ax.set_ylabel(f"{title} (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("四种模型总体性能对比", fontweight="bold")
    fig.savefig(
        output_dir / "patent_main_overall_comparison.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for variant in order:
        rows = (
            class_summary[class_summary["Variant"] == variant]
            .set_index("Class")
            .loc[CLASS_NAMES]
        )
        ax.errorbar(
            np.arange(len(CLASS_NAMES)),
            rows["F1_mean"].to_numpy() * 100,
            yerr=np.nan_to_num(rows["F1_std"].to_numpy() * 100),
            marker="o",
            linewidth=2,
            capsize=3,
            color=COLORS[variant],
            label=VARIANT_LABELS[variant],
        )
    ax.set_xticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES_ZH)
    ax.set_ylim(40, 100)
    ax.set_ylabel("F1 (%)")
    ax.set_title("四种模型各类别F1对比", fontweight="bold")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
    fig.legend(
        frameon=False,
        ncol=len(order),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.12, top=0.87)
    fig.savefig(
        output_dir / "patent_main_per_class_F1.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real-csv",
        default=str(PROJECT_ROOT / "data" / "real6_near300_per_class_sg_verified_deduplicated.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "step23_spatial_physics_tcn"),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "BiLSTM",
            "TCN",
            "Transformer",
            "PhysicsTCN",
            "SpatialPhysicsTCN",
        ],
        choices=list(VARIANT_LABELS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--split-mode", choices=["random", "spatial_block"], default="random")
    parser.add_argument("--block-size-m", type=float, default=1000.0)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--radius-m", type=float, default=500.0)
    parser.add_argument("--distance-scale-m", type=float, default=180.0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lambda-physics", type=float, default=0.12)
    parser.add_argument("--lambda-spatial", type=float, default=0.06)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_real_data(Path(args.real_csv))
    diagnostics = spatial_diagnostics(data)
    diagnostics.to_csv(output_dir / "spatial_diagnostics.csv", index=False, encoding="utf-8-sig")

    if args.split_mode == "random":
        train_indices, validation_indices, test_indices = split_random(data.labels)
        groups = np.full(len(data.labels), "", dtype=object)
    else:
        train_indices, validation_indices, test_indices, groups = split_spatial_blocks(
            data,
            args.block_size_m,
        )
    physics, physics_center, physics_scale = robust_scale_physics(data.physics, train_indices)
    split_name = np.full(len(data.labels), "unused", dtype=object)
    split_name[train_indices] = "train"
    split_name[validation_indices] = "validation"
    split_name[test_indices] = "test"
    split_frame = pd.DataFrame(
        {
            "Row_Index": np.arange(len(data.labels)),
            "fid": data.frame["fid"] if "fid" in data.frame.columns else np.arange(len(data.labels)),
            "xpos": data.frame["xpos"],
            "ypos": data.frame["ypos"],
            "Label": data.labels,
            "Split": split_name,
            "Spatial_Group": groups,
        }
    )
    split_frame.to_csv(output_dir / "data_split.csv", index=False, encoding="utf-8-sig")

    config = vars(args).copy()
    config.update(
        {
            "fixed_split_seed": FIXED_SPLIT_SEED,
            "class_names": CLASS_NAMES,
            "physical_features": [
                "total_displacement",
                "global_velocity",
                "early_velocity",
                "late_velocity",
                "acceleration",
                "max_rate_jump",
                "curvature_rms",
                "linear_residual_std",
                "amplitude",
                "monotonic_subsidence_ratio",
                "late_early_velocity_ratio",
                "input_velocity",
                "coherence",
            ],
            "physics_scaler_center": physics_center.tolist(),
            "physics_scaler_iqr": physics_scale.tolist(),
            "neighbor_reference_policy": "train-only for train/validation/test; no test-label or test-feature leakage",
        }
    )
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = (train_indices, validation_indices, test_indices)
    overall_rows = []
    class_frames = []
    for seed in args.seeds:
        for variant in args.variants:
            print(f"\n=== {variant}; seed={seed}; split={args.split_mode}; device={device} ===")
            overall, per_class = train_one(
                args,
                data,
                physics,
                split,
                variant,
                seed,
                device,
                output_dir,
            )
            overall_rows.append(overall)
            class_frames.append(per_class)
            print(
                f"Accuracy={overall['Accuracy'] * 100:.2f}%, "
                f"Macro-F1={overall['Macro_F1'] * 100:.2f}%, "
                f"best_epoch={overall['Best_Epoch']}"
            )

    summary, class_summary = aggregate_results(overall_rows, class_frames, output_dir)
    print("\nSummary:\n", summary.to_string(index=False))
    print("\nPer-class F1:\n", class_summary[["Variant_CN", "Class", "F1_mean", "F1_std"]].to_string(index=False))
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    main()
