# -*- coding: utf-8 -*-
"""Nested-sample M3/M4 learning curve for SpatialPhysicsTCN.

The real test and validation sets remain fixed. Only the nested real training
subset changes. M3 trains from scratch; M4 transfers a temporal/physics
backbone pretrained once on the five-class simulated dataset. The spatial gate
is initialized on real data because simulated samples have no valid locations.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_spatial_physics_tcn_patent_prototype as model_lib


FRACTIONS = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
SEED = 521
STRATEGY_COLORS = {"M3": "#0072B2", "M4": "#D55E00"}
STRATEGY_LABELS = {
    "M3": "M3 真实样本直接训练",
    "M4": "M4 模拟预训练+真实微调",
}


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


def nested_stratified_subsets(indices, labels, fractions, seed):
    rng = np.random.default_rng(seed)
    class_orders = {}
    for label in np.unique(labels[indices]):
        values = indices[labels[indices] == label].copy()
        rng.shuffle(values)
        class_orders[int(label)] = values

    subsets = {}
    for fraction in fractions:
        selected = []
        for values in class_orders.values():
            count = len(values) if fraction >= 1.0 else max(1, int(math.floor(len(values) * fraction)))
            selected.extend(values[:count])
        subsets[fraction] = np.asarray(sorted(selected), dtype=np.int64)
    return subsets


def load_simulation(path, real_time_columns, physics_center, physics_scale, coherence_value):
    frame = pd.read_csv(path)
    simulation_dates = model_lib.find_time_columns(frame)
    if simulation_dates != real_time_columns:
        raise ValueError("模拟数据与真实数据的时间列不一致")
    if "Label_ID" not in frame:
        raise ValueError("模拟数据缺少Label_ID")

    raw = frame[simulation_dates].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = model_lib.rowwise_zscore(raw)
    labels = pd.to_numeric(frame["Label_ID"], errors="raise").to_numpy(np.int64)
    if set(np.unique(labels)) != set(range(5)):
        raise ValueError(f"模拟数据标签不是0-4五分类: {np.unique(labels).tolist()}")

    dates = pd.to_datetime([column[1:] for column in simulation_dates], format="%Y%m%d")
    years = (dates - dates[0]).days.to_numpy(np.float32) / 365.25
    velocity = model_lib.linear_slope(years, raw).astype(np.float32)
    coherence = np.full(len(frame), coherence_value, dtype=np.float32)
    physics = model_lib.extract_physical_features(
        raw,
        simulation_dates,
        velocity,
        coherence,
    )
    physics = np.clip(
        (physics - physics_center) / physics_scale,
        -8.0,
        8.0,
    ).astype(np.float32)
    return normalized, physics, labels


def source_macro_f1(model, loader, device):
    model.eval()
    truth, prediction = [], []
    with torch.no_grad():
        for series, physics, labels, _ in loader:
            outputs = model(series.to(device), physics.to(device))
            prediction.extend(outputs["logits"].argmax(dim=1).cpu().numpy())
            truth.extend(labels.numpy())
    return precision_recall_fscore_support(
        truth,
        prediction,
        labels=np.arange(5),
        average="macro",
        zero_division=0,
    )[2]


def pretrain_source(
    sim_series,
    sim_physics,
    sim_labels,
    args,
    device,
    output_dir,
):
    train_indices, validation_indices = train_test_split(
        np.arange(len(sim_labels)),
        test_size=0.15,
        random_state=SEED,
        stratify=sim_labels,
    )

    def dataset(indices):
        return TensorDataset(
            torch.from_numpy(sim_series[indices, None, :]).float(),
            torch.from_numpy(sim_physics[indices]).float(),
            torch.from_numpy(sim_labels[indices]).long(),
            torch.from_numpy(indices).long(),
        )

    train_loader = make_loader(dataset(train_indices), args.pretrain_batch_size, True, SEED + 1)
    validation_loader = make_loader(
        dataset(validation_indices),
        args.pretrain_batch_size,
        False,
        SEED + 2,
    )
    model_lib.seed_everything(SEED)
    model = model_lib.PhysicsTCN(sim_physics.shape[1], classes=5, use_spatial=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=2e-6,
    )

    best_state = None
    best_f1 = -np.inf
    best_epoch = 0
    wait = 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for series, physics, labels, _ in train_loader:
            outputs = model(series.to(device), physics.to(device))
            labels = labels.to(device)
            loss = F.cross_entropy(outputs["logits"], labels)
            loss = loss + args.lambda_physics * F.cross_entropy(
                outputs["physics_logits"],
                labels,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
            sample_count += len(labels)

        validation_f1 = source_macro_f1(model, validation_loader, device)
        scheduler.step(validation_f1)
        history.append(
            {
                "Epoch": epoch,
                "Train_Loss": loss_sum / sample_count,
                "Val_Macro_F1": validation_f1,
                "Learning_Rate": optimizer.param_groups[0]["lr"],
            }
        )
        if validation_f1 > best_f1 + 1e-5:
            best_f1 = validation_f1
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
        if wait >= args.pretrain_patience:
            break

    elapsed = time.perf_counter() - start
    pd.DataFrame(history).to_csv(
        output_dir / "source_pretrain_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    torch.save(best_state, output_dir / "source_temporal_physics_pretrained.pth")
    return best_state, best_epoch, best_f1, elapsed


def load_transferable_backbone(target, source_state):
    target_state = target.state_dict()
    excluded_prefixes = ("classifier.", "physics_classifier.")
    transferred = {}
    for key, value in source_state.items():
        if key.startswith(excluded_prefixes):
            continue
        if key in target_state and target_state[key].shape == value.shape:
            transferred[key] = value
    target_state.update(transferred)
    target.load_state_dict(target_state)
    return sorted(transferred)


def fit_real_node(
    data,
    physics,
    train_indices,
    validation_indices,
    test_indices,
    strategy,
    source_state,
    args,
    device,
    output_dir,
    node_name,
):
    dataset_arguments = {
        "data": data,
        "physics": physics,
        "reference_indices": train_indices,
        "k": args.neighbors,
        "radius_m": args.radius_m,
        "distance_scale_m": args.distance_scale_m,
    }
    train_dataset = model_lib.SpatialPointDataset(indices=train_indices, **dataset_arguments)
    validation_dataset = model_lib.SpatialPointDataset(
        indices=validation_indices,
        **dataset_arguments,
    )
    test_dataset = model_lib.SpatialPointDataset(indices=test_indices, **dataset_arguments)
    train_loader = make_loader(train_dataset, args.batch_size, True, SEED + 11)
    validation_loader = make_loader(validation_dataset, args.batch_size, False, SEED + 12)
    test_loader = make_loader(test_dataset, args.batch_size, False, SEED + 13)

    model_lib.seed_everything(SEED)
    model = model_lib.PhysicsTCN(
        physics.shape[1],
        classes=6,
        use_spatial=True,
    ).to(device)
    transferred = []
    if strategy == "M4":
        transferred = load_transferable_backbone(model, source_state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=6,
        min_lr=2e-6,
    )
    best_state = None
    best_f1 = -np.inf
    best_epoch = 0
    wait = 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch in train_loader:
            outputs, labels, _, weights = model_lib.forward_batch(
                model,
                "SpatialPhysicsTCN",
                batch,
                device,
            )
            loss = model_lib.calculate_loss(
                outputs,
                labels,
                "SpatialPhysicsTCN",
                args.lambda_physics,
                args.lambda_spatial,
                weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
            sample_count += len(labels)

        validation, _, _, _, gate_mean = model_lib.evaluate(
            model,
            "SpatialPhysicsTCN",
            validation_loader,
            device,
        )
        scheduler.step(validation["Macro_F1"])
        history.append(
            {
                "Epoch": epoch,
                "Train_Loss": loss_sum / max(sample_count, 1),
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
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
        if wait >= args.patience:
            break

    training_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    overall, per_class, predictions, matrix, gate_mean = model_lib.evaluate(
        model,
        "SpatialPhysicsTCN",
        test_loader,
        device,
    )
    pd.DataFrame(history).to_csv(
        output_dir / f"{node_name}_{strategy}_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.insert(0, "Strategy", strategy)
    predictions.insert(1, "Train_Size", len(train_indices))
    predictions.to_csv(
        output_dir / f"{node_name}_{strategy}_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        matrix,
        index=model_lib.CLASS_NAMES,
        columns=model_lib.CLASS_NAMES,
    ).to_csv(
        output_dir / f"{node_name}_{strategy}_confusion_matrix.csv",
        encoding="utf-8-sig",
    )
    torch.save(best_state, output_dir / f"{node_name}_{strategy}.pth")

    row = {
        "Strategy": strategy,
        "Train_Size": len(train_indices),
        "Train_Fraction": float(node_name.replace("fraction_", "")),
        **overall,
        "Best_Epoch": best_epoch,
        "Training_Time_s": training_time,
        "Spatial_Gate_Mean": gate_mean,
        "Transferred_Parameter_Tensors": len(transferred),
    }
    per_class.insert(0, "Strategy", strategy)
    per_class.insert(1, "Train_Size", len(train_indices))
    per_class.insert(2, "Train_Fraction", row["Train_Fraction"])
    return row, per_class, predictions


def mcnemar_exact(left_predictions, right_predictions):
    truth = left_predictions["True_Label"].to_numpy()
    left_correct = left_predictions["Predicted_Label"].to_numpy() == truth
    right_correct = right_predictions["Predicted_Label"].to_numpy() == truth
    left_only = int(np.sum(left_correct & ~right_correct))
    right_only = int(np.sum(~left_correct & right_correct))
    discordant = left_only + right_only
    p_value = (
        float(binomtest(min(left_only, right_only), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return {
        "First_Correct_Second_Wrong": left_only,
        "First_Wrong_Second_Correct": right_only,
        "Discordant": discordant,
        "McNemar_Exact_p": p_value,
    }


def plot_results(overall, per_class, output_dir):
    model_lib.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ["Accuracy", "Macro_F1"],
        ["Accuracy", "Macro-F1"],
    ):
        for strategy in ["M3", "M4"]:
            rows = overall[overall["Strategy"] == strategy].sort_values("Train_Size")
            ax.plot(
                rows["Train_Size"],
                rows[metric] * 100,
                color=STRATEGY_COLORS[strategy],
                marker="o" if strategy == "M3" else "s",
                linewidth=2,
                label=STRATEGY_LABELS[strategy],
            )
        ax.set_ylim(40, 100)
        ax.set_xlabel("真实训练样本数")
        ax.set_ylabel(f"{title} (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(color="#D8D8D8", linewidth=0.7)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("SpatialPhysicsTCN嵌套样本量迁移学习曲线", fontweight="bold")
    fig.savefig(
        output_dir / "SpatialPhysicsTCN_M3_M4_learning_curve.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)

    m4 = per_class[per_class["Strategy"] == "M4"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for class_name, class_name_zh, color in zip(
        model_lib.CLASS_NAMES,
        model_lib.CLASS_NAMES_ZH,
        colors,
    ):
        rows = m4[m4["Class"] == class_name].sort_values("Train_Size")
        ax.plot(
            rows["Train_Size"],
            rows["F1"] * 100,
            marker="o",
            linewidth=1.8,
            color=color,
            label=class_name_zh,
        )
    ax.set_ylim(40, 100)
    ax.set_xlabel("真实训练样本数")
    ax.set_ylabel("F1 (%)")
    ax.set_title("M4迁移学习各类别F1随训练样本量变化", fontweight="bold")
    ax.grid(color="#D8D8D8", linewidth=0.7)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.savefig(
        output_dir / "SpatialPhysicsTCN_M4_per_class_learning_curve.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)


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
        "--sim-csv",
        default=str(PROJECT_ROOT / "data" / "SG_simulated_insar_20000_physics_v3.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "results"
            / "05_sample_size_convergence"
        ),
    )
    parser.add_argument("--fractions", nargs="+", type=float, default=FRACTIONS)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--pretrain-patience", type=int, default=8)
    parser.add_argument("--pretrain-batch-size", type=int, default=128)
    parser.add_argument("--pretrain-lr", type=float, default=5e-4)
    parser.add_argument("--lambda-physics", type=float, default=0.12)
    parser.add_argument("--lambda-spatial", type=float, default=0.06)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--radius-m", type=float, default=500.0)
    parser.add_argument("--distance-scale-m", type=float, default=180.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = model_lib.load_real_data(Path(args.real_csv))
    train_pool, validation_indices, test_indices = model_lib.split_random(data.labels)
    physics, physics_center, physics_scale = model_lib.robust_scale_physics(
        data.physics,
        train_pool,
    )
    subsets = nested_stratified_subsets(
        train_pool,
        data.labels,
        sorted(args.fractions),
        SEED,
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
    ).to_csv(output_dir / "fixed_data_split.csv", index=False, encoding="utf-8-sig")

    sim_series, sim_physics, sim_labels = load_simulation(
        Path(args.sim_csv),
        data.time_columns,
        physics_center,
        physics_scale,
        float(np.median(data.coherence[train_pool])),
    )
    source_state, source_epoch, source_f1, source_time = pretrain_source(
        sim_series,
        sim_physics,
        sim_labels,
        args,
        device,
        output_dir,
    )

    overall_rows = []
    class_frames = []
    predictions = {}
    for fraction, train_indices in subsets.items():
        node_name = f"fraction_{fraction:.2f}"
        for strategy in ["M3", "M4"]:
            print(
                f"\n=== SpatialPhysicsTCN {strategy}; "
                f"fraction={fraction:.0%}; n={len(train_indices)}; device={device} ==="
            )
            row, per_class, prediction = fit_real_node(
                data,
                physics,
                train_indices,
                validation_indices,
                test_indices,
                strategy,
                source_state,
                args,
                device,
                output_dir,
                node_name,
            )
            overall_rows.append(row)
            class_frames.append(per_class)
            predictions[(fraction, strategy)] = prediction
            print(
                f"Accuracy={row['Accuracy'] * 100:.2f}%, "
                f"Macro-F1={row['Macro_F1'] * 100:.2f}%, "
                f"best_epoch={row['Best_Epoch']}"
            )

    overall = pd.DataFrame(overall_rows).sort_values(["Train_Size", "Strategy"])
    per_class = pd.concat(class_frames, ignore_index=True)
    overall.to_csv(
        output_dir / "SpatialPhysicsTCN_M3_M4_learning_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_class.to_csv(
        output_dir / "SpatialPhysicsTCN_M3_M4_per_class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    plot_results(overall, per_class, output_dir)

    m4 = overall[overall["Strategy"] == "M4"].sort_values("Train_Size")
    rho_accuracy = spearmanr(m4["Train_Size"], m4["Accuracy"])
    rho_f1 = spearmanr(m4["Train_Size"], m4["Macro_F1"])
    smallest_fraction = min(subsets)
    largest_fraction = max(subsets)
    endpoint_test = mcnemar_exact(
        predictions[(smallest_fraction, "M4")],
        predictions[(largest_fraction, "M4")],
    )
    report = {
        "real_rows": int(len(data.labels)),
        "fixed_training_pool_rows": int(len(train_pool)),
        "fixed_validation_rows": int(len(validation_indices)),
        "fixed_test_rows": int(len(test_indices)),
        "nested_train_sizes": {
            f"{fraction:.0%}": int(len(indices))
            for fraction, indices in subsets.items()
        },
        "single_deterministic_seed": SEED,
        "source_pretrain_rows": int(len(sim_labels)),
        "source_best_epoch": int(source_epoch),
        "source_best_macro_f1": float(source_f1),
        "source_pretrain_time_s": float(source_time),
        "M4_accuracy_first_pct": float(m4.iloc[0]["Accuracy"] * 100),
        "M4_accuracy_last_pct": float(m4.iloc[-1]["Accuracy"] * 100),
        "M4_accuracy_gain_pct_point": float(
            (m4.iloc[-1]["Accuracy"] - m4.iloc[0]["Accuracy"]) * 100
        ),
        "M4_macro_f1_first_pct": float(m4.iloc[0]["Macro_F1"] * 100),
        "M4_macro_f1_last_pct": float(m4.iloc[-1]["Macro_F1"] * 100),
        "M4_macro_f1_gain_pct_point": float(
            (m4.iloc[-1]["Macro_F1"] - m4.iloc[0]["Macro_F1"]) * 100
        ),
        "M4_accuracy_spearman_rho": float(rho_accuracy.statistic),
        "M4_accuracy_spearman_p": float(rho_accuracy.pvalue),
        "M4_macro_f1_spearman_rho": float(rho_f1.statistic),
        "M4_macro_f1_spearman_p": float(rho_f1.pvalue),
        "M4_smallest_vs_full_mcnemar": endpoint_test,
        "important": (
            "A single training seed cannot quantify optimization variance. "
            "The McNemar test compares paired predictions on the same fixed test set."
        ),
    }
    (output_dir / "learning_curve_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\nOverall results:\n", overall.to_string(index=False))
    print("\nReport:\n", json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    main()
