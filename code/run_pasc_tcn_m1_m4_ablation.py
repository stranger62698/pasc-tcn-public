# -*- coding: utf-8 -*-
"""Run the four transfer-learning strategies for PASC-TCN.

M1: simulated training and simulated testing.
M2: simulated training and direct real testing.
M3: real training from scratch and real testing.
M4: simulated pretraining, real fine-tuning, and real testing.

M3 and M4 use exactly the same real training, validation, and test samples.
The simulated source domain has no trustworthy coordinates, so M1/M2 use the
temporal and physics branches. M3/M4 use the complete spatial PASC-TCN.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_spatial_physics_tcn_patent_prototype as model_lib
import run_spatial_physics_transfer_learning_curve as curve_lib


SEED = 521
STRATEGY_NAMES = {
    "M1": "M1 模拟训练-模拟测试",
    "M2": "M2 模拟训练-真实测试",
    "M3": "M3 真实样本直接训练",
    "M4": "M4 模拟预训练-真实微调",
}
COLORS = {
    "M1": "#0072B2",
    "M2": "#E69F00",
    "M3": "#009E73",
    "M4": "#D55E00",
}


def make_tensor_dataset(series, physics, labels, indices):
    return TensorDataset(
        torch.from_numpy(series[indices, None, :]).float(),
        torch.from_numpy(physics[indices]).float(),
        torch.from_numpy(labels[indices]).long(),
        torch.from_numpy(indices).long(),
    )


def evaluate_source(model, loader, device, class_names, output_classes):
    model.eval()
    truth, prediction, row_indices = [], [], []
    start = time.perf_counter()
    with torch.no_grad():
        for series, physics, labels, indices in loader:
            outputs = model(series.to(device), physics.to(device))
            prediction.extend(outputs["logits"].argmax(dim=1).cpu().numpy())
            truth.extend(labels.numpy())
            row_indices.extend(indices.numpy())
    test_time = time.perf_counter() - start
    truth = np.asarray(truth, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    labels = np.arange(output_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=labels,
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        truth,
        prediction,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    overall = {
        "Accuracy": accuracy_score(truth, prediction),
        "Macro_Precision": macro[0],
        "Macro_Recall": macro[1],
        "Macro_F1": macro[2],
        "Test_Time_s": test_time,
    }
    per_class = pd.DataFrame(
        {
            "Class": class_names,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Support": support,
        }
    )
    predictions = pd.DataFrame(
        {
            "Row_Index": row_indices,
            "True_Label": truth,
            "Predicted_Label": prediction,
        }
    )
    matrix = confusion_matrix(truth, prediction, labels=labels)
    return overall, per_class, predictions, matrix


def pretrain_source_with_independent_test(
    sim_series,
    sim_physics,
    sim_labels,
    args,
    device,
    output_dir,
):
    all_indices = np.arange(len(sim_labels))
    development, test_indices = train_test_split(
        all_indices,
        test_size=0.15,
        random_state=SEED,
        stratify=sim_labels,
    )
    train_indices, validation_indices = train_test_split(
        development,
        test_size=0.15 / 0.85,
        random_state=SEED + 10000,
        stratify=sim_labels[development],
    )
    loaders = {
        "train": curve_lib.make_loader(
            make_tensor_dataset(sim_series, sim_physics, sim_labels, train_indices),
            args.pretrain_batch_size,
            True,
            SEED + 1,
        ),
        "validation": curve_lib.make_loader(
            make_tensor_dataset(
                sim_series, sim_physics, sim_labels, validation_indices
            ),
            args.pretrain_batch_size,
            False,
            SEED + 2,
        ),
        "test": curve_lib.make_loader(
            make_tensor_dataset(sim_series, sim_physics, sim_labels, test_indices),
            args.pretrain_batch_size,
            False,
            SEED + 3,
        ),
    }

    model_lib.seed_everything(SEED)
    model = model_lib.PhysicsTCN(
        sim_physics.shape[1],
        classes=5,
        use_spatial=False,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.pretrain_lr,
        weight_decay=1e-4,
    )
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
        count = 0
        for series, physics, labels, _ in loaders["train"]:
            outputs = model(series.to(device), physics.to(device))
            labels = labels.to(device)
            loss = F.cross_entropy(outputs["logits"], labels)
            loss += args.lambda_physics * F.cross_entropy(
                outputs["physics_logits"],
                labels,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
            count += len(labels)

        validation_f1 = curve_lib.source_macro_f1(
            model,
            loaders["validation"],
            device,
        )
        scheduler.step(validation_f1)
        history.append(
            {
                "Epoch": epoch,
                "Train_Loss": loss_sum / count,
                "Val_Macro_F1": validation_f1,
                "Learning_Rate": optimizer.param_groups[0]["lr"],
            }
        )
        if validation_f1 > best_f1 + 1e-5:
            best_f1 = validation_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if wait >= args.pretrain_patience:
            break

    training_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(
        output_dir / "M1_source_pretrain_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    torch.save(best_state, output_dir / "M1_source_pretrained.pth")
    split = np.full(len(sim_labels), "unused", dtype=object)
    split[train_indices] = "train"
    split[validation_indices] = "validation"
    split[test_indices] = "test"
    pd.DataFrame(
        {"Row_Index": all_indices, "Label": sim_labels, "Split": split}
    ).to_csv(
        output_dir / "M1_simulated_data_split.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return model, best_state, best_epoch, best_f1, training_time, loaders["test"]


def real_source_loader(data, physics, indices, batch_size):
    dataset = TensorDataset(
        torch.from_numpy(data.normalized_series[indices, None, :]).float(),
        torch.from_numpy(physics[indices]).float(),
        torch.from_numpy(data.labels[indices]).long(),
        torch.from_numpy(indices).long(),
    )
    return curve_lib.make_loader(dataset, batch_size, False, SEED + 4)


def plot_summary(overall, per_class, output_dir):
    model_lib.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), constrained_layout=True)
    strategies = ["M1", "M2", "M3", "M4"]
    x = np.arange(len(strategies))
    for ax, metric, title in zip(
        axes,
        ["Accuracy", "Macro_F1"],
        ["Accuracy", "Macro-F1"],
    ):
        values = [
            overall.loc[overall["Strategy"] == item, metric].iloc[0] * 100
            for item in strategies
        ]
        bars = ax.bar(
            x,
            values,
            color=[COLORS[item] for item in strategies],
            width=0.66,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set_xticks(x, strategies)
        ax.set_ylim(0, 105)
        ax.set_ylabel(f"{title} (%)")
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
    fig.suptitle("PASC-TCN迁移学习策略M1-M4对比", fontweight="bold")
    fig.savefig(
        output_dir / "PASC_TCN_M1_M4_overall.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)

    subset = per_class[per_class["Strategy"].isin(["M3", "M4"])]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    class_names = model_lib.CLASS_NAMES_ZH
    positions = np.arange(len(class_names))
    width = 0.36
    for offset, strategy in zip([-width / 2, width / 2], ["M3", "M4"]):
        rows = subset[subset["Strategy"] == strategy].set_index("Class")
        values = [rows.loc[name, "F1"] * 100 for name in model_lib.CLASS_NAMES]
        bars = ax.bar(
            positions + offset,
            values,
            width=width,
            color=COLORS[strategy],
            label=STRATEGY_NAMES[strategy],
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
    ax.set_xticks(positions, class_names)
    ax.set_ylim(40, 102)
    ax.set_ylabel("F1 (%)")
    ax.set_title("PASC-TCN在真实测试集上的M3与M4各类别F1")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(
        output_dir / "PASC_TCN_M3_M4_per_class_F1.png",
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
        default=str(PROJECT_ROOT / "results" / "04_m1_m4"),
    )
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
    train_indices, validation_indices, test_indices = model_lib.split_random(data.labels)
    physics, physics_center, physics_scale = model_lib.robust_scale_physics(
        data.physics,
        train_indices,
    )
    sim_series, sim_physics, sim_labels = curve_lib.load_simulation(
        Path(args.sim_csv),
        data.time_columns,
        physics_center,
        physics_scale,
        float(np.median(data.coherence[train_indices])),
    )

    source_model, source_state, source_epoch, source_f1, source_time, sim_test_loader = (
        pretrain_source_with_independent_test(
            sim_series,
            sim_physics,
            sim_labels,
            args,
            device,
            output_dir,
        )
    )

    rows = []
    class_frames = []
    m1, m1_class, m1_predictions, m1_matrix = evaluate_source(
        source_model,
        sim_test_loader,
        device,
        model_lib.CLASS_NAMES[:5],
        5,
    )
    rows.append(
        {
            "Strategy": "M1",
            "Train_Domain": "Simulated",
            "Test_Domain": "Simulated",
            "Model_Scope": "Temporal+physics branches",
            **m1,
            "Best_Epoch": source_epoch,
            "Training_Time_s": source_time,
        }
    )
    m1_class.insert(0, "Strategy", "M1")
    class_frames.append(m1_class)
    m1_predictions.to_csv(
        output_dir / "M1_simulated_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        m1_matrix,
        index=model_lib.CLASS_NAMES[:5],
        columns=model_lib.CLASS_NAMES[:5],
    ).to_csv(output_dir / "M1_confusion_matrix.csv", encoding="utf-8-sig")

    real_test_loader = real_source_loader(
        data,
        physics,
        test_indices,
        args.batch_size,
    )
    m2, m2_class, m2_predictions, m2_matrix = evaluate_source(
        source_model,
        real_test_loader,
        device,
        model_lib.CLASS_NAMES,
        6,
    )
    rows.append(
        {
            "Strategy": "M2",
            "Train_Domain": "Simulated",
            "Test_Domain": "Real",
            "Model_Scope": "Temporal+physics branches",
            **m2,
            "Best_Epoch": source_epoch,
            "Training_Time_s": source_time,
        }
    )
    m2_class.insert(0, "Strategy", "M2")
    class_frames.append(m2_class)
    m2_predictions.to_csv(
        output_dir / "M2_real_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        m2_matrix,
        index=model_lib.CLASS_NAMES,
        columns=model_lib.CLASS_NAMES,
    ).to_csv(output_dir / "M2_confusion_matrix.csv", encoding="utf-8-sig")

    real_split = np.full(len(data.labels), "unused", dtype=object)
    real_split[train_indices] = "train"
    real_split[validation_indices] = "validation"
    real_split[test_indices] = "test"
    pd.DataFrame(
        {
            "Row_Index": np.arange(len(data.labels)),
            "fid": data.frame["fid"],
            "Label": data.labels,
            "Split": real_split,
        }
    ).to_csv(
        output_dir / "M2_M3_M4_fixed_real_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for strategy in ["M3", "M4"]:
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
            output_dir,
            "fraction_1.00",
        )
        rows.append(
            {
                "Strategy": strategy,
                "Train_Domain": "Real" if strategy == "M3" else "Simulated+Real",
                "Test_Domain": "Real",
                "Model_Scope": "Complete PASC-TCN",
                "Accuracy": row["Accuracy"],
                "Macro_Precision": row["Macro_Precision"],
                "Macro_Recall": row["Macro_Recall"],
                "Macro_F1": row["Macro_F1"],
                "Test_Time_s": row.get("Test_Time_s", np.nan),
                "Best_Epoch": row["Best_Epoch"],
                "Training_Time_s": row["Training_Time_s"],
            }
        )
        class_frames.append(per_class.drop(columns=["Train_Size", "Train_Fraction"]))

    overall = pd.DataFrame(rows)
    per_class = pd.concat(class_frames, ignore_index=True)
    overall.to_csv(
        output_dir / "PASC_TCN_M1_M4_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_class.to_csv(
        output_dir / "PASC_TCN_M1_M4_per_class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    plot_summary(overall, per_class, output_dir)

    report = {
        "model_name": "PASC-TCN",
        "seed": SEED,
        "device": str(device),
        "real_rows": int(len(data.labels)),
        "real_split": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "simulated_rows": int(len(sim_labels)),
        "important_protocol_note": (
            "M3 and M4 use identical real train/validation/test indices. "
            "M1/M2 omit the spatial branch because the simulated samples do "
            "not have trustworthy geographic coordinates."
        ),
        "strategies": STRATEGY_NAMES,
    }
    (output_dir / "experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
