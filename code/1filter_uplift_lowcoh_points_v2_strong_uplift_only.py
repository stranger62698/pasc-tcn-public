# -*- coding: utf-8 -*-
"""
1filter_uplift_lowcoh_points.py

用途：
1) 在进行形变模式识别前，简单、稳健地剔除低相干点和显著抬升点；
2) 适用于 raw CSV 或 SG.py 滤波后的 CSV；
3) 输出保留点 CSV、剔除点 CSV，以及剔除原因统计表；
4) 独立提取纯噪声点，统计每个点的时序标准差，并输出噪声直方图 SVG。

推荐流程：
原始全量点 CSV 或 SG 后全量点 CSV
    -> 本脚本剔除低相干和显著抬升点
    -> SG.py（如果还没有滤波）
    -> 5predict_all_models.py 进行 TCN/BiLSTM/Transformer 分类

注意：
- 你的模拟数据中沉降方向为负值，因此本脚本默认“正斜率/正累积形变”为抬升。
- 如果你的数据符号相反，请把 UPLIFT_IS_POSITIVE 改为 False。
"""

import argparse
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
OUTPUT_ROOT = os.environ.get("FYW_OUTPUT_ROOT", os.path.join(PROJECT_ROOT, "output"))
STEP_OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "step01_filter")

# ==========================================
# 0. 主要配置：你优先改这里
# ==========================================
INPUT_CSV = os.path.join(DATA_ROOT, "sentinel_rate_ts_cc.csv")
OUTPUT_REMOVED_CSV = os.path.join(STEP_OUTPUT_DIR, "removed_uplift_lowcoh_points.csv")
OUTPUT_KEEP_CSV = os.path.join(STEP_OUTPUT_DIR, "Filtered_subsidence_candidates.csv")

# 纯噪声分析输出。该部分只用于估计模拟/实测数据的噪声水平，
# 不参与后面的低相干点与抬升点筛选。
OUTPUT_NOISE_CSV = os.path.join(STEP_OUTPUT_DIR, "Pure_noise_points.csv")
OUTPUT_NOISE_HIST_SVG = os.path.join(STEP_OUTPUT_DIR, "Pure_noise_std_histogram.png")

# 是否在筛选前先做纯噪声统计。
RUN_NOISE_ANALYSIS = True

# 纯噪声点判定阈值。
# 逻辑：速度接近 0 + 高相干 + 整条时序振幅处于较小范围。
NOISE_VEL_MAX = 1.2      # |Vel| 或 |线性斜率| 小于该值，单位约 mm/yr
NOISE_COH_MIN = 0.8      # coherence 大于该值
NOISE_TS_BOUND = 15.0    # 所有时序点均需落在 [-15, 15] mm 内
NOISE_HIST_BINS = 40     # 噪声标准差直方图分箱数
NOISE_STD_COLUMN = "noise_std_mm"

# 分块大小。数据很大时建议 50000-200000。
CHUNKSIZE = 100000

# 相干性阈值。如果没有 coherence 列，则跳过该条件。
COHERENCE_MIN = 0.20

# 抬升方向。你的 2moni.py 中沉降是负向，因此真实数据中正向趋势一般可视为抬升。
UPLIFT_IS_POSITIVE = True

# 显著抬升判定阈值。
# 建议只剔除“强抬升”：速度为抬升方向，且累计抬升量也足够大。
# 注意：这里单位是 mm，不是 cm。
# 如果你真的想用 20 cm，请写 200.0，但一般不建议把 20 cm 作为稳定阈值。
UPLIFT_VEL_THR_MM_YR = 2.5
UPLIFT_CUM_THR_MM = 20.0

# 末端-起始端用前/后若干期中位数，避免单期噪声影响。
EDGE_MEDIAN_N = 5

# 如果存在 Vel/velocity/vlos 等速度列，是否也用于剔除。
USE_VEL_COLUMN = True

# 如果用速度列剔除，是否仍要求累计形变也呈抬升。
# True 更稳健，避免仅因速度估计异常误删；False 更严格剔除所有速度为抬升的点。
VEL_FILTER_REQUIRE_CUM_UPLIFT = True

# 输出时是否保留全部时间序列列。一般保持 True，后续还要分类。
KEEP_ALL_COLUMNS = True

# DYYYYMMDD time-series columns are rounded before analysis and output.
TIME_SERIES_ROUND_DECIMALS = 2


# ==========================================
# 1. 自动识别列名
# ==========================================
def find_time_columns(df: pd.DataFrame) -> List[str]:
    time_cols = [c for c in df.columns if str(c).strip().startswith("D")]
    if not time_cols:
        raise ValueError("未找到 D 开头的时间序列列。请确认 CSV 中包含 DYYYYMMDD 格式列。")
    try:
        time_cols = sorted(time_cols, key=lambda x: pd.to_datetime(str(x)[1:], format="%Y%m%d"))
    except Exception:
        pass
    return time_cols


def find_first_existing_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_to_col = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_to_col:
            return lower_to_col[name.lower()]
    return None


def infer_years_from_time_columns(time_cols: List[str]) -> float:
    """根据 DYYYYMMDD 列估算监测时长，失败则按 12 天间隔估算。"""
    if len(time_cols) < 2:
        return 1.0
    try:
        dates = pd.to_datetime([str(c)[1:] for c in time_cols], format="%Y%m%d")
        days = (dates[-1] - dates[0]).days
        return max(days / 365.25, 1e-6)
    except Exception:
        # 默认 12 天重访
        return max((len(time_cols) - 1) * 12.0 / 365.25, 1e-6)


# ==========================================
# 2. 核心指标计算
# ==========================================
def round_time_series_columns(chunk: pd.DataFrame, time_cols: List[str]) -> None:
    chunk[time_cols] = chunk[time_cols].apply(pd.to_numeric, errors="coerce").round(
        TIME_SERIES_ROUND_DECIMALS
    )


def compute_linear_slope_per_year(X: np.ndarray, years: float) -> np.ndarray:
    """
    向量化最小二乘线性斜率，输出单位约为 mm/yr。
    X: [n_points, T]
    """
    X = X.astype(np.float32, copy=False)
    n, t = X.shape
    x = np.linspace(0.0, years, t, dtype=np.float32)
    x_mean = np.mean(x)
    x_centered = x - x_mean
    denom = np.sum(x_centered ** 2) + 1e-8

    y_mean = np.nanmean(X, axis=1, keepdims=True)
    X_filled = np.where(np.isfinite(X), X, y_mean)
    X_centered = X_filled - np.mean(X_filled, axis=1, keepdims=True)
    slope = np.sum(X_centered * x_centered.reshape(1, -1), axis=1) / denom
    return slope.astype(np.float32)


def compute_edge_cumulative(X: np.ndarray, edge_n: int = 5) -> np.ndarray:
    """用后 edge_n 期中位数 - 前 edge_n 期中位数表示累计趋势，降低噪声影响。"""
    edge_n = max(1, min(edge_n, X.shape[1] // 2))
    start_med = np.nanmedian(X[:, :edge_n], axis=1)
    end_med = np.nanmedian(X[:, -edge_n:], axis=1)
    return (end_med - start_med).astype(np.float32)


def sign_positive(values: np.ndarray) -> np.ndarray:
    return values > 0 if UPLIFT_IS_POSITIVE else values < 0


def signed_values(values: np.ndarray) -> np.ndarray:
    """统一为：抬升方向为正。"""
    return values if UPLIFT_IS_POSITIVE else -values



# ==========================================
# 3. 纯噪声点提取与噪声水平统计
# ==========================================
def plot_noise_std_histogram(
    std_values: np.ndarray,
    output_svg: str,
    bins: int = NOISE_HIST_BINS,
) -> None:
    """绘制纯噪声点时序标准差直方图，并导出 SVG/PDF/PNG。"""
    if std_values.size == 0:
        print("未提取到纯噪声点，跳过噪声直方图绘制。")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from insar_figure_style import PALETTE, save_figure, style_axes
    except ImportError as exc:
        raise ImportError(
            "绘制噪声直方图需要 matplotlib。请先安装：pip install matplotlib"
        ) from exc

    median_sigma = float(np.nanmedian(std_values))
    mean_sigma = float(np.nanmean(std_values))

    os.makedirs(os.path.dirname(output_svg) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(std_values, bins=bins, color=PALETTE["blue"], edgecolor="white", alpha=0.86)
    ax.axvline(
        median_sigma,
        color=PALETTE["gold"],
        linestyle="--",
        linewidth=1.6,
        label=f"中位数 σ = {median_sigma:.2f} mm",
    )
    ax.axvline(
        mean_sigma,
        color=PALETTE["green"],
        linestyle="-.",
        linewidth=1.6,
        label=f"均值 σ = {mean_sigma:.2f} mm",
    )

    ax.set_title("纯噪声点时序标准差分布")
    ax.set_xlabel("单点时序标准差 σ (mm)")
    ax.set_ylabel("点数")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output_svg)
    plt.close(fig)

    print(f"噪声标准差直方图已保存为: {output_svg}")

def pure_noise_analysis_csv(
    input_csv: str,
    output_noise_csv: str,
    output_noise_hist_svg: str,
    chunksize: int = CHUNKSIZE,
) -> None:
    """
    独立提取纯噪声点并计算噪声标准差。

    该函数与 filter_csv 的筛选结果没有耦合关系：
    - 它不会改变保留点/剔除点输出；
    - 它只用于估计当前数据的噪声水平，便于模拟数据加噪声或解释模型结果。
    """
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入文件: {input_csv}")

    os.makedirs(os.path.dirname(output_noise_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(output_noise_hist_svg) or ".", exist_ok=True)
    if os.path.exists(output_noise_csv):
        os.remove(output_noise_csv)

    print("\n" + "=" * 80)
    print("▶ 开始处理 [1/2]: 纯噪声分析与统计")
    print(f"输入文件: {input_csv}")
    print(f"纯噪声点输出: {output_noise_csv}")
    print(f"噪声直方图输出: {output_noise_hist_svg}")
    print(
        f"纯噪声阈值: |Vel/斜率| < {NOISE_VEL_MAX} mm/yr, "
        f"coherence > {NOISE_COH_MIN}, "
        f"时序范围在 [-{NOISE_TS_BOUND}, {NOISE_TS_BOUND}] mm"
    )
    print("=" * 80)

    first_noise = True
    time_cols = None
    years = None
    coherence_col = None
    vel_col = None
    all_std_values = []

    total_points = 0
    noise_points = 0
    chunk_count = 0
    start_time = time.time()

    reader = pd.read_csv(input_csv, chunksize=chunksize)

    for chunk_idx, chunk in enumerate(reader, start=1):
        chunk_count = chunk_idx
        chunk.columns = chunk.columns.str.strip()

        if time_cols is None:
            time_cols = find_time_columns(chunk)
            years = infer_years_from_time_columns(time_cols)
            coherence_col = find_first_existing_column(
                chunk,
                ["coherence", "coh", "mean_coh", "avg_coh", "gamma", "corr"],
            )
            vel_col = find_first_existing_column(
                chunk,
                ["Vel", "vel", "Velocity", "velocity", "V_LOS", "v_los", "vlos", "mean_velocity"],
            )
            print(f"[*] 识别到时间列: {len(time_cols)} 期，监测时长约 {years:.2f} 年")
            print(f"[*] 相干性列: {coherence_col if coherence_col else '未找到，将跳过相干性条件'}")
            print(f"[*] 速度列: {vel_col if vel_col else '未找到，将用时序线性斜率近似 Vel 条件'}")

        round_time_series_columns(chunk, time_cols)
        X = chunk[time_cols].values.astype(np.float32)

        # 1) 速度/斜率接近 0。优先使用数据中的 Vel 列；没有 Vel 时用时序线性斜率代替。
        if vel_col is not None:
            vel_or_slope = pd.to_numeric(chunk[vel_col], errors="coerce").values.astype(np.float32)
        else:
            vel_or_slope = compute_linear_slope_per_year(X, years=years)
        cond_noise_vel = np.isfinite(vel_or_slope) & (np.abs(vel_or_slope) < NOISE_VEL_MAX)

        # 2) 高相干。没有相干性列时不使用该条件，但会在日志里提示。
        if coherence_col is not None:
            coh = pd.to_numeric(chunk[coherence_col], errors="coerce").values.astype(np.float32)
            cond_noise_coh = np.isfinite(coh) & (coh > NOISE_COH_MIN)
        else:
            cond_noise_coh = np.ones(len(chunk), dtype=bool)

        # 3) 整条时序均处于较小振幅范围内，避免把真实形变点当作噪声点。
        cond_noise_ts = np.isfinite(X).all(axis=1) & ((X >= -NOISE_TS_BOUND) & (X <= NOISE_TS_BOUND)).all(axis=1)

        noise_mask = cond_noise_vel & cond_noise_coh & cond_noise_ts

        # 每个纯噪声点自身时序的标准差，反映单点时间序列噪声水平。
        std_per_point = np.nanstd(X, axis=1, ddof=1)
        std_noise = std_per_point[noise_mask]
        all_std_values.append(std_noise)

        pure_noise_df = chunk.loc[noise_mask].copy()
        pure_noise_df[NOISE_STD_COLUMN] = np.round(std_noise, 6)
        if len(pure_noise_df) > 0:
            pure_noise_df.to_csv(
                output_noise_csv,
                mode="a",
                index=False,
                header=first_noise,
                encoding="utf-8-sig",
            )
            first_noise = False

        total_points += len(chunk)
        noise_points += int(noise_mask.sum())

        elapsed = time.time() - start_time
        print(
            f"  [+] Chunk {chunk_idx}: 已处理 {total_points:,} 个点 | "
            f"纯噪声点 {noise_points:,} | 耗时 {elapsed:.1f}s"
        )

    if first_noise:
        # 没有纯噪声点时，也生成一个带表头的空 CSV，方便后续检查。
        header_cols = list(pd.read_csv(input_csv, nrows=0).columns.str.strip()) + [NOISE_STD_COLUMN]
        pd.DataFrame(columns=header_cols).to_csv(output_noise_csv, index=False, encoding="utf-8-sig")

    non_empty_std_values = [v for v in all_std_values if v.size > 0]
    if non_empty_std_values:
        std_values = np.concatenate(non_empty_std_values)
    else:
        std_values = np.array([], dtype=np.float32)

    summary_csv = os.path.splitext(output_noise_csv)[0] + "_summary.csv"
    if std_values.size > 0:
        summary = {
            "total_points": total_points,
            "pure_noise_points": int(noise_points),
            "pure_noise_percent": noise_points / max(total_points, 1) * 100.0,
            "median_sigma_mm": float(np.nanmedian(std_values)),
            "mean_sigma_mm": float(np.nanmean(std_values)),
            "std_sigma_mm": float(np.nanstd(std_values, ddof=1)) if std_values.size > 1 else 0.0,
            "q25_sigma_mm": float(np.nanpercentile(std_values, 25)),
            "q75_sigma_mm": float(np.nanpercentile(std_values, 75)),
            "chunks": chunk_count,
        }
    else:
        summary = {
            "total_points": total_points,
            "pure_noise_points": 0,
            "pure_noise_percent": 0.0,
            "median_sigma_mm": np.nan,
            "mean_sigma_mm": np.nan,
            "std_sigma_mm": np.nan,
            "q25_sigma_mm": np.nan,
            "q75_sigma_mm": np.nan,
            "chunks": chunk_count,
        }

    pd.DataFrame([summary]).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("纯噪声分析完成")
    print(f"总点数: {summary['total_points']:,}")
    print(f"纯噪声点: {summary['pure_noise_points']:,} ({summary['pure_noise_percent']:.2f}%)")
    if std_values.size > 0:
        print(f"📈 噪声中位数标准差: {summary['median_sigma_mm']:.4f} mm")
        print(f"📈 噪声平均值标准差: {summary['mean_sigma_mm']:.4f} mm")
    print(f"纯噪声点 CSV: {output_noise_csv}")
    print(f"噪声统计表: {summary_csv}")
    print("=" * 80)

    plot_noise_std_histogram(std_values, output_noise_hist_svg, bins=NOISE_HIST_BINS)

# ==========================================
# 4. 分块筛选
# ==========================================
def filter_chunk(
    chunk: pd.DataFrame,
    time_cols: List[str],
    years: float,
    coherence_col: Optional[str],
    vel_col: Optional[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    round_time_series_columns(chunk, time_cols)
    X = chunk[time_cols].values.astype(np.float32)

    slope_yr = compute_linear_slope_per_year(X, years=years)
    edge_cum = compute_edge_cumulative(X, EDGE_MEDIAN_N)

    # 统一方向：uplift_score 越大越像抬升
    slope_uplift = signed_values(slope_yr)
    cum_uplift = signed_values(edge_cum)

    # 1) 基于时序趋势的显著抬升：速度和累计量同时满足
    remove_by_ts_uplift = (slope_uplift > UPLIFT_VEL_THR_MM_YR) & (cum_uplift > UPLIFT_CUM_THR_MM)

    # 2) 基于速度列的显著抬升，如果有 Vel/velocity/vlos 列
    remove_by_vel_col = np.zeros(len(chunk), dtype=bool)
    if USE_VEL_COLUMN and vel_col is not None:
        vel = pd.to_numeric(chunk[vel_col], errors="coerce").values.astype(np.float32)
        vel_uplift = signed_values(vel)
        if VEL_FILTER_REQUIRE_CUM_UPLIFT:
            # 速度列也必须满足完整的累计抬升阈值，避免 Vel 略大但总形变量很小的稳定/弱漂移点被误删
            remove_by_vel_col = (vel_uplift > UPLIFT_VEL_THR_MM_YR) & (cum_uplift > UPLIFT_CUM_THR_MM)
        else:
            remove_by_vel_col = vel_uplift > UPLIFT_VEL_THR_MM_YR

    # 3) 低相干剔除
    remove_by_low_coh = np.zeros(len(chunk), dtype=bool)
    if coherence_col is not None:
        coh = pd.to_numeric(chunk[coherence_col], errors="coerce").values.astype(np.float32)
        remove_by_low_coh = np.isfinite(coh) & (coh < COHERENCE_MIN)

    remove_mask = remove_by_ts_uplift | remove_by_vel_col | remove_by_low_coh

    # 记录诊断指标，便于后续检查为什么被剔除
    out = chunk.copy() if KEEP_ALL_COLUMNS else chunk.drop(columns=time_cols, errors="ignore").copy()
    out["filter_slope_mm_yr"] = np.round(slope_yr, 4)
    out["filter_edge_cum_mm"] = np.round(edge_cum, 4)
    out["filter_remove_low_coh"] = remove_by_low_coh.astype(int)
    out["filter_remove_uplift_by_ts"] = remove_by_ts_uplift.astype(int)
    out["filter_remove_uplift_by_vel"] = remove_by_vel_col.astype(int)
    out["filter_uplift_score_slope_mm_yr"] = np.round(slope_uplift, 4)
    out["filter_uplift_score_cum_mm"] = np.round(cum_uplift, 4)
    out["filter_weak_uplift_not_removed"] = ((slope_uplift > UPLIFT_VEL_THR_MM_YR) & (cum_uplift > 0) & (cum_uplift <= UPLIFT_CUM_THR_MM)).astype(int)

    reason = np.full(len(out), "keep", dtype=object)
    reason[remove_by_low_coh] = "low_coherence"
    reason[remove_by_ts_uplift] = "uplift_by_timeseries"
    reason[remove_by_vel_col] = "uplift_by_velocity"
    both = remove_by_low_coh & (remove_by_ts_uplift | remove_by_vel_col)
    reason[both] = "low_coherence_and_uplift"
    out["filter_reason"] = reason

    keep_df = out.loc[~remove_mask].copy()
    removed_df = out.loc[remove_mask].copy()

    stats = {
        "total": len(chunk),
        "keep": len(keep_df),
        "removed": len(removed_df),
        "low_coherence": int(remove_by_low_coh.sum()),
        "uplift_by_timeseries": int(remove_by_ts_uplift.sum()),
        "uplift_by_velocity": int(remove_by_vel_col.sum()),
    }
    return keep_df, removed_df, stats


def filter_csv(
    input_csv: str,
    output_keep_csv: str,
    output_removed_csv: str,
    chunksize: int = CHUNKSIZE,
) -> None:
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入文件: {input_csv}")

    os.makedirs(os.path.dirname(output_keep_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(output_removed_csv) or ".", exist_ok=True)
    for p in [output_keep_csv, output_removed_csv]:
        if os.path.exists(p):
            os.remove(p)

    print("=" * 80)
    print("▶ 开始处理 [2/2]: InSAR 点筛选：剔除低相干点 + 显著抬升点")
    print(f"输入文件: {input_csv}")
    print(f"保留输出: {output_keep_csv}")
    print(f"剔除输出: {output_removed_csv}")
    print(f"相干性阈值: coherence >= {COHERENCE_MIN}")
    print(f"强抬升剔除阈值: slope/Vel > {UPLIFT_VEL_THR_MM_YR} mm/yr 且 end-start > {UPLIFT_CUM_THR_MM} mm")
    print("=" * 80)

    first_keep = True
    first_removed = True
    time_cols = None
    years = None
    coherence_col = None
    vel_col = None

    total_stats = {
        "total": 0,
        "keep": 0,
        "removed": 0,
        "low_coherence": 0,
        "uplift_by_timeseries": 0,
        "uplift_by_velocity": 0,
    }

    start_time = time.time()
    reader = pd.read_csv(input_csv, chunksize=chunksize)

    for chunk_idx, chunk in enumerate(reader, start=1):
        chunk.columns = chunk.columns.str.strip()
        if time_cols is None:
            time_cols = find_time_columns(chunk)
            years = infer_years_from_time_columns(time_cols)
            coherence_col = find_first_existing_column(
                chunk,
                ["coherence", "coh", "mean_coh", "avg_coh", "gamma", "corr"],
            )
            vel_col = find_first_existing_column(
                chunk,
                ["Vel", "vel", "Velocity", "velocity", "V_LOS", "v_los", "vlos", "mean_velocity"],
            )
            print(f"[*] 识别到时间列: {len(time_cols)} 期，监测时长约 {years:.2f} 年")
            print(f"[*] 相干性列: {coherence_col if coherence_col else '未找到，跳过相干性筛选'}")
            print(f"[*] 速度列: {vel_col if vel_col else '未找到，仅用时序趋势筛选抬升'}")

        keep_df, removed_df, st = filter_chunk(chunk, time_cols, years, coherence_col, vel_col)
        keep_df.to_csv(output_keep_csv, mode="a", index=False, header=first_keep, encoding="utf-8-sig")
        first_keep = False
        if len(removed_df) > 0:
            removed_df.to_csv(output_removed_csv, mode="a", index=False, header=first_removed, encoding="utf-8-sig")
            first_removed = False

        for k in total_stats:
            total_stats[k] += st[k]

        elapsed = time.time() - start_time
        print(
            f"  [+] Chunk {chunk_idx}: 总 {total_stats['total']:,} | "
            f"保留 {total_stats['keep']:,} | 剔除 {total_stats['removed']:,} | "
            f"耗时 {elapsed:.1f}s"
        )

    summary_csv = os.path.splitext(output_keep_csv)[0] + "_filter_summary.csv"
    summary_df = pd.DataFrame([total_stats])
    summary_df["removed_percent"] = total_stats["removed"] / max(total_stats["total"], 1) * 100.0
    summary_df["keep_percent"] = total_stats["keep"] / max(total_stats["total"], 1) * 100.0
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("筛选完成")
    print(f"总点数: {total_stats['total']:,}")
    print(f"保留点: {total_stats['keep']:,} ({total_stats['keep'] / max(total_stats['total'], 1) * 100:.2f}%)")
    print(f"剔除点: {total_stats['removed']:,} ({total_stats['removed'] / max(total_stats['total'], 1) * 100:.2f}%)")
    print(f"  低相干触发: {total_stats['low_coherence']:,}")
    print(f"  时序趋势抬升触发: {total_stats['uplift_by_timeseries']:,}")
    print(f"  速度列抬升触发: {total_stats['uplift_by_velocity']:,}")
    print(f"统计表: {summary_csv}")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser(description="Filter low-coherence and significant uplift InSAR points before deformation-pattern classification.")
    parser.add_argument("--input-csv", type=str, default=INPUT_CSV)
    parser.add_argument("--output-keep-csv", type=str, default=OUTPUT_KEEP_CSV)
    parser.add_argument("--output-removed-csv", type=str, default=OUTPUT_REMOVED_CSV)
    parser.add_argument("--output-noise-csv", type=str, default=OUTPUT_NOISE_CSV)
    parser.add_argument("--output-noise-hist-svg", type=str, default=OUTPUT_NOISE_HIST_SVG)
    parser.add_argument("--chunksize", type=int, default=CHUNKSIZE)
    parser.add_argument(
        "--skip-noise-analysis",
        action="store_true",
        help="跳过纯噪声点提取、标准差统计和 SVG 直方图输出。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if RUN_NOISE_ANALYSIS and not args.skip_noise_analysis:
        pure_noise_analysis_csv(
            input_csv=args.input_csv,
            output_noise_csv=args.output_noise_csv,
            output_noise_hist_svg=args.output_noise_hist_svg,
            chunksize=args.chunksize,
        )

    filter_csv(
        input_csv=args.input_csv,
        output_keep_csv=args.output_keep_csv,
        output_removed_csv=args.output_removed_csv,
        chunksize=args.chunksize,
    )
