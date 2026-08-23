# -*- coding: utf-8 -*-
"""
2moni_rule_based_v2.py

面向 InSAR 形变模式识别的规则约束模拟数据生成脚本。

核心改动：
1) 不再让 Piecewise / Accelerating / Decelerating 只依赖直觉曲线；
2) 用“可执行判定标准”定义五类模拟样本；
3) Piecewise 强调“突变点 + 段内近似线性 + 段间斜率突变”；
4) Accelerating / Decelerating 强调“连续平滑的速率变化”，避免和 Piecewise 过度重叠；
5) 输出 Label、Subtype、断点、前/中/后段斜率等元信息，方便检查模拟规则是否合理。

五类标签：
0 Stable
1 Linear
2 Piecewise
3 Decelerating
4 Accelerating

建议流程：
1. 运行本脚本生成 simulated_insar_30000_rule_based.csv；
2. 如果你的训练流程需要 SG 后数据，则再用 SG.py 对这个模拟 CSV 做滤波；
3. 用 3train_models.py 重新预训练 TCN / BiLSTM / Transformer；
4. 用 4finetune.py 微调真实数据。
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from insar_figure_style import CLASS_ZH, PALETTE, save_figure, style_axes

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_ROOT = os.environ.get("FYW_OUTPUT_ROOT", os.path.join(PROJECT_ROOT, "output"))
STEP_OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "step02_simulation")

# ==============================
# 0. 全局参数
# ==============================
RANDOM_SEED = 42
T = 248
START_DATE = "2017-03-22"
FREQ_DAYS = 12
DAYS_PER_YEAR = 365.25
STEPS_PER_YEAR = DAYS_PER_YEAR / FREQ_DAYS

# 你的纯噪声点估计值可以填在这里，例如 3.8 或 4.6
NOISE_STD = 4.0

# 每类中用于制造真实边界模糊的样本比例。只改变趋势形态，不改变 NOISE_STD。
OVERLAP_RATIO = 0.25

TOTAL_SAMPLES = 30000
OUTPUT_CSV = os.path.join(STEP_OUTPUT_DIR, "simulated_insar_30000.csv")
OUTPUT_PLOT_DIR = os.path.join(STEP_OUTPUT_DIR, "simulated_plots_rule_based")
SAMPLES_PER_CLASS_TO_PLOT = 30


# ==============================
# 1. 基础工具函数
# ==============================
def mmyr_to_step_slope(v_mm_yr: float) -> float:
    """mm/year -> mm/epoch，默认 12 天一景。"""
    return v_mm_yr / STEPS_PER_YEAR


def step_slope_to_mmyr(k_step: float) -> float:
    """mm/epoch -> mm/year。"""
    return k_step * STEPS_PER_YEAR


def linear_slope_mm_yr(y: np.ndarray, start: int = None, end: int = None) -> float:
    """计算指定片段的线性斜率，单位 mm/year。"""
    if start is None:
        start = 0
    if end is None:
        end = len(y)
    yy = np.asarray(y[start:end], dtype=float)
    if len(yy) < 3:
        return np.nan
    x = np.arange(len(yy), dtype=float)
    k, _ = np.polyfit(x, yy, 1)
    return step_slope_to_mmyr(k)


def r2_score(y: np.ndarray, y_fit: np.ndarray) -> float:
    """简单 R²。"""
    y = np.asarray(y, dtype=float)
    y_fit = np.asarray(y_fit, dtype=float)
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot < 1e-10:
        return 1.0 if ss_res < 1e-10 else 0.0
    return 1.0 - ss_res / ss_tot


def linear_fit_r2(y: np.ndarray) -> float:
    x = np.arange(len(y), dtype=float)
    k, b = np.polyfit(x, y, 1)
    return r2_score(y, k * x + b)


def quadratic_fit_r2(y: np.ndarray) -> float:
    x = np.linspace(0, 1, len(y))
    coef = np.polyfit(x, y, 2)
    y_fit = np.polyval(coef, x)
    return r2_score(y, y_fit)


def make_piecewise_trend(T: int, breakpoints, slopes_mm_yr, offsets=None) -> np.ndarray:
    """
    生成连续分段线性曲线。
    breakpoints: 例如 [90] 或 [70, 170]
    slopes_mm_yr: 每段斜率，单位 mm/year，长度 = 段数
    offsets: 可选，断点后的微小台阶偏移；默认不加台阶，保持连续。
    """
    if offsets is None:
        offsets = [0.0] * len(breakpoints)
    breakpoints = list(breakpoints)
    cuts = [0] + breakpoints + [T]
    trend = np.zeros(T, dtype=float)
    current_value = 0.0

    for i in range(len(cuts) - 1):
        s, e = cuts[i], cuts[i + 1]
        k = mmyr_to_step_slope(slopes_mm_yr[i])
        local_t = np.arange(e - s)
        segment = current_value + k * local_t
        trend[s:e] = segment
        current_value = segment[-1] if len(segment) else current_value
        if i < len(offsets):
            current_value += offsets[i]
    return trend - trend[0]


def describe_trend(trend: np.ndarray, label_id: int, label_name: str, subtype: str,
                   break1=-1, break2=-1, rule="") -> dict:
    """输出每条模拟曲线的规则元信息。"""
    n = len(trend)
    early = linear_slope_mm_yr(trend, 0, n // 3)
    middle = linear_slope_mm_yr(trend, n // 3, 2 * n // 3)
    late = linear_slope_mm_yr(trend, 2 * n // 3, n)
    global_slope = linear_slope_mm_yr(trend)
    total_def = float(trend[-1] - trend[0])
    lin_r2 = linear_fit_r2(trend)
    quad_r2 = quadratic_fit_r2(trend)

    return {
        "Label_ID": int(label_id),
        "Label_Name": label_name,
        "Subtype": subtype,
        "Break1_Index": int(break1),
        "Break2_Index": int(break2),
        "Total_Deformation_mm": round(total_def, 4),
        "Global_Slope_mm_yr": round(global_slope, 4),
        "Early_Slope_mm_yr": round(early, 4),
        "Middle_Slope_mm_yr": round(middle, 4),
        "Late_Slope_mm_yr": round(late, 4),
        "Late_minus_Early_Slope_mm_yr": round(late - early, 4),
        "Linear_R2_clean": round(lin_r2, 5),
        "Quadratic_R2_clean": round(quad_r2, 5),
        "Rule_Description": rule,
    }


# ==============================
# 2. 模拟器主体
# ==============================
class InSARDataSimulator:
    def __init__(self, T=248, noise_std=3.8, overlap_ratio=0.25, seed=None):
        self.T = int(T)
        self.time_steps = np.arange(self.T)
        self.noise_std = float(noise_std)
        self.overlap_ratio = float(np.clip(overlap_ratio, 0.0, 0.5))
        if seed is not None:
            np.random.seed(seed)

    def _add_noise(self, trend: np.ndarray):
        """添加高斯白噪声；第一期作为 InSAR 参考期，噪声固定为 0。"""
        trend = np.asarray(trend, dtype=float)
        trend = trend - trend[0]
        noise = np.random.normal(0, self.noise_std, self.T)
        noise[0] = 0.0
        noisy = trend + noise
        return noisy.astype(np.float32), trend.astype(np.float32)

    def _use_boundary_sample(self, boundary=None) -> bool:
        if boundary is not None:
            return bool(boundary)
        return bool(np.random.rand() < self.overlap_ratio)

    @staticmethod
    def _finish_meta(meta: dict, is_boundary: bool, overlap_with: str = "") -> dict:
        meta["Boundary_Sample"] = int(is_boundary)
        meta["Overlap_With"] = overlap_with if is_boundary else ""
        return meta

    # --------------------------
    # 0 Stable
    # --------------------------
    def generate_stable(self, boundary=None):
        """
        稳定型：整体无持续单向形变。
        可执行规则：
        - |global slope| 通常 < 1.2 mm/year；
        - 累计趋势量接近 0；
        - 主要波动来自噪声。
        """
        is_boundary = self._use_boundary_sample(boundary)
        if is_boundary:
            # 稳定-弱线性边界：真实稳定点常带轻微漂移，容易与弱线性混淆。
            # 但 2017-2025 全时段累计趋势应控制在约 25 mm 内，作为稳定与弱线性的边界样本。
            k_mm_yr = np.random.choice([-1, 1]) * np.random.uniform(0.8, 3.0)
            subtype = "boundary_weak_linear_drift"
            rule = "stable-linear boundary; weak persistent drift; total trend usually within 25 mm"
            overlap_with = "Linear"
        else:
            # 加一个极弱漂移，避免模型只学到完全水平线，但仍严格属于稳定。
            k_mm_yr = np.random.uniform(-1.0, 1.0)
            subtype = "near_zero_trend"
            rule = "|global_slope| < 1.0 mm/yr; no persistent deformation"
            overlap_with = ""
        trend = mmyr_to_step_slope(k_mm_yr) * self.time_steps
        noisy, clean = self._add_noise(trend)
        meta = describe_trend(
            clean, 0, "Stable", subtype,
            rule=rule
        )
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap_with)

    # --------------------------
    # 1 Linear
    # --------------------------
    def generate_linear(self, boundary=None):
        """
        线性沉降型：整段斜率近似恒定，线性拟合优度高。
        可执行规则：
        - global slope < -2.5 mm/year；
        - early/middle/late slope 差异较小；
        - 不设置断点，不设置连续曲率。
        """
        is_boundary = self._use_boundary_sample(boundary)
        if is_boundary:
            subtype = np.random.choice(["boundary_near_stable", "boundary_weak_accel", "boundary_weak_decel"],
                                       p=[0.45, 0.30, 0.25])
            x = np.linspace(0, 1, self.T)
            if subtype == "boundary_near_stable":
                k_mm_yr = np.random.uniform(-4.0, -1.3)
                trend = mmyr_to_step_slope(k_mm_yr) * self.time_steps
                overlap_with = "Stable"
            else:
                # 线性-加/减速边界：整体仍近似线性，但含很弱曲率。
                k_mm_yr = np.random.uniform(-16, -5)
                curve_amp = np.random.uniform(4, 14)
                base = mmyr_to_step_slope(k_mm_yr) * self.time_steps
                if subtype == "boundary_weak_accel":
                    trend = base - curve_amp * (x ** 2 - x.mean() ** 2)
                    overlap_with = "Accelerating"
                else:
                    trend = base - curve_amp * (1.0 - np.exp(-2.0 * x)) / (1.0 - np.exp(-2.0))
                    overlap_with = "Decelerating"
            rule = "linear boundary sample; weak slope or weak curvature overlaps neighboring classes"
        else:
            subtype = np.random.choice(["mild_linear", "moderate_linear", "strong_linear"], p=[0.35, 0.45, 0.20])
            if subtype == "mild_linear":
                k_mm_yr = np.random.uniform(-8, -3.0)
            elif subtype == "moderate_linear":
                k_mm_yr = np.random.uniform(-20, -8)
            else:
                k_mm_yr = np.random.uniform(-40, -20)
            trend = mmyr_to_step_slope(k_mm_yr) * self.time_steps
            overlap_with = ""
            rule = "single constant negative slope; high linear R2; no breakpoint"
        noisy, clean = self._add_noise(trend)
        meta = describe_trend(
            clean, 1, "Linear", subtype,
            rule=rule
        )
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap_with)

    # --------------------------
    # 2 Piecewise
    # --------------------------
    def generate_piecewise_linear(self, boundary=None):
        """
        分段线性型：重点是“明确变化点 + 段内近似线性 + 段间斜率突变”。

        和 Accelerating / Decelerating 的区别：
        - Piecewise 的速率变化是突变式 regime shift；
        - Accelerating / Decelerating 的速率变化是连续平滑变化。
        """
        is_boundary = self._use_boundary_sample(boundary)
        if is_boundary:
            subtype = np.random.choice(
                [
                    "boundary_delayed_drop_plateau",
                    "boundary_two_drop_plateau",
                    "boundary_slope_change_to_consolidation",
                ],
                p=[0.45, 0.30, 0.25],
            )
            overlap_with = "Decelerating"

            if subtype == "boundary_delayed_drop_plateau":
                # 对应海口局部工程/填筑区常见形态：前期稳定，某阶段快速沉降，后期平台。
                t1 = np.random.randint(int(0.36 * self.T), int(0.58 * self.T))
                t2 = np.random.randint(int(0.62 * self.T), int(0.82 * self.T))
                breakpoints = [t1, t2]
                break1, break2 = t1, t2
                slopes = [
                    np.random.uniform(-2.0, 0.8),
                    np.random.uniform(-45, -18),
                    np.random.uniform(-3.0, 1.5),
                ]
                offsets = [np.random.uniform(-2.0, 1.0), np.random.uniform(-2.0, 2.0)]
            elif subtype == "boundary_two_drop_plateau":
                # 两次施工/固结阶段下沉，中间短平台，整体看起来也像快速减速收敛。
                t1 = np.random.randint(int(0.30 * self.T), int(0.48 * self.T))
                t2 = np.random.randint(int(0.52 * self.T), int(0.68 * self.T))
                t3 = np.random.randint(int(0.72 * self.T), int(0.86 * self.T))
                breakpoints = [t1, t2, t3]
                break1, break2 = t1, t3
                slopes = [
                    np.random.uniform(-3.0, 1.0),
                    np.random.uniform(-38, -16),
                    np.random.uniform(-8, 0.5),
                    np.random.uniform(-3.0, 1.5),
                ]
                offsets = [np.random.uniform(-2, 1), np.random.uniform(-2, 1), np.random.uniform(-1.5, 2)]
            else:
                t1 = np.random.randint(int(0.24 * self.T), int(0.50 * self.T))
                breakpoints = [t1]
                break1, break2 = t1, -1
                k1 = np.random.uniform(-30, -12)
                k2 = np.random.uniform(-6, 1.5)
                slopes = [k1, k2]
                offsets = [np.random.uniform(-1.5, 1.5)]

            trend = make_piecewise_trend(self.T, breakpoints, slopes, offsets=offsets)
            # 后期轻微回弹/抬升常见于截图中的平台段，幅度控制很小，避免变成未定义。
            if np.random.rand() < 0.35:
                tail = np.linspace(0, 1, self.T)
                trend += np.where(tail > 0.70, np.random.uniform(2, 8) * (tail - 0.70) / 0.30, 0.0)
            noisy, clean = self._add_noise(trend)
            meta = describe_trend(
                clean, 2, "Piecewise", subtype, break1=break1, break2=break2,
                rule="piecewise-decelerating boundary; staged rapid settlement followed by plateau"
            )
            return noisy, clean, self._finish_meta(meta, is_boundary, overlap_with)

        subtype = np.random.choice(
            [
                "stable_to_subsidence",
                "subsidence_to_stable",
                "slow_to_fast_abrupt",
                "fast_to_slow_abrupt",
                "three_stage_settlement",
            ],
            p=[0.20, 0.25, 0.25, 0.20, 0.10],
        )

        # 断点尽量避开两端，保证每段都有足够长度。
        if subtype in ["stable_to_subsidence", "subsidence_to_stable", "slow_to_fast_abrupt", "fast_to_slow_abrupt"]:
            t1 = np.random.randint(int(0.30 * self.T), int(0.72 * self.T))
            breakpoints = [t1]
            break1, break2 = t1, -1

            if subtype == "stable_to_subsidence":
                slopes = [np.random.uniform(-1.0, 1.0), np.random.uniform(-28, -8)]
            elif subtype == "subsidence_to_stable":
                slopes = [np.random.uniform(-30, -8), np.random.uniform(-2.0, 1.0)]
            elif subtype == "slow_to_fast_abrupt":
                k1 = np.random.uniform(-8, -3.0)
                k2 = k1 - np.random.uniform(10, 28)
                slopes = [k1, k2]
            else:  # fast_to_slow_abrupt
                k1 = np.random.uniform(-35, -15)
                k2 = np.random.uniform(-7, -1.5)
                slopes = [k1, k2]

            # 允许少量施工/参考点引起的台阶，但不宜太大，否则会变成异常跳变。
            offsets = [np.random.uniform(-3, 3)]
            trend = make_piecewise_trend(self.T, breakpoints, slopes, offsets=offsets)

        else:
            t1 = np.random.randint(int(0.20 * self.T), int(0.38 * self.T))
            t2 = np.random.randint(int(0.60 * self.T), int(0.82 * self.T))
            breakpoints = [t1, t2]
            break1, break2 = t1, t2
            # 三阶段：稳定/慢沉降 -> 明显沉降 -> 趋稳/慢沉降
            slopes = [
                np.random.uniform(-3.0, 0.5),
                np.random.uniform(-32, -12),
                np.random.uniform(-5, 0.5),
            ]
            offsets = [np.random.uniform(-2, 2), np.random.uniform(-2, 2)]
            trend = make_piecewise_trend(self.T, breakpoints, slopes, offsets=offsets)

        noisy, clean = self._add_noise(trend)
        meta = describe_trend(
            clean, 2, "Piecewise", subtype, break1=break1, break2=break2,
            rule="abrupt breakpoint(s); segment-wise linear; adjacent segment slope difference is large"
        )
        return noisy, clean, self._finish_meta(meta, is_boundary, "")

    # --------------------------
    # 3 Decelerating
    # --------------------------
    def generate_decelerating_subsidence(self, boundary=None):
        """
        减速沉降型：初期沉降快，后期逐渐趋稳，速率连续变小。
        可执行规则：
        - early slope 更负，late slope 接近 0；
        - 不设置明确突变点；
        - 更符合软土主固结后期收敛形态。
        """
        is_boundary = self._use_boundary_sample(boundary)
        A = np.random.uniform(35, 180)          # 总沉降量 mm
        beta = np.random.uniform(2.0, 6.0)      # 越大，初期越快、后期越趋稳
        x = np.linspace(0, 1, self.T)
        if is_boundary:
            # 减速-分段边界：仍是连续收敛，但把主要沉降集中到中前期，视觉上接近分段平台。
            beta = np.random.uniform(5.0, 9.0)
            delay = np.random.uniform(0.08, 0.22)
            xx = np.clip((x - delay) / (1.0 - delay), 0.0, 1.0)
            trend = -A * (1.0 - np.exp(-beta * xx)) / (1.0 - np.exp(-beta))
            subtype = "boundary_sharp_consolidation_plateau"
            overlap_with = "Piecewise"
            rule = "decelerating-piecewise boundary; continuous but sharp consolidation to plateau"
        else:
            trend = -A * (1.0 - np.exp(-beta * x)) / (1.0 - np.exp(-beta))
            subtype = "smooth_consolidation"
            overlap_with = ""
            rule = "smoothly decreasing settlement rate; no abrupt breakpoint; late slope magnitude < early slope magnitude"

        # 可加入极弱长期线性项，使真实感更强，但不能破坏减速趋势。
        if np.random.rand() < 0.25:
            trend += mmyr_to_step_slope(np.random.uniform(-2.0, 0.0)) * self.time_steps

        noisy, clean = self._add_noise(trend)
        meta = describe_trend(
            clean, 3, "Decelerating", subtype,
            rule=rule
        )
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap_with)

    # --------------------------
    # 4 Accelerating
    # --------------------------
    def generate_accelerating_subsidence(self, boundary=None):
        """
        加速沉降型：初期平缓，后期沉降速率连续增大。
        可执行规则：
        - late slope 比 early slope 更负；
        - 速率变化是连续曲率，而不是突然换挡；
        - 不设置明确突变点。
        """
        is_boundary = self._use_boundary_sample(boundary)
        A = np.random.uniform(35, 180)          # 总沉降量 mm
        beta = np.random.uniform(1.8, 5.0)      # 越大，后期越快
        x = np.linspace(0, 1, self.T)

        # 指数型平滑加速，比单纯幂函数更接近后期加剧但无硬折点。
        if is_boundary:
            # 加速-线性边界：曲率较弱，后期变快但不夸张。
            beta = np.random.uniform(0.8, 1.8)
            trend = -A * (np.exp(beta * x) - 1.0) / (np.exp(beta) - 1.0)
            subtype = "boundary_weak_acceleration"
            overlap_with = "Linear"
            rule = "accelerating-linear boundary; weak smooth acceleration"
        else:
            trend = -A * (np.exp(beta * x) - 1.0) / (np.exp(beta) - 1.0)
            subtype = "smooth_acceleration"
            overlap_with = ""
            rule = "smoothly increasing settlement rate; no abrupt breakpoint; late slope magnitude > early slope magnitude"

        # 加一点轻微基础沉降项，使其不完全贴近 0，但仍为连续加速。
        if np.random.rand() < 0.35:
            trend += mmyr_to_step_slope(np.random.uniform(-4.0, -1.0)) * self.time_steps

        noisy, clean = self._add_noise(trend)
        meta = describe_trend(
            clean, 4, "Accelerating", subtype,
            rule=rule
        )
        return noisy, clean, self._finish_meta(meta, is_boundary, overlap_with)


# ==============================
# 3. 导出 CSV
# ==============================
def export_simulated_data_to_csv(simulator, total_samples=30000, start_date="2017-03-22",
                                 output_file="simulated_insar_30000_rule_based.csv"):
    generators = [
        simulator.generate_stable,
        simulator.generate_linear,
        simulator.generate_piecewise_linear,
        simulator.generate_decelerating_subsidence,
        simulator.generate_accelerating_subsidence,
    ]
    label_names = ["Stable", "Linear", "Piecewise", "Decelerating", "Accelerating"]
    num_classes = len(generators)
    samples_per_class = total_samples // num_classes

    print("=" * 70)
    print("开始生成规则约束模拟数据")
    print(f"T={simulator.T}, noise_std={simulator.noise_std}, total_samples={samples_per_class * num_classes}")
    print(f"每类样本数: {samples_per_class}")
    print(f"边界样本比例: {simulator.overlap_ratio:.2f}")
    print("=" * 70)

    X = []
    meta_rows = []
    clean_X = []
    boundary_count = int(round(samples_per_class * simulator.overlap_ratio))

    for label, gen_func in enumerate(generators):
        print(f"正在生成 {label} - {label_names[label]} ...")
        boundary_flags = np.array([True] * boundary_count + [False] * (samples_per_class - boundary_count))
        np.random.shuffle(boundary_flags)
        for is_boundary in boundary_flags:
            noisy, clean, meta = gen_func(boundary=bool(is_boundary))
            X.append(noisy)
            clean_X.append(clean)
            meta_rows.append(meta)

    dates = pd.date_range(start=start_date, periods=simulator.T, freq=f"{FREQ_DAYS}D")
    date_cols = [d.strftime("D%Y%m%d") for d in dates]

    meta_df = pd.DataFrame(meta_rows)
    ts_df = pd.DataFrame(np.asarray(X), columns=date_cols)
    df = pd.concat([meta_df, ts_df], axis=1)

    # 为了兼容你的 3train_models.py，Label_ID 和 Label_Name 放在最前面。
    front_cols = ["Label_ID", "Label_Name", "Subtype"]
    other_meta_cols = [c for c in meta_df.columns if c not in front_cols]
    df = df[front_cols + other_meta_cols + date_cols]

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"[OK] 已保存模拟数据: {output_file}")
    print(f"数据维度: {df.shape}")

    # 额外保存每类元信息统计，方便检查生成规则。
    summary_file = output_file.replace(".csv", "_metadata_summary.csv")
    summary = df.groupby(["Label_ID", "Label_Name", "Subtype"])[[
        "Total_Deformation_mm",
        "Global_Slope_mm_yr",
        "Early_Slope_mm_yr",
        "Late_Slope_mm_yr",
        "Late_minus_Early_Slope_mm_yr",
        "Linear_R2_clean",
        "Quadratic_R2_clean",
    ]].agg(["count", "mean", "std", "min", "max"])
    summary.to_csv(summary_file, encoding="utf-8-sig")
    print(f"[OK] 已保存元信息统计: {summary_file}")

    boundary_file = output_file.replace(".csv", "_boundary_summary.csv")
    boundary_summary = (
        df.groupby(["Label_ID", "Label_Name", "Boundary_Sample", "Overlap_With"], dropna=False)
        .size()
        .reset_index(name="Count")
    )
    boundary_summary.to_csv(boundary_file, index=False, encoding="utf-8-sig")
    print(f"[OK] 已保存边界样本统计: {boundary_file}")
    return df


# ==============================
# 4. 可视化抽样
# ==============================
def plot_and_save_samples(simulator, samples_per_class=20, output_dir="simulated_plots_rule_based"):
    os.makedirs(output_dir, exist_ok=True)

    generators = {
        "0_Stable": simulator.generate_stable,
        "1_Linear": simulator.generate_linear,
        "2_Piecewise": simulator.generate_piecewise_linear,
        "3_Decelerating": simulator.generate_decelerating_subsidence,
        "4_Accelerating": simulator.generate_accelerating_subsidence,
    }

    print(f"\n开始生成抽样图，将保存至: {output_dir}")
    for label_name, gen_func in generators.items():
        class_dir = os.path.join(output_dir, label_name)
        os.makedirs(class_dir, exist_ok=True)
        for i in range(samples_per_class):
            noisy, clean, meta = gen_func()
            fig, ax = plt.subplots(figsize=(8.2, 3.8))
            ax.plot(simulator.time_steps, noisy, ".", color=PALETTE["gray"], markersize=3, alpha=0.72, label="含噪观测")
            ax.plot(simulator.time_steps, clean, "-", color=PALETTE["rose"], linewidth=1.8, label="真实趋势")

            b1 = meta.get("Break1_Index", -1)
            b2 = meta.get("Break2_Index", -1)
            if b1 is not None and b1 >= 0:
                ax.axvline(b1, color=PALETTE["gray"], linestyle="--", linewidth=1.0, label="断点" if i == 0 else None)
            if b2 is not None and b2 >= 0:
                ax.axvline(b2, color=PALETTE["gray"], linestyle="--", linewidth=1.0)

            class_zh = CLASS_ZH.get(label_name.split("_", 1)[-1], label_name)
            title = (
                f"{class_zh} | {meta['Subtype']} | "
                f"早期={meta['Early_Slope_mm_yr']:.1f}, 后期={meta['Late_Slope_mm_yr']:.1f} mm/yr"
            )
            ax.set_title(title)
            ax.set_xlabel("时间序号")
            ax.set_ylabel("形变量 (mm)")
            style_axes(ax)
            ax.legend()
            fig.tight_layout()
            save_figure(fig, os.path.join(class_dir, f"{label_name}_sample_{i + 1:02d}"), dpi=600, formats=("png",))
            plt.close(fig)
    print("[OK] 抽样图保存完成！")


# ==============================
# 5. 运行入口
# ==============================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate five-class rule-based InSAR simulation data with optional boundary-overlap samples."
    )
    parser.add_argument("--total-samples", type=int, default=TOTAL_SAMPLES, help="Total sample count across five classes.")
    parser.add_argument("--noise-std", type=float, default=NOISE_STD, help="Gaussian noise std in mm. Default keeps the measured value 4.0.")
    parser.add_argument("--overlap-ratio", type=float, default=OVERLAP_RATIO, help="Boundary sample ratio per class, recommended 0.20-0.30.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output-csv", default=OUTPUT_CSV)
    parser.add_argument("--plot-dir", default=OUTPUT_PLOT_DIR)
    parser.add_argument("--plot-samples", type=int, default=SAMPLES_PER_CLASS_TO_PLOT)
    parser.add_argument("--skip-plots", action="store_true", help="Only export CSV and metadata summaries.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    np.random.seed(args.seed)
    simulator = InSARDataSimulator(T=T, noise_std=args.noise_std, overlap_ratio=args.overlap_ratio, seed=args.seed)

    if not args.skip_plots:
        plot_and_save_samples(
            simulator=simulator,
            samples_per_class=args.plot_samples,
            output_dir=args.plot_dir,
        )

    export_simulated_data_to_csv(
        simulator=simulator,
        total_samples=args.total_samples,
        start_date=START_DATE,
        output_file=args.output_csv,
    )
