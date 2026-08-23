import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from datetime import datetime
import matplotlib.dates as mdates
import os
import random
from insar_figure_style import CLASS_ZH, PALETTE, save_figure, style_axes

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_ROOT = os.environ.get("FYW_OUTPUT_ROOT", os.path.join(PROJECT_ROOT, "output"))

# ==========================================
# 0. 配置区域 (请根据实际情况修改路径)
# ==========================================
# 【处理模拟数据】
input_file = os.path.join(OUTPUT_ROOT, "step02_simulation", "simulated_insar_30000.csv")
data_output_file = os.path.join(OUTPUT_ROOT, "step03_sg", "SG_simulated_insar_30000.csv")
plot_output_dir = os.path.join(OUTPUT_ROOT, "step03_sg", "SG_moni_points_Preview_Plots")

# # 【处理标注数据】
# input_file = r"D:\pycharm\PyCharm 2023.2.1\tsl_project\other\SG\radom_pts5000.csv"
# data_output_file = 'SG_radom_pts5000.csv'
# plot_output_dir = 'SG_radom_pts5000'

# # 【处理模拟数据】
# input_file = r"D:\pycharm\PyCharm 2023.2.1\tsl_project\other\simulated_insar_30000.csv"
# data_output_file = 'SG_simulated_insar_30000.csv'
# plot_output_dir = 'SG_moni_points_Preview_Plots'


if not os.path.exists(plot_output_dir):
    os.makedirs(plot_output_dir)

# ==========================================
# 1. 数据读取与“瘦身” (保留特定有用属性)
# ==========================================
print(f"Step 1: 正在读取数据 {input_file} ...")
df = pd.read_csv(input_file)

# 剥离列名首尾可能存在的空格
df.columns = df.columns.str.strip()

# 自动识别时间序列列
date_cols = [c for c in df.columns if str(c).startswith('D') and len(str(c)) >= 8]

# 明确只要这几个核心属性，抛弃多余列，同时保护标签列
required_meta = ['xpos', 'ypos', 'Vel', 'coherence', 'Label', 'Label_Name', 'Label_ID', 'pred_class']
meta_cols = [c for c in required_meta if c in df.columns]

print(f"  -> 将保留的核心属性列: {meta_cols}")
print(f"  -> 将过滤的多余旧列数量: {len(df.columns) - len(date_cols) - len(meta_cols)} 个")

df_meta = df[meta_cols]
df_ts_raw = df[date_cols].T  # 转置为行=时间, 列=点位

# 转换时间索引
dates = [datetime.strptime(str(c), 'D%Y%m%d') for c in date_cols]
df_ts_raw.index = pd.DatetimeIndex(dates)
df_ts_raw.columns = df.index  # 列名设为原始行号

print(f"  -> 参与滤波的数据: {len(df)} 个点，时间序列长度 {len(date_cols)} 期")

# ==========================================
# 2. 稳健核心处理 (插值 + 防空值 + SG滤波)
# ==========================================
print("Step 2: 执行稳健的 12天重采样、插值与 SG 滤波...")

# 追加 .bfill().ffill() 防止首尾存在缺失值导致滤波崩溃
df_resampled = df_ts_raw.resample('12D').interpolate(method='linear').bfill().ffill()

# 矩阵化 SG 滤波 (Window=9, Order=3)
filtered_values = savgol_filter(df_resampled.values, window_length=9, polyorder=3, axis=0)
df_filtered = pd.DataFrame(filtered_values, index=df_resampled.index, columns=df_resampled.columns)

print("  ✅ 滤波完成！")

# ==========================================
# 3. 二合一可视化绘图逻辑
# ==========================================
print("Step 3: 开始生成滤波对比图 (全局盲抽 + 按类精细检查)...")

# ---------------------------------------------------------
# 【图 A】全局随机盲抽 20 个点
# ---------------------------------------------------------
num_samples_global = min(20, df_filtered.shape[1])
sample_indices_global = random.sample(list(df_filtered.columns), num_samples_global)

fig, axes = plt.subplots(4, 5, figsize=(20, 15))
fig.suptitle("SG 滤波全局随机预览", fontsize=18, fontweight='bold')
axes = axes.flatten()

for idx, pt_idx in enumerate(sample_indices_global):
    ax = axes[idx]
    ax.scatter(df_ts_raw.index, df_ts_raw[pt_idx], color=PALETTE["gray"], s=8, alpha=0.42, label='原始观测')
    ax.plot(df_filtered.index, df_filtered[pt_idx], color=PALETTE["rose"], linewidth=2.0, label='SG 滤波')
    ax.set_title(f"行号: {pt_idx}", fontsize=9, fontweight='bold')
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.tick_params(axis='x', labelsize=9, rotation=45)
    style_axes(ax)
    if idx == 0: ax.legend(fontsize=10, loc='best')

for i in range(num_samples_global, len(axes)): axes[i].axis('off')
plt.tight_layout(rect=[0, 0, 1, 0.96])
save_path_global = os.path.join(plot_output_dir, "00_SG_Preview_Global_Random.png")
save_figure(fig, save_path_global, dpi=600)
plt.close()
print(f"  ✅ [图A] 全局随机预览图已保存: {save_path_global}")

# ---------------------------------------------------------
# 【图 B】按形变模式分类抽样
# ---------------------------------------------------------
label_col = None
for col in ['Label_Name', 'Label', 'Label_ID', 'pred_class']:
    if col in df.columns:
        label_col = col
        break

# 💡 核心修复：更新为最新的6大类别！
label_map = {0: 'Stable', 1: 'Linear', 2: 'Piecewise', 3: 'Decelerating', 4: 'Accelerating', 5: 'Undefined'}

if label_col:
    unique_labels = df[label_col].unique()
    for label in unique_labels:
        if str(label) in ['-1', '-2', 'nan', 'NaN']: continue

        label_str = label_map.get(label, str(label)) if isinstance(label, (int, float, np.integer)) else str(label)
        idx_list = df[df[label_col] == label].index.tolist()
        sample_indices_class = idx_list[:20]  # 每类抽前 20 个

        if not sample_indices_class: continue

        fig, axes = plt.subplots(4, 5, figsize=(20, 12))
        fig.suptitle(f"SG 滤波分类预览 - {CLASS_ZH.get(label_str, label_str)}", fontsize=18, fontweight='bold')
        axes = axes.flatten()

        for i, ax in enumerate(axes):
            if i < len(sample_indices_class):
                pt_idx = sample_indices_class[i]
                ax.scatter(df_ts_raw.index, df_ts_raw[pt_idx], color=PALETTE["gray"], s=8, alpha=0.42, label='原始观测')
                ax.plot(df_filtered.index, df_filtered[pt_idx], color=PALETTE["blue"], linewidth=2.0, label='SG 滤波')
                ax.set_title(f"行号: {pt_idx}", fontsize=9, fontweight='bold')
                ax.xaxis.set_major_locator(mdates.YearLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
                ax.tick_params(axis='x', labelsize=9, rotation=45)
                style_axes(ax)
                if i == 0: ax.legend(fontsize=9, loc='best')
            else:
                ax.axis('off')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        save_path_class = os.path.join(plot_output_dir, f"01_SG_Pattern_{label_str}.png")
        save_figure(fig, save_path_class, dpi=600)
        plt.close()
        print(f"  ✅ [图B] 类别 {label_str} 精细检查图已保存.")
else:
    print("  [!] 数据中未包含 Label 标签列，跳过按类精细绘图步骤。")

# ==========================================
# 4. 数据导出 (恢复原格式并极致压缩)
# ==========================================
print("Step 4: 保存最终的数据表...")

# 再次转置回来，并强制将 SG 滤波产生的小数截断为 2 位
df_final = df_filtered.T.round(2)

# 恢复列名为 DYYYYMMDD 格式
new_date_cols = [d.strftime('D%Y%m%d') for d in df_final.columns]
df_final.columns = new_date_cols

# 完美拼接：受保护的核心元数据 + 压缩后的时序序列
df_output = pd.concat([df_meta.reset_index(drop=True), df_final.reset_index(drop=True)], axis=1)

# 保存 CSV
df_output.to_csv(data_output_file, index=False, encoding='utf-8-sig')

print(f"🎉 任务完成！极致压缩版的滤波数据已保存至: {data_output_file}")
print(f"  -> 处理后表结构: {list(df_meta.columns)} + {len(new_date_cols)} 期时序序列")
