# 论文流程图件（fyw0822正式口径）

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
