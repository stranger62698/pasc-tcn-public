# 数据说明

## 真实标注数据

文件：`real6_near300_per_class_sg_verified_deduplicated.csv`

- 总数：1742条。
- 时间序列长度：248期。
- 类别数：6类。
- 类别数量：稳定300、线性297、分段281、减速297、加速293、未定义274。
- 重复坐标：0条；速度、相干性均无缺失。

候选标签只提供类别，最终记录按照坐标与SG处理后的真实点表匹配，并继承真实点的`fid`、坐标、速度、相干性和完整时间序列。详细检查见`real_dataset_audit.json`。

## 真实监测点pre-SG与SG全量表

- `Filtered_subsidence_candidates_pre_sg_755780.csv`：质量筛选后的755780条pre-SG监测点，约969 MB，SHA-256记录于`PACKAGE_MANIFEST.json`。
- `SG_Filtered_subsidence_candidates_full_755780.csv`：对应的755780条SG全量监测点，248期，约1.13 GB。

两个表以`fid`对应，后者与fyw0717正式step03输出SHA-256完全一致。pre-SG表用于严格复现SG处理和论文前后效果图；全量推理直接使用SG表。

## 模拟预训练数据

- `simulated_insar_20000_physics_v3_raw.csv`：20000条含噪raw模拟样本。
- `SG_simulated_insar_20000_physics_v3.csv`：对应的SG模拟样本，正式预训练输入。

两者均为248期，包含稳定、线性、分段、减速和加速5类，每类4000条。形变主体由物理规则生成；噪声只采用标准差5 mm的独立高斯白噪声。模拟域没有可信地理坐标，因此预训练只迁移时间编码器与物理特征编码器。详细检查见`simulation_dataset_audit.json`。

## 论文图件数据链

`code/generate_paper_workflow_figures.py`使用上述两组raw/SG表生成模拟与真实SG效果图，并使用`results/04_m1_m4/`中的正式history和confusion CSV生成预训练/迁移学习图。图件源数据和代表样本选择表保存在`results/10_paper_workflow_figures/`。

## 完整性

全部大型CSV通过GitHub Release的无损`tar.zst`数据包发布。文件大小、SHA-256和关键行数记录在`PACKAGE_MANIFEST.json`，可运行：

```bash
python scripts/verify_data.py --include-results
```
