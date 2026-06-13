# Pipeline 目录说明

本目录只保留当前完整数据集训练流程使用的脚本。

## 当前入口

- `01_check_iupred2a.sh`：检查 IUPred2A 与 ANCHOR2 是否可调用。
- `02_rebuild_bioinf_parquet.sh`：从 `dataset_full_fixed` 重建训练 parquet。
- `04_prepare_full_dataset_runtime.sh`：生成完整数据集的 runtime IDs 与清洗摘要。
- `04b_preflight_full_dataset_training.sh`：训练前结构与热点预检。
- `04_check_runtime_summary.sh`：查看 runtime 清洗结果。
- `bioinf_pipeline_common.sh`：统一数据集、脚本和工具路径。

正式训练入口仍位于项目根目录：

```bash
sbatch 05_submit_bubble_sy_medium.sh
```

## 数据集约定

所有脚本只使用项目根目录下的 `dataset_full_fixed`。已取消
`dataset_part_2000_fixed` 和其他小规模数据集的自动回退，避免误用子集训练。

## 已知依赖

`04_prepare_full_dataset_runtime.sh` 和
`04b_preflight_full_dataset_training.sh` 的自动重建分支会调用项目根目录下的：

- `prepare_runtime_training_assets.py`
- `preblacklist_structurally_invalid_examples.py`

当前工作区没有这两个脚本。已有 runtime/preflight 摘要可供训练脚本复用，但若要从零
重建这些产物，需要从此前训练环境恢复这两个工具。
