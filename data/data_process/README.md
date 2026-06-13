# data_process 目录说明

本目录下的脚本按使用场景分成两类：

## 1) `in_job/`（提交训练作业后自动调用）

这类脚本会在 `train.sh` 启动后执行，用于在每次作业的 `RUN_DIR` 下生成训练/验证划分产物（推荐输出为 `train_ids.json/val_ids.json`），然后由训练脚本加载。

- `in_job/7_prepare_train_val_for_training.py`：单次 8:2（或 `val_ratio`）切分
- `in_job/8_prepare_kfold_for_training.py`：K-fold / Group K-fold 切分

## 2) `pre_submit/`（训练前离线数据构建/清洗/可视化）

这类脚本通常在提交训练作业之前单独运行，用于从原始结构文件构建 parquet、做过滤与质量检查，以及生成数据集统计图。

- `pre_submit/*.py`：数据构建/过滤/检查
- `pre_submit/slurm/`：SLURM pipeline 脚本
- `pre_submit/visualization/`：数据统计与可视化脚本
- `pre_submit/logs/`：历史运行日志/错误输出

