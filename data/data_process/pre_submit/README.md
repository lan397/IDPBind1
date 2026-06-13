# 数据处理与加载流程

## 目录与输入输出

- 输入目录默认是 `dataset_backup`
  - `IDR_PDBs/*.json` 标注文件
  - `Combined_PDBs/*.cif` 结构文件
  - `Mapped_PDBs/*.tsv` 映射文件
  - `Uniprot_seq.json`、`Disobind_Uniprot_seq.json` 元数据
- 输出目录
  - `dataset_filter` 过滤后的子集
  - `dataset` 训练用数据集与 parquet

## 脚本说明与顺序

1. `1_data_label.py`
   - 读取 `dataset_backup/IDR_PDBs/*.json`
   - 统计 prot1/prot2 组合类型
   - 输出 `dataset_filter/data_label.json`
2. `2_data_filter.py`
   - 过滤规则：prot1/prot2 均非空
   - `--overlap_policy` 可选 `skip` 或 `move_to_prot1`
   - `--require_single_chain_binder {0,1}` 控制是否只保留单链 binder
   - 输出 `dataset_filter` 子集（IDR_PDBs/Combined_PDBs/Mapped_PDBs 以及 summary）
3. `4_refresh_mmcif_and_make_parquet.py`
   - 下载官方 mmCIF 替换本地 cif
   - 使用 AtomWorks parse 重新解析
   - 在所有可用 assemblies 中选择真正能形成 prot1/prot2 界面的装配
   - 过滤到界面链，生成 `dataset/interfaces_df_train.parquet`
4. `5_make_strict_parquet.py`
   - 依赖 `dataset/strict_trainable_examples.json`
   - 支持 `success/failed`、`example_ids` 或纯列表三种 strict 输入
   - 生成 `dataset/interfaces_df_train_strict.parquet`
   - 同步输出 strict summary，记录 `mapped_success_count` 与 `unmatched_success_count`

`3_make_interface_parquet.py` 是早期版本的 parquet 生成逻辑，仅使用本地 cif，不自动刷新 mmCIF。

## 一键复现脚本

在仓库根目录执行：

```bash
bash data/data_process/pre_submit/run_pipeline.sh
```

可通过环境变量重定向路径或 Python 命令：

```bash
DATASET_BASE=/path/to/dataset_backup \
FILTER_DIR=/path/to/dataset_filter \
DATASET_DIR=/path/to/dataset \
PYTHON_CMD="conda run -n foundry python" \
bash data/data_process/pre_submit/run_pipeline.sh
```

## 训练加载路径

- 训练 parquet 默认位于 `dataset/interfaces_df_train.parquet`
- 严格过滤 parquet 默认位于 `dataset/interfaces_df_train_strict.parquet`
- v7 训练默认优先从 `dataset_part2` 读取 clean parquet 与 split ids
- v7 训练入口默认使用双验证集：`val_dev + val_strict`
- 配置引用在：
  - `models/rfd3/configs/datasets/idp_binder.yaml`
  - `models/rfd3/configs/datasets/val/idp_binder_interface.yaml`
  - `models/rfd3/configs/datasets/idp_binder_v7.yaml`

## 数据集可训练性审查与结论

### 1) 是否确保是 IDP + binder 的复合物并可用于训练
- 真实 IDP/binder 标注依赖输入的 `IDR_PDBs/*.json`，脚本不会改变该标注，仅基于标注进行筛选
- `2_data_filter.py` 只保留 prot1 与 prot2 都非空的条目；对 overlap 样本可选择跳过或并回 prot1，且可配置是否要求 prot2 为单链
- `4_refresh_mmcif_and_make_parquet.py` 仅保留 prot1/prot2 相关链，并要求两侧存在界面残基，避免非相互作用复合体进入训练
- 训练目标是以复合物结构为监督，学习生成 binder 结构；IDP 底物序列与结构来自原始标注与 mmCIF
- 结论：在 “标注可信” 的前提下，筛选与界面约束确保数据为 IDP/binder 复合体，可用于训练 IDP binder 设计模型

### 2) 是否破坏数据集信息、是否可被 RFdiffusion3 正确识别
- `4_refresh_mmcif_and_make_parquet.py` 用官方 mmCIF 替换本地 cif，避免格式差异导致解析失败，不改动 IDR 标注
- AtomWorks `parse` 会补全缺失原子并加注释，确保 RFD3 训练所需的原子/链信息完整；当前脚本优先保留真实 metadata，并基于界面有效性选择 assembly
- 生成的 parquet 字段与 `InterfacesDFParser` 所需字段一致，加载路径由 `paths/data/idp_binder.yaml` 统一管理
- `example_id` 已按花括号格式生成（`{['interface']}{pdb_id}{assembly_id}{['pn1','pn2']}`），避免旧式下划线 id 与新解析器冲突
- 若提供 `strict_trainable_examples.json`，`5_make_strict_parquet.py` 会保证 strict parquet 与训练管线一致，并保留 unmatched success 审计信息
- 结论：数据处理不会修改原始标注，只对结构来源与格式做规范化，且输出与 RFdiffusion3 的数据加载协议一致

### 已知前提与约束
- 该流程不验证 “生物学功能真实性”，依赖原始 IDR 标注与结构数据的可信度
- 训练是否能覆盖所有 IDP 无序片段取决于界面残基过滤策略与输入结构质量

## 进一步检查步骤

### 如何验证标注可信度
- 统计 prot1/prot2 的链级覆盖情况，确认所有样本均有明确的 prot1/prot2 链集
- 抽样核对：在 `dataset_filter/IDR_PDBs` 中随机抽取若干条目，与 `Combined_PDBs/*.cif` 的链 ID 对齐，确认链标注与结构一致
- 统计 prot1/prot2 的链类型与数量分布，确认 prot2 单链约束不会过滤掉关键样本
- 检查重叠链移动日志（`filter_summary.json` 的 overlap_moved），确保重叠处理符合预期

### 如何统计可训练样本覆盖度
- 统计 `interfaces_df_train.parquet` 行数与唯一 pdb_id 数量，评估界面筛选后样本规模
- 若存在 `strict_trainable_examples.json`，统计其 success/failed 比例，并与 parquet 行数对比
- 统计训练 parquet 中 `pn_unit_1_iid`/`pn_unit_2_iid` 的分布，确认接口对覆盖充分
- 在训练前运行一次数据集加载与单批次 pipeline，确认无格式与解析异常

### 可直接运行的检查脚本
- 运行：

```bash
python data/data_process/pre_submit/6_check_dataset.py
```

- 指定路径与抽样数量：

```bash
python data/data_process/pre_submit/6_check_dataset.py \
  --dataset_filter ./dataset_filter \
  --dataset_dir ./dataset \
  --sample_n 20 \
  --output_dir ./dataset_check
```

- 输出文件：
  - `dataset_check/dataset_check_report.json`
  - `dataset_check/sample_checklist.csv`
