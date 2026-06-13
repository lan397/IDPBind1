import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _load_hydra_cfg(project_root, input_parquet, crop_size, datasets_config="idp_binder_v8"):
    os.environ["PROJECT_ROOT"] = project_root
    from foundry.hydra.resolvers import register_resolvers

    register_resolvers()

    from hydra import compose, initialize_config_dir

    config_dir = os.path.join(project_root, "models/rfd3/configs")
    overrides = [
        "experiment=pretrain",
        f"datasets={datasets_config}",
        "paths/data=idp_binder",
        f"datasets.crop_size={int(crop_size)}",
        f"datasets.train.pdb.sub_datasets.interface.dataset.dataset.data={input_parquet}",
        f"datasets.val.dev.dataset.dataset.data={input_parquet}",
        "+datasets.train.pdb.sub_datasets.interface.transform.crop_interface_probability=1.0",
        "+datasets.val.dev.dataset.transform.crop_interface_probability=0.0",
        "datasets.val.dev.dataset.transform.crop_contiguous_probability=1.0",
        "datasets.val.dev.dataset.transform.crop_spatial_probability=0.0",
    ]
    with initialize_config_dir(config_dir=config_dir, version_base="1.3") as _:
        cfg = compose(config_name="train", overrides=overrides)
    return cfg


def _instantiate_pandas_dataset(cfg):
    import hydra.utils

    ds_cfg = cfg.datasets.train.pdb.sub_datasets.interface.dataset.dataset
    return hydra.utils.instantiate(ds_cfg)


def _instantiate_wrapper_dataset(cfg):
    import hydra.utils

    wrapper_cfg = cfg.datasets.train.pdb.sub_datasets.interface.dataset
    return hydra.utils.instantiate(wrapper_cfg)


def _instantiate_val_wrapper_dataset(cfg):
    import hydra.utils

    wrapper_cfg = cfg.datasets.val.dev.dataset
    return hydra.utils.instantiate(wrapper_cfg)


def _split_kfold_indices(n: int, k: int, fold: int):
    if k <= 1:
        raise ValueError("k must be >= 2")
    if not (0 <= fold < k):
        raise ValueError(f"fold must be in [0, {k-1}]")

    base = n // k
    extra = n % k
    sizes = [(base + 1) if i < extra else base for i in range(k)]
    offsets = [0]
    for s in sizes[:-1]:
        offsets.append(offsets[-1] + s)

    start = offsets[fold]
    end = start + sizes[fold]
    val_idx = set(range(start, end))
    train_idx = [i for i in range(n) if i not in val_idx]
    val_idx = list(range(start, end))
    return train_idx, val_idx


def _assign_groups_to_folds(group_sizes: dict, k: int, seed: int):
    rng = np.random.RandomState(seed)
    groups = list(group_sizes.items())
    rng.shuffle(groups)
    groups.sort(key=lambda x: x[1], reverse=True)

    fold_groups = [[] for _ in range(k)]
    fold_counts = [0 for _ in range(k)]
    for g, sz in groups:
        i = min(range(k), key=lambda j: fold_counts[j])
        fold_groups[i].append(g)
        fold_counts[i] += int(sz)
    return fold_groups, fold_counts


def _split_group_kfold(df: pd.DataFrame, group_col: str, k: int, fold: int, seed: int):
    if group_col not in df.columns:
        raise ValueError(f"group_col '{group_col}' not found in dataframe")
    group_sizes = df[group_col].value_counts(dropna=False).to_dict()
    fold_groups, fold_counts = _assign_groups_to_folds(group_sizes, k=k, seed=seed)
    val_groups = set(fold_groups[fold])
    is_val = df[group_col].isin(val_groups)
    val_df = df[is_val].copy()
    train_df = df[~is_val].copy()
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), fold_counts


def _filter_df_to_success_ids(df: pd.DataFrame, success_ids: list[str]):
    if "example_id" not in df.columns:
        return df
    success_ids = set(map(str, success_ids))
    return df[df["example_id"].astype(str).isin(success_ids)].copy().reset_index(drop=True)


@dataclass
class PrecheckResult:
    success_ids: list[str]
    failed: list[dict]


def _precheck_transforms(wrapper_dataset, max_examples=None, log_every=500):
    success = []
    failed = []
    n = len(wrapper_dataset)
    if max_examples is not None:
        n = min(n, int(max_examples))

    for i in range(n):
        try:
            item = wrapper_dataset[i]
            example_id = None
            if isinstance(item, dict):
                example_id = item.get("example_id") or item.get("id")
            if example_id is None:
                example_id = str(i)
            success.append(str(example_id))
        except Exception as e:
            failed.append({"index": i, "error": repr(e)})

        if log_every and (i + 1) % int(log_every) == 0:
            print(f"precheck: {i+1}/{n} ok={len(success)} fail={len(failed)}")

    return PrecheckResult(success_ids=success, failed=failed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=os.environ.get("PROJECT_ROOT", os.getcwd()))
    parser.add_argument("--input_parquet", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--kfold", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop_size", type=int, default=384)
    parser.add_argument("--group_col", default="cluster")
    parser.add_argument("--group_kfold", action="store_true")
    parser.add_argument("--output_ids_only", action="store_true")
    parser.add_argument("--validate_transforms", action="store_true")
    parser.add_argument("--max_precheck", type=int, default=None)
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    input_parquet = os.path.abspath(args.input_parquet)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    k = int(args.kfold)
    fold = int(args.fold)
    if k < 2:
        raise ValueError("--kfold must be >= 2")
    if not (0 <= fold < k):
        raise ValueError(f"--fold must be in [0, {k-1}]")

    cfg = _load_hydra_cfg(project_root=project_root, input_parquet=input_parquet, crop_size=args.crop_size)
    pandas_dataset = _instantiate_pandas_dataset(cfg)
    df_filtered = pandas_dataset.data.copy()

    strict_json_path = os.path.join(output_dir, "strict_trainable_examples.json")
    strict_parquet_path = os.path.join(output_dir, "interfaces_df_train_strict.parquet")

    train_final_path = os.path.join(output_dir, f"interfaces_df_train_final_fold{fold}.parquet")
    val_final_path = os.path.join(output_dir, f"interfaces_df_val_final_fold{fold}.parquet")
    train_ids_path = os.path.join(output_dir, f"train_ids_fold{fold}.json")
    val_ids_path = os.path.join(output_dir, f"val_ids_fold{fold}.json")
    split_meta_path = os.path.join(output_dir, f"kfold_split_fold{fold}.json")

    train_precheck = None
    val_precheck = None
    if args.validate_transforms:
        t0 = time.time()
    df_for_split = df_filtered.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    fold_counts = None
    if args.group_kfold:
        train_df, val_df, fold_counts = _split_group_kfold(
            df_for_split,
            group_col=str(args.group_col),
            k=k,
            fold=fold,
            seed=int(args.seed),
        )
        split_mode = "group_kfold"
    else:
        train_idx, val_idx = _split_kfold_indices(len(df_for_split), k=k, fold=fold)
        train_df = df_for_split.iloc[train_idx].reset_index(drop=True)
        val_df = df_for_split.iloc[val_idx].reset_index(drop=True)
        split_mode = "kfold"

    if args.validate_transforms:
        train_wrapper_dataset = _instantiate_wrapper_dataset(cfg)
        val_wrapper_dataset = _instantiate_val_wrapper_dataset(cfg)
        train_precheck = _precheck_transforms(train_wrapper_dataset, max_examples=args.max_precheck)
        val_precheck = _precheck_transforms(val_wrapper_dataset, max_examples=args.max_precheck)
        print(
            f"precheck_done_sec={time.time()-t0:.1f} train_ok={len(train_precheck.success_ids)} train_fail={len(train_precheck.failed)} val_ok={len(val_precheck.success_ids)} val_fail={len(val_precheck.failed)}"
        )
        train_df = _filter_df_to_success_ids(train_df, train_precheck.success_ids)
        val_df = _filter_df_to_success_ids(val_df, val_precheck.success_ids)

    df_filtered = pd.concat([train_df, val_df], ignore_index=True)
    success_ids = (
        df_filtered["example_id"].astype(str).tolist() if "example_id" in df_filtered.columns else []
    )
    failed = {
        "train": train_precheck.failed if train_precheck is not None else [],
        "val": val_precheck.failed if val_precheck is not None else [],
    }
    _write_json(strict_json_path, {"success": success_ids, "failed": failed})

    if not args.output_ids_only:
        df_filtered.to_parquet(strict_parquet_path, index=False)

    if "example_id" in train_df.columns:
        _write_json(train_ids_path, {"example_ids": train_df["example_id"].astype(str).tolist()})
        _write_json(val_ids_path, {"example_ids": val_df["example_id"].astype(str).tolist()})

    if not args.output_ids_only:
        train_df.to_parquet(train_final_path, index=False)
        val_df.to_parquet(val_final_path, index=False)

    meta = {
        "mode": split_mode,
        "k": k,
        "fold": fold,
        "seed": int(args.seed),
        "group_col": str(args.group_col) if args.group_kfold else None,
        "rows_filtered": int(len(df_filtered)),
        "rows_train": int(len(train_df)),
        "rows_val": int(len(val_df)),
        "fold_counts": fold_counts,
        "train_parquet": None if args.output_ids_only else train_final_path,
        "val_parquet": None if args.output_ids_only else val_final_path,
        "train_ids": train_ids_path if "example_id" in train_df.columns else None,
        "val_ids": val_ids_path if "example_id" in val_df.columns else None,
    }
    _write_json(split_meta_path, meta)

    print(f"filtered_rows={len(df_filtered)}")
    print(f"train_rows={len(train_df)}")
    print(f"val_rows={len(val_df)}")
    if not args.output_ids_only:
        print(f"train_parquet={train_final_path}")
        print(f"val_parquet={val_final_path}")
    if "example_id" in train_df.columns:
        print(f"train_ids={train_ids_path}")
        print(f"val_ids={val_ids_path}")
    print(f"split_meta={split_meta_path}")


if __name__ == "__main__":
    main()
