import argparse
import json
import os
import time
from dataclasses import dataclass

import pandas as pd


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False)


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
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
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


def _split_train_val(df, val_ratio, seed):
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    val_size = max(1, int(len(df) * float(val_ratio)))
    train_df = df.iloc[:-val_size].reset_index(drop=True)
    val_df = df.iloc[-val_size:].reset_index(drop=True)
    return train_df, val_df


def _filter_df_to_success_ids(df, success_ids):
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
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop_size", type=int, default=384)
    parser.add_argument("--output_ids_only", action="store_true")
    parser.add_argument("--validate_transforms", action="store_true")
    parser.add_argument("--max_precheck", type=int, default=None)
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    input_parquet = os.path.abspath(args.input_parquet)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    cfg = _load_hydra_cfg(project_root=project_root, input_parquet=input_parquet, crop_size=args.crop_size)

    pandas_dataset = _instantiate_pandas_dataset(cfg)
    df_filtered = pandas_dataset.data.copy()

    strict_json_path = os.path.join(output_dir, "strict_trainable_examples.json")
    strict_parquet_path = os.path.join(output_dir, "interfaces_df_train_strict.parquet")
    train_final_path = os.path.join(output_dir, "interfaces_df_train_final.parquet")
    val_final_path = os.path.join(output_dir, "interfaces_df_val_final.parquet")
    train_ids_path = os.path.join(output_dir, "train_ids.json")
    val_ids_path = os.path.join(output_dir, "val_ids.json")
    split_meta_path = os.path.join(output_dir, "train_val_split.json")

    train_precheck = None
    val_precheck = None
    if args.validate_transforms:
        t0 = time.time()
    train_df, val_df = _split_train_val(df_filtered, val_ratio=args.val_ratio, seed=args.seed)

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
    success_ids = df_filtered["example_id"].astype(str).tolist() if "example_id" in df_filtered.columns else []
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

    _write_json(
        split_meta_path,
        {
            "mode": "train_val",
            "seed": int(args.seed),
            "val_ratio": float(args.val_ratio),
            "rows_filtered": int(len(df_filtered)),
            "rows_train": int(len(train_df)),
            "rows_val": int(len(val_df)),
            "train_parquet": None if args.output_ids_only else train_final_path,
            "val_parquet": None if args.output_ids_only else val_final_path,
            "train_ids": train_ids_path if "example_id" in train_df.columns else None,
            "val_ids": val_ids_path if "example_id" in val_df.columns else None,
        },
    )

    print(f"filtered_rows={len(df_filtered)}")
    print(f"train_rows={len(train_df)}")
    print(f"val_rows={len(val_df)}")
    print(f"strict_json={strict_json_path}")
    if not args.output_ids_only:
        print(f"strict_parquet={strict_parquet_path}")
        print(f"train_parquet={train_final_path}")
        print(f"val_parquet={val_final_path}")
    if "example_id" in train_df.columns:
        print(f"train_ids={train_ids_path}")
        print(f"val_ids={val_ids_path}")
    print(f"split_meta={split_meta_path}")


if __name__ == "__main__":
    main()
