import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd


def load_bad_example_ids(json_path: str | None, log_path: str | None) -> set[str]:
    bad_ids: set[str] = set()
    if json_path:
        path = Path(json_path)
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                bad_ids.update(map(str, payload.get("bad_example_ids", [])))
            elif isinstance(payload, list):
                bad_ids.update(map(str, payload))
    if log_path:
        path = Path(log_path)
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            bad_ids.update(
                re.findall(
                    r"network_input \(X_noisy_L\) for example_id: (.+?): Tensor contains NaNs!",
                    text,
                )
            )
            bad_ids.update(
                re.findall(r"Failure occurred for example ID: (.+?)\.", text)
            )
    return bad_ids


def main():
    parser = argparse.ArgumentParser(description="从全量 Parquet 中抽取更稳定的训练子集")
    parser.add_argument("--input", required=True, help="输入的全量 Parquet 文件路径")
    parser.add_argument("--output", required=True, help="输出的子集 Parquet 文件路径")
    parser.add_argument("--n_samples", type=int, default=1000, help="抽取的样本数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--require-nonempty-hotspots", action="store_true")
    parser.add_argument("--max-resolution", type=float, default=None)
    parser.add_argument("--max-polymer-pn-units", type=int, default=None)
    parser.add_argument("--before-date", default=None, help="只保留在该日期之前的样本，如 2021-09-30")
    parser.add_argument("--require-nonnull-cluster", action="store_true")
    parser.add_argument("--exclude-bad-examples-json", default=None)
    parser.add_argument("--exclude-bad-examples-log", default=None)
    parser.add_argument("--write-bad-examples-json", default=None)
    args = parser.parse_args()

    print(f"正在读取全量数据集: {args.input}")
    if not os.path.exists(args.input):
        raise SystemExit(f"错误: 找不到输入文件 {args.input}")

    df = pd.read_parquet(args.input)
    total_rows = len(df)
    print(f"全量数据集共有 {total_rows} 条数据。")

    if args.before_date:
        df["deposition_date"] = pd.to_datetime(df["deposition_date"], errors="coerce")
        df = df[df["deposition_date"] < pd.Timestamp(args.before_date)]
        print(f"应用 before-date<{args.before_date} 后剩余 {len(df)} 条。")

    if args.max_resolution is not None:
        df = df[df["resolution"] < args.max_resolution]
        print(f"应用 resolution<{args.max_resolution} 后剩余 {len(df)} 条。")

    if args.max_polymer_pn_units is not None:
        df = df[df["num_polymer_pn_units"] <= args.max_polymer_pn_units]
        print(f"应用 num_polymer_pn_units<={args.max_polymer_pn_units} 后剩余 {len(df)} 条。")

    if args.require_nonnull_cluster:
        df = df[df["cluster"].notna()]
        print(f"应用 cluster.notnull() 后剩余 {len(df)} 条。")

    if args.require_nonempty_hotspots:
        df = df[df["select_hotspots"].fillna("").ne("")]
        print(f"应用 nonempty hotspots 后剩余 {len(df)} 条。")

    bad_ids = load_bad_example_ids(
        args.exclude_bad_examples_json, args.exclude_bad_examples_log
    )
    if bad_ids:
        df = df[~df["example_id"].astype(str).isin(bad_ids)]
        print(f"剔除已知坏样本 {len(bad_ids)} 条后剩余 {len(df)} 条。")

    if len(df) <= args.n_samples:
        print(f"警告: 过滤后数据量 ({len(df)}) 小于或等于请求抽取数量 ({args.n_samples})，将全部保留。")
        df_subset = df
    else:
        print(f"正在使用随机种子 {args.seed} 抽取 {args.n_samples} 条数据...")
        df_subset = df.sample(n=args.n_samples, random_state=args.seed)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df_subset.to_parquet(args.output, index=False)

    if args.write_bad_examples_json:
        payload = {
            "bad_example_ids": sorted(bad_ids),
            "removed_count": len(bad_ids),
            "source_rows": total_rows,
            "clean_rows": len(df),
            "subset_rows": len(df_subset),
        }
        Path(args.write_bad_examples_json).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print("抽取完成！")
    print(f"子集已保存至: {args.output}")
    print(f"子集包含行数: {len(df_subset)}")


if __name__ == "__main__":
    main()
