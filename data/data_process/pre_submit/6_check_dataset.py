import argparse
import glob
import json
import os
import random
from collections import Counter

import pandas as pd


def load_idr_record(path):
    with open(path, "r") as f:
        data = json.load(f)
    pdb_id = next(iter(data["entry"].keys()))
    record = data["entry"][pdb_id]
    return pdb_id, record


def summarize_idr(idr_paths):
    stats = {
        "total": 0,
        "prot1_non_empty": 0,
        "prot2_non_empty": 0,
        "both_non_empty": 0,
        "overlap_remaining": 0,
        "prot2_single_chain": 0,
    }
    prot1_chain_counts = Counter()
    prot2_chain_counts = Counter()
    for path in idr_paths:
        pdb_id, record = load_idr_record(path)
        prot1 = set(record.get("prot1", {}).get("Asym ID", []))
        prot2 = set(record.get("prot2", {}).get("Asym ID", []))
        stats["total"] += 1
        if prot1:
            stats["prot1_non_empty"] += 1
        if prot2:
            stats["prot2_non_empty"] += 1
        if prot1 and prot2:
            stats["both_non_empty"] += 1
        if prot1 & prot2:
            stats["overlap_remaining"] += 1
        if len(prot2) == 1:
            stats["prot2_single_chain"] += 1
        prot1_chain_counts[len(prot1)] += 1
        prot2_chain_counts[len(prot2)] += 1
    return stats, dict(prot1_chain_counts), dict(prot2_chain_counts)


def summarize_parquet(parquet_path):
    if not os.path.exists(parquet_path):
        return None
    df = pd.read_parquet(parquet_path)
    return {
        "rows": len(df),
        "unique_example_id": int(df["example_id"].nunique()),
        "unique_pdb_id": int(df["pdb_id"].nunique()),
        "unique_pn_unit_1_iid": int(df["pn_unit_1_iid"].nunique()),
        "unique_pn_unit_2_iid": int(df["pn_unit_2_iid"].nunique()),
        "duplicate_example_id": int(df.duplicated(subset=["example_id"]).sum()),
    }


def summarize_strict(strict_json_path, strict_parquet_path):
    if not os.path.exists(strict_json_path):
        return None
    with open(strict_json_path, "r") as f:
        strict = json.load(f)
    success = strict.get("success", [])
    failed = strict.get("failed", [])
    result = {
        "success": len(success),
        "failed": len(failed),
        "success_ratio": len(success) / max(1, len(success) + len(failed)),
    }
    if os.path.exists(strict_parquet_path):
        df = pd.read_parquet(strict_parquet_path)
        result["strict_parquet_rows"] = len(df)
    return result


def sample_check(idr_paths, combined_dir, sample_n, seed):
    random.seed(seed)
    sample_paths = random.sample(idr_paths, min(sample_n, len(idr_paths)))
    rows = []
    for path in sample_paths:
        pdb_id, record = load_idr_record(path)
        prot1 = sorted(set(record.get("prot1", {}).get("Asym ID", [])))
        prot2 = sorted(set(record.get("prot2", {}).get("Asym ID", [])))
        cif_path = os.path.join(combined_dir, f"{pdb_id}.cif")
        rows.append(
            {
                "pdb_id": pdb_id,
                "prot1_chains": ",".join(prot1),
                "prot2_chains": ",".join(prot2),
                "cif_exists": os.path.exists(cif_path),
                "idr_json_path": path,
                "cif_path": cif_path,
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_backup", default="./dataset_backup")
    parser.add_argument("--dataset_filter", default="./dataset_filter")
    parser.add_argument("--dataset_dir", default="./dataset")
    parser.add_argument("--sample_n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output_dir", default="./dataset_check")
    args = parser.parse_args()

    dataset_filter = os.path.abspath(args.dataset_filter)
    dataset_dir = os.path.abspath(args.dataset_dir)
    idr_dir = os.path.join(dataset_filter, "IDR_PDBs")
    combined_dir = os.path.join(dataset_dir, "Combined_PDBs")

    idr_paths = sorted(glob.glob(os.path.join(idr_dir, "*.json")))
    idr_stats, prot1_chain_counts, prot2_chain_counts = summarize_idr(idr_paths)

    train_parquet = os.path.join(dataset_dir, "interfaces_df_train.parquet")
    strict_parquet = os.path.join(dataset_dir, "interfaces_df_train_strict.parquet")
    strict_json = os.path.join(dataset_dir, "strict_trainable_examples.json")

    parquet_stats = summarize_parquet(train_parquet)
    strict_stats = summarize_strict(strict_json, strict_parquet)

    os.makedirs(args.output_dir, exist_ok=True)
    sample_df = sample_check(idr_paths, combined_dir, args.sample_n, args.seed)
    sample_path = os.path.join(args.output_dir, "sample_checklist.csv")
    sample_df.to_csv(sample_path, index=False)

    report = {
        "paths": {
            "dataset_filter": dataset_filter,
            "dataset_dir": dataset_dir,
            "idr_dir": idr_dir,
            "combined_dir": combined_dir,
            "train_parquet": train_parquet,
            "strict_parquet": strict_parquet,
            "strict_json": strict_json,
        },
        "idr_stats": idr_stats,
        "prot1_chain_count_hist": prot1_chain_counts,
        "prot2_chain_count_hist": prot2_chain_counts,
        "parquet_stats": parquet_stats,
        "strict_stats": strict_stats,
        "sample_checklist": sample_path,
    }

    report_path = os.path.join(args.output_dir, "dataset_check_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(report_path)
    print(sample_path)


if __name__ == "__main__":
    main()
