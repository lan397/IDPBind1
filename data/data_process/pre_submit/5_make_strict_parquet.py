import argparse
import json
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_parquet", default="./dataset/interfaces_df_train.parquet")
    parser.add_argument("--strict_json", default="./dataset/strict_trainable_examples.json")
    parser.add_argument("--output_parquet", default="./dataset/interfaces_df_train_strict.parquet")
    parser.add_argument("--allow_all_if_missing", action="store_true")
    parser.add_argument("--summary_json", default=None)
    args = parser.parse_args()

    input_parquet = os.path.abspath(args.input_parquet)
    strict_json = os.path.abspath(args.strict_json)
    output_parquet = os.path.abspath(args.output_parquet)
    summary_json = (
        os.path.abspath(args.summary_json)
        if args.summary_json
        else os.path.splitext(output_parquet)[0] + "_summary.json"
    )

    df = pd.read_parquet(input_parquet)
    if not os.path.exists(strict_json):
        if args.allow_all_if_missing:
            success = df["example_id"].astype(str).tolist()
            failed = []
        else:
            raise FileNotFoundError(
                f"strict_json not found: {strict_json}. "
                "Please generate strict_trainable_examples.json first or pass --allow_all_if_missing."
            )
    else:
        with open(strict_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            if "success" in payload:
                success = list(map(str, payload.get("success", [])))
                failed = list(map(str, payload.get("failed", [])))
            elif "example_ids" in payload:
                success = list(map(str, payload.get("example_ids", [])))
                failed = []
            else:
                raise ValueError("strict_json must contain success/failed or example_ids")
        elif isinstance(payload, list):
            success = list(map(str, payload))
            failed = []
        else:
            raise ValueError("strict_json must be dict or list")

    def sanitize_example_token(value):
        return str(value).replace("_", "-")

    legacy_ids = (
        df["pdb_id"].astype(str)
        + "_"
        + df["pn_unit_1_iid"].astype(str)
        + "_"
        + df["pn_unit_2_iid"].astype(str)
    )
    legacy_ids_with_assembly = (
        df["pdb_id"].astype(str)
        + "_"
        + df["assembly_id"].astype(str)
        + "_"
        + df["pn_unit_1_iid"].astype(str).map(sanitize_example_token)
        + "_"
        + df["pn_unit_2_iid"].astype(str).map(sanitize_example_token)
    )
    legacy_to_new = dict(zip(legacy_ids, df["example_id"].astype(str)))
    legacy_to_new.update(dict(zip(legacy_ids_with_assembly, df["example_id"].astype(str))))

    mapped_success = set()
    unmatched_success = []
    existing_ids = set(df["example_id"].astype(str).tolist())
    for example_id in success:
        if example_id in existing_ids:
            mapped_success.add(example_id)
        elif example_id in legacy_to_new:
            mapped_success.add(legacy_to_new[example_id])
        else:
            unmatched_success.append(example_id)

    df_strict = df[df["example_id"].isin(mapped_success)].copy()
    os.makedirs(os.path.dirname(output_parquet), exist_ok=True)
    df_strict.to_parquet(output_parquet, index=False)
    summary = {
        "input_parquet": input_parquet,
        "strict_json": strict_json,
        "output_parquet": output_parquet,
        "allow_all_if_missing": bool(args.allow_all_if_missing),
        "input_rows": int(len(df)),
        "output_rows": int(len(df_strict)),
        "success_input_count": int(len(success)),
        "failed_input_count": int(len(failed)),
        "mapped_success_count": int(len(mapped_success)),
        "unmatched_success_count": int(len(unmatched_success)),
        "unmatched_success_examples": unmatched_success[:100],
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(output_parquet)
    print(f"rows={len(df_strict)}")
    print(f"success_input={len(success)}")
    print(f"mapped_success={len(mapped_success)}")
    print(f"failed_input={len(failed)}")
    print(f"unmatched_success={len(unmatched_success)}")
    print(f"summary_json={summary_json}")


if __name__ == "__main__":
    main()
