import argparse
import json

import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_parquet", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()
    df = pd.read_parquet(args.input_parquet, columns=["example_id"])
    payload = {"example_ids": df["example_id"].astype(str).tolist()}
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(
        f"Generated strict json at {args.output_json} with {len(payload['example_ids'])} example_ids."
    )

if __name__ == "__main__":
    main()
