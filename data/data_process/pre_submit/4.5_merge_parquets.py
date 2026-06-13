import argparse
import glob
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./dataset")
    parser.add_argument("--output_parquet", default="./dataset/interfaces_df_train.parquet")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_parquet = os.path.abspath(args.output_parquet)

    part_files = sorted(glob.glob(os.path.join(input_dir, "interfaces_df_train_part_*.parquet")))
    if not part_files:
        print(f"No part files found in {input_dir}")
        return

    dfs = []
    for f in part_files:
        df = pd.read_parquet(f)
        dfs.append(df)
    
    if dfs:
        merged_df = pd.concat(dfs, ignore_index=True)
        merged_df.to_parquet(output_parquet, index=False)
        print(f"Merged {len(part_files)} files into {output_parquet} (total rows: {len(merged_df)})")
        
        # Clean up part files
        for f in part_files:
            os.remove(f)
            
if __name__ == "__main__":
    main()