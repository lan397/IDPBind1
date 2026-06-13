import pandas as pd
import numpy as np
import os
import argparse

def split_dataset(input_parquet, output_dir, val_ratio=0.1, random_state=42):
    print(f"Loading dataset from: {input_parquet}")
    df = pd.read_parquet(input_parquet)
    total_len = len(df)
    print(f"Total examples: {total_len}")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # We force random shuffle splitting here because currently all 93 items have the same cluster (or nan)
    # In a real large dataset, you should use cluster-aware splitting to prevent data leakage.
    print("Performing random shuffle splitting for this small dataset...")
    df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    val_size = max(1, int(total_len * val_ratio)) # Ensure at least 1 val sample
    train_size = total_len - val_size
    
    train_df = df_shuffled.iloc[:train_size]
    val_df = df_shuffled.iloc[train_size:]

    print(f"Split complete. Train: {len(train_df)} examples, Val: {len(val_df)} examples.")

    train_out_path = os.path.join(output_dir, "interfaces_df_train_final.parquet")
    val_out_path = os.path.join(output_dir, "interfaces_df_val_final.parquet")

    train_df.to_parquet(train_out_path, index=False)
    val_df.to_parquet(val_out_path, index=False)

    print(f"Saved Train dataset to: {train_out_path}")
    print(f"Saved Val dataset to: {val_out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split parquet dataset into train and val sets.")
    parser.add_argument("--input", type=str, default="/home/sjtucxk/foundry_RFdiffusion3/dataset/interfaces_df_train_strict.parquet", help="Path to input parquet")
    parser.add_argument("--output_dir", type=str, default="/home/sjtucxk/foundry_RFdiffusion3/dataset/", help="Directory to save the split parquets")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    split_dataset(args.input, args.output_dir, args.val_ratio, args.seed)
