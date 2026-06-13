# Visualization

## Waterfall

```bash
python data_process/pre_submit/visualization/plot_waterfall.py \
  --filter_summary dataset_filter/filter_summary.json \
  --parquet dataset/interfaces_df_train.parquet \
  --cif_dir dataset/Combined_PDBs
```

Outputs are written to `data_process/pre_submit/visualization/figures/`.

Generated figures:
- `waterfall_827_to_93.png/.pdf`

## Quality Distributions

```bash
python data_process/pre_submit/visualization/plot_quality_distributions.py
```

Outputs:
- `quality_before_after.png/.pdf`

Notes:
- Resolution/method/size are fetched from the RCSB Data API and cached in `outputs/rcsb_entry_cache.json`.

## Fonts

This folder includes an open-source Chinese font for correct rendering:
- `assets/fonts/NotoSerifCJKsc-Regular.otf` (SIL Open Font License)

For English/numbers, the script uses an available serif font on the system (e.g. Liberation Serif / Nimbus Roman). If you must use Times New Roman, pass `--font_en /path/to/times.ttf`.
