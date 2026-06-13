# Public Data and Model Assets

Large artifacts are intentionally excluded from the GitHub repository.

## Hosting Decision

Zenodo will be the primary archive for both releases because it supports large
research deposits, assigns a DOI, and allows the code release to cite immutable
dataset and model versions.

**Publication status:** blocked pending clarification of the STRIDR license
statement and confirmation that the upstream data and base checkpoint terms
permit redistribution of the derived dataset and trained weights.

Use two separate Zenodo records:

1. `foundry_RFdiffusion3 IDP-binder dataset`
2. `foundry_RFdiffusion3 IDP-binder checkpoint`

The checkpoint may later be mirrored to Hugging Face for easier programmatic
download, but Zenodo remains the versioned source of record.

## Dataset Release

Local source:

```text
dataset_full_fixed/
```

Current local inventory:

- 13,397 files
- 5,768,310,374 bytes (about 5.37 GiB)

Publish the directory as a compressed archive named:

```text
foundry_rfd3_idp_dataset_v1.tar.zst
```

The archive should include:

- `Combined_PDBs/`
- `IDR_PDBs/`
- `interfaces_df_train.parquet`
- `interfaces_df_train_strict.parquet`
- train and validation ID JSON files
- runtime cleaning and preflight summaries
- sequence metadata JSON files

Before uploading, add:

- a dataset license compatible with every upstream source
- a short data card describing provenance and preprocessing
- `SHA256SUMS`

After publication, replace this placeholder:

```text
Dataset DOI: pending
```

## Checkpoint Release

Local source:

```text
checkpoints/rfd3_latest_with_idp_tokens.ckpt
```

Current local inventory:

- 2,690,302,218 bytes (about 2.51 GiB)
- SHA-256:
  `7a2f3fe97aca2fa65648ea40c200963d4ff8c24a14249835166b2d2728582352`

Upload it to a separate Zenodo record with:

- model architecture and training configuration
- base checkpoint provenance and license
- intended-use and limitation notes
- exact SHA-256 checksum

After publication, replace this placeholder:

```text
Checkpoint DOI: pending
```

## Expected Local Layout

After downloading the external assets:

```text
foundry_RFdiffusion3/
├── checkpoints/
│   └── rfd3_latest_with_idp_tokens.ckpt
└── dataset_full_fixed/
    ├── Combined_PDBs/
    ├── IDR_PDBs/
    ├── interfaces_df_train.parquet
    └── interfaces_df_train_strict.parquet
```

These paths are ignored by Git and must never be committed to the public code
repository.
