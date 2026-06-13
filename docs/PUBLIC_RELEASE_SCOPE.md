# Public Repository Scope

The public repository will contain source code and reproducibility tooling, not
large generated artifacts or personal research files.

## Include

- `.github/`
- `docs/`, excluding personal thesis material
- `examples/`
- `models/`
- `pipeline/`
- `src/`
- `tests/`
- `data/data_process/`
- root build and packaging files
- `NOTICE.md`
- `05_submit_bubble_sy.sh`
- `05_submit_bubble_sy_medium.sh`
- `.env.example`

## Exclude

- `.env`
- `checkpoints/`
- `dataset_full_fixed/`
- `dataset_part_2000_fixed/`
- `foundry0/`
- `data/stridr/`
- `logs/`, `reports/`, caches, and job output
- `毕业论文/`
- `文献/`
- local PDFs, presentations, metrics, and analysis reports

## History Strategy

Do not push the current repository history directly to the new public
repository. The current checkout originates from another owner's repository
and `.env` is tracked in that history.

Create a clean public branch with a fresh root commit, then add only the
approved paths above. Keep the existing remote under the name `upstream` for
attribution and comparison.

Do not use `git add -A` for the first public commit. Stage approved paths
explicitly and inspect the complete staged file list before committing.
