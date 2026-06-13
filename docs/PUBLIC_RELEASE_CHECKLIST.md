# Public Release Checklist

## Repository

- [ ] Create `lan397/foundry_RFdiffusion3` on GitHub.
- [ ] Install GitHub CLI (`gh`); it is not currently available on this machine.
- [ ] Preserve the current remote as `upstream`.
- [ ] Point `origin` to the new repository.
- [ ] Create a clean public branch with no inherited private-file history.
- [ ] Remove `.env` from the public index and include `.env.example`.

## Legal and Attribution

- [x] Confirm the upstream Foundry/RFdiffusion3 redistribution license
      (BSD-3-Clause).
- [ ] Confirm redistribution terms for STRIDR-derived data and PDB structures.
- [ ] Confirm whether the trained checkpoint may be redistributed.
- [ ] Add upstream citations and modification notes.
- [ ] Add a dataset license and model license.

## External Assets

- [ ] Package `dataset_full_fixed` as `foundry_rfd3_idp_dataset_v1.tar.zst`.
- [ ] Generate SHA-256 checksums for the dataset archive and checkpoint.
- [ ] Upload the dataset to its Zenodo record.
- [ ] Upload the checkpoint to its Zenodo record.
- [ ] Add the final DOI links to `docs/PUBLIC_ASSETS.md`.

## Code Validation

- [ ] Scan the public file list for secrets and personal paths.
- [ ] Confirm that no tracked file exceeds GitHub's size limit.
- [ ] Run focused unit tests for the modified RFD3 components.
- [ ] Run a configuration composition or training dry run.
- [ ] Run one documented inference smoke test.

## Publication

- [ ] Commit in reviewable groups.
- [ ] Push the public branch to `lan397/foundry_RFdiffusion3`.
- [ ] Open a draft pull request into the new repository's default branch.
- [ ] Review the GitHub file tree before merging.
- [ ] Tag the first public release after the assets and documentation are final.
