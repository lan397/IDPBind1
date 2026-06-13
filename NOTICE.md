# Attribution and Licensing Notes

## Foundry and RFdiffusion3

This project is derived from the Foundry/RFdiffusion3 codebase developed by
the Institute for Protein Design, University of Washington.

Upstream repository:

```text
https://github.com/RosettaCommons/foundry
```

The retained upstream code is distributed under the BSD 3-Clause License in
`LICENSE.md`. IDPBind1 modifications are distributed under the same license
unless a file states otherwise.

## STRIDR and Source Databases

The local training data were assembled using STRIDR and additional public
biological databases. STRIDR's README links to CC BY-SA 4.0 but also describes
the work as CC BY-NC-SA 4.0. Because those statements are inconsistent, the
derived dataset and trained checkpoint are not included in the GitHub source
release and must not be uploaded publicly until the applicable terms are
confirmed.

STRIDR citation:

Kartik Majila and Shruthi Viswanath, "StrIDR: a database of intrinsically
disordered regions of proteins with experimentally resolved structures,"
bioRxiv (2024), https://doi.org/10.1101/2024.08.22.609111.

Each underlying database and PDB-derived structure may impose additional
attribution or redistribution requirements. Those requirements must be
reviewed before publishing the combined dataset.
