# Data availability

The project uses the OpenIPF extract from the OpenPowerlifting Data Service, a collection of IPF-affiliated competition results.

- Source: https://data.openpowerlifting.org/
- Bulk download information: https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html
- Column documentation: https://gitlab.com/openpowerlifting/opl-data/-/blob/main/docs/data-readme.md

## Exact original snapshot

The evaluated source was `openipf-2026-11-21-fb43e52f.csv` (November 21, 2026, revision fb43e52f), containing 1,540,272 result rows and 42 columns. After filtering to Raw and SBD, the last recorded date was November 15, 2026.

Original SHA-256:
```
51efdd84a1e27d57b619b6f9e82fb561170c00ffd32b5c16909f6b9b5e45e31c
```

The current public download changes over time. Access to the exact archived snapshot is required for exact reproduction; this repository does not provide that snapshot or a private download link. If you obtain it, place it in this folder with its original filename. On macOS, verify and run from the repository root:

```bash
shasum -a 256 data/openipf-2026-11-21-fb43e52f.csv
python src/main.py --evaluate-test
```

## Processed splits

The original generated files are not included in this public repository. If you already have the original files, place them here without reordering rows or renumbering IDs.

| File | Result rows | Distinct lifter IDs | Positive labels |
|---|---:|---:|---:|
| train.csv | 123,814 | 57,339 | 83,951 |
| test.csv | 30,298 | 14,134 | 20,461 |

There is no overlap in lifter IDs. Run `python src/main.py --use-split --evaluate-test` from the repository root to reproduce modeling experiments from the splits. The raw source audit and feature construction require the exact source file.

## Privacy

The original source contains published lifter names. The builder replaces names with numeric IDs, but the processed data contain dates and competition characteristics, so the IDs are pseudonyms rather than a guarantee of anonymity. Only aggregate outputs and figures are included here; the original and processed datasets are ignored by Git.
