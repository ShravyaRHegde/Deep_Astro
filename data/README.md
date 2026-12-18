# Data Folder Notes

This directory holds the datasets used by Deep_Astro.

## Directory Layout

```text
data/
├── README.md               # Notes on dataset layout and sources
├── raw/                    # Raw light-curve downloads (.csv / .tar.gz)
├── processed/              # Cleaned Parquet / NPZ files and dataset_summary.json
└── latent/                 # Cached 100D embeddings for quick re-runs
```

## Sources

1. **ZTF ALeRCE Benchmark**: Real Zwicky Transient Facility features and labels across 14 transient, stochastic, and periodic classes (cleaned into `clean_train.parquet` and `clean_test.parquet`).
2. **PLAsTiCC / Sequential Simulations**: Multi-passband light curves covering 12 common classes and 5 unseen rare anomaly classes (`KN`, `PISN`, `ILOT`, `uLens-BSR`, `CaRT`) for sequential GRU and streaming experiments.

## Git Ignore Rules

Large data files (`.csv`, `.h5`, `.tar.gz`, `.parquet`, `.npz`) are ignored in `.gitignore` so the repository stays small. Keep `dataset_summary.json` tracked for reference.
