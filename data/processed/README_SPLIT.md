# Authoritative split

Use ONLY:

- `configs/splits.yaml` (`chosen: C_73_9_18`)
- `data/processed/split_applied.json`
- column `split` in `daily_with_split.csv`

DEPRECATED / DO NOT USE:

- `split_bounds.STALE_per_well_ratios.json` (old per-well ratio bounds; preserved for history)

Training code must refuse non-locked cutoffs.
