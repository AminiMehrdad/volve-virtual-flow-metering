# Data Card

## Reconciliation

- raw rows: **15634**
- kept rows: **8626**
- dropped unique: **7008**
- raw == kept + dropped: **True**

```json
{
  "n_raw": 15634,
  "n_kept": 8626,
  "n_dropped_unique": 7008,
  "n_raw_equals_kept_plus_dropped": true,
  "breakdown": {
    "exclude_injector": 6633,
    "exclude_F1C_WI_zero": 1,
    "trim_pre_or_end_of_life": 374,
    "flag_label_suspect": 1,
    "clip_hours_to_24": 4,
    "flag_exclude_from_rate": 9,
    "flag_inconsistency": 14
  }
}
```

processed_content_hash: `a46a34ce02426b9bf03ffe5678e66ad9ff8fae6517172bd02a6bd258259011c7`

See `outputs/PROVENANCE.csv`.

