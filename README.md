# Construct-AI
A Construction Equipment Health Monitor, can machine learning detect abnormal operating behaviour in construction equipment before a failure occurs?

## Notes
- The `failure` label is derived from `data/raw/maintenance_records.csv`, not from a
  direct rule on sensor values. Labels come from real maintenance events.
- Vibration values are clipped at 0, since negative vibration is impossible.
- Run `python -m src.train` to train and save the failure and anomaly models.
