# Construct-AI
A Construction Equipment Health Monitor, can machine learning detect abnormal operating behaviour in construction equipment before a failure occurs?

## Notes
- The `failure` label in `data/raw/equipment_sensor_data.csv` is synthetic but noisy.
  It is drawn from a probability that depends on sensor readings plus an unobserved
  component, so a model cannot trivially recover it (no label leakage).
- Vibration values are clipped at 0, since negative vibration is impossible.
- Run `python -m src.train` to train and save the failure and anomaly models.
