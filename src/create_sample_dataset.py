import numpy as np
import pandas as pd

from pathlib import Path

np.random.seed(42)

n_samples = 1000

data = {
    "engine_temperature": np.random.normal(85, 10, n_samples),
    "oil_temperature": np.random.normal(90, 8, n_samples),
    "hydraulic_pressure": np.random.normal(180, 25, n_samples),
    # Vibration cannot be negative in real life, so clip at 0.
    "vibration": np.clip(np.random.normal(3, 1.2, n_samples), 0, None),
    "engine_rpm": np.random.normal(1800, 300, n_samples),
    "fuel_consumption": np.random.normal(15, 3, n_samples),
    "operating_hours": np.random.randint(100, 10000, n_samples)
}

df = pd.DataFrame(data)

# Failure label: probabilistic and noisy, with an unobserved component.
# This is NOT a deterministic rule on the sensors, so a model cannot
# trivially recover it (no label leakage).
unobserved = np.random.normal(0, 1, n_samples)
risk_score = (
    0.08 * (df["engine_temperature"] - 85)
    + 0.07 * (df["oil_temperature"] - 90)
    + 0.4 * (df["vibration"] - 3)
    + 0.00005 * (df["operating_hours"] - 5000)
    + 0.5 * unobserved
    - 2.0
)
failure_prob = 1.0 / (1.0 + np.exp(-risk_score))
df["failure"] = (np.random.rand(n_samples) < failure_prob).astype(int)

output_path = Path("data/raw/equipment_sensor_data.csv")

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"Dataset created successfully: {output_path}")
print(df.head())
print("Failure rate:", df["failure"].mean())
