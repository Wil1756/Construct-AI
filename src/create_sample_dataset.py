import numpy as np
import pandas as pd

from pathlib import Path

np.random.seed(42)

n_machines = 50
readings_per_machine = 20
n_samples = n_machines * readings_per_machine

machine_ids = np.repeat(np.arange(1, n_machines + 1), readings_per_machine)

# Operating hours per machine, increasing over time.
operating_hours = np.concatenate(
    [np.sort(np.random.randint(100, 10000, readings_per_machine)) for _ in range(n_machines)]
)

data = {
    "machine_id": machine_ids,
    "engine_temperature": np.random.normal(85, 10, n_samples),
    "oil_temperature": np.random.normal(90, 8, n_samples),
    "hydraulic_pressure": np.random.normal(180, 25, n_samples),
    "vibration": np.clip(np.random.normal(3, 1.2, n_samples), 0, None),
    "engine_rpm": np.random.normal(1800, 300, n_samples),
    "fuel_consumption": np.random.normal(15, 3, n_samples),
    "operating_hours": operating_hours,
}

df = pd.DataFrame(data)

# Generate maintenance (failure) records per machine.
records = []
for m in range(1, n_machines + 1):
    m_hours = operating_hours[machine_ids == m]
    # 1-3 failures per machine at random operating hours.
    n_failures = np.random.randint(1, 4)
    failure_hours = np.random.choice(m_hours, size=n_failures, replace=False)
    for fh in failure_hours:
        records.append({"machine_id": m, "failure_operating_hours": int(fh)})

maintenance = pd.DataFrame(records)

# Label a reading as failure if a maintenance failure occurs within the next
# 500 operating hours for that machine. Labels come from maintenance records,
# not from a direct rule on sensor values (no label leakage).
failure_window = 500
labels = np.zeros(n_samples, dtype=int)
for m in range(1, n_machines + 1):
    m_mask = machine_ids == m
    m_hours = operating_hours[m_mask]
    m_failures = np.sort(
        maintenance.loc[maintenance["machine_id"] == m, "failure_operating_hours"].values
    )
    for i, h in enumerate(m_hours):
        upcoming = m_failures[m_failures > h]
        if len(upcoming) and (upcoming[0] - h) <= failure_window:
            labels[np.where(m_mask)[0][i]] = 1

# Add precursor degradation to readings near an upcoming failure.
near_failure = labels == 1
rng = np.random.default_rng(7)
df.loc[near_failure, "vibration"] = np.clip(
    df.loc[near_failure, "vibration"] + rng.normal(2.0, 0.5, near_failure.sum()), 0, None
)
df.loc[near_failure, "engine_temperature"] += rng.normal(8.0, 2.0, near_failure.sum())
df.loc[near_failure, "oil_temperature"] += rng.normal(6.0, 2.0, near_failure.sum())

df["failure"] = labels

output_path = Path("data/raw/equipment_sensor_data.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

maintenance_path = Path("data/raw/maintenance_records.csv")
maintenance.to_csv(maintenance_path, index=False)

print(f"Dataset created successfully: {output_path}")
print(f"Maintenance records: {maintenance_path}")
print(df.head())
print("Failure rate:", df["failure"].mean())
