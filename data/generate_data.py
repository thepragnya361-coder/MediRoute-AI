
import numpy as np
import pandas as pd

# Make results reproducible
np.random.seed(42)

# Number of emergency scenarios
N = 2000

# Generate synthetic emergency data
data = {
    "region_id": np.random.randint(1, 51, N),
    "population_affected": np.random.randint(500, 50000, N),
    "disaster_severity": np.random.randint(1, 6, N),
    "temperature_c": np.random.randint(-15, 41, N),
    "rainfall_mm": np.random.uniform(0, 200, N),
    "road_accessibility": np.random.uniform(0.1, 1.0, N),
    "hospital_beds_available": np.random.randint(10, 500, N),
    "current_medical_stock": np.random.randint(20, 1000, N),
}

df = pd.DataFrame(data)

# Simulate medical demand based on emergency conditions
df["medical_demand"] = (
    df["population_affected"] * 0.08
    + df["disaster_severity"] * 120
    + df["rainfall_mm"] * 1.5
    + np.maximum(0, 10 - df["temperature_c"]) * 8
    - df["road_accessibility"] * 100
    + np.random.normal(0, 100, N)
).clip(lower=0).round().astype(int)

# Save dataset
df.to_csv("data/emergency_demand.csv", index=False)

print("Dataset generated successfully!")
print("Total records:", len(df))
print(df.head())
print("\nDataset saved to data/emergency_demand.csv")
