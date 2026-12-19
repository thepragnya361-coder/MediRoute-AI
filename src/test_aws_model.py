
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/aws_best_demand_model.pkl")

print("MEDIROUTE AI - AWS MODEL TEST")
print("=" * 40)

print("\nLoading model downloaded from AWS...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

test_data = pd.DataFrame([{
    "population_affected": 25000,
    "disaster_severity": 4,
    "temperature_c": -5,
    "rainfall_mm": 80,
    "road_accessibility": 0.6,
    "hospital_beds_available": 150,
    "current_medical_stock": 300
}])

prediction = model.predict(test_data)[0]

print("\nPredicted medical demand:", round(prediction))
print("\nAWS-hosted model prediction successful!")
