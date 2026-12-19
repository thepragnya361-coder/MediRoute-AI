
import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/best_demand_model.pkl")

# Example emergency scenario
scenario = pd.DataFrame([{
    "population_affected": 25000,
    "disaster_severity": 4,
    "temperature_c": -5,
    "rainfall_mm": 80,
    "road_accessibility": 0.6,
    "hospital_beds_available": 150,
    "current_medical_stock": 300
}])

# Predict demand
prediction = model.predict(scenario)[0]

print("\nMEDIROUTE AI - EMERGENCY DEMAND PREDICTION")
print("------------------------------------------")
print("Affected population:", 25000)
print("Disaster severity: 4/5")
print("Temperature: -5 C")
print("Predicted medical demand:", round(prediction), "units")
