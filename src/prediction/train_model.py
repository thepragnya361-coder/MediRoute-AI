
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# 1. Load dataset
df = pd.read_csv("data/emergency_demand.csv")

# 2. Separate features and target
# region_id is excluded because it is only an identifier.
X = df.drop(columns=["medical_demand", "region_id"])
y = df["medical_demand"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Define models
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1
    )
}

results = {}
trained_models = {}

# 5. Train and evaluate
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2": round(float(r2), 4)
    }

    trained_models[name] = model

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

# 6. Select model with lowest MAE
best_model_name = min(
    results,
    key=lambda name: results[name]["MAE"]
)

best_model = trained_models[best_model_name]

# 7. Save best model and metrics
joblib.dump(best_model, "models/best_demand_model.pkl")

with open("models/model_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\n------------------------------")
print("MODEL TRAINING COMPLETED")
print("------------------------------")
print("Best model:", best_model_name)
print("Saved to: models/best_demand_model.pkl")
print("Metrics saved to: models/model_metrics.json")
