
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_PATH = ROOT_DIR / "data" / "cold_chain_readings.csv"

MIN_TEMP = 2
MAX_TEMP = 8


# ---------------------------------------------------------
# GENERATE SIMULATED SENSOR READINGS
# ---------------------------------------------------------

def generate_temperature_data():

    rng = np.random.default_rng(42)

    # Generate 100 normal temperature readings
    temperatures = rng.normal(5, 0.7, 100)

    # Introduce abnormal temperature events
    temperatures[20:24] = [10, 12, 14, 11]
    temperatures[65:68] = [-2, -3, -1]

    df = pd.DataFrame({
        "reading_id": range(1, 101),
        "temperature_c": temperatures
    })

    return df


# ---------------------------------------------------------
# COLD-CHAIN MONITORING ENGINE
# ---------------------------------------------------------

def monitor_cold_chain():

    df = generate_temperature_data()

    # Rule-based temperature excursion detection
    df["temperature_alert"] = (
        (df["temperature_c"] < MIN_TEMP) |
        (df["temperature_c"] > MAX_TEMP)
    )

    # Machine learning anomaly detection
    detector = IsolationForest(
        contamination=0.08,
        random_state=42
    )

    predictions = detector.fit_predict(
        df[["temperature_c"]]
    )

    df["anomaly"] = predictions == -1

    # Combine both detection methods
    df["alert"] = (
        df["temperature_alert"] |
        df["anomaly"]
    )

    # Classify readings for the dashboard
    df["status"] = np.where(
        df["temperature_alert"],
        "Temperature Excursion",
        np.where(
            df["anomaly"],
            "AI Anomaly",
            "Normal"
        )
    )

    # Save readings
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    return df


# ---------------------------------------------------------
# STANDALONE TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    results = monitor_cold_chain()

    print("\nMEDIROUTE AI - COLD CHAIN MONITOR")
    print("=" * 45)

    print("Total sensor readings:", len(results))

    print(
        "Temperature excursions:",
        int(results["temperature_alert"].sum())
    )

    print(
        "ML anomalies detected:",
        int(results["anomaly"].sum())
    )

    print(
        "Total flagged readings:",
        int(results["alert"].sum())
    )

    print("\nFlagged temperature readings:")

    print(
        results[results["alert"]][
            [
                "reading_id",
                "temperature_c",
                "temperature_alert",
                "anomaly",
                "status"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", OUTPUT_PATH)
