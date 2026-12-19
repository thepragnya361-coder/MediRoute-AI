
import pandas as pd


def evaluate_supply_safety(cold_chain_df):

    results = []

    for _, reading in cold_chain_df.iterrows():

        if reading["temperature_alert"]:
            status = "TEMPERATURE EXCURSION"
            action = "Investigate storage conditions"

        elif reading["anomaly"]:
            status = "AI ANOMALY"
            action = "Inspect sensor reading"

        else:
            status = "NORMAL"
            action = "Continue monitoring"

        results.append({
            "reading_id": int(reading["reading_id"]),
            "temperature_c": round(
                float(reading["temperature_c"]), 2
            ),
            "safety_status": status,
            "recommended_action": action
        })

    return pd.DataFrame(results)
