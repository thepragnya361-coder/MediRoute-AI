
import pandas as pd


def generate_alerts(
    cold_chain_df,
    allocation_results=None,
    route_results=None
):

    alerts = []

    # 1. Cold-chain alerts
    for _, reading in cold_chain_df.iterrows():

        if reading["temperature_alert"]:
            alerts.append({
                "alert_type": "TEMPERATURE EXCURSION",
                "severity": "CRITICAL",
                "source": f"Sensor {reading['reading_id']}",
                "message": (
                    f"Temperature reached "
                    f"{reading['temperature_c']}°C"
                ),
                "recommended_action": "Investigate storage conditions"
            })

        elif reading["anomaly"]:
            alerts.append({
                "alert_type": "AI SENSOR ANOMALY",
                "severity": "WARNING",
                "source": f"Sensor {reading['reading_id']}",
                "message": "Unusual sensor reading detected",
                "recommended_action": "Inspect sensor reading"
            })

    # 2. Regional medical supply shortage alerts
    if allocation_results is not None:

        for region, result in allocation_results.items():

            coverage = result["coverage"]

            if coverage < 50:
                alerts.append({
                    "alert_type": "LOW SUPPLY COVERAGE",
                    "severity": "CRITICAL",
                    "source": region,
                    "message": (
                        f"Medical supply coverage is "
                        f"{coverage:.2f}%"
                    ),
                    "recommended_action": (
                        "Review and optimize regional allocation"
                    )
                })

    # 3. Delivery route alerts
    if route_results is not None:

        for hospital, route_info in route_results.items():

            if not route_info.get("path"):

                alerts.append({
                    "alert_type": "ROUTE UNAVAILABLE",
                    "severity": "CRITICAL",
                    "source": hospital,
                    "message": (
                        "No available delivery route detected"
                    ),
                    "recommended_action": (
                        "Recalculate route or inspect road network"
                    )
                })

    columns = [
        "alert_type",
        "severity",
        "source",
        "message",
        "recommended_action"
    ]

    return pd.DataFrame(alerts, columns=columns)
