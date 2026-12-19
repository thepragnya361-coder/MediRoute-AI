
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import pulp
import folium

from streamlit_folium import st_folium

from simulation.route_optimizer import optimize_routes
from simulation.cold_chain_monitor import monitor_cold_chain
from simulation.supply_safety import evaluate_supply_safety
from simulation.alert_engine import generate_alerts


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="MediRoute AI",
    page_icon="🏥",
    layout="wide"
)

ROOT_DIR = Path(__file__).resolve().parents[1]

# AWS-downloaded model
AWS_MODEL_PATH = ROOT_DIR / "models" / "aws_best_demand_model.pkl"

# Original local model (fallback)
LOCAL_MODEL_PATH = ROOT_DIR / "models" / "best_demand_model.pkl"

FEATURES = [
    "population_affected",
    "disaster_severity",
    "temperature_c",
    "rainfall_mm",
    "road_accessibility",
    "hospital_beds_available",
    "current_medical_stock"
]


# ---------------------------------------------------------
# LOAD TRAINED MODEL FROM AWS OR LOCAL FALLBACK
# ---------------------------------------------------------

@st.cache_resource
def load_model():

    if AWS_MODEL_PATH.exists():

        model = joblib.load(AWS_MODEL_PATH)

        return model, "AWS S3 Downloaded Model"

    elif LOCAL_MODEL_PATH.exists():

        model = joblib.load(LOCAL_MODEL_PATH)

        return model, "Local Fallback Model"

    else:

        raise FileNotFoundError(
            "Neither AWS-downloaded nor local model was found."
        )


try:

    model, model_source = load_model()

    if model_source == "AWS S3 Downloaded Model":

        st.success(
            "☁️ Demand prediction model loaded from AWS S3!"
        )

    else:

        st.warning(
            "Local fallback model loaded. "
            "AWS-downloaded model was not found."
        )

    st.caption(f"Active model source: {model_source}")

except Exception as error:

    st.error(
        f"Could not load the trained model: {error}"
    )

    st.stop()


# ---------------------------------------------------------
# LOAD COLD-CHAIN DATA
# ---------------------------------------------------------

@st.cache_data
def load_cold_chain_data():

    return monitor_cold_chain()


try:

    cold_chain_df = load_cold_chain_data()

except Exception as error:

    st.error(
        f"Cold-chain monitoring error: {error}"
    )

    st.stop()


# ---------------------------------------------------------
# PRIORITY ENGINE
# ---------------------------------------------------------

def calculate_priority(
    demand,
    severity,
    population,
    accessibility,
    current_stock
):

    demand = max(float(demand), 1)

    severity_score = (severity / 5) * 40

    shortage_ratio = max(
        0,
        (demand - current_stock) / demand
    )

    shortage_score = shortage_ratio * 25

    population_score = min(
        population / 50000,
        1
    ) * 20

    accessibility_score = (
        1 - accessibility
    ) * 15

    total_score = (
        severity_score
        + shortage_score
        + population_score
        + accessibility_score
    )

    return round(
        min(total_score, 100),
        2
    )


# ---------------------------------------------------------
# SUPPLY ALLOCATION OPTIMIZER
# ---------------------------------------------------------

def optimize_allocation(regions, total_supply):

    region_names = list(regions.keys())

    problem = pulp.LpProblem(
        "MediRoute_Supply_Allocation",
        pulp.LpMaximize
    )

    allocation = pulp.LpVariable.dicts(
        "Medical_Supply",
        region_names,
        lowBound=0,
        cat="Continuous"
    )

    problem += pulp.lpSum(
        (
            regions[name]["priority"]
            / max(regions[name]["demand"], 1)
        ) * allocation[name]
        for name in region_names
    )

    problem += (
        pulp.lpSum(
            allocation[name]
            for name in region_names
        ) <= total_supply
    )

    for name in region_names:

        problem += (
            allocation[name]
            <= regions[name]["demand"]
        )

    total_demand = sum(
        regions[name]["demand"]
        for name in region_names
    )

    minimum_coverage = 0.20

    if total_supply >= minimum_coverage * total_demand:

        for name in region_names:

            problem += (
                allocation[name]
                >= minimum_coverage
                * regions[name]["demand"]
            )

    solver = pulp.PULP_CBC_CMD(msg=False)

    problem.solve(solver)

    status = pulp.LpStatus[problem.status]

    if status != "Optimal":

        raise RuntimeError(
            f"Allocation optimization failed: {status}"
        )

    results = {}

    for name in region_names:

        demand = regions[name]["demand"]

        allocated = pulp.value(
            allocation[name]
        ) or 0

        coverage = (
            allocated / demand * 100
            if demand > 0 else 0
        )

        results[name] = {
            "demand": round(demand, 2),
            "priority": regions[name]["priority"],
            "allocated": round(allocated, 2),
            "coverage": round(coverage, 2)
        }

    return results, status


# ---------------------------------------------------------
# DASHBOARD HEADER
# ---------------------------------------------------------

st.title("🏥 MediRoute AI")

st.subheader(
    "AI-Powered Emergency Medical Supply "
    "Intelligence and Disaster Response System"
)

st.caption(
    "Predict medical demand • Prioritize regions • "
    "Optimize supply allocation • Plan emergency routes • "
    "Monitor cold-chain conditions"
)

st.divider()


# ---------------------------------------------------------
# EMERGENCY SCENARIO SIMULATOR
# ---------------------------------------------------------

st.header("🚨 Emergency Scenario Simulator")

st.write(
    "Adjust the emergency conditions to simulate a new "
    "disaster scenario for Region A."
)

col1, col2, col3 = st.columns(3)

with col1:

    population = st.slider(
        "Population affected",
        min_value=5000,
        max_value=50000,
        value=25000,
        step=1000
    )

    severity = st.slider(
        "Disaster severity",
        min_value=1,
        max_value=5,
        value=4
    )

    temperature = st.slider(
        "Temperature (°C)",
        min_value=-20,
        max_value=40,
        value=-5
    )

with col2:

    rainfall = st.slider(
        "Rainfall (mm)",
        min_value=0,
        max_value=200,
        value=80
    )

    accessibility = st.slider(
        "Road accessibility",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05
    )

    hospital_beds = st.number_input(
        "Hospital beds available",
        min_value=0,
        max_value=10000,
        value=150,
        step=10
    )

with col3:

    current_stock = st.number_input(
        "Current medical stock",
        min_value=0,
        max_value=100000,
        value=300,
        step=50
    )

    st.write("")
    st.write("")

    st.info(
        "Region A uses these live scenario inputs. "
        "Regions B and C are reference scenarios."
    )


# ---------------------------------------------------------
# JUDGE-CONTROLLED SUPPLY SLIDER
# ---------------------------------------------------------

st.divider()

st.header("📦 Judge-Controlled Medical Supply")

total_supply = st.slider(
    "Total emergency medical supplies available",
    min_value=1000,
    max_value=15000,
    value=5000,
    step=500,
    help=(
        "Change the available supply. The optimization "
        "engine will recalculate regional allocations."
    )
)

st.metric(
    "Total available medical supply",
    f"{total_supply:,.0f} units"
)


# ---------------------------------------------------------
# LIVE DEMAND PREDICTION
# ---------------------------------------------------------

scenario = pd.DataFrame(
    [[
        population,
        severity,
        temperature,
        rainfall,
        accessibility,
        hospital_beds,
        current_stock
    ]],
    columns=FEATURES
)

predicted_demand = max(
    0,
    float(model.predict(scenario)[0])
)

region_a_priority = calculate_priority(
    demand=predicted_demand,
    severity=severity,
    population=population,
    accessibility=accessibility,
    current_stock=current_stock
)

if region_a_priority >= 70:

    priority_label = "HIGH"

elif region_a_priority >= 45:

    priority_label = "MEDIUM"

else:

    priority_label = "LOW"


st.subheader("Region A — Live AI Prediction")

prediction_col1, prediction_col2 = st.columns(2)

with prediction_col1:

    st.metric(
        "Predicted medical demand",
        f"{predicted_demand:,.0f} units"
    )

with prediction_col2:

    st.metric(
        "Emergency priority score",
        f"{region_a_priority:.2f} / 100",
        delta=priority_label
    )


# ---------------------------------------------------------
# THREE-REGION SCENARIO DATA
# ---------------------------------------------------------

regions = {

    "Region A": {
        "demand": predicted_demand,
        "priority": region_a_priority
    },

    "Region B": {
        "demand": 2327,
        "priority": 80.55
    },

    "Region C": {
        "demand": 1284,
        "priority": 45.56
    }

}


# ---------------------------------------------------------
# RUN THE SUPPLY OPTIMIZATION ENGINE
# ---------------------------------------------------------

try:

    allocation_results, optimization_status = (
        optimize_allocation(regions, total_supply)
    )

except Exception as error:

    st.error(
        f"Supply optimization error: {error}"
    )

    st.stop()


# ---------------------------------------------------------
# CREATE REGIONAL RESULTS TABLE
# ---------------------------------------------------------

df = pd.DataFrame.from_dict(
    allocation_results,
    orient="index"
)

df.index.name = "Region"

df = df.reset_index()

df["Unmet Demand"] = (
    df["demand"] - df["allocated"]
).clip(lower=0)

total_demand = df["demand"].sum()

total_allocated = df["allocated"].sum()

total_unmet = df["Unmet Demand"].sum()

average_coverage = (
    total_allocated / total_demand * 100
    if total_demand > 0 else 0
)

unused_supply = max(
    0,
    total_supply - total_allocated
)


# ---------------------------------------------------------
# KEY PERFORMANCE INDICATORS
# ---------------------------------------------------------

st.divider()

st.header("📊 Emergency Response Overview")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric(
    "Total predicted demand",
    f"{total_demand:,.0f}"
)

kpi2.metric(
    "Supplies allocated",
    f"{total_allocated:,.0f}"
)

kpi3.metric(
    "Average demand coverage",
    f"{average_coverage:.2f}%"
)

kpi4.metric(
    "Regions analyzed",
    "3"
)

st.caption(
    f"Unmet demand: {total_unmet:,.0f} units | "
    f"Unused supply: {unused_supply:,.0f} units | "
    f"Solver status: {optimization_status}"
)


# ---------------------------------------------------------
# ALLOCATION TABLE
# ---------------------------------------------------------

st.subheader("Regional Medical Supply Allocation")

display_df = df.copy()

display_df["demand"] = display_df["demand"].round(0)

display_df["allocated"] = display_df["allocated"].round(0)

display_df["Unmet Demand"] = display_df["Unmet Demand"].round(0)

display_df = display_df.rename(
    columns={
        "demand": "Predicted Demand",
        "priority": "Priority Score",
        "allocated": "Allocated Supply",
        "coverage": "Demand Coverage (%)"
    }
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)


# ---------------------------------------------------------
# REGIONAL ANALYTICS
# ---------------------------------------------------------

st.divider()

st.header("📈 Regional Analytics")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    demand_chart = px.bar(
        df,
        x="Region",
        y=["demand", "allocated"],
        barmode="group",
        title="Predicted Demand vs Allocated Supply",
        labels={
            "value": "Medical supply units",
            "variable": "Metric"
        }
    )

    st.plotly_chart(
        demand_chart,
        use_container_width=True
    )

with chart_col2:

    priority_chart = px.bar(
        df,
        x="Region",
        y="priority",
        color="priority",
        title="Regional Emergency Priority Scores",
        range_y=[0, 100],
        labels={
            "priority": "Priority Score"
        }
    )

    st.plotly_chart(
        priority_chart,
        use_container_width=True
    )

coverage_chart = px.bar(
    df,
    x="Region",
    y="coverage",
    color="coverage",
    title="Medical Demand Coverage by Region",
    range_y=[0, 100],
    labels={
        "coverage": "Coverage (%)"
    }
)

st.plotly_chart(
    coverage_chart,
    use_container_width=True
)


# ---------------------------------------------------------
# DYNAMIC ROAD CLOSURE SIMULATOR
# ---------------------------------------------------------

st.divider()

st.header("🚧 Dynamic Road Closure Simulator")

st.write(
    "Select a road to simulate a blockage. "
    "The NetworkX engine will recalculate the shortest "
    "available routes to all hospitals."
)

road_options = {

    "No road closure": None,

    "Junction A ↔ Hospital A":
        ("Junction_A", "Hospital_A"),

    "Junction C ↔ Hospital A":
        ("Junction_C", "Hospital_A"),

    "Junction B ↔ Hospital B":
        ("Junction_B", "Hospital_B"),

    "Junction C ↔ Hospital C":
        ("Junction_C", "Hospital_C"),

    "Warehouse ↔ Junction A":
        ("Warehouse", "Junction_A"),

    "Warehouse ↔ Junction B":
        ("Warehouse", "Junction_B"),

    "Warehouse ↔ Junction C":
        ("Warehouse", "Junction_C"),

    "Junction A ↔ Junction C":
        ("Junction_A", "Junction_C"),

    "Junction A ↔ Junction B":
        ("Junction_A", "Junction_B"),

    "Junction B ↔ Junction C":
        ("Junction_B", "Junction_C")

}

selected_road = st.selectbox(
    "Choose a road to block",
    options=list(road_options.keys())
)

blocked_road = road_options[selected_road]

blocked_roads = (
    [blocked_road]
    if blocked_road is not None
    else []
)

if blocked_road is None:

    st.success(
        "All simulated roads are currently available."
    )

else:

    st.warning(
        f"Simulated road closure: "
        f"{blocked_road[0]} → {blocked_road[1]}"
    )

try:

    dynamic_routes = optimize_routes(blocked_roads)

except Exception as error:

    st.error(
        f"Route optimization error: {error}"
    )

    st.stop()


region_hospital_map = {
    "Region A": "Hospital_A",
    "Region B": "Hospital_B",
    "Region C": "Hospital_C"
}

region_colors = {
    "Region A": "blue",
    "Region B": "green",
    "Region C": "purple"
}

st.subheader("Live Alternative Route Results")

for region_name, hospital_name in region_hospital_map.items():

    route_info = dynamic_routes[hospital_name]

    allocation_info = allocation_results[region_name]

    with st.expander(
        f"{region_name} — {hospital_name.replace('_', ' ')}",
        expanded=True
    ):

        route_col1, route_col2 = st.columns(2)

        with route_col1:

            st.write(
                f"**Predicted demand:** "
                f"{allocation_info['demand']:,.0f} units"
            )

            st.write(
                f"**Allocated supply:** "
                f"{allocation_info['allocated']:,.0f} units"
            )

            st.write(
                f"**Priority score:** "
                f"{allocation_info['priority']:.2f}/100"
            )

        with route_col2:

            st.write(
                f"**Demand coverage:** "
                f"{allocation_info['coverage']:.2f}%"
            )

            st.write(
                f"**Route status:** {route_info['status']}"
            )

            if route_info["path"]:

                st.write(
                    f"**Route cost:** "
                    f"{route_info['cost']} abstract cost units"
                )

        if route_info["path"]:

            st.success(
                " → ".join(route_info["path"])
            )

        else:

            st.error(
                "No available delivery route!"
            )


# ---------------------------------------------------------
# INTERACTIVE DYNAMIC MAP
# ---------------------------------------------------------

st.divider()

st.header("🗺️ Live Emergency Logistics Map")

st.caption(
    "Illustrative Hyderabad-area coordinates and simulated "
    "roads. Route costs are abstract weights, not actual "
    "travel distances or times."
)

coordinates = {

    "Warehouse": [17.3850, 78.4867],

    "Junction_A": [17.4050, 78.4700],

    "Junction_B": [17.3650, 78.5100],

    "Junction_C": [17.3500, 78.4600],

    "Hospital_A": [17.4250, 78.4450],

    "Hospital_B": [17.3300, 78.5350],

    "Hospital_C": [17.3150, 78.4300]

}

emergency_map = folium.Map(
    location=coordinates["Warehouse"],
    zoom_start=11
)

folium.Marker(
    coordinates["Warehouse"],
    popup="Central Medical Warehouse",
    tooltip="Medical Warehouse",
    icon=folium.Icon(
        color="blue",
        icon="home"
    )
).add_to(emergency_map)

for node in [
    "Junction_A",
    "Junction_B",
    "Junction_C"
]:

    folium.Marker(
        coordinates[node],
        popup=node.replace("_", " "),
        tooltip=node.replace("_", " "),
        icon=folium.Icon(
            color="orange",
            icon="info-sign"
        )
    ).add_to(emergency_map)

for hospital in [
    "Hospital_A",
    "Hospital_B",
    "Hospital_C"
]:

    folium.Marker(
        coordinates[hospital],
        popup=hospital.replace("_", " "),
        tooltip=hospital.replace("_", " "),
        icon=folium.Icon(
            color="green",
            icon="plus-sign"
        )
    ).add_to(emergency_map)

if blocked_road is not None:

    folium.PolyLine(
        [
            coordinates[blocked_road[0]],
            coordinates[blocked_road[1]]
        ],
        color="red",
        weight=6,
        dash_array="10, 10",
        tooltip="BLOCKED ROAD"
    ).add_to(emergency_map)

for region_name, hospital_name in region_hospital_map.items():

    route_info = dynamic_routes[hospital_name]

    if route_info["path"]:

        route_coordinates = [
            coordinates[node]
            for node in route_info["path"]
        ]

        folium.PolyLine(
            route_coordinates,
            color=region_colors[region_name],
            weight=5,
            tooltip=(
                f"{region_name} — "
                f"Cost: {route_info['cost']}"
            )
        ).add_to(emergency_map)

st_folium(
    emergency_map,
    width=None,
    height=550,
    returned_objects=[]
)


# ---------------------------------------------------------
# COLD-CHAIN MONITORING MODULE
# ---------------------------------------------------------

st.divider()

st.header("🌡️ AI Cold-Chain Monitoring System")

st.write(
    "Monitor simulated medical-storage temperatures, "
    "identify temperature excursions, and detect unusual "
    "sensor readings using Isolation Forest."
)

total_readings = len(cold_chain_df)

temperature_excursions = int(
    cold_chain_df["temperature_alert"].sum()
)

ml_anomalies = int(
    cold_chain_df["anomaly"].sum()
)

total_flagged = int(
    cold_chain_df["alert"].sum()
)

ml_only_anomalies = int(
    (
        cold_chain_df["anomaly"]
        & ~cold_chain_df["temperature_alert"]
    ).sum()
)

cold1, cold2, cold3, cold4 = st.columns(4)

cold1.metric(
    "Total sensor readings",
    f"{total_readings}"
)

cold2.metric(
    "Temperature excursions",
    f"{temperature_excursions}",
    delta="Outside 2–8°C illustrative range",
    delta_color="inverse"
)

cold3.metric(
    "ML anomalies",
    f"{ml_anomalies}"
)

cold4.metric(
    "Total flagged readings",
    f"{total_flagged}"
)

st.divider()

st.subheader("📉 Medical Storage Temperature Trends")

temperature_chart = px.line(
    cold_chain_df,
    x="reading_id",
    y="temperature_c",
    markers=True,
    title="Temperature Monitoring Across Sensor Readings",
    labels={
        "reading_id": "Sensor Reading ID",
        "temperature_c": "Temperature (°C)"
    }
)

temperature_chart.add_hline(
    y=2,
    line_dash="dash",
    annotation_text="Lower illustrative limit: 2°C"
)

temperature_chart.add_hline(
    y=8,
    line_dash="dash",
    annotation_text="Upper illustrative limit: 8°C"
)

st.plotly_chart(
    temperature_chart,
    use_container_width=True
)

st.subheader("🚨 Cold-Chain Alert Analysis")

status_counts = (
    cold_chain_df["status"]
    .value_counts()
    .reset_index()
)

status_counts.columns = [
    "Status",
    "Readings"
]

status_chart = px.pie(
    status_counts,
    names="Status",
    values="Readings",
    title="Distribution of Normal and Flagged Readings",
    hole=0.4
)

st.plotly_chart(
    status_chart,
    use_container_width=True
)

st.subheader("⚠️ Readings Requiring Investigation")

flagged_df = cold_chain_df[
    cold_chain_df["alert"]
].copy()

if not flagged_df.empty:

    flagged_display = flagged_df[
        [
            "reading_id",
            "temperature_c",
            "temperature_alert",
            "anomaly",
            "status"
        ]
    ].copy()

    flagged_display = flagged_display.rename(
        columns={
            "reading_id": "Reading ID",
            "temperature_c": "Temperature (°C)",
            "temperature_alert": "Temperature Excursion",
            "anomaly": "AI Anomaly",
            "status": "Alert Status"
        }
    )

    st.dataframe(
        flagged_display,
        use_container_width=True,
        hide_index=True
    )

else:

    st.success(
        "No readings were flagged in this simulation."
    )

st.info(
    f"AI detected {ml_only_anomalies} unusual reading(s) "
    "that were not outside the illustrative temperature "
    "limits. This demonstrates how anomaly detection can "
    "identify unusual patterns beyond simple threshold rules."
)

st.warning(
    "Cold-chain readings are synthetic demonstration data. "
    "The 2–8°C range is illustrative, not universal. "
    "Actual storage limits depend on the specific medical "
    "product. Flagged readings require investigation and "
    "do not automatically establish product compromise."
)


# ---------------------------------------------------------
# INTELLIGENT SUPPLY SAFETY ENGINE
# ---------------------------------------------------------

st.divider()

st.header("🛡️ Intelligent Supply Safety System")

st.write(
    "Convert cold-chain monitoring results into "
    "actionable supply safety recommendations."
)

safety_df = evaluate_supply_safety(cold_chain_df)

excursion_count = int(
    (
        safety_df["safety_status"]
        == "TEMPERATURE EXCURSION"
    ).sum()
)

anomaly_count = int(
    (
        safety_df["safety_status"]
        == "AI ANOMALY"
    ).sum()
)

normal_count = int(
    (
        safety_df["safety_status"]
        == "NORMAL"
    ).sum()
)

safety_col1, safety_col2, safety_col3 = st.columns(3)

safety_col1.metric(
    "Temperature Excursions",
    excursion_count
)

safety_col2.metric(
    "AI-only Anomalies",
    anomaly_count
)

safety_col3.metric(
    "Normal Readings",
    normal_count
)

safety_summary = pd.DataFrame({
    "Safety Status": [
        "Temperature Excursion",
        "AI Anomaly",
        "Normal"
    ],
    "Readings": [
        excursion_count,
        anomaly_count,
        normal_count
    ]
})

safety_chart = px.bar(
    safety_summary,
    x="Safety Status",
    y="Readings",
    color="Safety Status",
    title="Supply Safety Classification"
)

st.plotly_chart(
    safety_chart,
    use_container_width=True
)

st.subheader("⚠️ Supply Safety Action Report")

flagged_safety = safety_df[
    safety_df["safety_status"] != "NORMAL"
].copy()

if not flagged_safety.empty:

    st.warning(
        f"{len(flagged_safety)} sensor readings require "
        "investigation or inspection."
    )

    st.dataframe(
        flagged_safety,
        use_container_width=True,
        hide_index=True
    )

else:

    st.success(
        "No safety alerts detected."
    )

csv_report = safety_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Supply Safety Report",
    data=csv_report,
    file_name="mediroute_supply_safety_report.csv",
    mime="text/csv"
)

st.info(
    "These are simulated monitoring recommendations. "
    "A flagged reading does not automatically establish "
    "that a medical product is unsafe."
)


# ---------------------------------------------------------
# REAL-TIME EMERGENCY ALERT CENTER
# ---------------------------------------------------------

st.divider()

st.header("🚨 Real-Time Emergency Alert Center")

alerts_df = generate_alerts(
    cold_chain_df,
    allocation_results,
    dynamic_routes
)

if not alerts_df.empty:

    critical_count = len(
        alerts_df[
            alerts_df["severity"] == "CRITICAL"
        ]
    )

    warning_count = len(
        alerts_df[
            alerts_df["severity"] == "WARNING"
        ]
    )

    alert_col1, alert_col2, alert_col3 = st.columns(3)

    alert_col1.metric(
        "Total Alerts",
        len(alerts_df)
    )

    alert_col2.metric(
        "Critical Alerts",
        critical_count
    )

    alert_col3.metric(
        "Warning Alerts",
        warning_count
    )

    st.subheader("Active Emergency Alerts")

    st.dataframe(
        alerts_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Emergency Alerts CSV",
        data=alerts_df.to_csv(index=False),
        file_name="mediroute_emergency_alerts.csv",
        mime="text/csv"
    )

else:

    st.success(
        "No active emergency alerts."
    )


# ---------------------------------------------------------
# SYSTEM NOTES
# ---------------------------------------------------------

st.divider()

st.subheader("ℹ️ System Information")

st.write(
    """
    - Demand prediction uses a trained XGBoost model.
    - The active model is loaded from the AWS S3 downloaded
      model file when available, with a local fallback.
    - Priority scores use the prototype emergency priority engine.
    - Supply allocation uses Linear Programming with PuLP.
    - A 20% minimum regional coverage is applied when
      available supply makes it feasible.
    - Regions B and C use reference scenario data.
    - Dynamic routing uses NetworkX shortest-path algorithms.
    - Road closures trigger automatic route recalculation.
    - Cold-chain monitoring combines threshold alerts
      with Isolation Forest anomaly detection.
    - Route locations and costs are simulated.
    - Dataset and demonstration scenarios are synthetic.
    """
)

st.warning(
    "MediRoute AI is a prototype decision-support system. "
    "It is not validated for real-world medical dispatch, "
    "clinical decision-making, or pharmaceutical safety decisions."
)

st.caption(
    "DOOMVERSE | MediRoute AI | Hackathon Prototype"
)
