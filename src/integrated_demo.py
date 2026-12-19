
import pandas as pd
import networkx as nx
import pulp
import joblib

# ==========================================
# 1. LOAD TRAINED DEMAND PREDICTION MODEL
# ==========================================

model = joblib.load("models/best_demand_model.pkl")

# ==========================================
# 2. DEFINE EMERGENCY REGIONS
# ==========================================

regions = {
    "Region_A": {
        "population_affected": 25000,
        "disaster_severity": 4,
        "temperature_c": -5,
        "rainfall_mm": 80,
        "road_accessibility": 0.6,
        "hospital_beds_available": 150,
        "current_medical_stock": 300,
        "destination": "Hospital_A"
    },

    "Region_B": {
        "population_affected": 18000,
        "disaster_severity": 5,
        "temperature_c": -10,
        "rainfall_mm": 120,
        "road_accessibility": 0.3,
        "hospital_beds_available": 80,
        "current_medical_stock": 200,
        "destination": "Hospital_B"
    },

    "Region_C": {
        "population_affected": 12000,
        "disaster_severity": 3,
        "temperature_c": 8,
        "rainfall_mm": 40,
        "road_accessibility": 0.9,
        "hospital_beds_available": 250,
        "current_medical_stock": 500,
        "destination": "Hospital_C"
    }
}

# ==========================================
# 3. PREDICT MEDICAL DEMAND
# ==========================================

feature_names = [
    "population_affected",
    "disaster_severity",
    "temperature_c",
    "rainfall_mm",
    "road_accessibility",
    "hospital_beds_available",
    "current_medical_stock"
]

for name, d in regions.items():

    input_data = pd.DataFrame(
        [[d[feature] for feature in feature_names]],
        columns=feature_names
    )

    prediction = model.predict(input_data)[0]

    d["predicted_demand"] = int(round(prediction))

# ==========================================
# 4. CALCULATE PRIORITY SCORES
# ==========================================

for name, d in regions.items():

    demand = d["predicted_demand"]

    severity_score = (
        d["disaster_severity"] / 5
    ) * 40

    shortage_score = (
        max(0, demand - d["current_medical_stock"])
        / demand
    ) * 25 if demand > 0 else 0

    population_score = min(
        d["population_affected"] / 50000, 1
    ) * 20

    accessibility_score = (
        1 - d["road_accessibility"]
    ) * 15

    priority = (
        severity_score
        + shortage_score
        + population_score
        + accessibility_score
    )

    d["priority_score"] = round(priority, 2)

# ==========================================
# 5. OPTIMISE MEDICAL SUPPLY ALLOCATION
# ==========================================

total_supply = 5000
minimum_coverage = 0.20

problem = pulp.LpProblem(
    "Medical_Supply_Allocation",
    pulp.LpMaximize
)

allocation = {}

for name, d in regions.items():

    allocation[name] = pulp.LpVariable(
        f"allocation_{name}",
        lowBound=0,
        upBound=d["predicted_demand"]
    )

# Objective: prioritise weighted supply coverage
problem += pulp.lpSum(
    (
        d["priority_score"] / d["predicted_demand"]
    ) * allocation[name]
    for name, d in regions.items()
)

# Total available supply constraint
problem += pulp.lpSum(
    allocation[name] for name in regions
) <= total_supply

# Minimum regional coverage constraint
for name, d in regions.items():

    problem += (
        allocation[name]
        >= minimum_coverage * d["predicted_demand"]
    )

problem.solve(pulp.PULP_CBC_CMD(msg=False))

for name, d in regions.items():

    d["allocated"] = round(
        pulp.value(allocation[name]), 2
    )

# ==========================================
# 6. BUILD ROAD NETWORK AND FIND ROUTES
# ==========================================

road_graph = nx.Graph()

roads = [
    ("Warehouse", "Junction_A", 10),
    ("Junction_A", "Hospital_A", 12),
    ("Warehouse", "Junction_B", 15),
    ("Junction_B", "Hospital_B", 12),
    ("Warehouse", "Junction_C", 18),
    ("Junction_C", "Hospital_C", 10),
    ("Junction_A", "Junction_C", 8),
    ("Junction_C", "Hospital_A", 14)
]

for start, end, cost in roads:

    road_graph.add_edge(
        start,
        end,
        weight=cost
    )

# Simulate a blocked road
road_graph.remove_edge(
    "Junction_A",
    "Hospital_A"
)

# Find the shortest available route
for name, d in regions.items():

    destination = d["destination"]

    try:

        route = nx.shortest_path(
            road_graph,
            source="Warehouse",
            target=destination,
            weight="weight"
        )

        cost = nx.shortest_path_length(
            road_graph,
            source="Warehouse",
            target=destination,
            weight="weight"
        )

        d["route"] = route
        d["travel_cost"] = cost

    except (nx.NetworkXNoPath, nx.NodeNotFound):

        d["route"] = None
        d["travel_cost"] = None

# ==========================================
# 7. DISPLAY INTEGRATED RESPONSE
# ==========================================

print("\n========================================")
print("       MEDIROUTE AI RESPONSE SYSTEM")
print("========================================")

for name, d in regions.items():

    print(f"\n{name}")
    print("-" * 35)

    print(
        "Predicted medical demand:",
        d["predicted_demand"], "units"
    )

    print(
        "Priority score:",
        d["priority_score"], "/ 100"
    )

    print(
        "Allocated medical supplies:",
        d["allocated"], "units"
    )

    coverage = (
        d["allocated"] / d["predicted_demand"] * 100
        if d["predicted_demand"] > 0 else 0
    )

    print(
        "Demand coverage:",
        round(coverage, 2), "%"
    )

    if d["route"]:

        print(
            "Recommended route:",
            " -> ".join(d["route"])
        )

        print(
            "Simulated travel cost:",
            d["travel_cost"]
        )

    else:

        print("Route status: No available route")

print("\n========================================")
print("       RESPONSE PLANNING COMPLETED")
print("========================================")
