
import pulp

regions = {
    "Region_A": {"demand": 1000, "priority": 90},
    "Region_B": {"demand": 1500, "priority": 70},
    "Region_C": {"demand": 800, "priority": 50}
}

total_supply = 2000
minimum_coverage = 0.20

problem = pulp.LpProblem(
    "Fair_Medical_Supply_Allocation",
    pulp.LpMaximize
)

allocation = {
    region: pulp.LpVariable(
        f"allocation_{region}",
        lowBound=0,
        cat="Continuous"
    )
    for region in regions
}

# Maximise priority-weighted supply coverage
problem += pulp.lpSum(
    allocation[r] / regions[r]["demand"]
    * regions[r]["priority"]
    for r in regions
)

# Never exceed regional demand
for region in regions:
    problem += (
        allocation[region] <= regions[region]["demand"]
    )

# Minimum coverage for every region
for region in regions:
    problem += (
        allocation[region]
        >= minimum_coverage * regions[region]["demand"]
    )

# Total supply constraint
problem += pulp.lpSum(allocation.values()) <= total_supply

# Solve
problem.solve(pulp.PULP_CBC_CMD(msg=False))

print("\nMEDIROUTE AI - FAIR SUPPLY ALLOCATION")
print("------------------------------------")

for region in regions:
    allocated = pulp.value(allocation[region])
    demand = regions[region]["demand"]

    print(f"\n{region}")
    print("Demand:", demand)
    print("Allocated:", round(allocated, 2))
    print("Coverage:", round(allocated / demand * 100, 2), "%")

print("\nTotal allocated:", round(
    sum(pulp.value(v) for v in allocation.values()), 2
))

print("Solver status:", pulp.LpStatus[problem.status])
