
def calculate_priority(
    severity,
    predicted_demand,
    available_stock,
    affected_population,
    road_accessibility
):
    # 1. Severity score (maximum 40)
    severity_score = (severity / 5) * 40

    # 2. Supply shortage score (maximum 25)
    shortage_ratio = max(
        0,
        (predicted_demand - available_stock) / max(predicted_demand, 1)
    )
    shortage_score = shortage_ratio * 25

    # 3. Population impact score (maximum 20)
    population_score = min(affected_population / 50000, 1) * 20

    # 4. Accessibility risk score (maximum 15)
    accessibility_score = (1 - road_accessibility) * 15

    # Total score
    total_score = (
        severity_score
        + shortage_score
        + population_score
        + accessibility_score
    )

    if total_score >= 75:
        priority = "CRITICAL"
    elif total_score >= 50:
        priority = "HIGH"
    elif total_score >= 25:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    return round(total_score, 2), priority


# Example emergency
score, priority = calculate_priority(
    severity=4,
    predicted_demand=2699,
    available_stock=300,
    affected_population=25000,
    road_accessibility=0.6
)

print("\nMEDIROUTE AI - EMERGENCY PRIORITY")
print("--------------------------------")
print("Priority score:", score, "/ 100")
print("Priority level:", priority)
