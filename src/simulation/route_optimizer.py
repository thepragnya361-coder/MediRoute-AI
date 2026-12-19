
import networkx as nx


def build_road_network():
    """Create the simulated road network."""
    graph = nx.Graph()

    roads = [
        ("Warehouse", "Junction_A", 10),
        ("Warehouse", "Junction_B", 15),
        ("Warehouse", "Junction_C", 18),
        ("Junction_A", "Hospital_A", 12),
        ("Junction_C", "Hospital_A", 14),
        ("Junction_B", "Hospital_B", 12),
        ("Junction_C", "Hospital_C", 10),
        ("Junction_A", "Junction_C", 8),
        ("Junction_A", "Junction_B", 12),
        ("Junction_B", "Junction_C", 10),
    ]

    for start, end, cost in roads:
        graph.add_edge(start, end, weight=cost)

    return graph


def optimize_routes(blocked_roads=None):
    """
    Find the shortest available route to each hospital.

    blocked_roads example:
    [("Junction_A", "Hospital_A")]
    """
    graph = build_road_network()

    if blocked_roads is None:
        blocked_roads = []

    for start, end in blocked_roads:
        if graph.has_edge(start, end):
            graph.remove_edge(start, end)

    destinations = [
        "Hospital_A",
        "Hospital_B",
        "Hospital_C"
    ]

    results = {}

    for destination in destinations:
        try:
            path = nx.shortest_path(
                graph,
                source="Warehouse",
                target=destination,
                weight="weight"
            )

            cost = nx.shortest_path_length(
                graph,
                source="Warehouse",
                target=destination,
                weight="weight"
            )

            results[destination] = {
                "path": path,
                "cost": cost,
                "status": "Route available"
            }

        except nx.NetworkXNoPath:
            results[destination] = {
                "path": [],
                "cost": None,
                "status": "No available route"
            }

    return results


if __name__ == "__main__":
    print("MEDIROUTE AI - DYNAMIC ROUTE TEST")
    print("=" * 45)

    # Simulate a blocked road
    blocked = [("Junction_A", "Hospital_A")]

    print("\nBlocked road:", blocked[0])
    print("\nCalculating alternative routes...\n")

    routes = optimize_routes(blocked)

    for hospital, details in routes.items():
        print(hospital)
        print("Status:", details["status"])

        if details["path"]:
            print("Alternative route:", " -> ".join(details["path"]))
            print("Route cost:", details["cost"])

        print("-" * 35)
