"""Scalability benchmark: build synthetic road networks and time the algorithms."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .graph import Graph
from .routing import DeliveryStop, RoutePlanner
from .shortest_path import all_pairs, dijkstra


@dataclass
class BenchmarkRow:
    nodes: int
    edges: int
    stops: int
    dijkstra_ms: float
    all_pairs_ms: float
    plan_ms: float
    nn_km: float
    ci_km: float
    best_km: float


def random_graph(n: int, seed: int = 1, extra_edges: int | None = None) -> Graph:
    """Connected random road network: spanning tree + shortcuts, plan coordinates."""
    if n < 2:
        raise ValueError("a benchmark network needs at least 2 locations")
    rng = random.Random(seed)
    graph = Graph()
    for i in range(n):
        graph.add_node(f"V{i:03d}", rng.uniform(0, 100), rng.uniform(0, 100))

    names = graph.node_names()
    for index in range(1, n):
        partner = names[rng.randrange(index)]
        graph.add_edge(names[index], partner, round(rng.uniform(1, 15), 1))

    if extra_edges is None:
        extra_edges = n  # roughly degree 4
    seen = {tuple(sorted((u, v))) for u, v, _ in graph.edges()}
    added = 0
    guard = 0
    while added < extra_edges and guard < extra_edges * 40:
        guard += 1
        u, v = rng.sample(names, 2)
        key = tuple(sorted((u, v)))
        if key in seen:
            continue
        seen.add(key)
        graph.add_edge(u, v, round(rng.uniform(1, 15), 1))
        added += 1
    return graph


def _best_ms(action, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        action()
        best = min(best, (time.perf_counter() - started) * 1000)
    return best


def _stops(graph: Graph, count: int, seed: int) -> tuple[str, list[DeliveryStop]]:
    rng = random.Random(seed)
    names = graph.node_names()
    depot = names[0]
    picks = rng.sample(names[1:], min(count, len(names) - 1))
    stops = [
        DeliveryStop(name, ready=480 + (i % 6) * 30, due=600 + (i % 8) * 45, service=5)
        for i, name in enumerate(picks)
    ]
    return depot, stops


def run_benchmark(
    sizes: tuple[int, ...] = (10, 50, 100, 200, 400),
    stops: int = 12,
    repeats: int = 3,
    seed: int = 42,
) -> list[BenchmarkRow]:
    """Time Dijkstra, all-pairs and full route optimisation for growing networks."""
    rows: list[BenchmarkRow] = []
    for size in sizes:
        graph = random_graph(size, seed=seed + size)
        depot, deliveries = _stops(graph, stops, seed + size)
        targets = [stop.name for stop in deliveries]

        dijkstra_ms = _best_ms(lambda: [dijkstra(graph, name) for name in targets[:3]], repeats)
        dijkstra_ms /= min(3, len(targets))
        pairs_ms = _best_ms(lambda: all_pairs(graph), repeats)

        planner_holder: dict[str, RoutePlanner] = {}

        def plan_once() -> list:
            planner = RoutePlanner(graph, depot, deliveries)
            planner_holder["planner"] = planner
            return planner.compare_strategies()

        plan_ms = _best_ms(plan_once, repeats)
        planner = planner_holder["planner"]
        nn = planner.nearest_neighbour()
        ci = planner.cheapest_insertion()
        best = planner.improve_two_opt(nn)

        rows.append(
            BenchmarkRow(
                nodes=size,
                edges=graph.edge_count,
                stops=len(deliveries),
                dijkstra_ms=dijkstra_ms,
                all_pairs_ms=pairs_ms,
                plan_ms=plan_ms,
                nn_km=nn.total_distance,
                ci_km=ci.total_distance,
                best_km=best.total_distance,
            )
        )
    return rows


def run_quality_benchmark(
    graph_size: int = 120,
    stop_counts: tuple[int, ...] = (5, 10, 20, 40, 80),
    seed: int = 7,
) -> list[BenchmarkRow]:
    """Measure route distance as the number of stops grows on one fixed network."""
    graph = random_graph(graph_size, seed=seed)
    rows: list[BenchmarkRow] = []
    for count in stop_counts:
        depot, deliveries = _stops(graph, count, seed + count)
        planner = RoutePlanner(graph, depot, deliveries)
        nn = planner.nearest_neighbour()
        ci = planner.cheapest_insertion()
        best = min(
            planner.improve_two_opt(nn),
            planner.improve_two_opt(ci),
            key=lambda plan: plan.total_distance,
        )
        rows.append(
            BenchmarkRow(
                nodes=graph_size,
                edges=graph.edge_count,
                stops=len(deliveries),
                dijkstra_ms=0.0,
                all_pairs_ms=0.0,
                plan_ms=0.0,
                nn_km=nn.total_distance,
                ci_km=ci.total_distance,
                best_km=best.total_distance,
            )
        )
    return rows


def format_runtime_table(rows: list[BenchmarkRow]) -> str:
    head = (
        f"{'V':>5}{'E':>6}{'stops':>7}{'Dijkstra ms':>13}"
        f"{'all-pairs ms':>14}{'planning ms':>13}"
    )
    lines = [head, "-" * len(head)]
    for row in rows:
        lines.append(
            f"{row.nodes:>5}{row.edges:>6}{row.stops:>7}{row.dijkstra_ms:>13.2f}"
            f"{row.all_pairs_ms:>14.2f}{row.plan_ms:>13.2f}"
        )
    return "\n".join(lines)


def format_quality_table(rows: list[BenchmarkRow]) -> str:
    head = f"{'stops':>6}{'NN km':>10}{'insertion km':>15}{'best km':>10}{'gain vs NN':>13}"
    lines = [head, "-" * len(head)]
    for row in rows:
        gain = 0.0 if row.nn_km == 0 else (row.nn_km - row.best_km) / row.nn_km * 100
        lines.append(
            f"{row.stops:>6}{row.nn_km:>10.1f}{row.ci_km:>15.1f}{row.best_km:>10.1f}"
            f"{gain:>12.1f}%"
        )
    return "\n".join(lines)
