"""Test suite: algorithms, scheduling, datasets, validation and boundary cases.

Run from the project root:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from routeopt import benchmark  # noqa: E402
from routeopt.dataset import load_dataset, save_dataset  # noqa: E402
from routeopt.graph import Graph, GraphError  # noqa: E402
from routeopt.routing import (  # noqa: E402
    DeliveryStop,
    RoutePlanner,
    build_schedule,
    hhmm,
)
from routeopt.shortest_path import INF, dijkstra, shortest_path  # noqa: E402

DATA = ROOT / "data"


def line_graph() -> Graph:
    """Depot --10-- A --10-- B (a straight road)."""
    graph = Graph()
    for name, x in (("Depot", 0), ("A", 10), ("B", 20)):
        graph.add_node(name, x, 0)
    graph.add_edge("Depot", "A", 10)
    graph.add_edge("A", "B", 10)
    return graph


def diamond_graph() -> Graph:
    """Two options from S to T: direct 10 km or detour 3+3 km."""
    graph = Graph()
    for name in ("S", "M", "T"):
        graph.add_node(name)
    graph.add_edge("S", "T", 10)
    graph.add_edge("S", "M", 3)
    graph.add_edge("M", "T", 3)
    return graph


class GraphTests(unittest.TestCase):
    def test_nodes_and_edges(self):
        graph = line_graph()
        self.assertEqual(len(graph), 3)
        self.assertEqual(graph.edge_count, 2)
        self.assertEqual(graph.weight("Depot", "A"), 10)
        self.assertEqual(graph.weight("A", "Depot"), 10)  # undirected
        self.assertEqual(len(graph.neighbors("A")), 2)
        self.assertTrue(graph.is_connected())

    def test_duplicate_node_rejected(self):
        graph = Graph()
        graph.add_node("X")
        with self.assertRaises(GraphError):
            graph.add_node("X")

    def test_empty_node_name_rejected(self):
        with self.assertRaises(GraphError):
            Graph().add_node("   ")

    def test_unknown_endpoint_rejected(self):
        graph = Graph()
        graph.add_node("X")
        with self.assertRaises(GraphError):
            graph.add_edge("X", "Ghost", 5)

    def test_self_loop_rejected(self):
        graph = Graph()
        graph.add_node("X")
        with self.assertRaises(GraphError):
            graph.add_edge("X", "X", 4)

    def test_non_positive_weight_rejected(self):
        graph = Graph()
        graph.add_node("X")
        graph.add_node("Y")
        with self.assertRaises(GraphError):
            graph.add_edge("X", "Y", 0)
        with self.assertRaises(GraphError):
            graph.add_edge("X", "Y", -3)
        with self.assertRaises(GraphError):
            graph.add_edge("X", "Y", "far")

    def test_conflicting_weight_rejected(self):
        graph = line_graph()
        with self.assertRaises(GraphError):
            graph.add_edge("Depot", "A", 99)  # road already exists at 10 km
        graph.add_edge("Depot", "B", 25)  # brand new road, accepted
        self.assertEqual(graph.weight("Depot", "B"), 25)
        graph.add_edge("B", "Depot", 25)  # same road, same weight, idempotent
        self.assertEqual(graph.edge_count, 3)

    def test_components_and_validation(self):
        graph = Graph()
        for name in ("A", "B", "C", "Lonely"):
            graph.add_node(name)
        graph.add_edge("A", "B", 2)
        graph.add_edge("B", "C", 2)
        self.assertFalse(graph.is_connected())
        self.assertEqual(len(graph.components()), 2)
        issues = " ".join(graph.validate())
        self.assertIn("disconnected", issues)
        self.assertIn("Lonely", issues)

    def test_empty_graph_validation(self):
        graph = Graph()
        self.assertTrue(graph.is_connected())  # vacuously true
        self.assertIn("no locations", " ".join(graph.validate()))


class DijkstraTests(unittest.TestCase):
    def test_distances_and_path(self):
        graph = line_graph()
        result = shortest_path(graph, "Depot", "B")
        self.assertAlmostEqual(result.distance, 20)
        self.assertEqual(result.path, ["Depot", "A", "B"])
        self.assertTrue(result.reachable)

    def test_prefers_shorter_detour(self):
        graph = diamond_graph()
        result = shortest_path(graph, "S", "T")
        self.assertAlmostEqual(result.distance, 6)
        self.assertEqual(result.path, ["S", "M", "T"])

    def test_same_source_and_target(self):
        graph = line_graph()
        result = shortest_path(graph, "A", "A")
        self.assertEqual(result.distance, 0)
        self.assertEqual(result.path, ["A"])

    def test_unreachable_is_not_an_exception(self):
        graph = Graph()
        graph.add_node("A")
        graph.add_node("B")
        result = shortest_path(graph, "A", "B")
        self.assertEqual(result.distance, INF)
        self.assertEqual(result.path, [])
        self.assertFalse(result.reachable)

    def test_unknown_endpoints_raise(self):
        graph = line_graph()
        with self.assertRaises(GraphError):
            shortest_path(graph, "Nowhere", "A")
        with self.assertRaises(GraphError):
            shortest_path(graph, "A", "Nowhere")
        with self.assertRaises(GraphError):
            dijkstra(graph, "")

    def test_single_node_graph(self):
        graph = Graph()
        graph.add_node("Only")
        dist, prev, settled = dijkstra(graph, "Only")
        self.assertEqual(dist, {"Only": 0.0})
        self.assertEqual(settled, 1)
        self.assertIsNone(prev["Only"])

    def test_settled_counter_bounded(self):
        graph = line_graph()
        result = shortest_path(graph, "Depot", "B")
        self.assertEqual(result.settled_nodes, 3)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.network = load_dataset(DATA / "city_small.json")
        self.planner = RoutePlanner(
            self.network.graph, self.network.depot, self.network.stops
        )

    def test_matrix_is_symmetric_and_consistent(self):
        planner = self.planner
        names = planner.graph.node_names()
        for u in names:
            for v in names:
                self.assertAlmostEqual(planner.distance(u, v), planner.distance(v, u))

    def test_nearest_neighbour_is_a_permutation(self):
        plan = self.planner.nearest_neighbour()
        expected = sorted(stop.name for stop in self.network.stops)
        self.assertEqual(sorted(plan.order), expected)
        self.assertEqual(len(set(plan.order)), len(plan.order))

    def test_tour_length_matches_legs(self):
        plan = self.planner.nearest_neighbour()
        legs = plan.legs()
        self.assertEqual(legs[0][0], self.planner.depot)
        self.assertEqual(legs[-1][1], self.planner.depot)
        total = sum(self.planner.distance(u, v) for u, v in legs)
        self.assertAlmostEqual(total, plan.total_distance)

    def test_two_opt_never_worse(self):
        nn = self.planner.nearest_neighbour()
        improved = self.planner.improve_two_opt(nn)
        self.assertLessEqual(improved.total_distance, nn.total_distance + 1e-9)
        self.assertEqual(sorted(improved.order), sorted(nn.order))

    def test_cheapest_insertion_is_valid(self):
        plan = self.planner.cheapest_insertion()
        self.assertEqual(sorted(plan.order), sorted(st.name for st in self.network.stops))
        self.assertEqual(len(self.planner.leg_paths(plan)), len(plan.order) + 1)

    def test_best_plan_is_the_shortest(self):
        plans = self.planner.compare_strategies()
        self.assertEqual(len(plans), 4)
        self.assertEqual(
            plans[0].total_distance, min(plan.total_distance for plan in plans)
        )
        self.assertEqual(self.planner.best_plan().total_distance, plans[0].total_distance)

    def test_edd_order_sorted_by_due(self):
        plan = self.planner.earliest_due_order()
        dues = [self.planner.by_name[name].due for name in plan.order]
        self.assertEqual(dues, sorted(dues))

    def test_planner_rejects_empty_stops(self):
        with self.assertRaises(GraphError):
            RoutePlanner(self.network.graph, "Warehouse", [])

    def test_planner_rejects_duplicate_stops(self):
        stops = [DeliveryStop("A"), DeliveryStop("A")]
        with self.assertRaises(GraphError):
            RoutePlanner(self.network.graph, "Warehouse", stops)

    def test_planner_rejects_depot_as_stop(self):
        with self.assertRaises(GraphError):
            RoutePlanner(
                self.network.graph, "Warehouse", [DeliveryStop("Warehouse")]
            )

    def test_planner_rejects_unknown_stop(self):
        with self.assertRaises(GraphError):
            RoutePlanner(self.network.graph, "Warehouse", [DeliveryStop("Atlantis")])

    def test_planner_rejects_unknown_depot(self):
        with self.assertRaises(GraphError):
            RoutePlanner(self.network.graph, "Atlantis", [DeliveryStop("A")])

    def test_disconnected_dataset_is_refused(self):
        network = load_dataset(DATA / "disconnected.json")
        with self.assertRaises(GraphError) as ctx:
            RoutePlanner(network.graph, network.depot, network.stops)
        self.assertIn("Island2", str(ctx.exception))


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.graph = line_graph()
        self.stops = [
            DeliveryStop("A", ready=0, due=700, service=5),
            DeliveryStop("B", ready=0, due=700, service=5),
        ]
        self.planner = RoutePlanner(self.graph, "Depot", self.stops)
        self.plan = RoutePlanner(self.graph, "Depot", self.stops).nearest_neighbour()

    def test_forward_pass_times(self):
        schedule = build_schedule(self.planner, self.plan, 480)
        self.assertEqual([row.stop for row in schedule.rows], ["A", "B"])
        first, second = schedule.rows
        self.assertAlmostEqual(first.arrival, 490)
        self.assertAlmostEqual(first.start, 490)
        self.assertAlmostEqual(first.finish, 495)
        self.assertAlmostEqual(second.arrival, 505)
        self.assertAlmostEqual(second.finish, 510)
        self.assertAlmostEqual(schedule.finish_time, 530)
        self.assertEqual(schedule.late_count, 0)
        self.assertEqual(schedule.total_lateness, 0)

    def test_late_delivery_detected(self):
        stops = [
            DeliveryStop("A", ready=0, due=492, service=5),
            DeliveryStop("B", ready=0, due=700, service=5),
        ]
        planner = RoutePlanner(self.graph, "Depot", stops)
        plan = planner.nearest_neighbour()
        schedule = build_schedule(planner, plan, 480)
        self.assertAlmostEqual(schedule.rows[0].lateness, 3)
        self.assertEqual(schedule.rows[0].status, "LATE")
        self.assertEqual(schedule.late_count, 1)
        self.assertEqual(schedule.on_time_count, 1)

    def test_waiting_for_window(self):
        stops = [DeliveryStop("A", ready=500, due=700, service=5)] + [
            DeliveryStop("B", ready=0, due=700, service=5)
        ]
        planner = RoutePlanner(self.graph, "Depot", stops)
        schedule = build_schedule(planner, planner.nearest_neighbour(), 480)
        first = schedule.rows[0]
        self.assertAlmostEqual(first.arrival, 490)
        self.assertAlmostEqual(first.wait, 10)
        self.assertAlmostEqual(first.start, 500)
        self.assertAlmostEqual(schedule.total_wait, 10)
        self.assertEqual(first.status, "early")

    def test_makespan_and_totals(self):
        schedule = build_schedule(self.planner, self.plan, 480)
        self.assertAlmostEqual(schedule.makespan, 50)
        self.assertAlmostEqual(schedule.total_service, 10)
        self.assertIn("distance", schedule.table())

    def test_stop_validation(self):
        with self.assertRaises(GraphError):
            DeliveryStop("X", ready=-1)
        with self.assertRaises(GraphError):
            DeliveryStop("X", ready=600, due=500)
        with self.assertRaises(GraphError):
            DeliveryStop("X", service=-2)

    def test_hhmm_formatting(self):
        self.assertEqual(hhmm(480), "08:00")
        self.assertEqual(hhmm(0), "00:00")
        self.assertEqual(hhmm(24 * 60), "00:00")  # wraps to midnight
        self.assertEqual(hhmm(23 * 60 + 59), "23:59")


class DatasetTests(unittest.TestCase):
    def test_load_small(self):
        network = load_dataset(DATA / "city_small.json")
        self.assertEqual(network.depot, "Warehouse")
        self.assertEqual(len(network.graph), 10)
        self.assertEqual(network.graph.edge_count, 16)
        self.assertEqual(len(network.stops), 7)
        self.assertEqual(network.source, str(DATA / "city_small.json"))

    def test_load_medium(self):
        network = load_dataset(DATA / "city_medium.json")
        self.assertEqual(len(network.graph), 24)
        self.assertTrue(network.graph.is_connected())

    def test_missing_file(self):
        with self.assertRaises(GraphError):
            load_dataset(DATA / "nope.json")

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            with self.assertRaises(GraphError):
                load_dataset(broken)

    def test_missing_depot_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "no_depot.json"
            path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
            with self.assertRaises(GraphError):
                load_dataset(path)

    def test_negative_weight_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_weight.json"
            path.write_text(
                json.dumps(
                    {
                        "depot": "A",
                        "nodes": [{"name": "A"}, {"name": "B"}],
                        "edges": [["A", "B", -5]],
                        "deliveries": [{"name": "B"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(GraphError):
                load_dataset(path)

    def test_depot_not_in_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_depot.json"
            path.write_text(
                json.dumps({"depot": "Z", "nodes": [{"name": "A"}], "edges": []}),
                encoding="utf-8",
            )
            with self.assertRaises(GraphError):
                load_dataset(path)

    def test_save_load_roundtrip(self):
        network = load_dataset(DATA / "city_small.json")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "copy.json"
            save_dataset(network, target)
            again = load_dataset(target)
        self.assertEqual(again.depot, network.depot)
        self.assertEqual(len(again.graph), len(network.graph))
        self.assertEqual(again.graph.edge_count, network.graph.edge_count)
        self.assertEqual(
            [(s.name, s.ready, s.due, s.service) for s in again.stops],
            [(s.name, s.ready, s.due, s.service) for s in network.stops],
        )


class BenchmarkTests(unittest.TestCase):
    def test_random_graph_connected(self):
        graph = benchmark.random_graph(40, seed=3)
        self.assertTrue(graph.is_connected())
        self.assertGreaterEqual(graph.edge_count, len(graph) - 1)

    def test_random_graph_requires_two_nodes(self):
        with self.assertRaises(ValueError):
            benchmark.random_graph(1)

    def test_single_benchmark_row(self):
        rows = benchmark.run_benchmark(sizes=(20,), stops=5, repeats=1, seed=11)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertGreater(row.dijkstra_ms, 0)
        self.assertGreater(row.all_pairs_ms, 0)
        self.assertGreater(row.best_km, 0)
        self.assertLessEqual(row.best_km, row.nn_km + 1e-9)
        self.assertIn("Dijkstra", benchmark.format_runtime_table(rows))
        self.assertIn("gain", benchmark.format_quality_table(rows))

    def test_quality_benchmark_monotonic_stop_counts(self):
        rows = benchmark.run_quality_benchmark(graph_size=40, stop_counts=(3, 6), seed=5)
        self.assertEqual([row.stops for row in rows], [3, 6])


class MainHelpersTests(unittest.TestCase):
    def test_parse_hhmm(self):
        from main import parse_hhmm

        self.assertEqual(parse_hhmm("08:30"), 510)
        self.assertEqual(parse_hhmm("0:00"), 0)
        for bad in ("", "abc", "25:00", "12:75", "24:00", "8-30"):
            with self.assertRaises(GraphError):
                parse_hhmm(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
