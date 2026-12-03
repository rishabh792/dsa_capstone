"""Smart Delivery Route Optimization System - algorithm package.

Modules
-------
graph         undirected weighted graph (adjacency list + hash maps)
shortest_path Dijkstra with a binary min-heap, all-pairs distance table
routing       greedy route construction, 2-opt, time-window scheduling
dataset       JSON test-data loading/saving
visualize     matplotlib route map, schedule Gantt chart, benchmark charts
benchmark     synthetic graph generation and runtime measurements
"""

from .graph import Graph, GraphError, Node
from .routing import (
    DeliveryStop,
    RoutePlan,
    RoutePlanner,
    Schedule,
    build_schedule,
    hhmm,
)
from .shortest_path import PathResult, all_pairs, dijkstra, shortest_path

__all__ = [
    "Graph",
    "GraphError",
    "Node",
    "DeliveryStop",
    "RoutePlan",
    "RoutePlanner",
    "Schedule",
    "build_schedule",
    "hhmm",
    "PathResult",
    "all_pairs",
    "dijkstra",
    "shortest_path",
]
