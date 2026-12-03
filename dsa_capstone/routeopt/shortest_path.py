"""Shortest path computation.

Dijkstra's algorithm driven by a binary min-heap (``heapq``)::

    while heap:
        d, u = heappop(heap)      # cheapest unfinished node   O(log V)
        for v, w in adj[u]:       # every road once            O(E) total
            relax(u, v, w)

Time  : O((V + E) log V) for one source, O(V (V + E) log V) for all pairs.
Space : O(V + E)  (distance table, predecessor table, heap).

All weights are strictly positive, which is what Dijkstra requires; the graph
module rejects zero / negative roads before they reach this code.
"""

from __future__ import annotations

import heapq
from typing import NamedTuple

from .graph import Graph, GraphError

INF = float("inf")


class PathResult(NamedTuple):
    """Outcome of one point-to-point query."""

    source: str
    target: str
    distance: float
    path: list[str]
    settled_nodes: int  # nodes finalised by Dijkstra, useful for benchmarking

    @property
    def reachable(self) -> bool:
        return self.distance != INF and bool(self.path)


def dijkstra(graph: Graph, source: str) -> tuple[dict[str, float], dict[str, str | None], int]:
    """Single-source shortest distances from ``source``.

    Returns (dist, prev, settled) where ``prev`` allows path reconstruction and
    ``settled`` counts the nodes whose final distance was fixed.
    """
    if not graph.has_node(source):
        raise GraphError(f"unknown source location: '{source}'")

    dist: dict[str, float] = dict.fromkeys(graph.nodes, INF)
    prev: dict[str, str | None] = dict.fromkeys(graph.nodes, None)
    dist[source.strip()] = 0.0

    heap: list[tuple[float, str]] = [(0.0, source.strip())]
    settled = 0
    while heap:
        current_dist, u = heapq.heappop(heap)
        if current_dist > dist[u]:  # stale heap entry (lazy deletion)
            continue
        settled += 1
        for v, weight in graph.neighbors(u).items():
            new_dist = current_dist + weight
            if new_dist < dist[v]:
                dist[v] = new_dist
                prev[v] = u
                heapq.heappush(heap, (new_dist, v))
    return dist, prev, settled


def _rebuild_path(prev: dict[str, str | None], source: str, target: str) -> list[str]:
    path: list[str] = []
    node: str | None = target
    while node is not None:
        path.append(node)
        if node == source:
            break
        node = prev[node]
    else:  # pragma: no cover - defensive
        return []
    path.reverse()
    return path if path and path[0] == source else []


def shortest_path(graph: Graph, source: str, target: str) -> PathResult:
    """Cheapest route between two locations.

    Raises GraphError for unknown locations. An unreachable target is reported
    with distance ``inf`` and an empty path (a normal result, not an error).
    """
    if not graph.has_node(target):
        raise GraphError(f"unknown target location: '{target}'")
    dist, prev, settled = dijkstra(graph, source)
    target = target.strip()
    distance = dist[target]
    path = [] if distance == INF else _rebuild_path(prev, source.strip(), target)
    return PathResult(source.strip(), target, distance, path, settled)


def all_pairs(graph: Graph) -> dict[str, dict[str, float]]:
    """Distance matrix for every ordered pair (V runs of Dijkstra)."""
    matrix: dict[str, dict[str, float]] = {}
    for name in graph.nodes:
        dist, _, _ = dijkstra(graph, name)
        matrix[name] = dist
    return matrix


def describe_path(graph: Graph, result: PathResult) -> str:
    """Readable one-line description with per-leg distances."""
    if not result.reachable:
        return (
            f"no route from '{result.source}' to '{result.target}' "
            "(graph is disconnected for these locations)"
        )
    parts: list[str] = []
    for u, v in zip(result.path, result.path[1:]):
        parts.append(f"{u} -{graph.weight(u, v):g}-> {v}")
    return f"{' | '.join(parts)}  = {result.distance:g} km"
