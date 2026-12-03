"""Graph representation of the delivery network.

Data structures
---------------
* ``dict`` (hash map)        node name -> Node                O(1) average lookup
* ``dict`` of ``dict``      adjacency list node -> {nbr: km}   memory O(V + E)
* ``list``                  ordered output of nodes/edges      iteration O(V)
* ``set``                   connectivity / visited marks       O(1) membership

The network is an undirected, weighted graph: locations are vertices and roads
are edges weighted by distance in kilometres.
"""

from __future__ import annotations

from dataclasses import dataclass


class GraphError(ValueError):
    """Raised when network data is invalid or a request is impossible."""


@dataclass
class Node:
    """A delivery location (depot, customer, hub ...)."""

    name: str
    x: float = 0.0
    y: float = 0.0


class Graph:
    """Undirected weighted graph stored as an adjacency list."""

    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self._adj: dict[str, dict[str, float]] = {}
        self._edges: set[tuple[str, str]] = set()

    # ------------------------------------------------------------------ build
    def add_node(self, name: str, x: float = 0.0, y: float = 0.0) -> Node:
        if not isinstance(name, str) or not name.strip():
            raise GraphError("location name must be a non-empty string")
        name = name.strip()
        if name in self.nodes:
            raise GraphError(f"duplicate location: '{name}'")
        node = Node(name, float(x), float(y))
        self.nodes[name] = node
        self._adj[name] = {}
        return node

    def add_edge(self, u: str, v: str, weight: float) -> None:
        """Add an undirected road between two existing locations."""
        u, v = self._check_node(u), self._check_node(v)
        if u == v:
            raise GraphError(f"self loop not allowed: '{u}'")
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            raise GraphError(f"edge weight must be a number, got {weight!r}") from None
        if weight != weight:  # NaN
            raise GraphError("edge weight must be a number")
        if weight <= 0:
            raise GraphError(f"edge weight must be greater than zero: '{u}' - '{v}'")

        previous = self._adj[u].get(v)
        if previous is not None and previous != weight:
            raise GraphError(f"conflicting weight for road '{u}' - '{v}'")
        self._adj[u][v] = weight
        self._adj[v][u] = weight
        self._edges.add((min(u, v), max(u, v)))

    # ------------------------------------------------------------- accessors
    def _check_node(self, name: str) -> str:
        if not isinstance(name, str):
            raise GraphError("location name must be a string")
        name = name.strip()
        if name not in self.nodes:
            raise GraphError(
                f"unknown location: '{name}' (known: {', '.join(sorted(self.nodes)) or 'none'})"
            )
        return name

    def has_node(self, name: str) -> bool:
        return isinstance(name, str) and name.strip() in self.nodes

    def neighbors(self, name: str) -> dict[str, float]:
        """Return {neighbour: km} for a location (empty dict if isolated)."""
        return self._adj[self._check_node(name)]

    def weight(self, u: str, v: str) -> float | None:
        return self._adj[self._check_node(u)].get(self._check_node(v))

    def node_names(self) -> list[str]:
        return list(self.nodes)

    def edges(self) -> list[tuple[str, str, float]]:
        """Unique roads as (u, v, km), sorted for stable output."""
        return [(u, v, self._adj[u][v]) for u, v in sorted(self._edges)]

    def is_isolated(self, name: str) -> bool:
        return not self._adj[self._check_node(name)]

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.strip() in self.nodes

    # ------------------------------------------------------------ validation
    def components(self) -> list[set[str]]:
        """Connected components (iterative DFS, avoids recursion limits)."""
        seen: set[str] = set()
        groups: list[set[str]] = []
        for start in self.nodes:
            if start in seen:
                continue
            group: set[str] = set()
            stack = [start]
            while stack:
                current = stack.pop()
                if current in group:
                    continue
                group.add(current)
                stack.extend(self._adj[current])
            seen |= group
            groups.append(group)
        return groups

    def is_connected(self) -> bool:
        return len(self.nodes) <= 1 or len(self.components()) == 1

    def validate(self) -> list[str]:
        """Collect human readable warnings about the network."""
        issues: list[str] = []
        if not self.nodes:
            issues.append("network has no locations")
        if len(self.nodes) and self.edge_count == 0:
            issues.append("network has locations but no roads")
        isolated = [name for name in self.nodes if self.is_isolated(name)]
        if isolated:
            issues.append(f"unreachable locations (no roads): {', '.join(sorted(isolated))}")
        groups = self.components()
        if len(groups) > 1:
            listing = " | ".join("{" + ", ".join(sorted(g)) + "}" for g in groups)
            issues.append(f"network is disconnected into {len(groups)} parts: {listing}")
        if len(self.nodes) > 1 and self.edge_count < len(self.nodes) - 1:
            issues.append("road count is below V-1, some locations cannot be reached")
        return issues

    def summary(self) -> str:
        density = 0.0
        n = len(self.nodes)
        if n > 1:
            density = self.edge_count / (n * (n - 1) / 2)
        avg_degree = 0.0 if not n else 2 * self.edge_count / n
        lines = [
            f"locations (V) : {n}",
            f"roads     (E) : {self.edge_count}",
            f"density       : {density:.3f}",
            f"avg degree    : {avg_degree:.2f}",
            f"connected     : {'yes' if self.is_connected() else 'no'}",
        ]
        for issue in self.validate():
            lines.append(f"warning       : {issue}")
        return "\n".join(lines)
