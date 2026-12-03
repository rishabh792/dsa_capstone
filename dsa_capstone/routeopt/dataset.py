"""Dataset loading and saving (JSON test data)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .graph import Graph, GraphError
from .routing import DeliveryStop


@dataclass
class Network:
    """A complete problem instance: road network + depot + deliveries."""

    name: str
    depot: str
    graph: Graph
    stops: list[DeliveryStop]
    source: str = ""
    notes: str = ""

    def stop_names(self) -> list[str]:
        return [stop.name for stop in self.stops]


def load_dataset(path: str | Path) -> Network:
    """Read a JSON dataset; every structural problem raises GraphError."""
    path = Path(path)
    if not path.is_file():
        raise GraphError(f"dataset not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GraphError(f"{path.name}: invalid JSON ({exc})") from None
    if not isinstance(raw, dict):
        raise GraphError(f"{path.name}: top level must be a JSON object")

    name = str(raw.get("name") or path.stem)
    depot = raw.get("depot")
    if not isinstance(depot, str) or not depot.strip():
        raise GraphError(f"{path.name}: missing 'depot'")

    graph = Graph()
    for entry in raw.get("nodes", []):
        if not isinstance(entry, dict) or "name" not in entry:
            raise GraphError(f"{path.name}: each node needs a 'name'")
        graph.add_node(str(entry["name"]), entry.get("x", 0), entry.get("y", 0))

    for entry in raw.get("edges", []):
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise GraphError(f"{path.name}: each edge must be [from, to, km]")
        graph.add_edge(str(entry[0]), str(entry[1]), entry[2])

    if not graph.has_node(depot):
        raise GraphError(f"{path.name}: depot '{depot}' is not in the node list")

    stops: list[DeliveryStop] = []
    for entry in raw.get("deliveries", []):
        if not isinstance(entry, dict) or "name" not in entry:
            raise GraphError(f"{path.name}: each delivery needs a 'name'")
        stops.append(
            DeliveryStop(
                name=str(entry["name"]),
                ready=int(entry.get("ready", 0)),
                due=int(entry.get("due", 24 * 60)),
                service=int(entry.get("service", 5)),
            )
        )

    return Network(
        name=name,
        depot=depot,
        graph=graph,
        stops=stops,
        source=str(path),
        notes=str(raw.get("notes", "")),
    )


def save_dataset(network: Network, path: str | Path) -> Path:
    """Serialise a network back to JSON (used to create new test data)."""
    payload = {
        "name": network.name,
        "depot": network.depot,
        "notes": network.notes,
        "nodes": [
            {"name": node.name, "x": round(node.x, 2), "y": round(node.y, 2)}
            for node in network.graph.nodes.values()
        ],
        "edges": [
            [u, v, round(weight, 3)] for u, v, weight in network.graph.edges()
        ],
        "deliveries": [
            {"name": stop.name, "ready": stop.ready, "due": stop.due, "service": stop.service}
            for stop in network.stops
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
