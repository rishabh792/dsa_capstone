"""Route planning (greedy TSP heuristics) and time-window scheduling.

Strategies
----------
* Nearest Neighbour   - greedy construction, O(n^2)
* Cheapest Insertion  - greedy construction, O(n^3)
* 2-opt               - local search improvement, O(n^2) per improving pass
* Earliest Due Date   - greedy time-window priority order (scheduling baseline)

All distances between stops come from one all-pairs table built with Dijkstra,
so route construction itself is pure array lookups.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .graph import Graph, GraphError
from .shortest_path import INF, all_pairs

DAY = 24 * 60


def hhmm(minutes: float) -> str:
    """Convert minutes-from-midnight to 'HH:MM' (wraps past midnight)."""
    total = int(round(minutes)) % DAY
    return f"{total // 60:02d}:{total % 60:02d}"


@dataclass(frozen=True)
class DeliveryStop:
    """A customer with a time window and a service duration (minutes)."""

    name: str
    ready: int = 0
    due: int = DAY
    service: int = 5

    def __post_init__(self) -> None:
        if self.ready < 0:
            raise GraphError(f"'{self.name}': ready time cannot be negative")
        if self.due < self.ready:
            raise GraphError(f"'{self.name}': due time {self.due} is before ready time {self.ready}")
        if self.service < 0:
            raise GraphError(f"'{self.name}': service time cannot be negative")


@dataclass
class RoutePlan:
    strategy: str
    depot: str
    order: list[str]
    total_distance: float
    elapsed_ms: float = 0.0

    def legs(self) -> list[tuple[str, str]]:
        full = [self.depot, *self.order, self.depot]
        return list(zip(full, full[1:]))

    def describe(self) -> str:
        stops = " -> ".join(self.order) if self.order else "(no stops)"
        return f"{self.strategy:<18} {self.depot} -> {stops} -> {self.depot}  [{self.total_distance:.1f} km]"


@dataclass
class ScheduleRow:
    position: int
    stop: str
    arrival: float
    wait: float
    start: float
    finish: float
    ready: float
    due: float
    lateness: float

    @property
    def status(self) -> str:
        if self.lateness > 0:
            return "LATE"
        return "early" if self.wait > 0 else "on time"


@dataclass
class Schedule:
    plan: RoutePlan
    rows: list[ScheduleRow]
    start_time: float
    total_distance: float
    total_wait: float
    total_lateness: float
    total_service: float
    finish_time: float

    @property
    def late_count(self) -> int:
        return sum(1 for row in self.rows if row.lateness > 0)

    @property
    def on_time_count(self) -> int:
        return len(self.rows) - self.late_count

    @property
    def makespan(self) -> float:
        return self.finish_time - self.start_time

    def table(self) -> str:
        head = (
            f"{'#':>2}  {'stop':<14}{'arrive':>7}{'wait':>6}{'start':>7}"
            f"{'finish':>7}{'due':>7}{'late':>6}  status"
        )
        lines = [head, "-" * len(head)]
        for row in self.rows:
            lines.append(
                f"{row.position:>2}  {row.stop:<14}{hhmm(row.arrival):>7}{int(row.wait):>6}"
                f"{hhmm(row.start):>7}{hhmm(row.finish):>7}{hhmm(row.due):>7}"
                f"{int(row.lateness):>6}  {row.status}"
            )
        lines.append("-" * len(head))
        lines.append(
            f"distance {self.total_distance:.1f} km | wait {int(self.total_wait)} min | "
            f"service {int(self.total_service)} min | late {self.late_count}/{len(self.rows)}"
        )
        lines.append(
            f"total lateness {int(self.total_lateness)} min | back at the depot "
            f"{hhmm(self.finish_time)}"
        )
        return "\n".join(lines)


class RoutePlanner:
    """Builds and scores delivery routes for one depot and one stop list."""

    def __init__(self, graph: Graph, depot: str, stops: list[DeliveryStop]) -> None:
        if not graph.has_node(depot):
            raise GraphError(f"unknown depot location: '{depot}'")
        if not stops:
            raise GraphError("at least one delivery stop is required")
        names = [stop.name for stop in stops]
        if len(set(names)) != len(names):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            raise GraphError(f"duplicate delivery stops: {', '.join(duplicates)}")
        if depot.strip() in {name.strip() for name in names}:
            raise GraphError("the depot cannot also be a delivery stop")

        self.graph = graph
        self.depot = depot.strip()
        self.stops: list[DeliveryStop] = list(stops)
        self.by_name: dict[str, DeliveryStop] = {stop.name.strip(): stop for stop in stops}

        missing = [name for name in self.by_name if not graph.has_node(name)]
        if missing:
            raise GraphError(f"delivery stops missing from network: {', '.join(sorted(missing))}")

        self.matrix = all_pairs(graph)  # O(V (V+E) log V), reused by every strategy
        unreachable = [
            name for name in self.by_name if self.matrix[self.depot].get(name.strip(), INF) == INF
        ]
        if unreachable:
            raise GraphError(
                "no road connection from the depot to: " + ", ".join(sorted(unreachable))
            )

    # ------------------------------------------------------------- distances
    def distance(self, a: str, b: str) -> float:
        return self.matrix[a.strip()][b.strip()]

    def tour_length(self, order: list[str]) -> float:
        full = [self.depot, *order, self.depot]
        return sum(self.distance(a, b) for a, b in zip(full, full[1:]))

    def is_reachable(self, name: str) -> bool:
        return self.matrix[self.depot].get(name.strip(), INF) != INF

    # ------------------------------------------------------------ strategies
    def nearest_neighbour(self) -> RoutePlan:
        """At each step travel to the closest unvisited stop (classic greedy)."""
        started = time.perf_counter()
        remaining = [stop.name.strip() for stop in self.stops]
        order: list[str] = []
        current = self.depot
        while remaining:
            nxt = min(remaining, key=lambda name: self.distance(current, name))
            order.append(nxt)
            remaining.remove(nxt)
            current = nxt
        return RoutePlan(
            "nearest-neighbour",
            self.depot,
            order,
            self.tour_length(order),
            (time.perf_counter() - started) * 1000,
        )

    def cheapest_insertion(self) -> RoutePlan:
        """Insert each unvisited stop where it adds the least extra distance."""
        started = time.perf_counter()
        remaining = [stop.name.strip() for stop in self.stops]
        # Interior stops first: those far from the depot tend to be badly served
        # by nearest neighbour, so seed the tour with the two most distant ones.
        seed = max(remaining, key=lambda name: self.distance(self.depot, name))
        order = [seed]
        remaining.remove(seed)
        while remaining:
            best_delta = INF
            best_pos = 0
            best_stop = remaining[0]
            for stop in remaining:
                for pos in range(len(order) + 1):
                    prev = self.depot if pos == 0 else order[pos - 1]
                    nxt = self.depot if pos == len(order) else order[pos]
                    delta = (
                        self.distance(prev, stop)
                        + self.distance(stop, nxt)
                        - self.distance(prev, nxt)
                    )
                    if delta < best_delta:
                        best_delta, best_pos, best_stop = delta, pos, stop
            order.insert(best_pos, best_stop)
            remaining.remove(best_stop)
        return RoutePlan(
            "cheapest-insertion",
            self.depot,
            order,
            self.tour_length(order),
            (time.perf_counter() - started) * 1000,
        )

    def improve_two_opt(self, plan: RoutePlan, max_passes: int = 50) -> RoutePlan:
        """Reverse segments while that shortens the tour (depot stays fixed)."""
        started = time.perf_counter()
        order = list(plan.order)
        passes = 0
        improved = True
        while improved and passes < max_passes:
            improved = False
            passes += 1
            for i in range(len(order) - 1):
                before = self.depot if i == 0 else order[i - 1]
                for j in range(i + 1, len(order)):
                    after = self.depot if j == len(order) - 1 else order[j + 1]
                    # O(1) gain of reversing order[i..j] instead of rebuilding the tour.
                    delta = (
                        self.distance(before, order[j])
                        + self.distance(order[i], after)
                        - self.distance(before, order[i])
                        - self.distance(order[j], after)
                    )
                    if delta < -1e-9:
                        order[i : j + 1] = reversed(order[i : j + 1])
                        before = self.depot if i == 0 else order[i - 1]
                        improved = True
        return RoutePlan(
            plan.strategy + " + 2-opt",
            self.depot,
            order,
            self.tour_length(order),
            plan.elapsed_ms + (time.perf_counter() - started) * 1000,
        )

    def earliest_due_order(self) -> RoutePlan:
        """Greedy scheduling order: serve the earliest deadline first (EDD)."""
        started = time.perf_counter()
        order = [
            stop.name.strip()
            for stop in sorted(
                self.stops, key=lambda s: (s.due, self.distance(self.depot, s.name.strip()))
            )
        ]
        return RoutePlan(
            "earliest-due-date",
            self.depot,
            order,
            self.tour_length(order),
            (time.perf_counter() - started) * 1000,
        )

    def compare_strategies(self) -> list[RoutePlan]:
        """Run every distance-oriented strategy, best distance first."""
        nn = self.nearest_neighbour()
        ci = self.cheapest_insertion()
        plans = [nn, self.improve_two_opt(nn), ci, self.improve_two_opt(ci)]
        return sorted(plans, key=lambda plan: plan.total_distance)

    def best_plan(self) -> RoutePlan:
        return self.compare_strategies()[0]

    # -------------------------------------------------------------- geometry
    def leg_paths(self, plan: RoutePlan) -> list[tuple[str, str, list[str], float]]:
        """Actual road path (list of nodes) for every leg of the plan."""
        from .shortest_path import shortest_path

        out: list[tuple[str, str, list[str], float]] = []
        for u, v in plan.legs():
            result = shortest_path(self.graph, u, v)
            out.append((u, v, result.path, result.distance))
        return out


# ------------------------------------------------------------------ schedule
def build_schedule(planner: RoutePlanner, plan: RoutePlan, start_minutes: float = 8 * 60) -> Schedule:
    """Greedy forward pass: arrive, wait until the window opens, serve, move on."""
    rows: list[ScheduleRow] = []
    clock = float(start_minutes)
    previous = planner.depot
    for position, name in enumerate(plan.order, start=1):
        stop = planner.by_name[name]
        arrival = clock + planner.distance(previous, name)
        wait = max(0.0, stop.ready - arrival)
        start = arrival + wait
        finish = start + stop.service
        lateness = max(0.0, finish - stop.due)
        rows.append(
            ScheduleRow(
                position=position,
                stop=name,
                arrival=arrival,
                wait=wait,
                start=start,
                finish=finish,
                ready=float(stop.ready),
                due=float(stop.due),
                lateness=lateness,
            )
        )
        clock = finish
        previous = name

    finish_time = clock + planner.distance(previous, planner.depot)
    return Schedule(
        plan=plan,
        rows=rows,
        start_time=float(start_minutes),
        total_distance=plan.total_distance,
        total_wait=sum(row.wait for row in rows),
        total_lateness=sum(row.lateness for row in rows),
        total_service=sum(planner.by_name[row.stop].service for row in rows),
        finish_time=finish_time,
    )
