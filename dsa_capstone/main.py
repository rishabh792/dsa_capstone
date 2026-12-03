#!/usr/bin/env python3
"""Smart Delivery Route Optimization System - single interactive program.

Run:
    python3 main.py                  # interactive program (guided menu)
    python3 main.py --demo           # scripted end-to-end demo, writes outputs/
    python3 main.py --dataset FILE   # start with a specific JSON dataset

New here? Start the program and press 'g': a guided tour runs every step for
you and explains, in plain words, what each screen is showing.
"""

from __future__ import annotations

import difflib
import sys
from pathlib import Path

from routeopt import benchmark, visualize
from routeopt.dataset import Network, load_dataset
from routeopt.graph import GraphError
from routeopt.routing import RoutePlanner, Schedule, build_schedule, hhmm
from routeopt.shortest_path import all_pairs, describe_path, shortest_path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DEFAULT_DATASET = DATA_DIR / "city_small.json"
WIDTH = 78

COMPLEXITY_NOTES = """\
Complexity of the main operations

  building the map        V locations, E roads        O(V + E)            memory O(V + E)
  Dijkstra (one start)    binary min-heap             O((V + E) log V)    memory O(V)
  all-pairs table         V runs of Dijkstra          O(V (V + E) log V)  memory O(V^2)
  nearest neighbour       greedy over distances       O(n^2)              memory O(n)
  cheapest insertion      greedy insertion            O(n^3)              memory O(n)
  2-opt improvement       at most k improvement passes O(k * n^2)         memory O(n)
  timetable pass          one sweep in route order    O(n)                memory O(n)

  (V = locations, E = roads, n = deliveries in one tour)

Why these choices

  * An adjacency list beats a V x V table for road networks, because E is far
    smaller than V^2: only real roads are stored, and Dijkstra walks roads
    instead of skipping over empty cells.
  * A binary heap keeps "the cheapest place not yet reached" at O(log V)
    instead of the O(V) a linear scan would cost.
  * The all-pairs table is built once, so every later greedy decision is a
    single dictionary lookup - that is why route building is so fast.
  * The delivery tour is the travelling-salesman problem, which has no known
    fast exact solution, so greedy heuristics are used: near-optimal tours in
    milliseconds instead of exponential time.
"""

# Plain-language names for the strategy keys produced by routeopt.routing.
STRATEGY_TEXT = {
    "nearest-neighbour": "nearest stop first",
    "nearest-neighbour + 2-opt": "nearest, then smoothed",
    "cheapest-insertion": "cheapest insert",
    "cheapest-insertion + 2-opt": "insert, then smoothed",
    "earliest-due-date": "earliest deadline first",
}

# Shown after an action, so the user always knows a sensible next move.
NEXT_HINTS = {
    "1": "option 4 works out the best delivery route for this map.",
    "2": "option 3 shows every distance at once; option 4 plans the whole tour.",
    "3": "option 4 turns these distances into a delivery route.",
    "4": "option 5 turns this route into a timetable with arrival times.",
    "5": "option 6 saves the route map and a chart of this timetable.",
    "6": "the PNG files are in the outputs/ folder - open them in any viewer.",
    "7": "option 9 explains the design choices behind these numbers.",
    "8": "option 1 shows the new map, option 4 plans a route on it.",
}


# ------------------------------------------------------------ text helpers
def rule(title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(f"  {title}")
    print("=" * WIDTH)


def banner(title: str, subtitle: str = "") -> None:
    print()
    print("=" * WIDTH)
    print(f"  {title}")
    if subtitle:
        print(f"  {subtitle}")
    print("=" * WIDTH)


def step(number: int, total: int, title: str) -> None:
    print("\n" + "-" * WIDTH)
    print(f"  STEP {number} of {total} - {title}")
    print("-" * WIDTH)


def explain(*lines: str) -> None:
    """Short plain-language explanation printed under a result."""
    print()
    for line in lines:
        print(f"   {line}")


def pause(message: str = "Press Enter to continue") -> bool:
    try:
        input(f"\n   {message}... ")
        return True
    except (EOFError, KeyboardInterrupt):
        print()
        return False


# ------------------------------------------------------------ input helpers
def ask(prompt: str, default: str | None = None) -> str:
    suffix = f"  (Enter = {default})" if default not in (None, "") else ""
    answer = input(f"   {prompt}{suffix}: ").strip()
    return answer if answer else (default or "")


def ask_choice(prompt: str, options: dict[str, str]) -> str:
    """Print numbered options and return the chosen key ('' cancels)."""
    for key, label in options.items():
        print(f"     {key}) {label}")
    while True:
        answer = input(f"   {prompt}: ").strip().lower()
        if answer in options:
            return answer
        if answer == "":
            print("   cancelled.")
            return ""
        print(f"   '{answer}' is not an option. Please type one of: {', '.join(options)}")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    choices = "Y/n" if default else "y/N"
    while True:
        try:
            answer = input(f"   {prompt} [{choices}]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return default
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("   please answer y (yes) or n (no)")


def ask_time(prompt: str, default: str = "08:00") -> int:
    """Ask for a HH:MM time, re-asking instead of aborting on a typo."""
    while True:
        text = ask(prompt, default)
        try:
            return parse_hhmm(text)
        except GraphError as exc:
            print(f"   {exc}. Please write 24-hour time like 08:00 or 14:30.")


def pick_location(graph, prompt: str, depot: str | None = None,
                  default: str | None = None) -> str:
    """Let the user choose a location by number (or name). '' cancels."""
    names = sorted(graph.node_names())
    print(f"\n   {prompt}")
    for index, name in enumerate(names, start=1):
        tag = "   <- depot, the van starts and ends here" if name == depot else ""
        print(f"     {index:>2}) {name}{tag}")
    hint = f"Enter = {default}" if default else "Enter = cancel"
    while True:
        try:
            text = input(f"   type a number or a name  ({hint}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return ""
        if not text:
            return default or ""
        if text.isdigit() and 1 <= int(text) <= len(names):
            return names[int(text) - 1]
        for name in names:
            if name.lower() == text.lower():
                return name
        close = difflib.get_close_matches(text, names, n=3, cutoff=0.5)
        if close:
            print(f"   there is no location called '{text}'. did you mean: "
                  + ", ".join(close) + "?")
        else:
            print(f"   there is no location called '{text}'. "
                  "Please pick a number from the list above.")


def parse_hhmm(text: str) -> int:
    """'08:30' -> 510 minutes, with a clear error on bad input."""
    text = text.strip()
    try:
        hours, minutes = text.split(":")
        hours, minutes = int(hours), int(minutes)
    except ValueError:
        raise GraphError(f"invalid time '{text}', expected HH:MM") from None
    if not (0 <= hours <= 24 and 0 <= minutes < 60):
        raise GraphError(f"time out of range: '{text}'")
    total = hours * 60 + minutes
    if total >= 24 * 60:
        raise GraphError(f"departure time must be before 24:00, got '{text}'")
    return total


def strategy_label(name: str) -> str:
    return STRATEGY_TEXT.get(name, name)


# ------------------------------------------------------------------- session
class Session:
    """Holds the loaded problem instance and the most recent results."""

    def __init__(self) -> None:
        self.network: Network | None = None
        self.planner: RoutePlanner | None = None
        self.plans = []
        self.plan = None
        self.schedule: Schedule | None = None

    # ------------------------------------------------------------- loading
    def load(self, path: Path) -> None:
        network = load_dataset(path)
        self.network = network
        self.plans, self.plan, self.schedule = [], None, None
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"\n   loaded '{network.name}' from {shown}")
        print(f"     {len(network.graph)} locations, {network.graph.edge_count} roads, "
              f"{len(network.stops)} deliveries, depot '{network.depot}'")
        for issue in network.graph.validate():
            print(f"     warning: {issue}")
        try:
            if not network.stops:
                raise GraphError("this dataset has no deliveries to plan")
            self.planner = RoutePlanner(network.graph, network.depot, network.stops)
        except GraphError as exc:
            self.planner = None
            print(f"\n   this map cannot be planned: {exc}")
            explain("The map itself loaded, so options 1, 2 and 3 still work and you",
                    "can see exactly which places are cut off. Route planning needs",
                    "every delivery to be reachable, so option 8 loads a working map.")

    def require_planner(self) -> RoutePlanner | None:
        if self.planner is not None:
            return self.planner
        print()
        if self.network is None:
            print("   no map is loaded yet. Choose option 8 to load one,")
            print("   or start the program again to load the default city.")
        else:
            print("   this map cannot be planned (some deliveries cannot be reached),")
            print("   so this option is switched off. Options 1, 2 and 3 still let you")
            print("   explore it; option 8 loads a working map.")
        return None

    # ------------------------------------------------------------ features
    def show_network(self) -> None:
        planner = self.require_planner()
        if not planner:
            return
        network, graph = self.network, planner.graph
        rule(f"THE MAP DATA - {network.name}")
        print("   In plain words: these are the places a parcel must reach, the roads")
        print("   between them, and the hours each customer is open.")
        print()
        print(f"     locations  : {len(graph)}")
        print(f"     roads      : {graph.edge_count}   (two-way, same cost both directions)")
        print(f"     deliveries : {len(network.stops)}")
        print(f"     depot      : {network.depot}   (the van starts and ends here)")
        if graph.is_connected():
            print("     connected  : yes - every location can be reached from the depot")
        else:
            print("     connected  : NO - some locations are cut off from the depot")
        if network.notes:
            print(f"     notes      : {network.notes}")

        print("\n   ROADS")
        print(f"     {'from':<16}{'to':<16}{'distance':>10}")
        print(f"     {'-' * 16}{'-' * 16}{'-' * 10}")
        for u, v, weight in sorted(graph.edges(), key=lambda edge: (edge[0], edge[1])):
            print(f"     {u:<16}{v:<16}{weight:>7.1f} km")

        print("\n   DELIVERIES  (on time = unloading finished by the deadline)")
        print(f"     {'#':>2}  {'stop':<16}{'opens':>7}{'deadline':>10}{'unloading':>12}")
        print(f"     {'-' * 2}  {'-' * 16}{'-' * 7}{'-' * 10}{'-' * 12}")
        for index, stop in enumerate(network.stops, start=1):
            print(f"     {index:>2}  {stop.name:<16}{hhmm(stop.ready):>7}"
                  f"{hhmm(stop.due):>10}{stop.service:>9} min")

        issues = graph.validate()
        if issues:
            print("\n   WARNINGS FOUND IN THIS DATA")
            for issue in issues:
                print(f"     ! {issue}")
            explain("A warning does not stop the program: the parts that are connected",
                    "can still be planned. The 'disconnected' dataset is included so",
                    "you can see how these messages look.")

    def query_path(self, source: str | None = None, target: str | None = None) -> None:
        # Works even on a broken map: finding a path needs only the roads.
        if not self.network:
            self.require_planner()
            return
        graph, depot = self.network.graph, self.network.depot
        if source is None:
            source = pick_location(graph, "Where does the van start?", depot)
            if not source:
                return
        if target is None:
            target = pick_location(graph, "Where should it go?", depot)
        if not target:
            print("   no destination chosen.")
            return

        if source == target:
            rule(f"SHORTEST WAY: {source} -> {target}")
            explain("Start and destination are the same place, so the trip is 0 km.",
                    "Pick two different locations to compare them.")
            return

        result = shortest_path(graph, source, target)
        rule(f"SHORTEST WAY FROM '{source}' TO '{target}'")
        if not result.reachable:
            print(f"\n   There is no road route from '{source}' to '{target}'.")
            explain("The map is split into separate groups of locations, so the van",
                    "cannot reach this customer at all. Option 1 lists which roads",
                    "exist, and loading another dataset (option 8) gives a usable map.")
            return

        print(f"\n   Best route : {' -> '.join(result.path)}")
        print(f"   Total      : {result.distance:.1f} km")
        print(f"   Details    : {describe_path(graph, result)}")
        if result.settled_nodes >= len(graph):
            explain(f"Dijkstra had to check all {len(graph)} locations, because the",
                    "destination was the last one it reached.")
        else:
            explain(f"Dijkstra stopped after checking {result.settled_nodes} of the {len(graph)} locations,",
                    "because the destination was already settled - stopping early like",
                    "that is the saving the heap-based search buys you.")

    def show_all_pairs(self) -> None:
        if not self.network:
            self.require_planner()
            return
        names = self.network.graph.node_names()
        matrix = all_pairs(self.network.graph)
        rule("DISTANCE TABLE - every pair of locations (km)")
        width = max(6, max(len(name) for name in names) + 1)
        header = " " * width + "".join(f"{name[:8]:>9}" for name in names)
        print(header)
        for u in names:
            cells = "".join(
                f"{'-':>9}" if matrix[u][v] == float("inf") else f"{matrix[u][v]:>9.1f}"
                for v in names
            )
            print(f"{u:<{width}}{cells}")
        explain(f"Read a row as: leaving '{names[0]}', the number under a column is the",
                "free driving distance to that location. A dash means no route exists.",
                f"Built from {len(names)} Dijkstra runs; the table is {len(names)}x{len(names)}.",
                "Every route this program plans is looked up in a table like this one.")

    def optimise(self) -> None:
        planner = self.require_planner()
        if not planner:
            return
        rule("BEST DELIVERY ROUTE - four strategies compared")
        print("   Each strategy builds a tour: leave the depot, visit every delivery,")
        print("   come back. Less driving means less fuel and a shorter working day.")

        plans = planner.compare_strategies()
        self.plans = plans
        self.plan = plans[0]
        baseline = next(
            (p.total_distance for p in plans if p.strategy == "nearest-neighbour"), None
        )

        print(f"\n     {'how the route was built':<26}{'driving':>10}"
              f"{'saving':>13}{'time':>10}")
        print(f"     {'-' * 26}{'-' * 10}{'-' * 13}{'-' * 10}")
        for plan in plans:
            if baseline:
                gain = (baseline - plan.total_distance) / baseline * 100
            else:
                gain = 0.0
            comparison = f"{gain:.1f}%"
            marker = "  <- best" if plan is self.plan else ""
            print(f"     {strategy_label(plan.strategy):<26}{plan.total_distance:>7.1f} km"
                  f"{comparison:>13}{plan.elapsed_ms:>7.2f} ms{marker}")

        print(f"\n   The route to drive ({strategy_label(self.plan.strategy)}):")
        print(f"     {planner.depot} -> " + " -> ".join(self.plan.order)
              + f" -> {planner.depot}")
        print(f"     total driving: {self.plan.total_distance:.1f} km")

        if baseline and self.plan.total_distance < baseline - 1e-9:
            saved = baseline - self.plan.total_distance
            print()
            print(f"   The simplest method (always drive to the nearest stop) needs "
                  f"{baseline:.1f} km.")
            print(f"   This route needs {self.plan.total_distance:.1f} km - that is "
                  f"{saved:.1f} km less, or "
                  f"{(baseline - self.plan.total_distance) / baseline * 100:.1f}% less driving.")
        else:
            explain("Here the simple nearest-stop order is already as short as the",
                    "improved ones, which happens on small, tidy maps.")

        print("\n   Road by road:")
        print(f"     {'from':<12}{'to':<12}{'actually drives':<40}{'distance':>9}")
        for u, v, path, distance in planner.leg_paths(self.plan):
            print(f"     {u:<12}{v:<12}{' -> '.join(path):<40}{distance:>6.1f} km")
        explain("A straight-looking leg can pass through other locations: the van",
                "follows real roads, not straight lines.")

    def show_schedule(self) -> None:
        planner = self.require_planner()
        if not planner:
            return
        if not self.plans:
            print("\n   (no route worked out yet - planning one now, so there is an")
            print("   order to put on the timetable)")
            self.optimise()
        if not self.plans:
            return
        rule("TIMETABLE - arrival times, waiting and late deliveries")
        start_minutes = ask_time("What time does the van leave the depot? (HH:MM)", "08:00")

        print("\n   Which visiting order should the van follow?")
        options = {
            "1": f"the best-distance route from option 4  ({self.plan.total_distance:.1f} km)"
        }
        for index, plan in enumerate(self.plans, start=2):
            options[str(index)] = (f"{strategy_label(plan.strategy)}"
                                   f"  ({plan.total_distance:.1f} km)")
        options["e"] = "earliest deadline first - punctuality matters more than distance"
        choice = ask_choice("type a number or e", options)
        if not choice:
            return

        if choice == "1":
            plan = self.plan
        elif choice == "e":
            plan = planner.earliest_due_order()
        else:
            plan = self.plans[int(choice) - 2]

        schedule = build_schedule(planner, plan, start_minutes)
        self.schedule = schedule

        print(f"\n   Order: {planner.depot} -> " + " -> ".join(plan.order)
              + f" -> {planner.depot}")
        print("\n   How to read the table:")
        print("     arrive = when the van reaches the stop     wait   = minutes spent waiting")
        print("     start  = when unloading begins             finish = when the van leaves")
        print("     late   = minutes past the deadline (0 = on time)")
        print()
        print(schedule.table())

        on_time = len(schedule.rows) - schedule.late_count
        explain(f"{on_time} of {len(schedule.rows)} deliveries are on time.",
                f"The van waits {int(schedule.total_wait)} min in total (arriving before a",
                f"customer opens) and is back at the depot at {hhmm(schedule.finish_time)}.")
        if schedule.late_count:
            print()
            print(f"   {schedule.late_count} delivery(s) arrive after their deadline. "
                  "Ordering by deadline")
            print("   instead (choose e next time) usually fixes this, at the cost of")
            print("   a little extra driving - try both and compare the two tables.")

    def visualise(self) -> None:
        planner = self.require_planner()
        if not planner:
            return
        if self.plan is None:
            print("\n   (no route worked out yet - planning one now so the pictures")
            print("   have something to show)")
            self.optimise()
        rule("PICTURES - saved as PNG files")
        OUT_DIR.mkdir(exist_ok=True)
        saved: list[tuple[Path, str]] = []

        map_path = visualize.plot_network(
            planner, self.plan, OUT_DIR / "route_map.png", title=self.network.name
        )
        saved.append((map_path, "the map with the numbered delivery order drawn on it"))
        if self.plans:
            chart = visualize.plot_strategies(
                self.plans,
                OUT_DIR / "strategy_comparison.png",
                baseline=next(
                    (p.total_distance for p in self.plans if p.strategy == "nearest-neighbour"),
                    None,
                ),
            )
            saved.append((chart, "a bar chart comparing the four strategies"))
        if self.schedule is None:
            self.schedule = build_schedule(planner, self.plan)
        gantt = visualize.plot_schedule(self.schedule, OUT_DIR / "schedule_gantt.png")
        saved.append((gantt, "a timeline of the day, with waiting and late slots highlighted"))

        for path, description in saved:
            print(f"\n   saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
            print(f"     {description}")
        explain("Open the outputs/ folder and double-click a PNG to view it.")
        if not ask_yes_no("Save a plain-text copy of the timetable too?", False):
            return
        trace = OUT_DIR / "timetable.txt"
        trace.write_text(
            f"{self.network.name} - timetable\n\n{self.schedule.table()}\n",
            encoding="utf-8",
        )
        print(f"\n   saved {trace.relative_to(ROOT) if trace.is_relative_to(ROOT) else trace}")

    def run_benchmark(self) -> None:
        rule("BENCHMARK - how fast, and how good?")
        print("   This builds random road networks of growing size and times the")
        print("   algorithms on each one, so you can see how the work grows.")
        print("   It takes a few seconds - please wait...")
        runtime_rows = benchmark.run_benchmark(sizes=(10, 50, 100, 200, 400), stops=12)
        print("\n   Part 1 - speed (best of 3 runs each)")
        print("     More locations and roads should cost more time. Read the last")
        print("     column as the price of planning one whole delivery route.")
        print()
        print(benchmark.format_runtime_table(runtime_rows))

        quality_rows = benchmark.run_quality_benchmark(graph_size=120, stop_counts=(5, 10, 20, 40, 80))
        print("\n   Part 2 - route quality on a 120-location network")
        print("     How much shorter the improved route is than simply always")
        print("     driving to the nearest stop.")
        print()
        print(benchmark.format_quality_table(quality_rows))

        OUT_DIR.mkdir(exist_ok=True)
        chart = visualize.plot_benchmark(runtime_rows, quality_rows, OUT_DIR / "benchmark_charts.png")
        text = OUT_DIR / "benchmark_report.txt"
        text.write_text(
            "Runtime scaling (best of 3 runs)\n"
            + benchmark.format_runtime_table(runtime_rows)
            + "\n\nRoute quality on a 120-location network\n"
            + benchmark.format_quality_table(quality_rows)
            + "\n",
            encoding="utf-8",
        )
        print()
        print(f"   saved {chart.relative_to(ROOT) if chart.is_relative_to(ROOT) else chart}")
        print(f"   saved {text.relative_to(ROOT) if text.is_relative_to(ROOT) else text}")
        explain("The growth you see matches the complexity notes (option 9): fast,",
                "predictable, and still instant for a real city round.")

    def choose_dataset(self) -> None:
        files = sorted(DATA_DIR.glob("*.json"))
        if not files:
            print(f"\n   no datasets found in {DATA_DIR}")
            return
        print("\n   Available maps:")
        for index, path in enumerate(files, start=1):
            try:
                probe = load_dataset(path)
                detail = (f"{probe.name} - {len(probe.graph)} places, "
                          f"{len(probe.stops)} deliveries")
            except GraphError:
                detail = "this file cannot be read"
            print(f"     {index}) {path.name}")
            print(f"        {detail}")
        print("\n     You can also type the path of your own JSON file.")
        print(f"     {DEFAULT_DATASET.name} is the default and the easiest to follow.")
        print("     disconnected.json is deliberately broken, so you can see how the")
        print("     program reports warnings without crashing.")
        answer = ask("number or path", "")
        if not answer:
            print("   cancelled.")
            return
        if answer.isdigit() and 1 <= int(answer) <= len(files):
            path = files[int(answer) - 1]
        else:
            path = Path(answer)
        try:
            self.load(path)
        except GraphError as exc:
            print(f"\n   could not load that file: {exc}")
            explain("Pick one of the numbered maps above, or check that your file has",
                    "the same shape as data/city_small.json (see README section 7).")

    def design_notes(self) -> None:
        rule("HOW IT WORKS - design and complexity")
        print("   The short version:")
        print("     1. Dijkstra finds the cheapest road route between locations.")
        print("     2. Those distances build a table, so route planning is instant.")
        print("     3. Greedy rules build a tour, then 2-opt swaps segments to")
        print("        shorten it, because a perfect tour is too slow to search for.")
        print("     4. A forward pass turns the tour into clock times, waiting when a")
        print("        customer is not open yet and flagging late deliveries.")
        print()
        print(COMPLEXITY_NOTES)


# ---------------------------------------------------------------------- tour
def guided_tour(session: Session) -> None:
    """Run the whole workflow once, explaining each screen in plain language."""
    if not session.planner:
        session.require_planner()
        return
    planner = session.planner
    total = 5
    banner("GUIDED TOUR",
           "I will do the work and explain it. Press Enter after each step.")
    print("   Nothing here changes any files until step 5, so you cannot break")
    print("   anything - and you can leave at any point with Ctrl+C.")

    step(1, total, "What we are solving")
    session.show_network()
    explain("So: a depot where the van lives, roads with distances, and customers",
            "with an opening time, a deadline and a fixed unloading time.",
            "Everything the program does is built on this one map.")
    if not pause():
        return

    step(2, total, "One trip: the shortest way between two places")
    furthest = max(planner.stops, key=lambda stop: planner.distance(planner.depot, stop.name.strip()))
    session.query_path(planner.depot, furthest.name.strip())
    explain("Dijkstra weighed options instead of guessing the road that 'looks'",
            "direct. That distance is the building block for every route.")
    if not pause():
        return

    step(3, total, "The whole delivery round")
    session.optimise()
    explain("Four greedy strategies are tried and the shortest is kept. Greedy",
            "means 'take the best-looking step now' - fast, and usually within a",
            "few percent of the perfect answer.")
    if not pause():
        return

    step(4, total, "The timetable for that round")
    rule("TIMETABLE - best route, leaving at 08:00")
    schedule = build_schedule(planner, session.plan, 8 * 60)
    session.schedule = schedule
    print(schedule.table())
    explain(f"The van is back at the depot at {hhmm(schedule.finish_time)}.",
            f"{len(schedule.rows) - schedule.late_count} of {len(schedule.rows)} deliveries are on time.")
    if schedule.late_count:
        print(f"   {schedule.late_count} miss their deadline: option 5, answer 'e', shows")
        print("   the deadline-first order that trades distance for punctuality.")
    if not pause():
        return

    step(5, total, "Pictures you can put in your report")
    session.visualise()
    banner("THAT IS THE WHOLE PROGRAM",
           "You have now used every phase of it.")
    print("   Worth trying next:")
    print("     1  look at the map data again")
    print("     5  build a timetable for a different departure time, or with e")
    print("     8  load city_medium.json (24 locations) and compare the numbers")
    print("     7  run the benchmark, then 9 to read why it grows that way")
    print("     0  leave the program")
    print("\n   The menu is always one Enter away - pick the option you want.")


# --------------------------------------------------------------------- menu
MENU = """
{context}
----------------------------------------------------------------------------
  Type the number (or letter) of an option, then press Enter.

  FIRST TIME HERE?
    g   guided tour ............... I run everything and explain each step

  STEP 1 - LOOK AT THE PROBLEM
    1   show the map data ......... locations, roads, delivery time windows
    2   shortest way between two places
    3   distance table ............ every pair of locations at once

  STEP 2 - SOLVE IT
    4   find the best delivery route ... four strategies compared
    5   build a timetable ......... arrival times, waiting, late deliveries
    6   save pictures ............. route map, comparison chart, Gantt chart

  STEP 3 - EXPLORE AND LEARN
    7   speed and quality benchmark
    8   load a different map
    9   how it works (design notes)
    0   exit
"""


def context_line(session: Session) -> str:
    if session.network:
        network = session.network
        name = network.name if len(network.name) <= 60 else network.name[:57] + "..."
        lines = [
            "  SMART DELIVERY ROUTE OPTIMISER",
            f"  loaded: {name}",
            f"  {len(network.graph)} places - {network.graph.edge_count} roads - "
            f"{len(network.stops)} deliveries - depot '{network.depot}'",
        ]
        if session.planner is None:
            lines.append("  view only: this map cannot be planned")
        return "\n".join(lines)
    return ("  SMART DELIVERY ROUTE OPTIMISER\n"
            "  no map loaded yet - choose option 8 to load one")


def interactive(session: Session) -> int:
    banner("SMART DELIVERY ROUTE OPTIMISER",
           "Work out the best way for a van to deliver every parcel and get back.")
    print("   You do not need to know anything about the code: every screen")
    print("   explains what it is showing and what to do next.")
    print("   If you are new, type g and press Enter for the guided tour.")

    while True:
        print(MENU.format(context=context_line(session)))
        previous_network = session.network
        try:
            choice = ask("your choice", "")
            if choice == "1":
                session.show_network()
            elif choice == "2":
                session.query_path()
            elif choice == "3":
                session.show_all_pairs()
            elif choice == "4":
                session.optimise()
            elif choice == "5":
                session.show_schedule()
            elif choice == "6":
                session.visualise()
            elif choice == "7":
                session.run_benchmark()
            elif choice == "8":
                session.choose_dataset()
            elif choice == "9":
                session.design_notes()
            elif choice in {"g", "tour"}:
                guided_tour(session)
            elif choice in {"0", "q", "quit", "exit"}:
                print("\n   bye - thanks for planning with us.\n")
                return 0
            elif choice == "":
                continue
            else:
                print(f"\n   '{choice}' is not one of the options.")
                print("   Type a number 0-9, or g for the guided tour.")
                print("   (0 leaves the program.)")
                continue
        except GraphError as exc:
            print(f"\n   that did not work: {exc}")
            print("   the program is still running - pick another option.")
        except (EOFError, KeyboardInterrupt):
            print("\n   bye\n")
            return 0

        # Only suggest a follow-up when the action actually produced something.
        loaded_something = choice != "8" or session.network is not previous_network
        if choice in NEXT_HINTS and session.planner and loaded_something:
            print(f"\n   Next: {NEXT_HINTS[choice]}")
        if choice != "g":  # the tour pauses at every step and ends with its own recap
            pause()


# --------------------------------------------------------------------- demo
def demo(dataset: Path | None) -> int:
    """Scripted end-to-end run: exercises every module and writes outputs/."""
    session = Session()
    session.load(dataset or DEFAULT_DATASET)
    session.show_network()
    session.query_path(session.network.depot, session.network.stops[-1].name)
    session.optimise()
    planner = session.planner
    plan = session.plan

    rule("TIMETABLE - distance-optimised route")
    schedule = build_schedule(planner, plan, 8 * 60)
    session.schedule = schedule
    print(schedule.table())

    rule("TIMETABLE - earliest-deadline-first order (same depot, same windows)")
    edd = planner.earliest_due_order()
    print(f"   order: {planner.depot} -> " + " -> ".join(edd.order) + f" -> {planner.depot}")
    print(build_schedule(planner, edd, 8 * 60).table())

    rule("PICTURES")
    OUT_DIR.mkdir(exist_ok=True)
    paths = [
        visualize.plot_network(
            planner, plan, OUT_DIR / "route_map.png", title=session.network.name
        ),
        visualize.plot_strategies(
            session.plans,
            OUT_DIR / "strategy_comparison.png",
            baseline=next(
                (p.total_distance for p in session.plans if p.strategy == "nearest-neighbour"),
                None,
            ),
        ),
        visualize.plot_schedule(schedule, OUT_DIR / "schedule_gantt.png"),
    ]
    for path in paths:
        print(f"   saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")

    session.run_benchmark()
    print("\n   demo complete")
    return 0


def main(argv: list[str]) -> int:
    dataset = None
    args = argv[1:]
    if "--help" in args or "-h" in args:
        print(__doc__)
        return 0
    if "--dataset" in args:
        index = args.index("--dataset")
        if index + 1 >= len(args):
            print("error: --dataset needs a path, e.g. --dataset data/city_medium.json")
            print("available maps:", ", ".join(sorted(p.name for p in DATA_DIR.glob("*.json"))))
            return 2
        dataset = Path(args[index + 1])
    if "--demo" in args:
        return demo(dataset)

    session = Session()
    try:
        session.load(dataset or DEFAULT_DATASET)
    except GraphError as exc:
        print(f"\n   could not load the map: {exc}")
        print(f"   available maps: {', '.join(sorted(p.name for p in DATA_DIR.glob('*.json')))}")
        print("   start with:  python3 main.py")
        return 1
    return interactive(session)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
