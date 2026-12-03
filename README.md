# Smart Delivery Route Optimization System

One connected program that models a city's delivery network as a weighted graph, computes
shortest paths with Dijkstra, builds delivery tours with greedy heuristics, schedules the
stops against time windows, and produces charts for routes, schedules and performance.

Built for the DSA capstone (Phases 1-5). Everything runs from a single menu-driven entry
point: `main.py`.

---

## 1. Quick start

```bash
# requires Python 3.10+ and matplotlib
python3 -m pip install matplotlib

# interactive menu (default dataset: data/city_small.json)
python3 main.py

# scripted end-to-end demo -> writes every chart and report into outputs/
python3 main.py --demo

# start with a specific dataset
python3 main.py --dataset data/city_medium.json

# test suite (48 tests: valid, invalid, boundary, disconnected)
python3 -m unittest discover -s tests -v
```

No other third-party packages are used: the graph, heap, Dijkstra, greedy planners and
scheduler are implemented from scratch with the standard library.

> **First time?** Start the program and press `g`. The guided tour runs the whole
> workflow for you (map, one trip, the full route, the timetable, the charts) and
> explains each screen in plain words. You cannot break anything from the menu.

---

## 2. Menu options

Every option explains what it is showing and suggests a sensible next step.

| # | Action | What it demonstrates |
|---|--------|----------------------|
| `g` | Guided tour (recommended first) | runs phases 1-5 in order, with explanations |
| 1 | Show the map data | adjacency list, hashing, validation |
| 2 | Shortest way between two places | Dijkstra + heap, path reconstruction |
| 3 | Distance table | repeated Dijkstra, O(V²) matrix |
| 4 | Find the best delivery route | greedy NN, cheapest insertion, 2-opt |
| 5 | Build a timetable | greedy forward pass, EDD ordering |
| 6 | Save pictures | route map, strategy bars, Gantt chart |
| 7 | Speed and quality benchmark | runtime + route-quality measurements |
| 8 | Load a different map | JSON loader with validation |
| 9 | How it works (design notes) | complexity justification |
| 0 | Exit | |

You never have to type an exact location name or remember syntax: locations are offered
as a numbered list (typing a name still works, and a typo gets a "did you mean" hint),
times accept `HH:MM` and are re-asked instead of aborting, and every entry is re-prompted
rather than ending the program.

Invalid menu choices, unknown locations, bad times and malformed datasets are all
reported as readable messages. A disconnected dataset still loads so you can inspect it
with options 1-3; the program explains which places are cut off and disables only the
planning options until you load a usable map.

---

## 3. Project layout

```
main.py                  interactive menu + scripted demo (single entry point)
routeopt/
  graph.py               undirected weighted graph: adjacency list + hash maps
  shortest_path.py       Dijkstra (binary min-heap), all-pairs table, path rebuild
  routing.py             greedy tour construction, 2-opt, time-window scheduling
  dataset.py             JSON dataset load/save with validation
  visualize.py           route map, strategy comparison, Gantt chart, benchmark charts
  benchmark.py           synthetic network generator + timing harness
data/
  city_small.json        10 locations / 16 roads / 7 deliveries
  city_medium.json       24 locations / 44 roads / 12 deliveries
  disconnected.json      validation case: unreachable deliveries
tests/test_system.py     48 unit tests
outputs/                 generated PNGs, traces, benchmark report
README.md                this file
REPORT.md                short project report (results, complexity, use cases)
```

---

## 4. Data structures and where they are used

| Structure | Where | Why it was chosen |
|-----------|-------|-------------------|
| Hash map (`dict`) `name -> Node` | graph nodes, delivery stop lookup | O(1) average location lookup by name; the user types names, not indices |
| Adjacency list `dict[str, dict[str, float]]` | road network | sparse road graph, `E ≈ 2V`; stores only real roads, keeps Dijkstra at O((V+E) log V) |
| Binary min-heap (`heapq`) | Dijkstra frontier | extract-cheapest in O(log V) instead of O(V) linear scan |
| `set` | visited nodes, connectivity, edge dedupe | O(1) membership, iterative DFS avoids recursion limits |
| `list` | route order, schedule rows, benchmark series | ordered output, O(1) append, easy slicing for 2-opt |
| 2-D matrix (`dict` of `dict`) | all-pairs distances | turns every greedy insertion / 2-opt comparison into an O(1) lookup |
| `dataclass` | `Node`, `DeliveryStop`, `RoutePlan`, `Schedule`, `BenchmarkRow` | typed records keep modules independent and the code readable |

---

## 5. Algorithms

* **Dijkstra (binary heap)** - single source and point-to-point. All-pairs is V runs of it.
* **Nearest neighbour** - greedy construction: always go to the closest unvisited stop.
* **Cheapest insertion** - greedy construction: insert each stop where it adds the least
  extra distance; seeded with the stop farthest from the depot.
* **2-opt** - local search: reverse segments while the tour gets shorter, using an O(1)
  delta formula per candidate pair.
* **Earliest due date (EDD)** - greedy scheduling order used as the punctuality baseline.
* **Forward scheduling pass** - arrive, wait for the window, serve, leave; produces
  arrival/start/finish, waiting time and lateness per stop.

The tour problem is an NP-hard TSP, so the system compares several greedy heuristics rather
than claiming an exact optimum.

---

## 6. Complexity summary

| Operation | Time | Space |
|-----------|------|-------|
| Build graph (V nodes, E roads) | O(V + E) | O(V + E) |
| Dijkstra, one source | O((V + E) log V) | O(V) |
| All-pairs table | O(V (V + E) log V) | O(V²) |
| Nearest neighbour tour | O(n²) | O(n) |
| Cheapest insertion tour | O(n³) | O(n) |
| 2-opt improvement | O(k·n²), k ≤ 50 passes | O(n) |
| Schedule forward pass | O(n) | O(n) |
| Connectivity check | O(V + E) | O(V) |

Measured scaling (best of 3, this machine, random sparse networks):

```
    V     E  stops  Dijkstra ms  all-pairs ms  planning ms
   10    19      9         0.04          0.44         1.35
   50    99     12         0.22         11.65        12.07
  100   199     12         0.50         41.44        43.45
  200   399     12         0.79        154.82       111.19
  400   799     12         2.20        473.90       505.44
```

Route quality on a 120-location network (gain vs nearest neighbour):

```
 stops     NN km   insertion km   best km   gain vs NN
     5     101.7          101.7     101.7         0.0%
    10     194.7          183.5     170.7        12.3%
    20     261.4          247.5     232.0        11.2%
    40     485.1          473.5     428.8        11.6%
    80     794.9          757.7     671.3        15.5%
```

---

## 7. Dataset format

```json
{
  "name": "Small City Network",
  "depot": "Warehouse",
  "notes": "free text",
  "nodes": [{"name": "A", "x": 2, "y": 3}],
  "edges": [["A", "B", 4.0]],
  "deliveries": [{"name": "A", "ready": 480, "due": 600, "service": 5}]
}
```

* `x`, `y` are kilometres used only for drawing.
* `edges` are undirected `[from, to, km]`, weight must be > 0.
* `ready` / `due` are minutes from midnight, `service` is minutes spent at the stop.
* Validation rejects: duplicate/missing names, unknown endpoints, self loops, non-positive
  or non-numeric weights, conflicting weights, a depot missing from `nodes`, negative
  `ready`, `due < ready`, and deliveries that cannot be reached from the depot.

---

## 8. Outputs (regenerated by `--demo`)

| File | Content |
|------|---------|
| `outputs/route_map.png` | small network + optimised route with visit order |
| `outputs/route_map_medium.png` | 24-location network route |
| `outputs/strategy_comparison.png` | distance per greedy strategy |
| `outputs/schedule_gantt.png` | time windows, waiting, lateness |
| `outputs/benchmark_charts.png` | runtime vs graph size, route quality vs stops |
| `outputs/benchmark_report.txt` | benchmark tables as text |
| `outputs/demo_trace.txt` | full console trace of the demo run |
| `outputs/test_results.txt` | verbose unit-test output |

---

## 9. Testing

`python3 -m unittest discover -s tests -v` runs 48 tests:

* **Valid cases** - known distances, shortest detour preferred, path reconstruction,
  tour is a permutation of the stops, 2-opt never worsens a tour, schedule arithmetic,
  makespan, dataset round-trip.
* **Invalid cases** - duplicate nodes, unknown endpoints, self loops, zero/negative/string
  weights, conflicting weights, empty stop list, duplicate stops, depot used as a stop,
  bad time strings, missing file, malformed JSON, missing depot, negative edge in a file.
* **Boundary cases** - single-node graph, source equals target (distance 0), empty graph
  validation, zero waiting and zero lateness, due time exactly at finish, 80-stop tours.
* **Disconnected graph** - unreachable target returns `inf` with an empty path instead of a
  crash; a route containing an unreachable delivery is rejected with a clear message.

---

## 10. Notes and limitations

* Single vehicle, single depot, soft time windows (late deliveries are reported, not
  forbidden). Multiple vehicles would need a clustering step before tour construction.
* Road weights are static; live traffic or time-dependent costs are not modelled.
* 2-opt stops after 50 improving passes, so tours are near-optimal, not provably optimal.
* Coordinates are for visualisation only; routes use the road weights.
