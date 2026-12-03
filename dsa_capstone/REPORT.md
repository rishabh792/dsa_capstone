# Smart Delivery Route Optimization System - Project Report

Course capstone (Phases 1-5) - delivery route optimisation with graphs and greedy algorithms.

---

## 1. Problem statement

A courier company runs one van from a depot. Every day the dispatcher must answer three
questions:

1. How do I get from A to B cheapest? (shortest path on a road network)
2. In what order should the driver visit today's customers? (tour construction)
3. When will each customer actually be served, and who is late? (scheduling)

The system answers all three in one program: it builds a weighted graph of locations, runs
Dijkstra for paths, applies greedy tour heuristics, and simulates a time-windowed schedule.
It also compares strategy quality and measures how the algorithms scale.

---

## 2. Phase 1 - Data structure selection and system design

**Data structures and their role**

| Need | Structure | Justification |
|------|-----------|---------------|
| Store locations addressed by name | hash map `dict[str, Node]` | dispatcher enters names; O(1) average lookup |
| Store roads with distances | adjacency list `dict[str, dict[str, float]]` | road networks are sparse (E ≈ 2V), a V×V matrix would waste memory and time |
| Find the cheapest unfinished location in Dijkstra | binary min-heap (`heapq`) | O(log V) extraction instead of O(V) scan |
| Track visited / detect components | `set` + iterative DFS | O(1) membership, no recursion depth limits |
| Ordered route and schedule output | `list` | O(1) append, slicing used by 2-opt |
| Instant distance between any two stops | 2-D matrix built once from V Dijkstra runs | every greedy choice becomes O(1) |
| Typed records | `dataclass` (`Node`, `DeliveryStop`, `RoutePlan`, `Schedule`) | keeps modules independent and testable |

**Design** - four layers, one process:

```
                 main.py  (menu / demo)
                        |
     +------------------+------------------+
     |                  |                  |
 dataset.py        routing.py         visualize.py
 (JSON <-> Graph)  (greedy TSP +      (route map, Gantt,
                    schedule)          benchmark charts)
     |                  |
     +--------+---------+
              |
        graph.py  ---->  shortest_path.py
        (adjacency list)  (Dijkstra + heap, all-pairs)
```

`main.py` holds a `Session` object (dataset, planner, plans, schedule) so every menu action
operates on the same live instance - the phases are integrated, not separate scripts.

---

## 3. Phase 2 - Implementation

Working modules (all menu-driven, see README section 2):

* **Graph** - node/edge insertion with validation, neighbours in O(1), connectivity and
  component analysis, human-readable warnings.
* **Shortest paths** - Dijkstra with lazy deletion in the heap, predecessor table, path
  reconstruction, all-pairs matrix, unreachable targets reported as `inf`/empty path.
* **Route optimisation** - nearest neighbour, cheapest insertion (seeded with the stop
  farthest from the depot), 2-opt local search with an O(1) delta rule, and a comparison
  of all four variants sorted by distance.
* **Scheduling** - greedy forward pass over the chosen order: arrive -> wait for the window
  -> serve -> next; reports arrival, waiting, lateness, on-time count, return time.
* **Dataset layer** - JSON load/save with structural validation.
* **Visualisation** - route map with visit numbers and direction arrows, strategy bar chart,
  schedule Gantt chart, two-panel benchmark chart.

Each menu action is independent, but they share the same planner, so option 4 feeds option
5 and option 6 directly.

---

## 4. Phase 3 - Optimisation and complexity analysis

**Optimisations applied**

1. Adjacency list instead of a matrix - Dijkstra iterates only real roads.
2. Binary heap frontier - cheapest node in O(log V).
3. All-pairs matrix computed once per planner; greedy decisions and 2-opt comparisons are
   O(1) lookups afterwards.
4. 2-opt moved from "rebuild the tour per candidate" to a constant-time reversal delta,
   turning each improving pass from O(n³) into O(n²).
5. Lazy heap deletion (skip stale entries) instead of decrease-key bookkeeping.
6. Benchmark harness reuses "best of 3" timing to reduce noise.

**Complexity**

| Operation | Time | Space |
|-----------|------|-------|
| Build graph | O(V + E) | O(V + E) |
| Dijkstra (one source) | O((V + E) log V) | O(V) |
| All-pairs Dijkstra | O(V (V + E) log V) | O(V²) |
| Nearest neighbour | O(n²) | O(n) |
| Cheapest insertion | O(n³) | O(n) |
| 2-opt | O(k·n²), k ≤ 50 | O(n) |
| Schedule pass | O(n) | O(n) |

**Measured runtime** (random sparse networks, 12 stops, best of 3):

```
    V     E  Dijkstra ms  all-pairs ms  planning ms
   10    19         0.04          0.44         1.35
   50    99         0.22         11.65        12.07
  100   199         0.50         41.44        43.45
  200   399         0.79        154.82       111.19
  400   799         2.20        473.90       505.44
```

Single-source Dijkstra stays in the low milliseconds because the heap cost is logarithmic;
the all-pairs table grows roughly linearly in V (V runs of the same work) and dominates
planning time at large sizes. A single route optimisation on 400 locations still finishes
in about half a second, which is well inside a dispatcher's workflow.

**Route quality** (120-location network, distance in km):

```
 stops     NN km   insertion km   best km   gain vs NN
     5     101.7          101.7     101.7         0.0%
    10     194.7          183.5     170.7        12.3%
    20     261.4          247.5     232.0        11.2%
    40     485.1          473.5     428.8        11.6%
    80     794.9          757.7     671.3        15.5%
```

2-opt consistently removes 11-16% of the distance compared with plain nearest neighbour,
and the advantage grows with the stop count.

---

## 5. Phase 4 - Testing and validation

`python3 -m unittest discover -s tests -v` -> **48 tests, all passing**
(`outputs/test_results.txt` holds the verbose log).

| Category | Examples covered |
|----------|------------------|
| Valid | known shortest distances, cheaper detour preferred, path list correctness, symmetric distance matrix, tour is a permutation, 2-opt never worse, schedule arithmetic, EDD ordering, dataset round-trip |
| Invalid | duplicate node, unknown endpoints, self loop, zero/negative/string weight, conflicting weight, empty stop list, duplicate stops, depot as a stop, unknown stop, bad `HH:MM`, missing file, malformed JSON, missing depot, negative weight in file |
| Boundary | single-node graph, source = target (0 km), empty graph, zero wait / zero lateness, deadline exactly at finish, 80-stop tour, node count 1 for random generator |
| Disconnected | point-to-point returns `inf` and empty path (no crash); a planner whose deliveries are unreachable raises `no road connection from the depot to: Island2`, which the menu reports while keeping the map usable for inspection |

Runtime behaviour on the disconnected dataset - the map loads, is clearly flagged as
unplannable, and the reason names the exact unreachable delivery:

```
loaded 'Disconnected Network (validation case)' from data/disconnected.json
  6 locations, 3 roads, 3 deliveries, depot 'Depot'
  warning: unreachable locations (no roads): Lonely
  warning: network is disconnected into 3 parts: {Depot, N1, N2} | {Island1, Island2} | {Lonely}
  warning: road count is below V-1, some locations cannot be reached

this map cannot be planned: no road connection from the depot to: Island2

Options 1, 2 and 3 still work and you can see exactly which places are cut off.
```

Bad menu input and mistyped places are re-prompted instead of ending the program:

```
'99' is not one of the options.
Type a number 0-9, or g for the guided tour.
(0 leaves the program.)

there is no location called 'Atlantis'. Please pick a number from the list above.
```

A badly formed time is re-asked rather than aborting the screen:

```
What time does the van leave the depot? (HH:MM)  (Enter = 08:00): 8am
invalid time '8am', expected HH:MM. Please write 24-hour time like 08:00 or 14:30.
```

---

## 6. Phase 5 - Results, use cases, presentation

### 6.1 Small city (10 locations, 7 deliveries, depart 08:00)

| Strategy | Distance | Time |
|----------|---------:|-----:|
| nearest-neighbour | 60.0 km | 0.05 ms |
| cheapest insertion | 53.0 km | 0.12 ms |
| nearest-neighbour + 2-opt | 51.0 km | 0.12 ms |
| cheapest insertion + 2-opt | 51.0 km | 0.17 ms |

2-opt cuts 15% of the distance (60.0 -> 51.0 km).

### 6.2 The scheduling trade-off (key finding)

Serving the distance-optimal order produced **3 late deliveries (169 min total lateness)**
because the geometric order ignores time windows. The greedy **earliest-due-date** order
costs **74.0 km (+45% distance) but delivers 0 late**, returning at 12:20 instead of 12:58.

The program prints both schedules side by side, which makes the real dispatching decision
visible: distance efficiency and punctuality are competing objectives, and the right order
depends on which the business prioritises.

### 6.3 Medium city (24 locations, 12 deliveries)

Nearest neighbour 85.9 km, cheapest insertion 86.2 km, both 78.0 km after 2-opt (-9.2%).
Route on the 5×5 grid grid takes 12 stops and 3 late deliveries under the distance-first
order, again showing the value of the deadline-based order.

### 6.4 Screenshots / output artefacts

| File | Shows |
|------|-------|
| `outputs/route_map.png` | route on the small network, numbered visit order, arrows |
| `outputs/route_map_medium.png` | same for 24 locations |
| `outputs/strategy_comparison.png` | greedy strategy distance bars with NN baseline |
| `outputs/schedule_gantt.png` | waiting blocks, service blocks, due-time markers, late labels |
| `outputs/benchmark_charts.png` | runtime vs V (log-log) and quality vs stop count |
| `outputs/demo_trace.txt` | full console trace of `python3 main.py --demo` |

### 6.5 Real-world use cases

* **Food / grocery delivery** - hot food has a hard freshness window; EDD ordering with
  distance optimisation keeps most orders inside their window.
* **Parcel and courier last mile** - hundreds of stops per depot; the benchmark shows the
  system scales to 400 locations in under a second, so a dispatcher can re-plan at any time.
* **Pharmacy / medical supplies** - priority customers with narrow windows; lateness is
  reported per stop so urgent drops can be escalated.
* **Field service and maintenance** - same structure with service durations longer than the
  travel time, which the scheduler already supports.

### 6.6 Originality and design choices

* Both module layers and the UI are written from scratch (no networkx / OR-tools), so every
  data structure is visible in the code and explained in the menus.
* The comparison of **distance-first vs deadline-first ordering**, quantified on two
  datasets, is the project's own analysis rather than a textbook demo.
* The program is one connected system: datasets, algorithms, scheduler, charts and
  benchmarks all use the same `Session`.

---

## 7. Conclusion and future work

The system meets the brief: locations are a weighted graph, shortest paths use a heap-based
Dijkstra, tours use greedy construction plus 2-opt, scheduling uses a greedy forward pass
with EDD comparison, and the results are visualised and benchmarked. Correctness is backed
by 48 tests including disconnected, invalid and boundary cases.

Natural next steps:

1. Multiple vehicles with capacity (cluster first, then route each cluster).
2. Hard time windows - reject or reorder instead of only reporting lateness.
3. Live traffic weights and re-optimisation during the run.
4. Or-opt / 3-opt or a small tabu search to close the gap to optimal tours.
