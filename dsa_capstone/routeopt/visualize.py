"""Charts for the delivery system: route map, schedule Gantt, benchmarks.

Matplotlib runs head-less ("Agg") so the program can save PNG files on any
machine, including servers without a display.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.lines import Line2D  # noqa: E402

from .graph import Graph  # noqa: E402
from .routing import RoutePlan, RoutePlanner, Schedule, hhmm  # noqa: E402

ROAD = "#c9d1d9"
NODE = "#4c6ef5"
DEPOT = "#2b8a3e"
STOP = "#f08c00"
LATE = "#c92a2a"
OK = "#2f9e44"
GRID = "#e9ecef"


def _prepare_axes(ax) -> None:
    ax.set_facecolor("#fbfbfd")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#d0d7de")


def plot_network(
    planner: RoutePlanner,
    plan: RoutePlan | None,
    out_path: str | Path,
    title: str = "Delivery network",
) -> Path:
    """Draw the road network and, optionally, one optimised route."""
    graph: Graph = planner.graph
    nodes = graph.nodes
    if not nodes:
        raise ValueError("cannot plot an empty network")

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=140)
    _prepare_axes(ax)

    for u, v, weight in graph.edges():
        (x1, y1), (x2, y2) = _xy(nodes[u]), _xy(nodes[v])
        ax.plot([x1, x2], [y1, y2], color=ROAD, linewidth=2.2, zorder=1)
        if len(nodes) <= 15:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                f"{weight:g}",
                fontsize=7,
                color="#6c757d",
                ha="center",
                va="center",
                zorder=2,
                bbox=dict(boxstyle="round,pad=0.12", fc="#fbfbfd", ec="none", alpha=0.9),
            )

    if plan is not None:
        legs = planner.leg_paths(plan)
        colors = plt.cm.viridis([i / max(len(legs), 1) for i in range(len(legs))])
        for index, (u, v, path, _distance) in enumerate(legs):
            xs = [nodes[name].x for name in path]
            ys = [nodes[name].y for name in path]
            ax.plot(xs, ys, color=colors[index], linewidth=3.4, zorder=3, solid_capstyle="round")
            # direction arrow halfway along the leg
            mid = max(len(xs) // 2, 1)
            dx, dy = xs[mid] - xs[mid - 1], ys[mid] - ys[mid - 1]
            if dx or dy:
                ax.annotate(
                    "",
                    xy=(xs[mid], ys[mid]),
                    xytext=(xs[mid] - dx * 0.35, ys[mid] - dy * 0.35),
                    arrowprops=dict(arrowstyle="-|>", color=colors[index], lw=2.0),
                    zorder=4,
                )

    for name, node in nodes.items():
        is_depot = name == planner.depot
        is_stop = name in planner.by_name
        if is_depot:
            ax.scatter(node.x, node.y, marker="s", s=310, color=DEPOT, edgecolor="white",
                       linewidth=2, zorder=5)
        elif is_stop:
            ax.scatter(node.x, node.y, marker="o", s=230, color=STOP, edgecolor="white",
                       linewidth=2, zorder=5)
        else:
            ax.scatter(node.x, node.y, marker="o", s=120, color=NODE, edgecolor="white",
                       linewidth=1.4, zorder=4)
        ax.annotate(
            name,
            (node.x, node.y),
            textcoords="offset points",
            xytext=(0, 13 if not is_depot else -20),
            ha="center",
            fontsize=8.5,
            color="#212529",
            zorder=6,
        )

    if plan is not None:
        for position, name in enumerate(plan.order, start=1):
            node = nodes[name]
            ax.annotate(
                str(position),
                (node.x, node.y),
                color="white",
                fontsize=8,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=7,
            )

    handles = [
        Line2D([], [], marker="s", color="w", markerfacecolor=DEPOT, markersize=12, label="depot"),
        Line2D([], [], marker="o", color="w", markerfacecolor=STOP, markersize=11, label="delivery"),
        Line2D([], [], marker="o", color="w", markerfacecolor=NODE, markersize=9, label="junction"),
        Line2D([], [], color=ROAD, linewidth=2.2, label="road (km)"),
    ]
    if plan is not None:
        handles.append(Line2D([], [], color="#440154", linewidth=3, label="optimised route"))
    ax.legend(handles=handles, loc="best", frameon=True, fontsize=8, ncol=2)

    subtitle = ""
    if plan is not None:
        subtitle = f"  |  {plan.strategy}: {plan.total_distance:.1f} km, {len(plan.order)} stops"
    ax.set_title(f"{title}{subtitle}", fontsize=12, fontweight="bold", loc="left")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.margins(0.09)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _xy(node) -> tuple[float, float]:
    return node.x, node.y


def plot_strategies(plans: list[RoutePlan], out_path: str | Path, baseline: float | None = None) -> Path:
    """Bar chart comparing route distance per strategy."""
    plans = sorted(plans, key=lambda p: p.total_distance)
    labels = [p.strategy for p in plans]
    distances = [p.total_distance for p in plans]
    best = min(distances) if distances else 0.0

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=140)
    _prepare_axes(ax)
    colors = ["#2f9e44" if d <= best + 1e-9 else "#868e96" for d in distances]
    bars = ax.barh(labels[::-1], distances[::-1], color=colors[::-1], height=0.55)
    for bar, distance in zip(bars, distances[::-1]):
        ax.text(distance + max(distances) * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{distance:.1f} km", va="center", fontsize=9)
    if baseline and baseline > 0:
        ax.axvline(baseline, color="#c92a2a", linestyle="--", linewidth=1.4,
                   label=f"nearest-neighbour baseline {baseline:.1f} km")
        ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("total route distance (km)")
    ax.set_title("Greedy route strategies - distance comparison", fontsize=12,
                 fontweight="bold", loc="left")
    ax.set_xlim(0, max(distances) * 1.18 if distances else 1)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_schedule(schedule: Schedule, out_path: str | Path, title: str = "Delivery schedule") -> Path:
    """Gantt chart: travel/wait/service blocks with due-time markers."""
    rows = schedule.rows
    if not rows:
        raise ValueError("cannot plot an empty schedule")

    fig, ax = plt.subplots(figsize=(10.5, max(3.2, 0.55 * len(rows) + 1.8)), dpi=140)
    _prepare_axes(ax)
    labels = []
    for index, row in enumerate(rows):
        labels.append(f"{row.position}. {row.stop}")
        ax.barh(index, row.start - row.arrival, left=row.arrival, height=0.42,
                color="#dee2e6", edgecolor="#adb5bd", linewidth=0.6)
        ax.barh(index, row.finish - row.start, left=row.start, height=0.42,
                color=LATE if row.lateness > 0 else OK, edgecolor="white", linewidth=0.8)
        ax.plot([row.due, row.due], [index - 0.32, index + 0.32], color=LATE,
                linewidth=2.2, linestyle="--")
        if row.lateness > 0:
            ax.text(row.finish + 4, index, f"+{int(row.lateness)} min late", va="center",
                    fontsize=8, color=LATE)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("time of day")
    start = min(row.arrival for row in rows)
    end = max(max(row.finish, row.due) for row in rows)
    ticks = list(range(int(start // 60) * 60, int(end) + 61, 30))
    ax.set_xticks(ticks)
    ax.set_xticklabels([hhmm(t) for t in ticks], fontsize=8)
    handles = [
        Line2D([], [], color="#dee2e6", linewidth=8, label="waiting for window"),
        Line2D([], [], color=OK, linewidth=8, label="service (on time)"),
        Line2D([], [], color=LATE, linewidth=8, label="service (late)"),
        Line2D([], [], color=LATE, linestyle="--", linewidth=2, label="due time"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower right", ncol=2)
    ax.set_title(
        f"{title}  |  {len(rows)} stops, late {schedule.late_count}, "
        f"total lateness {int(schedule.total_lateness)} min, back at depot {hhmm(schedule.finish_time)}",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_benchmark(runtime_rows, quality_rows, out_path: str | Path) -> Path:
    """Two-panel scalability report: runtime vs graph size, route quality vs stops."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    _prepare_axes(left)
    _prepare_axes(right)

    sizes = [row.nodes for row in runtime_rows]
    left.plot(sizes, [row.dijkstra_ms for row in runtime_rows], marker="o",
              label="Dijkstra (1 source)", color="#4c6ef5", linewidth=2)
    left.plot(sizes, [row.all_pairs_ms for row in runtime_rows], marker="s",
              label="all-pairs Dijkstra", color="#c92a2a", linewidth=2)
    left.plot(sizes, [row.plan_ms for row in runtime_rows], marker="^",
              label="route optimisation", color="#2b8a3e", linewidth=2)
    left.set_xlabel("locations (V)")
    left.set_ylabel("time (ms)")
    left.set_title("Runtime vs graph size", fontsize=11, fontweight="bold", loc="left")
    left.legend(fontsize=8)
    left.set_xscale("log")
    left.set_yscale("log")

    stops = [row.stops for row in quality_rows]
    right.plot(stops, [row.nn_km for row in quality_rows], marker="o",
               label="nearest neighbour", color="#f08c00", linewidth=2)
    right.plot(stops, [row.ci_km for row in quality_rows], marker="s",
               label="cheapest insertion", color="#4c6ef5", linewidth=2)
    right.plot(stops, [row.best_km for row in quality_rows], marker="^",
               label="after 2-opt", color="#2b8a3e", linewidth=2)
    right.set_xlabel("delivery stops (n)")
    right.set_ylabel("total route distance (km)")
    right.set_title("Route quality vs number of stops", fontsize=11, fontweight="bold", loc="left")
    right.legend(fontsize=8)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
