import argparse
import csv
import heapq
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

try:
    from ._project_paths import project_path
except ImportError:
    from _project_paths import project_path

try:
    from alive_progress import alive_bar
except ModuleNotFoundError:
    from contextlib import contextmanager

    @contextmanager
    def alive_bar(total, *args, **kwargs):
        count = 0

        def bar():
            nonlocal count
            count += 1
            if count == total or count % 10_000 == 0:
                print(f"Processed {count:,}/{total:,} agents", end="\r")

        yield bar
        print(f"Processed {count:,}/{total:,} agents")


def progress_bar(total: int):
    return alive_bar(total, bar="classic", spinner="classic")


def coord_tuple(lon: float, lat: float, decimals: int) -> tuple[float, float]:
    return (round(float(lon), decimals), round(float(lat), decimals))


def dedupe_path(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    deduped = []
    for coord in coords:
        if not deduped or coord != deduped[-1]:
            deduped.append(coord)
    return deduped


def parse_linestring_wkt(value: str, decimals: int) -> list[tuple[float, float]]:
    if not isinstance(value, str):
        return []
    value = value.strip()
    if not value.upper().startswith("LINESTRING"):
        return []
    start = value.find("(")
    end = value.rfind(")")
    if start < 0 or end <= start:
        return []

    coords = []
    for item in value[start + 1 : end].split(","):
        parts = item.strip().split()
        if len(parts) < 2:
            continue
        coords.append(coord_tuple(float(parts[0]), float(parts[1]), decimals))
    return coords


def load_edge_geometries(
    edges_path: Path,
    node_id_to_index: dict[str, int],
    coord_decimals: int,
) -> dict[tuple[int, int], list[tuple[float, float]]]:
    header = pd.read_csv(edges_path, nrows=0).columns.tolist()
    geometry_col = "geometry_wkt" if "geometry_wkt" in header else "geometry" if "geometry" in header else None
    if geometry_col is None:
        return {}

    source_col = target_col = None
    for left, right in [("u", "v"), ("from", "to"), ("source", "target"), ("from_node", "to_node")]:
        if left in header and right in header:
            source_col, target_col = left, right
            break
    if source_col is None:
        return {}

    edge_geometries: dict[tuple[int, int], list[tuple[float, float]]] = {}
    edges = pd.read_csv(edges_path, usecols=[source_col, target_col, geometry_col], dtype={source_col: str, target_col: str})
    for row in edges.itertuples(index=False):
        source_idx = node_id_to_index.get(getattr(row, source_col))
        target_idx = node_id_to_index.get(getattr(row, target_col))
        if source_idx is None or target_idx is None:
            continue
        coords = parse_linestring_wkt(getattr(row, geometry_col), coord_decimals)
        if len(coords) < 2:
            continue
        edge_geometries.setdefault((source_idx, target_idx), coords)
        edge_geometries.setdefault((target_idx, source_idx), list(reversed(coords)))
    return edge_geometries


def expand_node_path_geometry(
    node_path: list[int],
    node_coords: list[tuple[float, float]],
    edge_geometries: dict[tuple[int, int], list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    if not node_path:
        return []

    coords = [node_coords[node_path[0]]]
    for source_idx, target_idx in zip(node_path, node_path[1:]):
        segment = edge_geometries.get((source_idx, target_idx))
        if segment:
            coords.extend(segment[1:])
        else:
            coords.append(node_coords[target_idx])
    return dedupe_path(coords)


def reconstruct_path_to_destination(start_idx: int, dest_idx: int, predecessors: np.ndarray) -> list[int]:
    if start_idx == dest_idx:
        return [dest_idx]
    if predecessors[start_idx] < 0:
        return [start_idx, dest_idx]

    path = [start_idx]
    current = start_idx
    while current != dest_idx:
        current = int(predecessors[current])
        if current < 0:
            return [start_idx, dest_idx]
        path.append(current)
    return path


def reconstruct_parent_path(start_idx: int, dest_idx: int, parents: dict[int, int]) -> list[int]:
    if start_idx == dest_idx:
        return [start_idx]
    if dest_idx not in parents:
        return [start_idx, dest_idx]

    path = [dest_idx]
    current = dest_idx
    while current != start_idx:
        current = parents[current]
        path.append(current)
    path.reverse()
    return path


def astar_node_path(
    start_idx: int,
    dest_idx: int,
    graph: csr_matrix,
    node_xy: np.ndarray,
    max_expansions: int,
) -> list[int]:
    if start_idx == dest_idx:
        return [start_idx]

    indptr = graph.indptr
    indices = graph.indices
    weights = graph.data

    def heuristic(idx: int) -> float:
        return float(np.linalg.norm(node_xy[idx] - node_xy[dest_idx]))

    open_heap = [(heuristic(start_idx), 0.0, start_idx)]
    best_cost = {start_idx: 0.0}
    parents: dict[int, int] = {}
    closed: set[int] = set()
    expansions = 0

    while open_heap and expansions < max_expansions:
        _, cost, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == dest_idx:
            return reconstruct_parent_path(start_idx, dest_idx, parents)

        closed.add(current)
        expansions += 1
        for edge_pos in range(indptr[current], indptr[current + 1]):
            neighbor = int(indices[edge_pos])
            new_cost = cost + float(weights[edge_pos])
            if new_cost >= best_cost.get(neighbor, float("inf")):
                continue
            best_cost[neighbor] = new_cost
            parents[neighbor] = current
            heapq.heappush(open_heap, (new_cost + heuristic(neighbor), new_cost, neighbor))

    return [start_idx, dest_idx]


def build_graph_from_edges(
    edges_path: Path,
    node_id_to_index: dict[str, int],
    node_xy: np.ndarray,
    node_count: int,
) -> csr_matrix:
    if not edges_path.exists():
        raise FileNotFoundError(f"Expected edge file at {edges_path}")

    header = pd.read_csv(edges_path, nrows=0).columns.tolist()
    candidates = [("u", "v"), ("from", "to"), ("source", "target"), ("from_node", "to_node")]
    source_col = target_col = None
    for left, right in candidates:
        if left in header and right in header:
            source_col, target_col = left, right
            break
    if source_col is None:
        raise ValueError("edges.csv needs node columns like u/v, from/to, source/target, or from_node/to_node")

    weight_col = "length_m" if "length_m" in header else "length" if "length" in header else None
    usecols = [source_col, target_col] + ([weight_col] if weight_col else [])
    edges = pd.read_csv(edges_path, usecols=usecols, dtype={source_col: str, target_col: str})

    edge_source = edges[source_col].map(node_id_to_index)
    edge_target = edges[target_col].map(node_id_to_index)
    valid = edge_source.notna() & edge_target.notna()
    edge_source = edge_source[valid].astype(np.int32).to_numpy()
    edge_target = edge_target[valid].astype(np.int32).to_numpy()

    if weight_col:
        weights = edges.loc[valid, weight_col].astype(np.float64).to_numpy()
    else:
        weights = np.linalg.norm(node_xy[edge_source] - node_xy[edge_target], axis=1)

    row = np.concatenate([edge_source, edge_target])
    col = np.concatenate([edge_target, edge_source])
    data = np.concatenate([weights, weights])
    return csr_matrix((data, (row, col)), shape=(node_count, node_count))


def load_inputs(ticks_path: Path, nodes_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tick_header = pd.read_csv(ticks_path, nrows=0).columns.tolist()
    required_tick_cols = {"tick", "agent_id", "disease_state"}
    missing_tick_cols = required_tick_cols - set(tick_header)
    if missing_tick_cols:
        raise ValueError(f"{ticks_path} is missing required columns: {sorted(missing_tick_cols)}")

    if {"longitude", "latitude"} <= set(tick_header):
        lon_col, lat_col = "longitude", "latitude"
    elif {"lon", "lat"} <= set(tick_header):
        lon_col, lat_col = "lon", "lat"
    elif {"x", "y"} <= set(tick_header):
        # Historical data/tick1_latlon.csv stores latitude in x and longitude in y.
        lon_col, lat_col = "y", "x"
    else:
        raise ValueError(
            f"{ticks_path} needs longitude/latitude, lon/lat, or historical x/y lat-lon columns"
        )

    ticks = pd.read_csv(
        ticks_path,
        usecols=["tick", "agent_id", "disease_state", lon_col, lat_col],
        dtype={
            "tick": np.int32,
            "agent_id": np.int64,
            "disease_state": "string",
            lon_col: np.float64,
            lat_col: np.float64,
        },
    )
    ticks = ticks.rename(columns={lon_col: "lon", lat_col: "lat"})
    ticks["disease_state"] = ticks["disease_state"].fillna("Unknown").astype(str)

    nodes = pd.read_csv(
        nodes_path,
        usecols=["node_id", "lon", "lat"],
        dtype={"node_id": str, "lon": np.float64, "lat": np.float64},
    ).dropna()
    nodes = nodes.reset_index(drop=True)

    tick1 = ticks[ticks["tick"] == 1].drop_duplicates("agent_id", keep="first").set_index("agent_id")
    tick2 = ticks[ticks["tick"] == 2].drop_duplicates("agent_id", keep="first").set_index("agent_id")
    return tick1, tick2, nodes


def load_temporal_inputs(
    ticks_path: Path,
    nodes_path: Path,
    max_agents: int | None = None,
    chunk_size: int = 250_000,
    tick_minutes: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[list[int]] | None]:
    """Load a bounded set of agents from a potentially very large tick trace.

    Need-mobility traces are written once per agent per tick, so reading the
    complete file before applying a display limit can require many gigabytes of
    RAM.  Select the first observed agent IDs while streaming the CSV instead.
    When ``tick_minutes`` is supplied, also build full-population SEIRD counts
    in that same pass.
    """
    tick_header = pd.read_csv(ticks_path, nrows=0).columns.tolist()
    if {"longitude", "latitude"} <= set(tick_header):
        lon_col, lat_col = "longitude", "latitude"
    elif {"lon", "lat"} <= set(tick_header):
        lon_col, lat_col = "lon", "lat"
    else:
        lon_col, lat_col = "y", "x"

    usecols = ["tick", "agent_id", "disease_state", lon_col, lat_col]
    if "location_category" in tick_header:
        usecols.append("location_category")
    dtypes = {
        "tick": np.int32,
        # Keep IDs as text so small scenario experiments can use meaningful
        # names while the county-scale numeric IDs remain fully compatible.
        "agent_id": "string",
        "disease_state": "string",
        lon_col: np.float64,
        lat_col: np.float64,
        **({"location_category": "string"} if "location_category" in tick_header else {}),
    }
    nodes = pd.read_csv(
        nodes_path,
        usecols=["node_id", "lon", "lat"],
        dtype={"node_id": str, "lon": np.float64, "lat": np.float64},
    ).dropna().reset_index(drop=True)

    selected_agent_ids: set[str] | None = set() if max_agents is not None else None
    selected_chunks: list[pd.DataFrame] = []
    state_positions = {
        "Susceptible": 0, "Exposed": 1, "Infected": 2, "Infectious": 2,
        "Recovered": 3, "Removed": 4, "Dead": 4,
    }
    seird_counts: dict[int, list[int]] = {}
    rows_read = 0
    for chunk in pd.read_csv(
        ticks_path, usecols=usecols, dtype=dtypes, chunksize=chunk_size
    ):
        rows_read += len(chunk)
        if tick_minutes is not None:
            state_codes = chunk["disease_state"].fillna("").str.strip().map(state_positions)
            valid_states = state_codes.notna()
            grouped_counts = pd.DataFrame({
                "tick": chunk.loc[valid_states, "tick"],
                "state": state_codes.loc[valid_states].astype(np.int8),
            }).value_counts()
            for (tick, state), count in grouped_counts.items():
                seird_counts.setdefault(int(tick), [0, 0, 0, 0, 0])[int(state)] += int(count)
        if rows_read % 25_000_000 < len(chunk):
            print(f"Read {rows_read:,} tick rows...")
        if selected_agent_ids is not None and len(selected_agent_ids) < max_agents:
            for agent_id in chunk["agent_id"].dropna().unique():
                selected_agent_ids.add(str(agent_id))
                if len(selected_agent_ids) == max_agents:
                    break
        if selected_agent_ids is None:
            selected_chunks.append(chunk)
        elif selected_agent_ids:
            selected_chunks.append(chunk[chunk["agent_id"].isin(selected_agent_ids)])

    if not selected_chunks:
        raise ValueError(f"No tick rows found in {ticks_path}")
    ticks = pd.concat(selected_chunks, ignore_index=True)
    ticks = ticks.rename(columns={lon_col: "lon", lat_col: "lat"})
    ticks["disease_state"] = ticks["disease_state"].fillna("Unknown").astype(str)
    if "location_category" in ticks.columns:
        ticks["location_category"] = ticks["location_category"].fillna("Unknown").astype(str)
    else:
        ticks["location_category"] = "Unknown"
    # ``generate_temporal_paths`` orders each agent's rows when it needs them;
    # sorting the whole selected trace here would create another large copy.
    ticks = ticks.dropna(subset=["lon", "lat"])
    seird_series = None
    if tick_minutes is not None:
        if not seird_counts:
            raise ValueError(f"No disease-state rows found in {ticks_path}")
        seird_series = [
            [tick, tick * tick_minutes, *seird_counts[tick]]
            for tick in sorted(seird_counts)
        ]
    return ticks, nodes, seird_series


def generate_temporal_paths(
    ticks: pd.DataFrame,
    nodes: pd.DataFrame,
    edges_path: Path,
    output_path: Path,
    coord_decimals: int,
    max_agents: int | None,
    dijkstra_batch_size: int,
) -> None:
    agent_ids = np.sort(ticks["agent_id"].unique())
    if max_agents is not None:
        agent_ids = agent_ids[:max_agents]
        ticks = ticks[ticks["agent_id"].isin(agent_ids)]

    mean_lat_rad = math.radians(float(nodes["lat"].mean()))
    lon_scale = 111_320.0 * math.cos(mean_lat_rad)
    lat_scale = 110_540.0

    node_lons = nodes["lon"].to_numpy()
    node_lats = nodes["lat"].to_numpy()
    node_ids = nodes["node_id"].to_numpy()
    node_coords = [coord_tuple(lon, lat, coord_decimals) for lon, lat in zip(node_lons, node_lats)]
    node_xy = np.column_stack((node_lons * lon_scale, node_lats * lat_scale))
    node_tree = cKDTree(node_xy)
    node_id_to_index = {node_id: idx for idx, node_id in enumerate(node_ids)}

    print("Building graph...")
    graph = build_graph_from_edges(edges_path, node_id_to_index, node_xy, len(nodes))
    edge_geometries = load_edge_geometries(edges_path, node_id_to_index, coord_decimals)
    print(f"graph edges: {graph.nnz:,}")
    print(f"edge geometries: {len(edge_geometries):,}")
    print(f"temporal agents: {len(agent_ids):,}")
    print(f"simulation ticks: {ticks['tick'].min():,}..{ticks['tick'].max():,}")

    coord_node_cache: dict[tuple[float, float], int] = {}

    def nearest_node_for_coord(coord: tuple[float, float]) -> int:
        cached = coord_node_cache.get(coord)
        if cached is not None:
            return cached
        xy = np.array([[coord[0] * lon_scale, coord[1] * lat_scale]])
        idx = int(node_tree.query(xy, k=1)[1][0])
        coord_node_cache[coord] = idx
        return idx

    route_pairs: set[tuple[int, int]] = set()
    print("Collecting observed movement legs...")
    for _, agent_ticks in ticks.groupby("agent_id", sort=True):
        previous_coord: tuple[float, float] | None = None
        for row in agent_ticks.sort_values("tick").itertuples(index=False):
            coord = coord_tuple(row.lon, row.lat, coord_decimals)
            if previous_coord is not None and coord != previous_coord:
                route_pairs.add((nearest_node_for_coord(previous_coord), nearest_node_for_coord(coord)))
            previous_coord = coord

    route_cache: dict[tuple[int, int], list[tuple[float, float]]] = {}
    pairs_by_dest: dict[int, list[int]] = {}
    for start_idx, dest_idx in route_pairs:
        pairs_by_dest.setdefault(dest_idx, []).append(start_idx)

    destinations = np.array(sorted(pairs_by_dest), dtype=np.int32)
    print(f"unique observed road legs: {len(route_pairs):,}")
    print(f"unique destination nodes: {len(destinations):,}")
    print("Running batched Dijkstra for observed destinations...")
    with progress_bar(math.ceil(len(destinations) / max(dijkstra_batch_size, 1))) as bar:
        for start in range(0, len(destinations), max(dijkstra_batch_size, 1)):
            batch_destinations = destinations[start : start + max(dijkstra_batch_size, 1)]
            _, predecessor_matrix = dijkstra(
                graph,
                directed=False,
                indices=batch_destinations,
                return_predecessors=True,
            )

            for dest_row, dest_idx in enumerate(batch_destinations):
                predecessors = predecessor_matrix[dest_row]
                for start_idx in pairs_by_dest[int(dest_idx)]:
                    node_path = reconstruct_path_to_destination(start_idx, int(dest_idx), predecessors)
                    route_cache[(start_idx, int(dest_idx))] = expand_node_path_geometry(
                        node_path,
                        node_coords,
                        edge_geometries,
                    )
            bar()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "agent_id", "path", "disease_states", "activities", "simulation_ticks"
        ])

        print("Writing temporal paths...")
        with progress_bar(len(agent_ids)) as bar:
            for agent_id, agent_ticks in ticks.groupby("agent_id", sort=True):
                if max_agents is not None and agent_id not in set(agent_ids):
                    continue

                rows = agent_ticks.sort_values("tick")
                path: list[tuple[float, float]] = []
                states: list[str] = []
                activities: list[str] = []
                simulation_ticks: list[float] = []
                prev_coord: tuple[float, float] | None = None
                prev_tick: float | None = None

                for row in rows.itertuples(index=False):
                    coord = coord_tuple(row.lon, row.lat, coord_decimals)
                    state = str(row.disease_state)
                    activity = str(getattr(row, "location_category", "Unknown"))
                    tick = float(row.tick)

                    if prev_coord is None:
                        path.append(coord)
                        states.append(state)
                        activities.append(activity)
                        simulation_ticks.append(tick)
                        prev_coord = coord
                        prev_tick = tick
                        continue

                    if coord == prev_coord:
                        path.append(coord)
                        states.append(state)
                        activities.append(activity)
                        simulation_ticks.append(tick)
                        prev_tick = tick
                        continue

                    route = route_cache[(nearest_node_for_coord(prev_coord), nearest_node_for_coord(coord))]

                    leg = dedupe_path([prev_coord] + route + [coord])
                    for leg_index, leg_coord in enumerate(leg[1:], start=1):
                        path.append(leg_coord)
                        states.append(state)
                        activities.append("travelling" if leg_index < len(leg) - 1 else activity)
                        # Preserve the simulation clock while expanding one
                        # observed movement into its individual road edges.
                        # This lets the viewer traverse every edge during the
                        # interval between the two source ticks.
                        start_tick = tick if prev_tick is None else prev_tick
                        fraction = leg_index / max(1, len(leg) - 1)
                        simulation_ticks.append(round(start_tick + (tick - start_tick) * fraction, 6))

                    prev_coord = coord
                    prev_tick = tick

                writer.writerow([
                    str(agent_id), repr(path), repr(states), repr(activities),
                    repr(simulation_ticks),
                ])
                bar()

    print(f"cached road routes: {len(route_cache):,}")
    print(f"Wrote {len(agent_ids):,} rows to {output_path}")


def generate_synthetic_paths(
    tick1: pd.DataFrame,
    tick2: pd.DataFrame,
    nodes: pd.DataFrame,
    edges_path: Path,
    output_path: Path,
    seed: int,
    sampled_destination_count: int,
    destination_margin_degrees: float,
    coord_decimals: int,
    max_agents: int | None,
) -> None:
    if max_agents is not None:
        tick1 = tick1.sort_index().iloc[:max_agents]
    else:
        tick1 = tick1.sort_index()

    mean_lat_rad = math.radians(float(nodes["lat"].mean()))
    lon_scale = 111_320.0 * math.cos(mean_lat_rad)
    lat_scale = 110_540.0

    node_lons = nodes["lon"].to_numpy()
    node_lats = nodes["lat"].to_numpy()
    node_ids = nodes["node_id"].to_numpy()
    node_coords = [coord_tuple(lon, lat, coord_decimals) for lon, lat in zip(node_lons, node_lats)]
    node_xy = np.column_stack((node_lons * lon_scale, node_lats * lat_scale))
    node_tree = cKDTree(node_xy)
    node_id_to_index = {node_id: idx for idx, node_id in enumerate(node_ids)}

    print("Building graph...")
    graph = build_graph_from_edges(edges_path, node_id_to_index, node_xy, len(nodes))
    print(f"graph edges: {graph.nnz:,}")

    min_lon = tick1["lon"].min() - destination_margin_degrees
    max_lon = tick1["lon"].max() + destination_margin_degrees
    min_lat = tick1["lat"].min() - destination_margin_degrees
    max_lat = tick1["lat"].max() + destination_margin_degrees
    candidates = np.flatnonzero(
        (node_lons >= min_lon) & (node_lons <= max_lon) & (node_lats >= min_lat) & (node_lats <= max_lat)
    )
    if len(candidates) == 0:
        raise ValueError("No destination nodes found inside tick bounds")

    rng = np.random.default_rng(seed)
    sample_size = min(sampled_destination_count, len(candidates))
    sampled_destinations = rng.choice(candidates, size=sample_size, replace=False).astype(np.int32)

    agent_ids = tick1.index.to_numpy(dtype=np.int64)
    start_lons = tick1["lon"].to_numpy()
    start_lats = tick1["lat"].to_numpy()
    start_coords = [coord_tuple(lon, lat, coord_decimals) for lon, lat in zip(start_lons, start_lats)]
    start_xy = np.column_stack((start_lons * lon_scale, start_lats * lat_scale))
    _, nearest_starts = node_tree.query(start_xy, k=1)
    nearest_starts = nearest_starts.astype(np.int32)
    assigned_destinations = rng.choice(sampled_destinations, size=len(agent_ids), replace=True).astype(np.int32)

    tick1_states = tick1["disease_state"].astype(str).to_numpy()
    tick2_states = tick2["disease_state"].reindex(agent_ids).to_numpy()
    disease_state_reprs = []
    for state1, state2 in zip(tick1_states, tick2_states):
        states = [str(state1)]
        if not pd.isna(state2):
            states.append(str(state2))
        disease_state_reprs.append(repr(states))

    print(f"tick-1 agents: {len(agent_ids):,}")
    print(f"street nodes: {len(nodes):,}")
    print(f"candidate destination nodes: {len(candidates):,}")
    print(f"sampled destination nodes: {len(sampled_destinations):,}")
    print("Running Dijkstra for sampled destinations...")
    _, predecessor_matrix = dijkstra(
        graph,
        directed=False,
        indices=sampled_destinations,
        return_predecessors=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["agent_id", "path", "disease_states"])

        print("Writing paths...")
        with progress_bar(len(agent_ids)) as bar:
            for dest_row, dest_idx in enumerate(sampled_destinations):
                positions = np.flatnonzero(assigned_destinations == dest_idx)
                predecessors = predecessor_matrix[dest_row]
                destination_coord = node_coords[int(dest_idx)]

                for pos in positions:
                    start_idx = int(nearest_starts[pos])
                    node_path = reconstruct_path_to_destination(start_idx, int(dest_idx), predecessors)
                    path = dedupe_path([start_coords[pos]] + [node_coords[idx] for idx in node_path] + [destination_coord])
                    writer.writerow([int(agent_ids[pos]), repr(path), disease_state_reprs[pos]])
                    bar()

    print(f"Wrote {len(agent_ids):,} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast CPU generator for data/agent_paths.csv.")
    parser.add_argument("--ticks", default="outputs/intermediate/tick1_latlon.csv", type=project_path)
    parser.add_argument("--nodes", default="data/network/nodes.csv", type=project_path)
    parser.add_argument("--edges", default="data/network/edges.csv", type=project_path)
    parser.add_argument("--output", default="outputs/routes/agent_paths.csv", type=project_path)
    parser.add_argument("--seed", default=26, type=int)
    parser.add_argument("--sampled-destination-count", default=16, type=int)
    parser.add_argument("--destination-margin-degrees", default=0.01, type=float)
    parser.add_argument("--coord-decimals", default=8, type=int)
    parser.add_argument("--max-agents", default=None, type=int)
    parser.add_argument(
        "--temporal",
        action="store_true",
        help="Follow every observed tick per agent, adding waits and road-routed movement legs.",
    )
    parser.add_argument(
        "--max-astar-expansions",
        default=75_000,
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dijkstra-batch-size",
        default=16,
        type=int,
        help="Number of destination nodes to route per temporal Dijkstra batch.",
    )
    args = parser.parse_args()

    if args.temporal:
        ticks, nodes = load_temporal_inputs(args.ticks, args.nodes)
        generate_temporal_paths(
            ticks=ticks,
            nodes=nodes,
            edges_path=args.edges,
            output_path=args.output,
            coord_decimals=args.coord_decimals,
            max_agents=args.max_agents,
            dijkstra_batch_size=args.dijkstra_batch_size,
        )
    else:
        tick1, tick2, nodes = load_inputs(args.ticks, args.nodes)
        generate_synthetic_paths(
            tick1=tick1,
            tick2=tick2,
            nodes=nodes,
            edges_path=args.edges,
            output_path=args.output,
            seed=args.seed,
            sampled_destination_count=args.sampled_destination_count,
            destination_margin_degrees=args.destination_margin_degrees,
            coord_decimals=args.coord_decimals,
            max_agents=args.max_agents,
        )


if __name__ == "__main__":
    main()
