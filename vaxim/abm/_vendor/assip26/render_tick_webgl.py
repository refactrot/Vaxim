import argparse
import ast
import csv
import json
import shutil
import sys
from pathlib import Path
from alive_progress import alive_bar
import numpy as np

try:
    from ._project_paths import project_path
except ImportError:
    from _project_paths import project_path

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    # Windows' CSV parser accepts a C long, which is smaller than sys.maxsize.
    csv.field_size_limit(2**31 - 1)


DEFAULT_COLORS = {
    "Susceptible": "#2563eb",
    "Exposed": "#f59e0b",
    "Infected": "#dc2626",
    "Infectious": "#dc2626",
    "Recovered": "#16a34a",
    "Removed": "#64748b",
    "Dead": "#111827",
    "Unknown": "#7c3aed",
}
FALLBACK_COLORS = ["#0891b2", "#db2777", "#65a30d", "#9333ea", "#ea580c", "#475569"]

AGE_BRACKETS = ["00-17", "18-44", "45-64", "65+"]
INCOME_BRACKETS = ["$0-$24,999", "$25,000-$49,999", "$50,000-$99,999", "$100,000+"]
VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
WEBGL_ASSETS = (
    "maplibre-gl-4.7.1.css",
    "maplibre-gl-4.7.1.js",
    "deck.gl-8.9.36.min.js",
)


def copy_webgl_assets(output_directory: Path) -> None:
    """Place pinned browser dependencies beside the generated map."""
    for filename in WEBGL_ASSETS:
        source = VENDOR_DIR / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing vendored WebGL dependency: {source}")
        shutil.copy2(source, output_directory / filename)


def hex_to_rgb(color: str) -> list[int]:
    color = color.lstrip("#")
    return [int(color[i : i + 2], 16) for i in (0, 2, 4)]


def parse_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_agent_id(value: str | None) -> str | None:
    """Match IDs such as ``1`` and ``1.0`` without changing nonnumeric IDs."""
    if value is None:
        return None
    value = value.strip()
    if not value or "\x00" in value:
        return None
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return value


def enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "1.0", "true", "yes"}


def selected_label(row: dict[str, str], prefix: str, labels: list[str]) -> str:
    for index, label in enumerate(labels, start=1):
        if enabled(row.get(f"{prefix}{index}")):
            return label
    return "Unknown"


def load_agent_demographics(population_path: Path, agent_ids: set[str]) -> dict[str, list[str]]:
    """Load the compact click-card payload for only the rendered agents."""
    demographics: dict[str, list[str]] = {}
    if not agent_ids:
        return demographics

    with population_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if "agent_id" not in (reader.fieldnames or []):
            raise ValueError(f"{population_path} is missing required column: agent_id")
        for row in reader:
            agent_id = normalize_agent_id(row.get("agent_id"))
            if agent_id not in agent_ids:
                continue
            sex = "Male" if enabled(row.get("male")) else "Female" if enabled(row.get("female")) else "Unknown"
            vaccine_value = row.get("vaccine") if row.get("vaccine") not in {None, ""} else row.get("vaccinated")
            demographics[agent_id] = [
                "Yes" if enabled(vaccine_value) else "No",
                "Yes" if enabled(row.get("depression")) else "No",
                sex,
                selected_label(row, "race", ["Race 1", "Race 2", "Race 3", "Race 4"]),
                selected_label(row, "age", AGE_BRACKETS),
                "Yes" if enabled(row.get("bach")) else "No",
                selected_label(row, "income", INCOME_BRACKETS),
                "Yes" if enabled(row.get("health_insured")) else "No",
            ]
            if len(demographics) == len(agent_ids):
                break
    return demographics


def load_daily_rationales(rationales_path: Path) -> dict[str, dict[str, str]]:
    """Load compact agent/day rationale text from daily decision JSONL."""
    rationales: dict[str, dict[str, str]] = {}
    with rationales_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {rationales_path}: {error}"
                ) from error
            agent_id = normalize_agent_id(str(record.get("agent_id", "")))
            day = record.get("day")
            intent = record.get("intent") or {}
            rationale = str(intent.get("rationale", "")).strip()
            if agent_id is None or not isinstance(day, int) or not rationale:
                continue
            rationales.setdefault(agent_id, {})[str(day)] = rationale
    return rationales


def is_tick_one(value: str) -> bool:
    parsed = parse_float(value)
    return parsed == 1


def assign_colors(states: list[str]) -> dict[str, str]:
    colors = dict(DEFAULT_COLORS)
    for state in states:
        if state not in colors:
            colors[state] = FALLBACK_COLORS[len(colors) % len(FALLBACK_COLORS)]
    return colors


def valid_lon_lat(lon: float | None, lat: float | None) -> bool:
    return lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180


def count_csv_rows(input_path: Path) -> int:
    with input_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        return sum(1 for _ in reader)


def progress_bar(total: int):
    return alive_bar(total, bar="classic", spinner="classic")


def progress_total(row_count: int, max_items: int | None) -> int:
    if max_items is None:
        return row_count
    return min(row_count, max_items)


class ProgressCounter:
    def __init__(self, label: str, total: int | None = None, step: int = 10_000):
        self.label = label
        self.total = total
        self.step = step
        self.count = 0
        print(label)

    def tick(self) -> None:
        self.count += 1
        if self.count % self.step == 0:
            if self.total is None:
                print(f"  {self.count:,}", end="\r")
            else:
                print(f"  {self.count:,}/{self.total:,}", end="\r")

    def done(self) -> None:
        if self.total is None:
            print(f"  {self.count:,}")
        else:
            print(f"  {self.count:,}/{self.total:,}")


def normalize_path(value: str) -> list[list[float]]:
    if "\x00" in value:
        return []

    try:
        raw_path = ast.literal_eval(value or "[]")
    except (SyntaxError, ValueError):
        return []

    path = []
    for point in raw_path:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        lon = parse_float(point[0])
        lat = parse_float(point[1])
        if valid_lon_lat(lon, lat):
            path.append([round(lon, 8), round(lat, 8)])
    return path


def downsample_path(
    path: list[list[float]],
    path_step: int,
    max_path_points: int | None,
) -> list[list[float]]:
    if len(path) <= 2:
        return path

    if path_step > 1:
        sampled = path[::path_step]
        if sampled[-1] != path[-1]:
            sampled.append(path[-1])
        path = sampled

    if max_path_points is not None and len(path) > max_path_points:
        indices = np.linspace(0, len(path) - 1, max_path_points, dtype=int)
        path = [path[int(index)] for index in indices]

    return path


def downsample_path_and_states(
    path: list[list[float]],
    states: list[str],
    path_step: int,
    max_path_points: int | None,
) -> tuple[list[list[float]], list[str]]:
    if len(path) <= 2:
        return path, states

    original_path_length = len(path)
    indices = list(range(len(path)))
    if path_step > 1:
        indices = indices[::path_step]
        if indices[-1] != len(path) - 1:
            indices.append(len(path) - 1)

    if max_path_points is not None and len(indices) > max_path_points:
        sampled_positions = np.linspace(0, len(indices) - 1, max_path_points, dtype=int)
        indices = [indices[int(position)] for position in sampled_positions]

    path = [path[index] for index in indices]
    if len(states) == original_path_length:
        states = [states[index] for index in indices]
    return path, states


def downsample_parallel_series(
    path: list[list[float]],
    series: list[str],
    path_step: int,
    max_points_per_path: int | None,
) -> tuple[list[list[float]], list[str]]:
    if len(path) != len(series):
        raise ValueError("Path and series lengths must match before downsampling")
    if len(path) <= 2:
        return path, series

    indices = list(range(len(path)))
    if path_step > 1:
        indices = indices[::path_step]
        if indices[-1] != len(path) - 1:
            indices.append(len(path) - 1)

    if max_points_per_path is not None and len(indices) > max_points_per_path:
        sampled_positions = np.linspace(0, len(indices) - 1, max_points_per_path, dtype=int)
        indices = [indices[int(position)] for position in sampled_positions]

    return [path[index] for index in indices], [series[index] for index in indices]


def normalize_states(value: str) -> list[str]:
    if "\x00" in value:
        return ["Unknown"]

    try:
        raw_states = ast.literal_eval(value or "[]")
    except (SyntaxError, ValueError):
        raw_states = []

    states = []
    if isinstance(raw_states, (list, tuple)):
        for state in raw_states:
            label = (str(state) if state is not None else "Unknown").strip() or "Unknown"
            states.append(label)
    return states or ["Unknown"]


def normalize_activities(value: str, fallback_length: int = 0) -> list[str]:
    if "\x00" in value:
        return ["Unknown"] * fallback_length

    try:
        raw_activities = ast.literal_eval(value or "[]")
    except (SyntaxError, ValueError):
        raw_activities = []

    activities: list[str] = []
    if isinstance(raw_activities, (list, tuple)):
        for activity in raw_activities:
            label = (str(activity) if activity is not None else "Unknown").strip() or "Unknown"
            activities.append(label)
    if fallback_length and len(activities) < fallback_length:
        activities.extend(["Unknown"] * (fallback_length - len(activities)))
    return activities or ["Unknown"]


def normalize_simulation_ticks(value: str, fallback_length: int = 0) -> list[float]:
    if "\x00" in value:
        return []
    try:
        raw_ticks = ast.literal_eval(value or "[]")
    except (SyntaxError, ValueError):
        return []
    if not isinstance(raw_ticks, (list, tuple)):
        return []
    ticks: list[float] = []
    for raw_tick in raw_ticks:
        tick = parse_float(raw_tick)
        if tick is None:
            return []
        ticks.append(tick)
    if fallback_length and len(ticks) != fallback_length:
        return []
    return ticks


def collect_agent_path_data(
    input_path: Path,
    temp_path: Path,
    agent_column: str,
    path_column: str,
    states_column: str,
    activities_column: str | None,
    max_agents: int | None,
    path_step: int,
    max_points_per_path: int | None,
) -> tuple[int, int, int, int, list[str], dict[str, int], list[list[float]]]:
    total_rows = 0
    valid_agents = 0
    path_points = 0
    max_path_points = 0
    states: set[str] = set()
    state_index: dict[str, int] = {}
    min_lat = min_lon = float("inf")
    max_lat = max_lon = float("-inf")

    with input_path.open(newline="", encoding="utf-8") as src, temp_path.open("w", encoding="utf-8", newline="\n") as temp:
        reader = csv.DictReader(src)
        required = {agent_column, path_column, states_column}
        simulation_ticks_column = (
            "simulation_ticks" if "simulation_ticks" in (reader.fieldnames or []) else None
        )
        if activities_column is not None:
            required.add(activities_column)
        if simulation_ticks_column is not None:
            required.add(simulation_ticks_column)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{input_path} is missing required columns: {sorted(missing)}")

        progress = ProgressCounter("Parsing agent paths once...", total=max_agents)
        for row in reader:
            if max_agents is not None and valid_agents >= max_agents:
                break

            total_rows += 1
            agent_id = row.get(agent_column, "")
            if not agent_id or "\x00" in agent_id:
                progress.tick()
                continue

            path = normalize_path(row.get(path_column, ""))
            if not path:
                progress.tick()
                continue

            agent_states = normalize_states(row.get(states_column, ""))
            activities = normalize_activities(row.get(activities_column, ""), len(agent_states)) if activities_column else ["Unknown"] * len(agent_states)
            simulation_ticks = normalize_simulation_ticks(
                row.get(simulation_ticks_column, ""), len(path)
            ) if simulation_ticks_column else []
            path, agent_states = downsample_path_and_states(path, agent_states, path_step, max_points_per_path)
            if activities_column:
                original_path = normalize_path(row.get(path_column, ""))
                _, activities = downsample_parallel_series(original_path, activities, path_step, max_points_per_path)
            if simulation_ticks_column:
                original_path = normalize_path(row.get(path_column, ""))
                _, simulation_ticks = downsample_parallel_series(
                    original_path, simulation_ticks, path_step, max_points_per_path
                )
            for state in agent_states:
                states.add(state)
                state_index.setdefault(state, len(state_index))

            valid_agents += 1
            path_points += len(path)
            max_path_points = max(max_path_points, len(path))

            for lon, lat in path:
                min_lat = min(min_lat, lat)
                max_lat = max(max_lat, lat)
                min_lon = min(min_lon, lon)
                max_lon = max(max_lon, lon)

            temp.write(json.dumps(
                [agent_id, agent_states, activities, path, simulation_ticks],
                separators=(",", ":"),
            ))
            temp.write("\n")
            progress.tick()
        progress.done()

    if valid_agents == 0:
        raise ValueError("No valid agent paths found")

    ordered_states = sorted(states)
    ordered_state_index = {state: index for index, state in enumerate(ordered_states)}
    return (
        total_rows,
        valid_agents,
        path_points,
        max_path_points,
        ordered_states,
        ordered_state_index,
        [[min_lat, min_lon], [max_lat, max_lon]],
    )


def write_collected_agent_path_data(output, temp_path: Path, state_index: dict[str, int]) -> None:
    first = True
    progress = ProgressCounter("Writing agent path data...")
    with temp_path.open(encoding="utf-8") as temp:
        for line in temp:
            agent_id, agent_states, activities, path, simulation_ticks = json.loads(line)
            state_ids = [state_index[state] for state in agent_states]
            item = [agent_id, state_ids, activities, path, simulation_ticks]
            if not first:
                output.write(",\n")
            output.write(json.dumps(item, separators=(",", ":")))
            first = False
            progress.tick()
    progress.done()


def stream_agent_path_data(
    output,
    input_path: Path,
    agent_column: str,
    path_column: str,
    states_column: str,
    max_agents: int | None,
    path_step: int,
    max_points_per_path: int | None,
) -> tuple[int, int, int, int, list[str], list[list[float]]]:
    total_rows = 0
    valid_agents = 0
    path_points = 0
    max_path_points = 0
    state_index: dict[str, int] = {}
    min_lat = min_lon = float("inf")
    max_lat = max_lon = float("-inf")
    first = True

    with input_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        required = {agent_column, path_column, states_column}
        activities_column = "activities" if "activities" in (reader.fieldnames or []) else None
        simulation_ticks_column = (
            "simulation_ticks" if "simulation_ticks" in (reader.fieldnames or []) else None
        )
        if activities_column is not None:
            required.add(activities_column)
        if simulation_ticks_column is not None:
            required.add(simulation_ticks_column)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{input_path} is missing required columns: {sorted(missing)}")

        progress = ProgressCounter("Streaming agent path data...", total=max_agents)
        for row in reader:
            if max_agents is not None and valid_agents >= max_agents:
                break

            total_rows += 1
            agent_id = row.get(agent_column, "")
            if not agent_id or "\x00" in agent_id:
                progress.tick()
                continue

            path = normalize_path(row.get(path_column, ""))
            if not path:
                progress.tick()
                continue

            state_ids = []
            agent_states = normalize_states(row.get(states_column, ""))
            activities = normalize_activities(row.get(activities_column, ""), len(agent_states)) if activities_column else ["Unknown"] * len(agent_states)
            simulation_ticks = normalize_simulation_ticks(
                row.get(simulation_ticks_column, ""), len(path)
            ) if simulation_ticks_column else []
            path, agent_states = downsample_path_and_states(path, agent_states, path_step, max_points_per_path)
            if activities_column:
                original_path = normalize_path(row.get(path_column, ""))
                _, activities = downsample_parallel_series(original_path, activities, path_step, max_points_per_path)
            if simulation_ticks_column:
                original_path = normalize_path(row.get(path_column, ""))
                _, simulation_ticks = downsample_parallel_series(
                    original_path, simulation_ticks, path_step, max_points_per_path
                )
            for state in agent_states:
                state_ids.append(state_index.setdefault(state, len(state_index)))

            valid_agents += 1
            path_points += len(path)
            max_path_points = max(max_path_points, len(path))

            for lon, lat in path:
                min_lat = min(min_lat, lat)
                max_lat = max(max_lat, lat)
                min_lon = min(min_lon, lon)
                max_lon = max(max_lon, lon)

            if not first:
                output.write(",\n")
            output.write(json.dumps(
                [agent_id, state_ids, activities, path, simulation_ticks],
                separators=(",", ":"),
            ))
            first = False
            progress.tick()
        progress.done()

    if valid_agents == 0:
        raise ValueError("No valid agent paths found")

    return (
        total_rows,
        valid_agents,
        path_points,
        max_path_points,
        list(state_index.keys()),
        [[min_lat, min_lon], [max_lat, max_lon]],
    )


def scan_agent_paths(
    input_path: Path,
    agent_column: str,
    path_column: str,
    states_column: str,
    max_agents: int | None,
) -> tuple[int, int, int, int, list[str], list[list[float]]]:
    total_rows = 0
    valid_agents = 0
    path_points = 0
    max_path_points = 0
    states: set[str] = set()
    min_lat = min_lon = float("inf")
    max_lat = max_lon = float("-inf")

    row_count = count_csv_rows(input_path)

    with input_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        required = {agent_column, path_column, states_column}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{input_path} is missing required columns: {sorted(missing)}")

        print("Scanning agent paths...")
        with progress_bar(progress_total(row_count, max_agents)) as bar:
            for row in reader:
                if max_agents is not None and valid_agents >= max_agents:
                    break

                total_rows += 1
                agent_id = row.get(agent_column, "")
                if not agent_id or "\x00" in agent_id:
                    bar()
                    continue

                path = normalize_path(row.get(path_column, ""))
                if not path:
                    bar()
                    continue

                agent_states = normalize_states(row.get(states_column, ""))
                states.update(agent_states)
                valid_agents += 1
                path_points += len(path)
                max_path_points = max(max_path_points, len(path))

                for lon, lat in path:
                    min_lat = min(min_lat, lat)
                    max_lat = max(max_lat, lat)
                    min_lon = min(min_lon, lon)
                    max_lon = max(max_lon, lon)
                bar()

    if valid_agents == 0:
        raise ValueError("No valid agent paths found")

    return total_rows, valid_agents, path_points, max_path_points, sorted(states), [[min_lat, min_lon], [max_lat, max_lon]]


def write_agent_path_data(
    output,
    input_path: Path,
    agent_column: str,
    path_column: str,
    states_column: str,
    state_index: dict[str, int],
    max_agents: int | None,
) -> None:
    first = True
    valid_agents = 0
    row_count = count_csv_rows(input_path)

    with input_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        print("Writing agent path data...")
        with progress_bar(progress_total(row_count, max_agents)) as bar:
            for row in reader:
                if max_agents is not None and valid_agents >= max_agents:
                    break

                agent_id = row.get(agent_column, "")
                if not agent_id or "\x00" in agent_id:
                    bar()
                    continue

                path = normalize_path(row.get(path_column, ""))
                if not path:
                    bar()
                    continue

                agent_states = normalize_states(row.get(states_column, ""))
                state_ids = [state_index[state] for state in agent_states]
                item = [agent_id, state_ids, path]
                if not first:
                    output.write(",\n")
                output.write(json.dumps(item, separators=(",", ":")))
                first = False
                valid_agents += 1
                bar()


def scan_points(
    input_path: Path,
    tick_column: str,
    lat_column: str,
    lon_column: str,
    state_column: str,
) -> tuple[int, int, int, list[str], list[list[float]]]:
    total_rows = 0
    tick_rows = 0
    valid_points = 0
    states: set[str] = set()
    min_lat = min_lon = float("inf")
    max_lat = max_lon = float("-inf")

    row_count = count_csv_rows(input_path)

    with input_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        required = {tick_column, lat_column, lon_column, state_column}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{input_path} is missing required columns: {sorted(missing)}")

        print("Scanning points...")
        with progress_bar(row_count) as bar:
            for row in reader:
                total_rows += 1
                if not is_tick_one(row.get(tick_column)):
                    bar()
                    continue

                tick_rows += 1
                lat = parse_float(row.get(lat_column))
                lon = parse_float(row.get(lon_column))
                if not valid_lon_lat(lon, lat):
                    bar()
                    continue

                valid_points += 1
                state = (row.get(state_column) or "Unknown").strip() or "Unknown"
                states.add(state)
                min_lat = min(min_lat, lat)
                max_lat = max(max_lat, lat)
                min_lon = min(min_lon, lon)
                max_lon = max(max_lon, lon)
                bar()

    if valid_points == 0:
        raise ValueError("No valid points found where tick == 1")

    return total_rows, tick_rows, valid_points, sorted(states), [[min_lat, min_lon], [max_lat, max_lon]]


def write_point_data(
    output,
    input_path: Path,
    tick_column: str,
    lat_column: str,
    lon_column: str,
    state_column: str,
    state_index: dict[str, int],
) -> None:
    first = True
    row_count = count_csv_rows(input_path)

    with input_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)

        print("Writing point data...")
        with progress_bar(row_count) as bar:
            for row in reader:
                if not is_tick_one(row.get(tick_column)):
                    bar()
                    continue

                lat = parse_float(row.get(lat_column))
                lon = parse_float(row.get(lon_column))
                if not valid_lon_lat(lon, lat):
                    bar()
                    continue

                state = (row.get(state_column) or "Unknown").strip() or "Unknown"
                item = [round(lon, 8), round(lat, 8), state_index[state]]
                if not first:
                    output.write(",\n")
                output.write(json.dumps(item, separators=(",", ":")))
                first = False
                bar()


def load_seird_series(ticks_path: Path, tick_minutes: int) -> list[list[int]]:
    """Return per-tick [tick, minute, S, E, I, R, D] counts for the dashboard."""
    state_positions = {
        "Susceptible": 0, "Exposed": 1, "Infected": 2, "Infectious": 2,
        "Recovered": 3, "Removed": 4, "Dead": 4,
    }
    series: dict[int, list[int]] = {}
    with ticks_path.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        missing = {"tick", "disease_state"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{ticks_path} is missing required columns: {sorted(missing)}")
        for row in reader:
            try:
                tick = int(float(row["tick"]))
            except (TypeError, ValueError):
                continue
            position = state_positions.get((row.get("disease_state") or "").strip())
            if position is not None:
                series.setdefault(tick, [0, 0, 0, 0, 0])[position] += 1
    if not series:
        raise ValueError(f"No disease-state rows found in {ticks_path}")
    return [[tick, tick * tick_minutes, *series[tick]] for tick in sorted(series)]


def write_external_agent_path_data(
    output_path: Path,
    input_path: Path,
    agent_column: str,
    path_column: str,
    states_column: str,
    max_agents: int | None,
    path_step: int,
    max_points_per_path: int | None,
    seird_series: list[list[int]] | None,
    population_path: Path | None = None,
    rationales_path: Path | None = None,
) -> tuple[int, int, int, int, list[str]]:
    """Write the animation payload beside the HTML instead of embedding it."""
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        output.write('{"agents":[')
        total_rows, valid_agents, path_points, max_path_points, states, bounds = stream_agent_path_data(
            output, input_path, agent_column, path_column, states_column, max_agents,
            max(path_step, 1), max_points_per_path,
        )
        state_colors = assign_colors(states)
        demographics = {}
        if population_path is not None:
            rendered_agent_ids = set()
            rendered_count = 0
            with input_path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                for row in reader:
                    if rendered_count >= valid_agents:
                        break
                    if not normalize_path(row.get(path_column, "")):
                        continue
                    agent_id = normalize_agent_id(row.get(agent_column))
                    if agent_id is not None:
                        rendered_agent_ids.add(agent_id)
                        rendered_count += 1
            demographics = load_agent_demographics(population_path, rendered_agent_ids)
        metadata = {
            "stateLabels": states,
            "stateColors": [hex_to_rgb(state_colors[state]) for state in states],
            "legendItems": [{"state": state, "color": state_colors[state]} for state in states],
            "pointBounds": bounds,
            "seirdSeries": seird_series or [],
            "validAgents": valid_agents,
            "pathPoints": path_points,
            "maxPathPoints": max_path_points,
            "demographics": demographics,
            "dailyRationales": (
                load_daily_rationales(rationales_path)
                if rationales_path is not None else {}
            ),
        }
        output.write("]")
        for key, value in metadata.items():
            output.write(",")
            output.write(json.dumps(key))
            output.write(":")
            output.write(json.dumps(value, separators=(",", ":")))
        output.write("}\n")
    return total_rows, valid_agents, path_points, max_path_points, states


def make_html(
    input_path: Path,
    output_path: Path,
    agent_column: str,
    path_column: str,
    states_column: str,
    duration_seconds: float,
    max_agents: int | None,
    frame_rate: float,
    path_step: int,
    max_points_per_path: int | None,
    seird_series: list[list[int]] | None = None,
    population_path: Path | None = None,
    rationales_path: Path | None = None,
    embed_data: bool = False,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    copy_webgl_assets(output_path.parent)
    data_path = output_path.with_suffix(".json")
    print(f"Writing external animation data: {data_path}")
    total_rows, valid_agents, path_points, max_path_points, states = write_external_agent_path_data(
        data_path, input_path, agent_column, path_column, states_column, max_agents,
        path_step, max_points_per_path, seird_series, population_path,
        rationales_path,
    )
    embedded_data_tag = ""
    if embed_data:
        # Keep small sandbox viewers usable from file:// URLs. Escaping '<'
        # prevents model-authored text from terminating the inert script tag.
        embedded_payload = data_path.read_text(encoding="utf-8").replace("<", "\\u003c")
        embedded_data_tag = (
            '<script id="animation-data" type="application/json">'
            f"{embedded_payload}</script>"
        )
    output = output_path.open("w", encoding="utf-8", newline="\n")
    try:
        output.write(
                f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Animated Agent Path WebGL Map</title>
  <style>
    html, body, #webgl-map {{ height: 100%; margin: 0; }}
    body {{ font-family: Arial, sans-serif; }}
    #status {{ position: absolute; top: 10px; left: 10px; z-index: 10; background: rgba(255,255,255,.92); border: 1px solid #cbd5e1; border-radius: 4px; padding: 6px 8px; font: 12px Arial, sans-serif; }}
    #controls {{ position: absolute; left: 10px; bottom: 24px; z-index: 10; display: flex; align-items: center; gap: 8px; background: rgba(255,255,255,.94); border: 1px solid #cbd5e1; border-radius: 4px; padding: 8px; font: 12px Arial, sans-serif; box-shadow: 0 1px 3px rgba(15,23,42,.18); }}
    button {{ border: 1px solid #94a3b8; background: #fff; border-radius: 4px; padding: 4px 8px; cursor: pointer; }}
    button:hover {{ background: #f8fafc; }}
    input[type="range"] {{ width: 110px; }}
    #legend {{ position: absolute; right: 10px; bottom: 24px; z-index: 10; background: rgba(255,255,255,.94); border: 1px solid #cbd5e1; border-radius: 4px; padding: 8px 10px; font: 12px Arial, sans-serif; box-shadow: 0 1px 3px rgba(15,23,42,.18); }}
    #dashboard {{ position: absolute; top: 10px; right: 10px; z-index: 10; width: 300px; background: rgba(255,255,255,.94); border: 1px solid #cbd5e1; border-radius: 4px; padding: 8px 10px; font: 12px Arial, sans-serif; box-shadow: 0 1px 3px rgba(15,23,42,.18); }}
    #clock {{ font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    #seird-chart {{ display: block; width: 300px; height: 170px; margin-top: 6px; cursor: ew-resize; touch-action: none; }}
    #progress {{ display: block; margin-top: 3px; color: #475569; font-variant-numeric: tabular-nums; }}
    .legend-title {{ font-weight: 700; margin-bottom: 6px; }}
    .legend-item {{ display: flex; align-items: center; gap: 6px; margin-top: 4px; white-space: nowrap; }}
    .legend-swatch {{ width: 10px; height: 10px; border-radius: 50%; border: 1px solid rgba(15,23,42,.35); flex: 0 0 auto; }}
    #agent-card {{ position: absolute; z-index: 20; display: none; min-width: 245px; max-width: 310px; max-height: calc(100vh - 20px); overflow-y: auto; background: rgba(255,255,255,.98); border: 1px solid #94a3b8; border-radius: 6px; padding: 8px 10px 10px; font: 12px Arial, sans-serif; box-shadow: 0 3px 12px rgba(15,23,42,.25); }}
    #agent-card.visible {{ display: block; }}
    #agent-card .card-header {{ display: flex; justify-content: flex-end; align-items: center; gap: 8px; margin-bottom: 4px; }}
    #agent-card .card-close {{ appearance: none; border: 0; background: transparent; color: #475569; cursor: pointer; font-size: 18px; line-height: 1; padding: 0 2px; }}
    #agent-card .card-close:hover {{ color: #0f172a; }}
    .agent-row {{ display: flex; justify-content: space-between; gap: 18px; padding: 3px 0; }}
    .agent-label {{ color: #475569; }}
    .agent-value {{ font-weight: 600; text-align: right; }}
    #connector-layer {{ position: absolute; inset: 0; z-index: 15; width: 100%; height: 100%; pointer-events: none; }}
    #connector-path {{ fill: none; stroke: #475569; stroke-width: 2; stroke-dasharray: 4 5; stroke-linecap: round; opacity: .85; }}
    #agent-card details {{ border-top: 1px solid #e2e8f0; margin-top: 4px; padding-top: 5px; }}
    #agent-card summary {{ cursor: pointer; font-weight: 700; user-select: none; }}
    #agent-card .demographics {{ margin-top: 4px; }}
    #agent-card .agent-rationale {{ border-top: 1px solid #e2e8f0; margin-top: 6px; padding-top: 7px; line-height: 1.4; }}
    #agent-card .rationale-title {{ color: #475569; font-weight: 700; margin-bottom: 3px; }}
    #agent-card .rationale-text {{ margin: 0; white-space: normal; }}
    #agent-card .follow-agent {{ width: 100%; margin-top: 8px; font-weight: 700; }}
    #agent-card .follow-agent.active {{ color: #fff; background: #2563eb; border-color: #1d4ed8; }}
    #agent-card .follow-agent.active:hover {{ background: #1d4ed8; }}
  </style>
</head>
<body>
  <div id="webgl-map"></div>
  <div id="status">Loading WebGL map...</div>
  <div id="controls">
    <button id="play-pause" type="button">Pause</button>
    <button id="restart" type="button">Restart</button>
    <button id="previous-tick" type="button" aria-label="Previous tick" title="Previous tick">&#9664;</button>
    <button id="next-tick" type="button" aria-label="Next tick" title="Next tick">&#9654;</button>
    <label>Speed <input id="speed" type="range" min="0.25" max="4" step="0.25" value="1"></label>
    <label>Dot size <input id="dot-size" type="range" min="1" max="24" step="1" value="4"><output id="dot-size-value">4</output></label>
  </div>
  <div id="legend"><div class="legend-title">Disease state</div></div>
  <div id="dashboard">
    <div id="clock">Day 1 · 12:00 AM</div>
    <canvas id="seird-chart" width="600" height="340" aria-label="SEIRD counts over simulation time"></canvas>
    <span id="progress">0%</span>
  </div>
  <svg id="connector-layer" aria-hidden="true">
    <path id="connector-path"></path>
  </svg>
  <div id="agent-card" role="dialog" aria-label="Agent details"></div>

  {embedded_data_tag}
  <link href="maplibre-gl-4.7.1.css" rel="stylesheet">
  <script src="maplibre-gl-4.7.1.js"></script>
  <script src="deck.gl-8.9.36.min.js"></script>
  <script>
    const dataUrl = {json.dumps(data_path.name)};

    async function initialize() {{
      try {{
        const embeddedData = document.getElementById('animation-data');
        let data;
        if (embeddedData) {{
          data = JSON.parse(embeddedData.textContent);
        }} else {{
          const response = await fetch(dataUrl, {{ cache: 'no-store' }});
          if (!response.ok) throw new Error(`HTTP ${{response.status}}`);
          data = await response.json();
        }}
        const {{ agents, stateLabels, stateColors, legendItems, pointBounds, seirdSeries,
          validAgents, pathPoints, maxPathPoints, demographics, dailyRationales }} = data;
        const center = {{
          longitude: (pointBounds[0][1] + pointBounds[1][1]) / 2,
          latitude: (pointBounds[0][0] + pointBounds[1][0]) / 2
        }};
    const seirdLabels = ['Susceptible', 'Exposed', 'Infectious', 'Recovered', 'Deceased'];
    const seirdColors = ['#2563eb', '#f59e0b', '#dc2626', '#16a34a', '#111827'];
    const durationMs = {max(duration_seconds, 0.1) * 1000:.3f};
    const frameIntervalMs = {1000 / max(frame_rate, 1):.3f};
    const status = document.getElementById('status');
    const legend = document.getElementById('legend');
    const playPause = document.getElementById('play-pause');
    const restart = document.getElementById('restart');
    const previousTick = document.getElementById('previous-tick');
    const nextTick = document.getElementById('next-tick');
    const speed = document.getElementById('speed');
    const dotSize = document.getElementById('dot-size');
    const dotSizeValue = document.getElementById('dot-size-value');
    const progress = document.getElementById('progress');
    const clock = document.getElementById('clock');
    const chart = document.getElementById('seird-chart');
    const chartContext = chart.getContext('2d');
    const connectorPath = document.getElementById('connector-path');
    const agentCard = document.getElementById('agent-card');
    let isPlaying = true;
    let speedMultiplier = Number(speed.value);
    let agentDotSize = Number(dotSize.value);
    // Do not charge payload parsing and map setup against simulation runtime.
    // The clock is started only after the local agent layer is installed.
    let animationStart = null;
    let pausedElapsed = 0;
    let frameHandle = null;
    let lastFrameTime = 0;
    let isScrubbing = false;
    let followedAgentId = null;
    let dragOffsetX = 0;
    let dragOffsetY = 0;
    let isDraggingCard = false;
    let activeAgentPoint = null;
    let activeAgentId = null;
    let activeActivityValue = null;
    let activeDiseaseValue = null;
    let activeRationaleTitle = null;
    let activeRationaleText = null;
    let currentSimulationMinutes = 0;

    function getAgentId(point) {{
      return String(point[4] ?? point[3]);
    }}

    function getAgentActivity(point) {{
      return point[3] ?? 'Unknown';
    }}

    function addAgentRow(container, label, value) {{
      const row = document.createElement('div');
      row.className = 'agent-row';
      const labelElement = document.createElement('span');
      labelElement.className = 'agent-label';
      labelElement.textContent = label;
      const valueElement = document.createElement('span');
      valueElement.className = 'agent-value';
      valueElement.textContent = value;
      row.append(labelElement, valueElement);
      container.appendChild(row);
      return valueElement;
    }}

    function showAgentCard(info) {{
      if (!info.object) return;
      const point = info.object;
      activeAgentPoint = point;
      activeAgentId = getAgentId(point);
      agentCard.replaceChildren();
      const header = document.createElement('div');
      header.className = 'card-header';
      const closeButton = document.createElement('button');
      closeButton.type = 'button';
      closeButton.className = 'card-close';
      closeButton.setAttribute('aria-label', 'Close agent details');
      closeButton.textContent = 'x';
      closeButton.addEventListener('click', (event) => {{
        event.stopPropagation();
        agentCard.classList.remove('visible');
        followedAgentId = null;
        activeAgentPoint = null;
        activeAgentId = null;
        activeActivityValue = null;
        activeDiseaseValue = null;
        activeRationaleTitle = null;
        activeRationaleText = null;
        updateConnector();
      }});
      header.appendChild(closeButton);
      agentCard.appendChild(header);
      addAgentRow(agentCard, 'Agent', activeAgentId);
      activeActivityValue = addAgentRow(agentCard, 'Activity', getAgentActivity(point));
      activeDiseaseValue = addAgentRow(agentCard, 'Disease state', stateLabels[point[2]]);
      addAgentRow(agentCard, 'Home Lat', point[1].toFixed(8));
      addAgentRow(agentCard, 'Home Lon', point[0].toFixed(8));

      if (dailyRationales?.[activeAgentId]) {{
        const rationale = document.createElement('div');
        rationale.className = 'agent-rationale';
        activeRationaleTitle = document.createElement('div');
        activeRationaleTitle.className = 'rationale-title';
        activeRationaleText = document.createElement('p');
        activeRationaleText.className = 'rationale-text';
        rationale.append(activeRationaleTitle, activeRationaleText);
        agentCard.appendChild(rationale);
      }}

      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = 'Show more';
      details.appendChild(summary);
      const rows = document.createElement('div');
      rows.className = 'demographics';
      const agentId = activeAgentId;
      const numericAgentId = Number(agentId);
      const demographicKey = Number.isInteger(numericAgentId) ? String(numericAgentId) : agentId;
      const values = demographics?.[demographicKey];
      if (values) {{
        ['Vaccine', 'Depression', 'Sex', 'Race', 'Age bracket', "Bachelor's", 'Income', 'Health insured']
          .forEach((label, index) => addAgentRow(rows, label, values[index]));
      }} else {{
        addAgentRow(rows, 'Demographics', 'Unavailable');
      }}
      details.appendChild(rows);
      agentCard.appendChild(details);

      const followButton = document.createElement('button');
      followButton.type = 'button';
      followButton.className = 'follow-agent';
      const updateFollowButton = () => {{
        const isFollowing = followedAgentId === agentId;
        followButton.textContent = isFollowing ? 'Stop following' : 'Follow the agent';
        followButton.classList.toggle('active', isFollowing);
        followButton.setAttribute('aria-pressed', String(isFollowing));
      }};
      followButton.addEventListener('click', (event) => {{
        event.stopPropagation();
        followedAgentId = followedAgentId === agentId ? null : agentId;
        if (followedAgentId !== null) map.jumpTo({{ center: [point[0], point[1]] }});
        updateFollowButton();
      }});
      updateFollowButton();
      agentCard.appendChild(followButton);
      updateActiveAgentCard(point);
      agentCard.classList.add('visible');
      const left = Math.min(info.x + 12, window.innerWidth - agentCard.offsetWidth - 10);
      const top = Math.min(info.y + 12, window.innerHeight - agentCard.offsetHeight - 10);
      agentCard.style.left = `${{Math.max(10, left)}}px`;
      agentCard.style.top = `${{Math.max(10, top)}}px`;
      updateConnector();
    }}

    function updateActiveAgentCard(point) {{
      if (!point || activeAgentId === null) return;
      if (activeActivityValue) activeActivityValue.textContent = getAgentActivity(point);
      if (activeDiseaseValue) activeDiseaseValue.textContent = stateLabels[point[2]];
      if (activeRationaleTitle && activeRationaleText) {{
        const day = Math.floor(currentSimulationMinutes / 1440);
        activeRationaleTitle.textContent = `Day ${{day + 1}} rationale`;
        activeRationaleText.textContent = dailyRationales?.[activeAgentId]?.[String(day)]
          ?? 'No rationale recorded for this day.';
      }}
    }}

    function startCardDrag(event) {{
      if (!agentCard.classList.contains('visible')) return;
      isDraggingCard = true;
      const rect = agentCard.getBoundingClientRect();
      dragOffsetX = event.clientX - rect.left;
      dragOffsetY = event.clientY - rect.top;
      agentCard.style.right = 'auto';
      agentCard.style.bottom = 'auto';
      event.preventDefault();
    }}

    function dragCard(event) {{
      if (!isDraggingCard) return;
      const left = Math.max(10, Math.min(event.clientX - dragOffsetX, window.innerWidth - agentCard.offsetWidth - 10));
      const top = Math.max(10, Math.min(event.clientY - dragOffsetY, window.innerHeight - agentCard.offsetHeight - 10));
      agentCard.style.left = `${{left}}px`;
      agentCard.style.top = `${{top}}px`;
      updateConnector();
    }}

    function stopCardDrag() {{
      isDraggingCard = false;
    }}

    function updateConnector() {{
      if (!activeAgentPoint || !agentCard.classList.contains('visible')) {{
        connectorPath.setAttribute('d', '');
        return;
      }}
      const canvas = map.getCanvas();
      const mapRect = canvas.getBoundingClientRect();
      const agentScreen = map.project({{ lng: activeAgentPoint[0], lat: activeAgentPoint[1] }});
      // map.project() is relative to the map canvas; the SVG overlay uses
      // viewport coordinates, just like getBoundingClientRect().
      const agentX = agentScreen.x + mapRect.left;
      const agentY = agentScreen.y + mapRect.top;
      const cardRect = agentCard.getBoundingClientRect();
      const cardX = cardRect.left;
      const cardY = cardRect.top + cardRect.height / 2;
      const midX = (agentX + cardX) / 2 + (agentY - cardY) * 0.16;
      const midY = (agentY + cardY) / 2 + (cardX - agentX) * 0.16;
      connectorPath.setAttribute('d', `M ${{agentX.toFixed(1)}} ${{agentY.toFixed(1)}} Q ${{midX.toFixed(1)}} ${{midY.toFixed(1)}} ${{cardX.toFixed(1)}} ${{cardY.toFixed(1)}}`);
    }}

    agentCard.addEventListener('pointerdown', (event) => {{
      if (event.target.closest('button, details, summary')) return;
      startCardDrag(event);
    }});
    window.addEventListener('pointermove', dragCard);
    window.addEventListener('pointerup', stopCardDrag);
    window.addEventListener('pointercancel', stopCardDrag);
    window.addEventListener('resize', updateConnector);

    legendItems.forEach((item) => {{
      const row = document.createElement('div');
      row.className = 'legend-item';
      row.innerHTML = `<span class="legend-swatch" style="background:${{item.color}}"></span><span>${{item.state}}</span>`;
      legend.appendChild(row);
    }});

    function interpolateAgent(agent, progressValue) {{
      const path = agent[3];
      if (path.length === 1) {{
        const activity = agent[2]?.[agent[2].length - 1] ?? agent[2]?.[0] ?? 'Unknown';
        return [path[0][0], path[0][1], agent[1][agent[1].length - 1] ?? agent[1][0], activity, agent[0]];
      }}

      const simulationTicks = agent[4] ?? [];
      let segment;
      let t;
      if (simulationTicks.length === path.length && seirdSeries.length) {{
        const firstTick = seirdSeries[0][0];
        const lastTick = seirdSeries[seirdSeries.length - 1][0];
        const currentTick = firstTick + progressValue * (lastTick - firstTick);
        // Find the road edge containing the current simulation tick. Expanded
        // route vertices carry fractional tick values, so movement follows the
        // actual edge sequence without desynchronizing agents from the clock.
        let low = 1;
        let high = simulationTicks.length;
        while (low < high) {{
          const middle = Math.floor((low + high) / 2);
          if (simulationTicks[middle] <= currentTick) low = middle + 1;
          else high = middle;
        }}
        segment = Math.max(0, Math.min(low - 1, path.length - 2));
        const edgeStart = simulationTicks[segment];
        const edgeEnd = simulationTicks[segment + 1];
        t = edgeEnd > edgeStart
          ? Math.max(0, Math.min(1, (currentTick - edgeStart) / (edgeEnd - edgeStart)))
          : 0;
      }} else {{
        const scaled = progressValue * (path.length - 1);
        segment = Math.min(Math.floor(scaled), path.length - 2);
        t = scaled - segment;
      }}
      const a = path[segment];
      const b = path[segment + 1];
      const stateIds = agent[1];
      const stateIndex = stateIds.length === path.length
        ? Math.min(segment + (t > 0.5 ? 1 : 0), stateIds.length - 1)
        : Math.min(Math.floor(progressValue * stateIds.length), stateIds.length - 1);
      const activities = agent[2] ?? [];
      const activityIndex = activities.length === path.length
        ? Math.min(segment + (t > 0.5 ? 1 : 0), activities.length - 1)
        : Math.min(Math.floor(progressValue * activities.length), activities.length - 1);
      return [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        stateIds[stateIndex],
        activities[activityIndex] ?? 'Unknown',
        agent[0]
      ];
    }}

    function makeAnimatedPoints(now) {{
      let elapsed = isPlaying && animationStart !== null
        ? (now - animationStart) * speedMultiplier + pausedElapsed
        : pausedElapsed;
      if (elapsed >= durationMs && isPlaying) {{
        pausedElapsed = elapsed % durationMs;
        animationStart = now;
        elapsed = pausedElapsed;
      }}
      // A requestAnimationFrame timestamp may represent the start of the
      // browser frame and be slightly earlier than a performance.now() value
      // captured by Restart in that same frame. Never turn that into a
      // negative dashboard/path index.
      const clampedElapsed = Math.max(0, Math.min(elapsed, durationMs));
      const progressValue = clampedElapsed / durationMs;
      progress.textContent = `${{Math.round(progressValue * 100)}}%`;
      updateDashboard(progressValue);
      const animatedPoints = agents.map((agent) => interpolateAgent(agent, progressValue));
      if (activeAgentId !== null) {{
        const activePoint = animatedPoints.find((point) => getAgentId(point) === activeAgentId);
        if (activePoint) {{
          activeAgentPoint = activePoint;
          updateActiveAgentCard(activePoint);
          updateConnector();
        }}
      }}
      if (followedAgentId !== null) {{
        const followedPoint = animatedPoints.find((point) => getAgentId(point) === followedAgentId);
        if (followedPoint) {{
          activeAgentPoint = followedPoint;
          map.jumpTo({{ center: [followedPoint[0], followedPoint[1]] }});
          updateConnector();
        }}
      }}
      return animatedPoints;
    }}

    function formatSimulationTime(minutes) {{
      const day = Math.floor(minutes / 1440) + 1;
      const minuteOfDay = Math.floor(minutes % 1440);
      const hour = Math.floor(minuteOfDay / 60);
      const suffix = hour < 12 ? 'AM' : 'PM';
      return `Day ${{day}} · ${{hour % 12 || 12}}:${{String(minuteOfDay % 60).padStart(2, '0')}} ${{suffix}}`;
    }}

    function drawSeirdChart(currentIndex) {{
      const width = chart.width, height = chart.height;
      const pad = {{ left: 34, right: 8, top: 32, bottom: 76 }};
      chartContext.clearRect(0, 0, width, height);
      if (!seirdSeries.length) return;
      const maxCount = Math.max(1, ...seirdSeries.flatMap(row => row.slice(2)));
      const x = index => pad.left + index * (width - pad.left - pad.right) / Math.max(1, seirdSeries.length - 1);
      const y = count => height - pad.bottom - count * (height - pad.top - pad.bottom) / maxCount;
      chartContext.font = '20px Arial'; chartContext.fillStyle = '#334155';
      chartContext.fillText('SEIRD by simulation tick', pad.left, 20);
      chartContext.strokeStyle = '#cbd5e1'; chartContext.lineWidth = 1;
      chartContext.beginPath(); chartContext.moveTo(pad.left, pad.top); chartContext.lineTo(pad.left, height - pad.bottom); chartContext.lineTo(width - pad.right, height - pad.bottom); chartContext.stroke();
      chartContext.fillText(String(maxCount), 2, pad.top + 6); chartContext.fillText('0', 18, height - pad.bottom + 5);
      seirdLabels.forEach((label, seriesIndex) => {{
        chartContext.strokeStyle = seirdColors[seriesIndex]; chartContext.lineWidth = 3; chartContext.beginPath();
        seirdSeries.forEach((row, index) => {{
          if (index === 0) chartContext.moveTo(x(index), y(row[seriesIndex + 2]));
          else chartContext.lineTo(x(index), y(row[seriesIndex + 2]));
        }});
        chartContext.stroke();
      }});
      chartContext.strokeStyle = '#0f172a'; chartContext.lineWidth = 4; chartContext.beginPath(); chartContext.moveTo(x(currentIndex), pad.top); chartContext.lineTo(x(currentIndex), height - pad.bottom); chartContext.stroke();
      chartContext.font = '18px Arial';
      const legendLayout = [
        [34, height - 60], [190, height - 60], [330, height - 60],
        [34, height - 30], [220, height - 30],
      ];
      seirdLabels.forEach((label, index) => {{
        const [legendX, legendY] = legendLayout[index];
        chartContext.fillStyle = seirdColors[index]; chartContext.fillRect(legendX, legendY, 9, 9);
        chartContext.fillStyle = '#334155'; chartContext.fillText(label, legendX + 13, legendY + 8);
      }});
    }}

    function updateDashboard(progressValue) {{
      if (!seirdSeries.length) return;
      const index = Math.min(Math.floor(progressValue * (seirdSeries.length - 1)), seirdSeries.length - 1);
      currentSimulationMinutes = seirdSeries[index][1];
      clock.textContent = formatSimulationTime(currentSimulationMinutes);
      drawSeirdChart(index);
    }}

    function seekToProgress(progressValue) {{
      const clampedProgress = Math.max(0, Math.min(1, progressValue));
      pausedElapsed = clampedProgress * durationMs;
      animationStart = performance.now();
      overlay.setProps({{ layers: [makePointLayer(makeAnimatedPoints(animationStart))] }});
    }}

    function seekToTick(tickIndex) {{
      const lastTick = Math.max(0, seirdSeries.length - 1);
      const clampedTick = Math.max(0, Math.min(lastTick, tickIndex));
      isPlaying = false;
      playPause.textContent = 'Play';
      seekToProgress(lastTick ? clampedTick / lastTick : 0);
    }}

    function seekFromPointer(event) {{
      const rect = chart.getBoundingClientRect();
      const pad = {{ left: 34, right: 8 }};
      const chartX = (event.clientX - rect.left) * chart.width / rect.width;
      seekToProgress((chartX - pad.left) / (chart.width - pad.left - pad.right));
    }}

    function makePointLayer(data) {{
      return new deck.ScatterplotLayer({{
      id: 'tick-points',
      data,
      pickable: true,
      stroked: true,
      filled: true,
      radiusUnits: 'pixels',
      getRadius: agentDotSize,
      radiusMinPixels: 1,
      radiusMaxPixels: 24,
      lineWidthMinPixels: 1.5,
      opacity: 1,
      getPosition: d => [d[0], d[1]],
      getFillColor: d => stateColors[d[2]],
      getLineColor: d => stateColors[d[2]],
      updateTriggers: {{
        getFillColor: stateColors,
        getLineColor: stateColors,
        getRadius: agentDotSize
      }},
      onClick: showAgentCard
      }});
    }}

    const map = new maplibregl.Map({{
      container: 'webgl-map',
      style: {{
        version: 8,
        sources: {{
          osm: {{
            type: 'raster',
            tiles: [
              'https://a.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
              'https://b.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
              'https://c.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png'
            ],
            tileSize: 256,
            attribution: '&copy; OpenStreetMap contributors'
          }}
        }},
        layers: [
          {{
            id: 'osm',
            type: 'raster',
            source: 'osm'
          }}
        ]
      }},
      center: [center.longitude, center.latitude],
      zoom: 12,
      pitch: 0,
      bearing: 0
    }});
    map.addControl(new maplibregl.NavigationControl({{ showCompass: false }}), 'top-right');
    map.on('move', updateConnector);
    map.on('zoom', updateConnector);
    map.fitBounds(
      [
        [pointBounds[0][1], pointBounds[0][0]],
        [pointBounds[1][1], pointBounds[1][0]]
      ],
      {{ padding: 24, maxZoom: 13, duration: 0 }}
    );

    const overlay = new deck.MapboxOverlay({{
      interleaved: false,
      layers: [makePointLayer(makeAnimatedPoints(performance.now()))],
      getTooltip: () => null
    }});
    map.addControl(overlay);
    animationStart = performance.now();

    chart.addEventListener('pointerdown', (event) => {{
      isScrubbing = true;
      chart.setPointerCapture(event.pointerId);
      event.preventDefault();
      seekFromPointer(event);
    }});
    chart.addEventListener('pointermove', (event) => {{
      if (!isScrubbing) return;
      event.preventDefault();
      seekFromPointer(event);
    }});
    chart.addEventListener('pointerup', (event) => {{
      isScrubbing = false;
      if (chart.hasPointerCapture(event.pointerId)) chart.releasePointerCapture(event.pointerId);
    }});
    chart.addEventListener('pointercancel', () => {{ isScrubbing = false; }});

    function animate(now) {{
      // Clear the consumed request id first. If rendering throws, Restart can
      // still create a new loop instead of mistaking this expired id for one.
      frameHandle = null;
      try {{
        if (now - lastFrameTime >= frameIntervalMs) {{
          overlay.setProps({{ layers: [makePointLayer(makeAnimatedPoints(now))] }});
          lastFrameTime = now;
        }}
      }} catch (error) {{
        status.textContent = `Animation paused after a rendering error: ${{error.message}}`;
        console.error('WebGL animation frame failed', error);
        return;
      }}
      frameHandle = requestAnimationFrame(animate);
    }}

    function startAnimationLoop() {{
      if (frameHandle !== null) cancelAnimationFrame(frameHandle);
      lastFrameTime = 0;
      frameHandle = requestAnimationFrame(animate);
    }}

    playPause.addEventListener('click', () => {{
      const now = performance.now();
      if (isPlaying) {{
        if (animationStart !== null) pausedElapsed += (now - animationStart) * speedMultiplier;
        isPlaying = false;
        playPause.textContent = 'Play';
      }} else {{
        animationStart = now;
        isPlaying = true;
        playPause.textContent = 'Pause';
        startAnimationLoop();
      }}
    }});

    restart.addEventListener('click', () => {{
      const now = performance.now();
      pausedElapsed = 0;
      animationStart = now;
      isPlaying = true;
      playPause.textContent = 'Pause';
      // Render zero immediately, then replace any stale or failed frame loop.
      overlay.setProps({{ layers: [makePointLayer(makeAnimatedPoints(now))] }});
      startAnimationLoop();
    }});

    previousTick.addEventListener('click', () => {{
      const currentElapsed = isPlaying
        ? (performance.now() - animationStart) * speedMultiplier + pausedElapsed
        : pausedElapsed;
      const currentTick = Math.round((Math.min(currentElapsed, durationMs) / durationMs) * Math.max(0, seirdSeries.length - 1));
      seekToTick(currentTick - 1);
    }});

    nextTick.addEventListener('click', () => {{
      const currentElapsed = isPlaying
        ? (performance.now() - animationStart) * speedMultiplier + pausedElapsed
        : pausedElapsed;
      const currentTick = Math.round((Math.min(currentElapsed, durationMs) / durationMs) * Math.max(0, seirdSeries.length - 1));
      seekToTick(currentTick + 1);
    }});

    speed.addEventListener('input', () => {{
      const now = performance.now();
      if (isPlaying) {{
        if (animationStart !== null) pausedElapsed += (now - animationStart) * speedMultiplier;
        animationStart = now;
      }}
      speedMultiplier = Number(speed.value);
    }});

    dotSize.addEventListener('input', () => {{
      agentDotSize = Number(dotSize.value);
      dotSizeValue.textContent = String(agentDotSize);
      overlay.setProps({{ layers: [makePointLayer(makeAnimatedPoints(performance.now()))] }});
    }});

    // Agent rendering must not wait for remote raster tiles. MapLibre can keep
    // loading the basemap while the local deck.gl layer animates immediately.
    status.textContent = `Animating ${{validAgents.toLocaleString()}} agents across ${{pathPoints.toLocaleString()}} path points; longest path has ${{maxPathPoints.toLocaleString()}} points`;
    startAnimationLoop();
      }} catch (error) {{
        document.getElementById('status').textContent = `Could not initialize WebGL map: ${{error.message}}`;
        console.error('Unable to load WebGL animation data', error);
      }}
    }}

    initialize();
  </script>
</body>
</html>
"""
        )

        print(f"Rows in CSV scanned: {total_rows:,}")
        print(f"Valid agents written: {valid_agents:,}")
        print(f"Path points written: {path_points:,}")
        print(f"Longest path points: {max_path_points:,}")
        print(f"Disease states: {', '.join(states)}")
        print(f"Saved animated WebGL map to: {output_path.resolve()}")
        print(f"Saved external animation data to: {data_path.resolve()}")
    finally:
        output.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate agent paths by disease state with deck.gl/WebGL.")
    parser.add_argument("--input", default="outputs/routes/agent_paths.csv", type=project_path)
    parser.add_argument("--output", default="outputs/visualizations/agent_paths_webgl_map.html", type=project_path)
    parser.add_argument("--agent-column", default="agent_id")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--states-column", default="disease_states")
    parser.add_argument("--duration-seconds", default=30.0, type=float)
    parser.add_argument("--max-agents", default=None, type=int, help="Optional cap for smaller preview maps.")
    parser.add_argument("--frame-rate", default=30.0, type=float, help="Animation update cap for the generated HTML.")
    parser.add_argument("--path-step", default=1, type=int, help="Keep every Nth coordinate in each path.")
    parser.add_argument("--max-points-per-path", default=None, type=int, help="Cap each path to this many points.")
    parser.add_argument("--population", default=None, type=project_path, help="Optional population.csv for click-card demographics.")
    args = parser.parse_args()

    make_html(
        args.input,
        args.output,
        args.agent_column,
        args.path_column,
        args.states_column,
        args.duration_seconds,
        args.max_agents,
        args.frame_rate,
        args.path_step,
        args.max_points_per_path,
        population_path=args.population,
    )


if __name__ == "__main__":
    main()
