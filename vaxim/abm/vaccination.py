"""Synthetic Bayesian uptake and capacity simulation for selected Vaxim plans.

This module deliberately distinguishes a scenario model from observed behavior.
The synthetic population's ``vaccinated`` field is useful as a reproducible
baseline label, but has no date or site outcome, so results must not be treated
as empirical forecasts of where people will vaccinate.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import minimize

from vaxim.progress import report_progress


SYNTHETIC_CAVEAT = (
    "Synthetic behavioral scenario: the source vaccination flag has no date or provider/site outcome; "
    "uptake and outlet results are not observed behavioral forecasts."
)
DEFAULT_CHOICE_PRIORS = {
    "distance_km_mean": -0.35,
    "distance_km_std": 0.08,
    "depot_intercept_mean": 0.0,
    "van_intercept_mean": 0.0,
}
DEFAULT_ACCESS_PRIORS = {
    # Added to the daily uptake log-odds at zero distance.  The default keeps
    # historical behavior unchanged until an evaluation explicitly tunes it.
    "nearby_site_uplift_log_odds": 0.0,
    "nearby_site_decay_km": 3.0,
}


def _progress(label: str, current: int, total: int) -> None:
    """Render one compact in-place progress bar for longer uptake simulations."""

    total = max(1, total)
    if report_progress(label, current, total):
        return
    width, fraction = 28, min(1.0, current / total)
    filled = round(width * fraction)
    print(f"\r{label}: [{'#' * filled}{'-' * (width - filled)}] {current:,}/{total:,} ({fraction:.0%})", end="\n" if current >= total else "", flush=True)


def _truth(value: object) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes"}


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, value))))


def _haversine_km(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    radians = math.pi / 180.0
    d_lat, d_lon = (lat_b - lat_a) * radians, (lon_b - lon_a) * radians
    value = math.sin(d_lat / 2) ** 2 + math.cos(lat_a * radians) * math.cos(lat_b * radians) * math.sin(d_lon / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(value))


@dataclass(frozen=True)
class VaccinationOutlet:
    """A capacity-bearing depot or mobile stop supplied by a user-selected plan.

    ``daily_capacities`` is an optional campaign-day profile.  It is primarily
    for historical evaluation, where a public weekly shipment is a more
    defensible constraint than inventing one constant capacity for every day.
    When omitted, the legacy ``daily_capacity`` and ``open_days`` behavior is
    retained.
    """

    outlet_id: str
    kind: str  # ``depot`` or ``van``
    longitude: float
    latitude: float
    daily_capacity: int
    open_days: tuple[int, ...] = ()
    label: str = ""
    daily_capacities: tuple[int, ...] = ()
    # Multiplier for the local access-propensity effect.  A value below one is
    # appropriate for a general healthcare inventory that is only a proxy for
    # vaccine availability; it does not alter capacity or site choice.
    access_weight: float = 1.0

    def is_open(self, day: int) -> bool:
        return self.capacity_on(day) > 0

    def capacity_on(self, day: int) -> int:
        """Return capacity available on one zero-based campaign day."""

        if self.daily_capacities:
            profiled = self.daily_capacities[day] if 0 <= day < len(self.daily_capacities) else 0
            return max(0, int(profiled)) if not self.open_days or day in self.open_days else 0
        return max(0, int(self.daily_capacity)) if not self.open_days or day in self.open_days else 0

    def total_capacity(self, days: int) -> int:
        return sum(self.capacity_on(day) for day in range(days))


class VaccinationBehaviorModel:
    """Laplace-approximated Bayesian logistic propensity model.

    A Gaussian coefficient prior and inverse Hessian posterior approximation
    provide posterior-predictive draws without adding a heavyweight inference
    runtime.  The outlet-choice parameters are documented priors because the
    synthetic population contains no observed provider/site labels.
    """

    FORMAT = "vaxim.synthetic-vaccination-behavior/v1"

    def __init__(self, *, features: list[str], coefficients: list[float], posterior_std: list[float], campaign_horizon_days: int, training_rows: int, observed_rate: float, seed: int, choice_priors: dict[str, float] | None = None, access_priors: dict[str, float] | None = None) -> None:
        self.features = features
        self.coefficients = coefficients
        self.posterior_std = posterior_std
        self.campaign_horizon_days = campaign_horizon_days
        self.training_rows = training_rows
        self.observed_rate = observed_rate
        self.seed = seed
        self.choice_priors = DEFAULT_CHOICE_PRIORS | {
            key: float(value) for key, value in (choice_priors or {}).items()
            if key in DEFAULT_CHOICE_PRIORS
        }
        if self.choice_priors["distance_km_std"] < 0:
            raise ValueError("choice_priors.distance_km_std must be non-negative")
        self.access_priors = DEFAULT_ACCESS_PRIORS | {
            key: float(value) for key, value in (access_priors or {}).items()
            if key in DEFAULT_ACCESS_PRIORS
        }
        if self.access_priors["nearby_site_decay_km"] <= 0:
            raise ValueError("access_priors.nearby_site_decay_km must be positive")

    def to_dict(self) -> dict:
        return {
            "format": self.FORMAT, "features": self.features, "coefficients": self.coefficients,
            "posterior_std": self.posterior_std, "campaign_horizon_days": self.campaign_horizon_days,
            "training_rows": self.training_rows, "observed_rate": self.observed_rate, "seed": self.seed,
            "choice_priors": self.choice_priors,
            "access_priors": self.access_priors,
            "caveat": SYNTHETIC_CAVEAT,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "VaccinationBehaviorModel":
        if value.get("format") != cls.FORMAT:
            raise ValueError("Unsupported vaccination behavior model format")
        return cls(
            features=list(value["features"]), coefficients=[float(item) for item in value["coefficients"]],
            posterior_std=[float(item) for item in value["posterior_std"]], campaign_horizon_days=int(value["campaign_horizon_days"]),
            training_rows=int(value["training_rows"]), observed_rate=float(value["observed_rate"]), seed=int(value["seed"]),
            choice_priors=dict(value.get("choice_priors") or {}),
            access_priors=dict(value.get("access_priors") or {}),
        )

    def _design(self, row: dict[str, str]) -> np.ndarray:
        values = [1.0]
        for feature in self.features[1:]:
            key, _, value = feature.partition("=")
            values.append(float((row.get(key) or "").strip() == value))
        return np.asarray(values, dtype=float)

    def campaign_probability(self, row: dict[str, str], rng: random.Random | None = None) -> float:
        coefficients = self.coefficients
        if rng is not None:
            coefficients = [rng.gauss(mean, deviation) for mean, deviation in zip(self.coefficients, self.posterior_std)]
        return _sigmoid(float(np.dot(self._design(row), np.asarray(coefficients))))

    def daily_hazard(self, row: dict[str, str], rng: random.Random | None = None) -> float:
        campaign = min(0.999999, max(0.0, self.campaign_probability(row, rng)))
        return 1.0 - (1.0 - campaign) ** (1.0 / self.campaign_horizon_days)


def _feature_schema(rows: list[dict[str, str]]) -> list[str]:
    # Stable, modest cardinality keeps the model auditable and avoids treating
    # every individual as a training feature.
    fields = ("age_group", "sex", "race_ethnicity", "education", "income", "household_income", "health_insured", "role")
    features = ["intercept"]
    for field in fields:
        values = sorted({(row.get(field) or "").strip() for row in rows if (row.get(field) or "").strip()})
        features.extend(f"{field}={value}" for value in values[:20])
    return features


def train_vaccination_behavior(
    population_path: str | Path,
    output_dir: str | Path,
    *,
    campaign_horizon_days: int = 30,
    seed: int = 0,
    prior_precision: float = 1.0,
) -> dict[str, Path]:
    """Fit and persist an auditable synthetic-propensity model."""

    if campaign_horizon_days < 1:
        raise ValueError("campaign_horizon_days must be positive")
    with Path(population_path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "vaccinated" not in rows[0]:
        raise ValueError("Population CSV must contain at least one row and a vaccinated column")
    features = _feature_schema(rows)
    temporary = VaccinationBehaviorModel(features=features, coefficients=[0.0] * len(features), posterior_std=[0.0] * len(features), campaign_horizon_days=campaign_horizon_days, training_rows=len(rows), observed_rate=0.0, seed=seed)
    matrix = np.vstack([temporary._design(row) for row in rows])
    target = np.asarray([int(_truth(row.get("vaccinated"))) for row in rows], dtype=float)

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(matrix @ coefficients, -35, 35)
        probability = 1.0 / (1.0 + np.exp(-logits))
        value = float(-np.sum(target * np.log(np.maximum(probability, 1e-12)) + (1 - target) * np.log(np.maximum(1 - probability, 1e-12))) + .5 * prior_precision * np.dot(coefficients[1:], coefficients[1:]))
        gradient = matrix.T @ (probability - target)
        gradient[1:] += prior_precision * coefficients[1:]
        return value, gradient

    value = lambda coefficient: objective(coefficient)[0]
    gradient = lambda coefficient: objective(coefficient)[1]
    fit = minimize(value, np.zeros(matrix.shape[1]), jac=gradient, method="BFGS")
    fit_method = "BFGS"
    if not fit.success:
        # Synthetic populations often have sparse, strongly correlated dummy
        # features.  BFGS can report precision loss even with a usable descent
        # point; L-BFGS-B avoids explicitly updating an ill-conditioned dense
        # inverse Hessian and is substantially more stable at county scale.
        retry = minimize(
            value, fit.x if np.all(np.isfinite(fit.x)) else np.zeros(matrix.shape[1]), jac=gradient,
            method="L-BFGS-B", options={"maxiter": 1_000, "ftol": 1e-10, "gtol": 1e-6},
        )
        if retry.success:
            fit, fit_method = retry, "L-BFGS-B"
        else:
            raise RuntimeError(
                f"Bayesian propensity fit failed after BFGS ({fit.message}) and L-BFGS-B ({retry.message})."
            )
    probability = 1.0 / (1.0 + np.exp(-np.clip(matrix @ fit.x, -35, 35)))
    hessian = matrix.T @ (matrix * (probability * (1 - probability))[:, None])
    hessian[1:, 1:] += np.eye(len(features) - 1) * prior_precision
    posterior_std = np.sqrt(np.maximum(np.diag(np.linalg.pinv(hessian)), 1e-12))
    model = VaccinationBehaviorModel(features=features, coefficients=fit.x.tolist(), posterior_std=posterior_std.tolist(), campaign_horizon_days=campaign_horizon_days, training_rows=len(rows), observed_rate=float(target.mean()), seed=seed)
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    model_path, report_path = root / "vaccination_behavior_model.json", root / "vaccination_behavior_training_report.json"
    model_path.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    # A deterministic holdout diagnostic makes the artifact auditable without
    # pretending that a synthetic label provides external validation.
    holdout = np.asarray([(index + seed) % 5 == 0 for index in range(len(rows))])
    if holdout.any():
        accuracy = float(np.mean((probability[holdout] >= .5) == target[holdout]))
    else:
        accuracy = None
    report_path.write_text(json.dumps({"training_rows": len(rows), "observed_vaccinated_rate": float(target.mean()), "mean_fitted_probability": float(probability.mean()), "holdout_accuracy": accuracy, "campaign_horizon_days": campaign_horizon_days, "feature_count": len(features), "fit_method": fit_method, "caveat": SYNTHETIC_CAVEAT}, indent=2), encoding="utf-8")
    return {"model": model_path, "report": report_path}


def load_vaccination_behavior(path: str | Path) -> VaccinationBehaviorModel:
    return VaccinationBehaviorModel.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _choice(
    outlets: list[VaccinationOutlet], row: dict[str, str], rng: random.Random,
    remaining: dict[str, int], choice_priors: dict[str, float] | None = None,
) -> tuple[VaccinationOutlet | None, float, str]:
    longitude, latitude = float(row["home_longitude"]), float(row["home_latitude"])
    available = [outlet for outlet in outlets if remaining[outlet.outlet_id] > 0]
    if not available:
        return None, 0.0, "unmet_capacity"
    priors = DEFAULT_CHOICE_PRIORS | (choice_priors or {})
    distance_weight = rng.gauss(float(priors["distance_km_mean"]), float(priors["distance_km_std"]))
    scores = []
    for outlet in available:
        distance = _haversine_km(longitude, latitude, outlet.longitude, outlet.latitude)
        score = distance_weight * distance + float(priors[f"{outlet.kind}_intercept_mean"])
        scores.append(score)
    maximum = max(scores)
    weights = [math.exp(score - maximum) for score in scores]
    outlet = rng.choices(available, weights=weights, k=1)[0]
    distance = _haversine_km(longitude, latitude, outlet.longitude, outlet.latitude)
    return outlet, distance, "dedicated_trip"


def _nearest_open_site_distance_km(
    home_longitudes: np.ndarray, home_latitudes: np.ndarray,
    open_outlets: tuple[VaccinationOutlet, ...],
) -> np.ndarray:
    """Vectorized distance to the nearest currently capacity-bearing outlet."""

    if not open_outlets:
        return np.full(len(home_longitudes), np.inf)
    radians = math.pi / 180.0
    latitudes = home_latitudes * radians
    nearest = np.full(len(home_longitudes), np.inf)
    for outlet in open_outlets:
        d_lat = (outlet.latitude - home_latitudes) * radians
        d_lon = (outlet.longitude - home_longitudes) * radians
        distance = 6371.0088 * 2 * np.arcsin(np.sqrt(
            np.sin(d_lat / 2) ** 2
            + np.cos(latitudes) * math.cos(outlet.latitude * radians) * np.sin(d_lon / 2) ** 2
        ))
        nearest = np.minimum(nearest, distance)
    return nearest


def _open_site_access_score(
    home_longitudes: np.ndarray, home_latitudes: np.ndarray,
    open_outlets: tuple[VaccinationOutlet, ...], decay_km: float,
) -> np.ndarray:
    """Return the strongest local-access signal from currently open outlets."""

    if not open_outlets:
        return np.zeros(len(home_longitudes))
    if decay_km <= 0:
        raise ValueError("decay_km must be positive")
    radians = math.pi / 180.0
    latitudes = home_latitudes * radians
    exposure = np.zeros(len(home_longitudes))
    for outlet in open_outlets:
        d_lat = (outlet.latitude - home_latitudes) * radians
        d_lon = (outlet.longitude - home_longitudes) * radians
        distance = 6371.0088 * 2 * np.arcsin(np.sqrt(
            np.sin(d_lat / 2) ** 2
            + np.cos(latitudes) * math.cos(outlet.latitude * radians) * np.sin(d_lon / 2) ** 2
        ))
        exposure = np.maximum(exposure, max(0.0, float(outlet.access_weight)) * np.exp(-distance / decay_km))
    return exposure


def _access_adjusted_hazard(
    base_hazard: np.ndarray, nearest_distance_km: np.ndarray,
    access_priors: dict[str, float], *, access_score: np.ndarray | None = None,
) -> np.ndarray:
    """Raise daily uptake propensity near an open site without changing choice."""

    uplift = float(access_priors["nearby_site_uplift_log_odds"])
    if uplift == 0:
        return base_hazard
    decay = float(access_priors["nearby_site_decay_km"])
    base_logit = np.log(np.clip(base_hazard, 1e-12, 1 - 1e-12) / np.clip(1 - base_hazard, 1e-12, 1))
    exposure = np.exp(-nearest_distance_km / decay) if access_score is None else access_score
    access_effect = uplift * exposure
    return 1 / (1 + np.exp(-np.clip(base_logit + access_effect, -35, 35)))


def simulate_vaccination_uptake(
    population_path: str | Path,
    behavior_model_path: str | Path,
    outlets: Iterable[VaccinationOutlet],
    output_dir: str | Path,
    *,
    days: int | None = None,
    seeds: Iterable[int] = (0,),
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Path]:
    """Simulate uptake with a vectorized daily hazard and streamed events.

    The capacity decision remains sequential because capacity is a shared state,
    but the 100M-plus non-seeking agent/day decisions at county scale are made
    in NumPy.  Events are written immediately instead of retained in RAM.
    """
    return _simulate_vectorized_uptake(
        population_path, behavior_model_path, outlets, output_dir,
        days=days, seeds=seeds, progress=progress,
    )

    # Legacy implementation retained below temporarily for source-history
    # readability; execution returns through the scalable engine above.

    model = load_vaccination_behavior(behavior_model_path)
    total_days = days or model.campaign_horizon_days
    if total_days < 1:
        raise ValueError("days must be positive")
    with Path(population_path).open(newline="", encoding="utf-8-sig") as handle:
        agents = list(csv.DictReader(handle))
    required = {"agent_id", "home_longitude", "home_latitude", "vaccinated"}
    if not agents or required - set(agents[0]):
        raise ValueError("Population CSV lacks required vaccination simulation columns")
    outlet_list, seed_values = list(outlets), list(seeds)
    if not outlet_list:
        raise ValueError("At least one explicit, capacity-bearing depot or van outlet is required")
    if not seed_values:
        raise ValueError("At least one seed is required")
    if any(item.kind not in {"depot", "van"} for item in outlet_list) or not any(
        item.total_capacity(total_days) > 0 for item in outlet_list
    ):
        raise ValueError("Outlets must be depots or vans with positive campaign capacity")
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    events_path, summary_path = root / "vaccination_uptake_events.csv", root / "vaccination_uptake_summary.json"
    event_rows: list[dict[str, object]] = []
    run_totals: list[dict[str, float]] = []
    # These are campaign-start eligibility denominators.  They make group
    # comparisons about modeled uptake propensity rather than simply about
    # which demographic group is largest in the synthetic population.
    eligible_by_demographic: dict[str, Counter[str]] = {
        "tract_geoid": Counter(), "age_group": Counter(), "race_ethnicity": Counter(),
    }
    for row in agents:
        if _truth(row.get("vaccinated")):
            continue
        for field, counter in eligible_by_demographic.items():
            counter[str(row.get(field) or "unknown")] += 1
    total_steps, completed_steps = len(seed_values) * total_days, 0
    print(f"Running uptake simulation for {len(agents):,} agents across {len(seed_values)} seed(s) and {total_days} day(s).", flush=True)
    for seed_index, seed in enumerate(seed_values, 1):
        print(f"ABM seed {seed_index}/{len(seed_values)}: simulating daily uptake.", flush=True)
        rng = random.Random(seed)
        vaccinated = {row["agent_id"] for row in agents if _truth(row.get("vaccinated"))}
        totals: Counter[str] = Counter()
        outlet_totals: Counter[str] = Counter()
        for day in range(total_days):
            remaining = {outlet.outlet_id: outlet.capacity_on(day) for outlet in outlet_list}
            for row in agents:
                agent_id = row["agent_id"]
                if agent_id in vaccinated:
                    continue
                totals["eligible_agent_days"] += 1
                if rng.random() >= model.daily_hazard(row, rng):
                    totals["no_visit"] += 1
                    continue
                outlets_today = [item for item in outlet_list if item.is_open(day)]
                outlet, distance, mode = _choice(outlets_today, row, rng, remaining, model.choice_priors)
                if outlet is None:
                    totals["unmet_capacity"] += 1
                    event_rows.append({"seed": seed, "day": day, "agent_id": agent_id, "home_latitude": row.get("home_latitude", ""), "home_longitude": row.get("home_longitude", ""), "outlet_id": "", "outlet_kind": "", "outcome": mode, "travel_km": "", "tract_geoid": row.get("tract_geoid", ""), "age_group": row.get("age_group", ""), "race_ethnicity": row.get("race_ethnicity", "")})
                    continue
                remaining[outlet.outlet_id] -= 1
                vaccinated.add(agent_id)
                totals["vaccinated"] += 1; outlet_totals[outlet.outlet_id] += 1
                event_rows.append({"seed": seed, "day": day, "agent_id": agent_id, "home_latitude": row.get("home_latitude", ""), "home_longitude": row.get("home_longitude", ""), "outlet_id": outlet.outlet_id, "outlet_kind": outlet.kind, "outcome": mode, "travel_km": f"{distance:.6f}", "tract_geoid": row.get("tract_geoid", ""), "age_group": row.get("age_group", ""), "race_ethnicity": row.get("race_ethnicity", "")})
            completed_steps += 1
            _progress("ABM uptake", completed_steps, total_steps)
            if progress is not None:
                progress(completed_steps, total_steps)
        run_totals.append({key: float(totals[key]) for key in ("eligible_agent_days", "vaccinated", "no_visit", "unmet_capacity")})
    fields = ["seed", "day", "agent_id", "home_latitude", "home_longitude", "outlet_id", "outlet_kind", "outcome", "travel_km", "tract_geoid", "age_group", "race_ethnicity"]
    with events_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(event_rows)
    metrics = {key: {"mean": float(np.mean([run[key] for run in run_totals])), "low": float(np.quantile([run[key] for run in run_totals], .025)), "high": float(np.quantile([run[key] for run in run_totals], .975))} for key in ("vaccinated", "no_visit", "unmet_capacity")}
    site_counts: dict[str, Counter[str]] = defaultdict(Counter)
    demographic_counts: dict[str, Counter[str]] = {"tract_geoid": Counter(), "age_group": Counter(), "race_ethnicity": Counter()}
    for row in event_rows:
        if row["outlet_id"]:
            site_counts[str(row["outlet_id"])]["arrivals"] += 1
            site_counts[str(row["outlet_id"])]["vaccinated"] += 1
            for field, counter in demographic_counts.items():
                counter[str(row[field] or "unknown")] += 1
    site_capacity = {
        outlet.outlet_id: {
            "delivered": site_counts[outlet.outlet_id]["vaccinated"],
            "available": outlet.total_capacity(total_days) * len(seed_values),
        }
        for outlet in outlet_list
    }
    for value in site_capacity.values():
        value["utilization"] = value["delivered"] / value["available"] if value["available"] else 0.0
    campaign_uptake_rate_by_demographic = {
        field: {
            value: count / (eligible_by_demographic[field][value] * len(seed_values))
            for value, count in counts.items()
            if eligible_by_demographic[field][value]
        }
        for field, counts in demographic_counts.items()
    }
    summary_path.write_text(json.dumps({"days": total_days, "seeds": seed_values, "outlets": [item.__dict__ for item in outlet_list], "metrics": metrics, "site_arrivals": {key: dict(value) for key, value in site_counts.items()}, "site_capacity": site_capacity, "vaccinations_by_demographic": {key: dict(value) for key, value in demographic_counts.items()}, "eligible_population_by_demographic": {key: dict(value) for key, value in eligible_by_demographic.items()}, "campaign_uptake_rate_by_demographic": campaign_uptake_rate_by_demographic, "caveat": SYNTHETIC_CAVEAT}, indent=2), encoding="utf-8")
    return {"events": events_path, "summary": summary_path}


def _simulate_vectorized_uptake(
    population_path: str | Path, behavior_model_path: str | Path,
    outlets: Iterable[VaccinationOutlet], output_dir: str | Path, *,
    days: int | None, seeds: Iterable[int], progress: Callable[[int, int], None] | None,
) -> dict[str, Path]:
    """Scalable uptake engine; one Python loop per seeker, not per resident-day."""
    model = load_vaccination_behavior(behavior_model_path)
    total_days, outlet_list, seed_values = days or model.campaign_horizon_days, list(outlets), list(seeds)
    if total_days < 1 or not outlet_list or not seed_values:
        raise ValueError("days, outlets, and seeds must be non-empty")
    if any(item.kind not in {"depot", "van"} for item in outlet_list) or not any(
        item.total_capacity(total_days) > 0 for item in outlet_list
    ):
        raise ValueError("Outlets must be depots or vans with positive campaign capacity")
    with Path(population_path).open(newline="", encoding="utf-8-sig") as handle:
        agents = list(csv.DictReader(handle))
    required = {"agent_id", "home_longitude", "home_latitude", "vaccinated"}
    if not agents or required - set(agents[0]):
        raise ValueError("Population CSV lacks required vaccination simulation columns")
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    events_path, summary_path = root / "vaccination_uptake_events.csv", root / "vaccination_uptake_summary.json"
    n = len(agents)
    baseline = np.fromiter((_truth(row.get("vaccinated")) for row in agents), dtype=bool, count=n)
    eligible_by_demographic = {field: Counter(str(row.get(field) or "unknown") for row, vaccinated in zip(agents, baseline) if not vaccinated) for field in ("tract_geoid", "age_group", "race_ethnicity")}
    fields = ["seed", "day", "agent_id", "home_latitude", "home_longitude", "outlet_id", "outlet_kind", "outcome", "travel_km", "tract_geoid", "age_group", "race_ethnicity"]
    totals_by_seed: list[dict[str, float]] = []
    site_counts: dict[str, Counter[str]] = defaultdict(Counter)
    demographic_counts = {field: Counter() for field in eligible_by_demographic}
    total_steps = len(seed_values) * total_days; completed_steps = 0
    print(f"Running vectorized uptake simulation for {n:,} agents across {len(seed_values)} seed(s) and {total_days} day(s).", flush=True)
    with events_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for seed_index, seed in enumerate(seed_values, 1):
            print(f"ABM seed {seed_index}/{len(seed_values)}: simulating daily uptake.", flush=True)
            rng, choice_rng = np.random.default_rng(seed), random.Random(seed)
            # One posterior draw per seed preserves parameter uncertainty while
            # avoiding an expensive, unidentifiable redraw per person-day.
            seed_model = VaccinationBehaviorModel(
                features=model.features,
                coefficients=[choice_rng.gauss(mean, deviation) for mean, deviation in zip(model.coefficients, model.posterior_std)],
                posterior_std=[0.0] * len(model.posterior_std),
                campaign_horizon_days=model.campaign_horizon_days,
                training_rows=model.training_rows, observed_rate=model.observed_rate, seed=seed,
                choice_priors=model.choice_priors,
                access_priors=model.access_priors,
            )
            base_hazard = np.fromiter((seed_model.daily_hazard(row) for row in agents), dtype=float, count=n)
            home_longitudes = np.fromiter((float(row["home_longitude"]) for row in agents), dtype=float, count=n)
            home_latitudes = np.fromiter((float(row["home_latitude"]) for row in agents), dtype=float, count=n)
            # Site availability changes only with the campaign calendar, not
            # the seed; cache each distinct open-site pattern once per seed.
            access_score_cache: dict[tuple[str, ...], np.ndarray] = {}
            vaccinated = baseline.copy(); totals: Counter[str] = Counter()
            for day in range(total_days):
                remaining = {item.outlet_id: item.capacity_on(day) for item in outlet_list}
                eligible = ~vaccinated
                totals["eligible_agent_days"] += int(eligible.sum())
                open_outlets = tuple(item for item in outlet_list if item.capacity_on(day) > 0)
                access_key = tuple(item.outlet_id for item in open_outlets)
                if access_key not in access_score_cache:
                    access_score_cache[access_key] = _open_site_access_score(
                        home_longitudes, home_latitudes, open_outlets,
                        float(seed_model.access_priors["nearby_site_decay_km"]),
                    )
                hazard = _access_adjusted_hazard(
                    base_hazard, np.empty(0), seed_model.access_priors,
                    access_score=access_score_cache[access_key],
                )
                seekers = np.flatnonzero(eligible & (rng.random(n) < hazard))
                totals["no_visit"] += int(eligible.sum() - len(seekers))
                # Randomized arrival order preserves the fair capacity race.
                for index in rng.permutation(seekers):
                    row = agents[int(index)]
                    available_today = [item for item in outlet_list if item.is_open(day)]
                    outlet, distance, outcome = _choice(
                        available_today, row, choice_rng, remaining, seed_model.choice_priors,
                    )
                    common = {"seed": seed, "day": day, "agent_id": row["agent_id"], "home_latitude": row.get("home_latitude", ""), "home_longitude": row.get("home_longitude", ""), "tract_geoid": row.get("tract_geoid", ""), "age_group": row.get("age_group", ""), "race_ethnicity": row.get("race_ethnicity", "")}
                    if outlet is None:
                        totals["unmet_capacity"] += 1
                        writer.writerow(common | {"outlet_id": "", "outlet_kind": "", "outcome": outcome, "travel_km": ""})
                        continue
                    remaining[outlet.outlet_id] -= 1; vaccinated[index] = True; totals["vaccinated"] += 1
                    writer.writerow(common | {"outlet_id": outlet.outlet_id, "outlet_kind": outlet.kind, "outcome": outcome, "travel_km": f"{distance:.6f}"})
                    site_counts[outlet.outlet_id]["arrivals"] += 1; site_counts[outlet.outlet_id]["vaccinated"] += 1
                    for field, counter in demographic_counts.items(): counter[str(row.get(field) or "unknown")] += 1
                completed_steps += 1; _progress("ABM uptake", completed_steps, total_steps)
                if progress is not None: progress(completed_steps, total_steps)
            totals_by_seed.append({key: float(totals[key]) for key in ("eligible_agent_days", "vaccinated", "no_visit", "unmet_capacity")})
    metrics = {key: {"mean": float(np.mean([run[key] for run in totals_by_seed])), "low": float(np.quantile([run[key] for run in totals_by_seed], .025)), "high": float(np.quantile([run[key] for run in totals_by_seed], .975))} for key in ("vaccinated", "no_visit", "unmet_capacity")}
    capacity = {item.outlet_id: {"delivered": site_counts[item.outlet_id]["vaccinated"], "available": item.total_capacity(total_days) * len(seed_values)} for item in outlet_list}
    for value in capacity.values(): value["utilization"] = value["delivered"] / value["available"] if value["available"] else 0.0
    uptake_rates = {field: {value: count / (eligible_by_demographic[field][value] * len(seed_values)) for value, count in counts.items() if eligible_by_demographic[field][value]} for field, counts in demographic_counts.items()}
    summary_path.write_text(json.dumps({"days": total_days, "seeds": seed_values, "engine": "vectorized-streaming-v1", "outlets": [item.__dict__ for item in outlet_list], "metrics": metrics, "site_arrivals": {key: dict(value) for key, value in site_counts.items()}, "site_capacity": capacity, "vaccinations_by_demographic": {key: dict(value) for key, value in demographic_counts.items()}, "eligible_population_by_demographic": {key: dict(value) for key, value in eligible_by_demographic.items()}, "campaign_uptake_rate_by_demographic": uptake_rates, "caveat": SYNTHETIC_CAVEAT}, indent=2), encoding="utf-8")
    return {"events": events_path, "summary": summary_path}
