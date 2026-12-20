"""Public historical vaccine-provider inputs for uptake evaluation.

These helpers deliberately model Pennsylvania's *allocated* doses as a
time-varying supply ceiling.  They do not convert allocations into observed
administrations or claim that every Philadelphia provider is present: federal
programs and City-operated sites can be reported through different channels.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode
from urllib.request import urlopen
from vaxim.network import resilient_call

from vaxim.abm.vaccination import VaccinationOutlet


PA_WEEKLY_PROVIDER_ALLOCATIONS_URL = "https://data.pa.gov/resource/qsii-pka7.json"


def _as_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()


def _number(value: object) -> int:
    try:
        return max(0, int(float(str(value or "0"))))
    except (TypeError, ValueError):
        return 0


def _coordinates(value: object) -> tuple[float, float] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict) or value.get("type") != "Point":
        return None
    coordinates = value.get("coordinates")
    if not isinstance(coordinates, list) or len(coordinates) != 2:
        return None
    try:
        return float(coordinates[0]), float(coordinates[1])
    except (TypeError, ValueError):
        return None


def _outlet_id(label: str, address: str, longitude: float, latitude: float) -> str:
    stable = f"{label}|{address}|{longitude:.6f}|{latitude:.6f}".casefold()
    digest = hashlib.sha1(stable.encode("utf-8")).hexdigest()[:12]
    return f"pa_allocation_{digest}"


def download_pa_weekly_provider_allocations(
    output_path: str | Path,
    *,
    county: str = "Philadelphia",
    start: str | date = "2021-03-03",
    end: str | date = "2021-05-25",
    url: str = PA_WEEKLY_PROVIDER_ALLOCATIONS_URL,
) -> Path:
    """Download campaign-window rows from PA's public Socrata dataset.

    The returned CSV is a compact, reproducible input with one provider-week
    row.  A network failure is allowed to surface rather than silently using a
    different historical revision.
    """

    start_date, end_date = _as_date(start), _as_date(end)
    where = (
        f"upper(county_name)='{county.upper()}' AND "
        f"last_updated between '{start_date.isoformat()}T00:00:00' and "
        f"'{end_date.isoformat()}T23:59:59'"
    )
    rows: list[dict[str, object]] = []
    offset, page_size = 0, 50_000
    while True:
        query = urlencode({"$where": where, "$limit": page_size, "$offset": offset, "$order": "last_updated, clinic_name"})
        request_url = f"{url}?{query}"
        def invoke() -> list[dict[str, object]]:
            with urlopen(request_url, timeout=60) as response:
                payload = json.load(response)
            if not isinstance(payload, list):
                raise ValueError("PA provider allocation endpoint returned a non-list payload")
            return payload
        page = resilient_call(
            service="socrata", operation="pa-provider-allocations",
            fingerprint={"url": url, "county": county, "start": start_date.isoformat(), "end": end_date.isoformat(), "offset": offset},
            providers=(("pa-data", invoke),), cache=False,
        ).value
        if not isinstance(page, list):
            raise ValueError("PA provider allocation endpoint returned a non-list payload")
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "outlet_id", "label", "address", "week_start", "weekly_allocation",
        "longitude", "latitude", "federal_allocation", "source",
    ]
    normalized: list[dict[str, object]] = []
    for row in rows:
        coordinates = _coordinates(row.get("georeferenced_latitude_longitude"))
        weekly_allocation = _number(row.get("volume_ordered"))
        if coordinates is None or weekly_allocation < 1 or not row.get("clinic_name") or not row.get("last_updated"):
            continue
        longitude, latitude = coordinates
        label = str(row["clinic_name"]).strip()
        address = ", ".join(str(row.get(key) or "").strip() for key in ("street_address", "city", "state", "zip_code") if row.get(key))
        normalized.append({
            "outlet_id": _outlet_id(label, address, longitude, latitude),
            "label": label,
            "address": address,
            "week_start": _as_date(str(row["last_updated"])).isoformat(),
            "weekly_allocation": weekly_allocation,
            "longitude": longitude,
            "latitude": latitude,
            "federal_allocation": str(row.get("federal_allocation", "")).casefold(),
            "source": "PA weekly first-dose provider allocation",
        })
    normalized.sort(key=lambda row: (str(row["week_start"]), str(row["outlet_id"])))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(normalized)
    return output


def allocation_rows_to_outlets(
    allocation_csv: str | Path,
    *,
    campaign_start: str | date,
    campaign_end: str | date,
) -> list[VaccinationOutlet]:
    """Convert provider-week allocations to exact daily supply profiles.

    Each reported weekly allocation is spread as evenly as possible over the
    seven calendar days beginning on its reported ``week_start``.  The profile
    sums to the reported allocation (subject only to campaign-window clipping),
    so the simulator cannot administer more supply than the public record.
    """

    start, end = _as_date(campaign_start), _as_date(campaign_end)
    campaign_days = (end - start).days + 1
    if campaign_days < 1:
        raise ValueError("campaign_end must not precede campaign_start")
    profiles: dict[str, list[int]] = defaultdict(lambda: [0] * campaign_days)
    metadata: dict[str, dict[str, str | float]] = {}
    with Path(allocation_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            weekly_allocation = _number(row.get("weekly_allocation"))
            if weekly_allocation < 1:
                continue
            try:
                week_start = _as_date(str(row["week_start"]))
                longitude, latitude = float(row["longitude"]), float(row["latitude"])
            except (KeyError, TypeError, ValueError):
                continue
            outlet_id = str(row["outlet_id"])
            metadata[outlet_id] = {
                "label": str(row.get("label") or outlet_id),
                "longitude": longitude,
                "latitude": latitude,
            }
            base, remainder = divmod(weekly_allocation, 7)
            for day_in_week in range(7):
                day = week_start + timedelta(days=day_in_week)
                index = (day - start).days
                if 0 <= index < campaign_days:
                    profiles[outlet_id][index] += base + int(day_in_week < remainder)

    return [
        VaccinationOutlet(
            outlet_id=outlet_id,
            kind="depot",
            longitude=float(metadata[outlet_id]["longitude"]),
            latitude=float(metadata[outlet_id]["latitude"]),
            daily_capacity=1,
            daily_capacities=tuple(profile),
            label=f"{metadata[outlet_id]['label']} (PA allocated supply)",
        )
        for outlet_id, profile in sorted(profiles.items())
        if sum(profile) > 0
    ]


DEFAULT_HEALTHCARE_ACCESS_CAPACITIES = {
    "hospital": 800,
    "health_center": 300,
    "clinic": 250,
    "pharmacy": 175,
}


def healthcare_inventory_to_outlets(
    healthcare_csv: str | Path,
    *,
    campaign_start: str | date,
    campaign_end: str | date,
    daily_capacities: dict[str, int] | None = None,
    access_weight: float = 0.2,
) -> list[VaccinationOutlet]:
    """Convert Vaxim's healthcare inventory to explicitly proxy uptake outlets.

    The inventory does not publish COVID-vaccine participation, operating dates,
    facility size, or dose throughput.  We therefore retain only providers most
    plausibly able to administer community vaccines: hospitals, pharmacies,
    clinics, and HRSA health centers. ``daily_capacities`` is a configurable
    facility-tier size proxy, not observed vaccine capacity. ``access_weight``
    weakens their local-access effect relative to confirmed campaign sites.
    Every selected provider is assumed open throughout the supplied campaign
    window.
    """

    capacities = dict(DEFAULT_HEALTHCARE_ACCESS_CAPACITIES)
    if daily_capacities:
        capacities.update({key: _number(value) for key, value in daily_capacities.items()})
    if any(value < 1 for value in capacities.values()):
        raise ValueError("Healthcare access-proxy capacities must be positive")
    if not 0 <= access_weight <= 1:
        raise ValueError("Healthcare access-proxy weight must be between zero and one")

    start, end = _as_date(campaign_start), _as_date(campaign_end)
    if end < start:
        raise ValueError("campaign_end must not precede campaign_start")
    campaign_days = (end - start).days + 1
    selected: list[VaccinationOutlet] = []
    with Path(healthcare_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            source = str(row.get("source") or "").strip().casefold()
            amenity = str(row.get("amenity") or "").strip().casefold()
            healthcare = str(row.get("healthcare") or "").strip().casefold()
            if healthcare == "hospital" or amenity == "hospital":
                tier = "hospital"
            elif source == "hrsa" or healthcare == "health_center":
                tier = "health_center"
            elif healthcare == "pharmacy" or amenity == "pharmacy":
                tier = "pharmacy"
            elif healthcare == "clinic" or amenity == "clinic":
                tier = "clinic"
            else:
                continue
            try:
                longitude, latitude = float(row["longitude"]), float(row["latitude"])
            except (KeyError, TypeError, ValueError):
                continue
            source_id = str(row.get("source_id") or row.get("name") or "").strip()
            if not source_id:
                continue
            stable = hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:12]
            label = str(row.get("name") or source_id).strip()
            selected.append(VaccinationOutlet(
                outlet_id=f"healthcare_proxy_{stable}",
                kind="depot",
                longitude=longitude,
                latitude=latitude,
                daily_capacity=capacities[tier],
                open_days=tuple(range(campaign_days)),
                label=f"{label} ({tier} access proxy; {capacities[tier]} doses/day assumed)",
                access_weight=float(access_weight),
            ))
    return selected


def merge_historical_outlets(
    documented_outlets: Iterable[VaccinationOutlet],
    allocation_outlets: Iterable[VaccinationOutlet],
) -> list[VaccinationOutlet]:
    """Combine independent City/FEMA and PA allocation sources without IDs colliding."""

    merged: dict[str, VaccinationOutlet] = {}
    for outlet in (*documented_outlets, *allocation_outlets):
        if outlet.outlet_id in merged:
            raise ValueError(f"Duplicate historical outlet id: {outlet.outlet_id}")
        merged[outlet.outlet_id] = outlet
    return list(merged.values())
