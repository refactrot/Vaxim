"""Command-line builder for the real-OSM-POI mobility catalogue."""
from __future__ import annotations

import argparse

from .weekly_trip_assignment import build_poi_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Vaxim's OSM activity response into mobility POIs.")
    parser.add_argument("osm_activity", help="Vaxim *_activity_locations.osm.json input")
    parser.add_argument("--output", required=True, help="Destination pois.csv")
    args = parser.parse_args()
    pois = build_poi_catalog(args.osm_activity, args.output)
    print(f"Wrote {len(pois):,} real OSM POIs to {args.output}")


if __name__ == "__main__":
    main()
