"""Weekly NHTS-donor trip assignment and real-POI pairing for Vaxim."""

from .cbsa import NATIONAL_NHTS_CBSA, resolve_cbsa

__all__ = ["build_poi_catalog", "assign_weekly_trip_chains", "resolve_cbsa", "NATIONAL_NHTS_CBSA"]


def __getattr__(name: str):
    if name in __all__:
        from .weekly_trip_assignment import assign_weekly_trip_chains, build_poi_catalog
        return {"build_poi_catalog": build_poi_catalog, "assign_weekly_trip_chains": assign_weekly_trip_chains}[name]
    raise AttributeError(name)
