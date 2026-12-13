"""Weather stations: IEM ASOS station lists, neighbor-state buffer, county-to-station weights.

Inputs (written by ``download-census``): ``processed/counties.parquet`` and
``processed/county_shapes.geojson``. Outputs: ``processed/stations.parquet`` (contract
``stations``) and ``processed/county_stations.parquet`` (contract ``county_stations``).

Station-to-Michigan distance is measured in EPSG:5070 (equal-area metres). County matching uses
great-circle (haversine) kilometres from each county's population center.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from outage import contracts
from outage.config import Config
from outage.net import DownloadError, make_session, report_failure, request_with_retry

log = logging.getLogger(__name__)

WGS84 = "EPSG:4326"
PROJECTED_CRS = "EPSG:5070"  # NAD83 / Conus Albers, metres
EARTH_RADIUS_KM = 6371.0088
MIN_WEIGHT_KM = 1.0  # distance floor for inverse-distance weights (guards a zero distance)
ARCHIVE_CUTOFF = pd.Timestamp("2018-01-01")
RAW_COLUMNS = ["station", "name", "lat", "lon", "network", "archive_begin", "archive_end"]
COUNTY_STATION_COLUMNS = [
    "county_fips",
    "station",
    "icao",
    "distance_km",
    "weight",
    "beyond_radius",
]
CENSUS_HINT = "run `python -m outage download-census` first"


def icao_for(station: str) -> str:
    """ASOS 3-letter ID to 4-letter ICAO (``DTW`` -> ``KDTW``); other IDs are unchanged."""
    sid = station.strip().upper()
    return f"K{sid}" if len(sid) == 3 and sid.isalnum() else sid


def station_for(icao: str) -> str:
    """4-letter K-prefixed ICAO to ASOS 3-letter ID (``KDTW`` -> ``DTW``); others unchanged."""
    cid = icao.strip().upper()
    return cid[1:] if len(cid) == 4 and cid.startswith("K") else cid


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Great-circle distance in km between degree coordinates; inputs broadcast like numpy."""
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    dlam = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin((phi2 - phi1) / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _retry_kwargs(cfg: Config) -> dict[str, Any]:
    return {
        "max_attempts": int(cfg.get("network.max_attempts", 6)),
        "backoff_base": float(cfg.get("network.backoff_base_s", 2.0)),
    }


def _from_geojson(data: dict[str, Any], network: str) -> pd.DataFrame:
    """Flatten an IEM network GeoJSON FeatureCollection (``sid``, ``sname``, ``archive_*``)."""
    rows = []
    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        lon, lat = feat["geometry"]["coordinates"][:2]
        rows.append(
            {
                "station": str(props.get("sid") or feat.get("id")).strip().upper(),
                "name": props.get("sname") or "",
                "lat": float(lat),
                "lon": float(lon),
                "network": network,
                "archive_begin": props.get("archive_begin"),
                "archive_end": props.get("archive_end"),
            }
        )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _from_csv(text: str, network: str) -> pd.DataFrame:
    """Parse an IEM station table CSV (``stid``, ``lat``, ``lon`` required).

    The live service (``format=csv&nohtml=on``) names the other columns ``station_name``,
    ``begints`` and ``endts``; ``name``/``archive_begin``/``archive_end`` are also accepted.
    """
    reader = csv.DictReader(io.StringIO(text))
    header = {(name or "").strip().lower(): name for name in (reader.fieldnames or [])}
    if not {"stid", "lat", "lon"} <= header.keys():
        raise ValueError("response is not a station table (no stid/lat/lon columns)")
    rows = []
    for rec in reader:
        rows.append(
            {
                "station": rec[header["stid"]].strip().upper(),
                "name": rec.get(header.get("station_name", header.get("name", ""))) or "",
                "lat": float(rec[header["lat"]]),
                "lon": float(rec[header["lon"]]),
                "network": network,
                "archive_begin": rec.get(header.get("begints", header.get("archive_begin", ""))),
                "archive_end": rec.get(header.get("endts", header.get("archive_end", ""))),
            }
        )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _reason(exc: Exception) -> str:
    """Failure text for the log; DownloadError already carries the URL, which is logged apart."""
    return exc.reason if isinstance(exc, DownloadError) else str(exc)


def _fetch_network(
    session: requests.Session, cfg: Config, network: str, failure_log: Path
) -> pd.DataFrame | None:
    """Station table for one network: cached or fetched GeoJSON, else CSV; None if both fail."""
    raw_dir = cfg.raw / "weather" / "stations"
    raw_json = raw_dir / f"{network}.geojson"
    if raw_json.exists():
        log.info("using cached station list %s", raw_json)
        return _from_geojson(json.loads(raw_json.read_text(encoding="utf-8")), network)

    retry = _retry_kwargs(cfg)
    geo_url = cfg.get("stations.geojson_url_template").format(network=network)
    try:
        text = request_with_retry(session, geo_url, **retry).text
        data = json.loads(text)
    except (DownloadError, ValueError) as exc:
        report_failure(geo_url, raw_dir, _reason(exc), failure_log)
    else:
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_json.write_text(text, encoding="utf-8")
        return _from_geojson(data, network)

    csv_url = cfg.get("stations.csv_url_template").format(network=network)
    try:
        text = request_with_retry(session, csv_url, **retry).text
        frame = _from_csv(text, network)
    except (DownloadError, ValueError) as exc:
        report_failure(csv_url, raw_dir, _reason(exc), failure_log)
        return None
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{network}.csv").write_text(text, encoding="utf-8")
    return frame


def _michigan_geometry(shapes_path: Path) -> Any:
    """Union of the Michigan county polygons in EPSG:5070."""
    shapes = gpd.read_file(shapes_path)
    return shapes.to_crs(PROJECTED_CRS).geometry.union_all()


def _within_buffer(frame: pd.DataFrame, mi_geom: Any, buffer_km: float) -> np.ndarray:
    """Boolean mask: station lies within ``buffer_km`` of Michigan (0 km when inside)."""
    pts = gpd.GeoSeries(gpd.points_from_xy(frame["lon"], frame["lat"]), crs=WGS84)
    dist_km = pts.to_crs(PROJECTED_CRS).distance(mi_geom).to_numpy() / 1000.0
    return dist_km <= buffer_km


def _archive_ok(frame: pd.DataFrame) -> np.ndarray:
    """Keep stations whose archive is open or ended on/after 2018-01-01 (or has no end field)."""
    ended = pd.to_datetime(frame["archive_end"], errors="coerce")
    return (ended.isna() | (ended >= ARCHIVE_CUTOFF)).to_numpy()


def _station_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Shape the combined station rows to the ``stations`` contract (plus archive_begin)."""
    table = pd.DataFrame(
        {
            "station": raw["station"].astype(str),
            "icao": raw["station"].map(icao_for).astype(str),
            "name": raw["name"].fillna("").astype(str),
            "lat": raw["lat"].astype(float),
            "lon": raw["lon"].astype(float),
            "network": raw["network"].astype(str),
            "archive_begin": pd.to_datetime(raw["archive_begin"], errors="coerce"),
        }
    )
    return table.sort_values("station").reset_index(drop=True)


def run(cfg: Config, stations: list[str] | None = None) -> dict[str, int]:
    """Build the station list and county-to-station weights; return counts."""
    counties_path = cfg.processed / "counties.parquet"
    shapes_path = cfg.processed / "county_shapes.geojson"
    missing = [p for p in (counties_path, shapes_path) if not p.exists()]
    if missing:
        names = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"missing {names}; {CENSUS_HINT}")

    primary = list(cfg.get("stations.networks"))
    neighbors = list(cfg.get("stations.neighbor_networks"))
    buffer_km = float(cfg.get("stations.neighbor_buffer_km"))
    mi_geom = _michigan_geometry(shapes_path)
    failure_log = cfg.logs_dir / "failed_downloads.tsv"

    frames: list[pd.DataFrame] = []
    session = make_session()
    try:
        for network in primary + neighbors:
            frame = _fetch_network(session, cfg, network, failure_log)
            if frame is None:
                continue
            if network in neighbors:
                frame = frame[_within_buffer(frame, mi_geom, buffer_km)]
            frames.append(frame)
    finally:
        session.close()
    if not frames:
        raise RuntimeError(
            "no weather station network could be loaded; see logs/failed_downloads.tsv"
        )

    raw = pd.concat(frames, ignore_index=True)
    raw = raw[_archive_ok(raw)].drop_duplicates("station", keep="first")
    if stations:
        wanted = {station_for(s) for s in stations}
        raw = raw[raw["station"].isin(wanted)]
    station_df = _station_table(raw)
    contracts.write_table(station_df, cfg.processed / "stations.parquet", "stations")

    counties_df = contracts.read_table(counties_path, "counties")
    matches = match_counties(
        counties_df,
        station_df,
        n_nearest=int(cfg.get("stations.n_nearest")),
        radius_km=float(cfg.get("stations.radius_km")),
    )
    contracts.write_table(matches, cfg.processed / "county_stations.parquet", "county_stations")
    return {
        "stations": len(station_df),
        "counties_matched": int(matches["county_fips"].nunique()),
    }


def match_counties(
    counties_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    n_nearest: int,
    radius_km: float,
) -> pd.DataFrame:
    """Pick each county's nearest stations to its population center, weighted by 1/distance.

    Up to ``n_nearest`` stations within ``radius_km`` are kept. A county with none in range keeps
    only its single nearest station and is flagged ``beyond_radius``. Weights sum to 1 per county;
    distances below 1 km use the 1 km floor in the weight only.
    """
    if stations_df.empty:
        raise ValueError("no weather stations available to match counties against")
    st_lat = np.asarray(stations_df["lat"], dtype=float)
    st_lon = np.asarray(stations_df["lon"], dtype=float)
    cty_lat = np.asarray(counties_df["pop_lat"], dtype=float)[:, None]
    cty_lon = np.asarray(counties_df["pop_lon"], dtype=float)[:, None]
    dist = haversine_km(cty_lat, cty_lon, st_lat, st_lon)  # (counties, stations)

    fips = counties_df["county_fips"].astype(str).to_numpy()
    names = counties_df["county"].astype(str).to_numpy()
    station_ids = stations_df["station"].astype(str).to_numpy()
    icao_ids = stations_df["icao"].astype(str).to_numpy()

    records: list[dict[str, Any]] = []
    for i in range(len(fips)):
        order = np.argsort(dist[i], kind="stable")[:n_nearest]
        in_range = order[dist[i, order] <= radius_km]
        beyond = in_range.size == 0
        if beyond:
            nearest = int(order[0])
            log.warning(
                "county %s (%s): no station within %.0f km; using %s at %.1f km",
                fips[i],
                names[i],
                radius_km,
                station_ids[nearest],
                dist[i, nearest],
            )
            chosen = order[:1]
        else:
            chosen = in_range
        inverse = 1.0 / np.maximum(dist[i, chosen], MIN_WEIGHT_KM)
        weights = inverse / inverse.sum()
        for j, weight in zip(chosen, weights, strict=True):
            records.append(
                {
                    "county_fips": fips[i],
                    "station": station_ids[j],
                    "icao": icao_ids[j],
                    "distance_km": float(dist[i, j]),
                    "weight": float(weight),
                    "beyond_radius": beyond,
                }
            )
    return pd.DataFrame(records, columns=COUNTY_STATION_COLUMNS).astype(
        {
            "county_fips": str,
            "station": str,
            "icao": str,
            "distance_km": float,
            "weight": float,
            "beyond_radius": bool,
        }
    )


def reweight(county_stations_df: pd.DataFrame, available_stations: Any) -> pd.DataFrame:
    """Drop rows whose station (ASOS ID) is unavailable and renormalize weights per county.

    A county that loses every station is dropped and logged.
    """
    available = set(available_stations)
    kept = county_stations_df[county_stations_df["station"].isin(available)].copy()
    lost = sorted(set(county_stations_df["county_fips"]) - set(kept["county_fips"]))
    if lost:
        log.warning("%d counties have no available station and are dropped: %s", len(lost), lost)
    kept["weight"] = kept["weight"] / kept.groupby("county_fips")["weight"].transform("sum")
    return kept.reset_index(drop=True)
