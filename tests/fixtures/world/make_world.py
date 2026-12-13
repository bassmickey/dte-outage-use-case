"""Generate the tiny offline "world" served by ``tests/integration/test_pipeline_e2e.py``.

Run ``python tests/fixtures/world/make_world.py`` to regenerate every response body below. The
output is deterministic (seeded NumPy generators, fixed gzip and zip timestamps), so a rerun
leaves the files unchanged.

The world is three Michigan counties (Wayne, Oakland, Washtenaw as adjacent squares), two ASOS
stations (DTW, PTK) and three years (2021 to 2023). Each year covers the same 40 calendar days
(1 June to 10 July) of weather and outages, with five storm days and five borderline-windy days.
Outages follow the day's gust, so the day-ahead models have signal to learn.

Responses written (all small; the large ones are gzipped, the test decompresses them):

* ``eaglei/``      yearly county outage CSVs (2021, 2022 use ``customers_out``, 2023 uses ``sum``
                   and the postal state code), MCC.csv, coverage_history.csv, DQI.csv
* ``census/``      county shapefile zip (3 Michigan squares and 1 Minnesota square), CenPop
                   county and tract text files
* ``storm_events/`` NCEI directory listing and one details ``.csv.gz`` per year
* ``stations/``    IEM station GeoJSON for MI_ASOS and three neighbor networks (far away)
* ``asos/``        one hourly METAR CSV per station and year (IEM ``asos.py`` format)
* ``nbm/``         one NBS CSV per station and year (IEM ``mos.py`` format): a 13 UTC run every
                   day, valid 5 to 71 hours ahead, so the D-1 and D-2 cutoffs always find a run
* ``canopy/``      one gzipped uncompressed GeoTIFF per tree-canopy tile and year (the MRLC WCS
                   response for the tile's bbox), covering the 3 counties padded by 3 km
* ``acs/``         the ACS B25034 summary ``.dat`` with the world's 12 Michigan tracts (plus a
                   Minnesota tract and a national row the reader must skip)

``settings.yaml`` and ``synthetic.yaml`` in this folder are hand-written, not generated.
Every circuit, single and AMI value is produced later by the pipeline itself.
"""

from __future__ import annotations

import gzip
import io
import json
import struct
import tempfile
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import box

WORLD = Path(__file__).resolve().parent

YEARS = (2021, 2022, 2023)
N_DAYS = 40  # 1 June .. 10 July
MARGIN = 3  # extra truth days before and after the period
STORM_OFFSETS = (8, 16, 25, 32, 38)  # days after 1 June
BORDER_OFFSETS = (3, 12, 20, 29, 35)
EDT_HOURS = 4  # local summer time is UTC-4
KT_TO_MPH = 1.15078

# fips -> name, modelled customers, DTE share, outage scale (customers out at gust severity 1),
# polygon (lon_min, lat_min, lon_max, lat_max), ALAND (m2), population center, tract offsets
COUNTIES = {
    "26163": {
        "name": "Wayne",
        "customers": 19800,
        "scale": 1400.0,
        "box": (-83.55, 42.0, -83.05, 42.5),
        "aland": 1.58e9,
        "center": (42.28, -83.28, 1_800_000),
        "tracts": [(0.0, 0.0, 5200), (0.12, 0.10, 3900), (-0.10, 0.12, 4800), (0.15, -0.12, 2100)],
    },
    "26125": {
        "name": "Oakland",
        "customers": 10800,
        "scale": 900.0,
        "box": (-83.55, 42.5, -83.05, 43.0),
        "aland": 2.20e9,
        "center": (42.65, -83.30, 1_250_000),
        "tracts": [(0.0, 0.0, 4600), (0.13, 0.08, 2500), (-0.12, -0.10, 3900), (0.10, -0.14, 2000)],
    },
    "26161": {
        "name": "Washtenaw",
        "customers": 9900,
        "scale": 700.0,
        "box": (-84.05, 42.0, -83.55, 42.5),
        "aland": 1.82e9,
        "center": (42.25, -83.80, 370_000),
        "tracts": [(0.0, 0.0, 4300), (0.14, 0.09, 2300), (-0.11, 0.12, 3600), (0.09, -0.13, 2200)],
    },
}
STATIONS = {
    "DTW": {"name": "DETROIT METRO AIRPORT", "lat": 42.2124, "lon": -83.3534, "scale": 1.00},
    "PTK": {"name": "OAKLAND COUNTY INTL", "lat": 42.6653, "lon": -83.4188, "scale": 0.93},
}
# Tree canopy (NLCD grid, EPSG:3857). The origin is north-west of the three counties; tiles are
# 64 px x 1 km = 64 km, so the world needs only a handful of them. Must match
# tests/fixtures/world/settings.yaml condition_data.canopy.
CANOPY_YEAR = 2018  # also circuits.canopy_year in synthetic.yaml
CANOPY_PIXEL_M = 1000.0
CANOPY_TILE_PX = 64
CANOPY_ORIGIN = (-9_418_000.0, 5_420_000.0)  # upper-left corner of the native grid, metres
CANOPY_PAD_M = 3_000.0  # the canopy step pads each county box by this much
EARTH_RADIUS_M = 6_378_137.0
ACS_NAME = "acsdt5y2023-b25034.dat"  # the name of the URL in settings.yaml
# Neighbor-state networks: every station is far outside the 50 km buffer and must be dropped.
NEIGHBORS = {
    "OH_ASOS": ("CLE", "CLEVELAND HOPKINS", 41.4117, -81.8519, "OH"),
    "IN_ASOS": ("SBN", "SOUTH BEND", 41.7086, -86.3173, "IN"),
    "WI_ASOS": ("MKE", "MILWAUKEE", 42.9472, -87.8966, "WI"),
}


# ----------------------------------------------------------------------------- byte helpers


def gz_bytes(data: bytes) -> bytes:
    """Gzip ``data`` with a fixed header time so reruns are byte-identical."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as fh:
        fh.write(data)
    return buf.getvalue()


def gz(text: str) -> bytes:
    return gz_bytes(text.encode("utf-8"))


def write_text(path: Path, text: str, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    path.write_bytes((b"\xef\xbb\xbf" + data) if bom else data)


def write_gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gz(text))


# ----------------------------------------------------------------------------- weather truth


class YearWeather:
    """Hourly truth for one year: gust (kt), precip (in) and temperature (F) per station."""

    def __init__(self, year: int) -> None:
        self.year = year
        self.day0 = date(year, 6, 1)
        self.t0 = datetime(year, 6, 1) - timedelta(days=MARGIN)  # UTC, naive
        self.n_days = N_DAYS + 2 * MARGIN
        self.n_hours = self.n_days * 24
        rng = np.random.default_rng(1000 + year)
        peaks = np.clip(rng.gamma(6.0, 2.0, self.n_days), 6.0, 24.0)
        for off in STORM_OFFSETS:
            peaks[off + MARGIN] = rng.uniform(36.0, 50.0)
        for off in BORDER_OFFSETS:
            peaks[off + MARGIN] = rng.uniform(27.0, 33.0)
        self.peaks = peaks
        self.storm = np.zeros(self.n_days, dtype=bool)
        for off in STORM_OFFSETS:
            self.storm[off + MARGIN] = True

        hours = np.arange(self.n_hours)
        local = hours - EDT_HOURS
        day_idx = np.clip(local // 24, 0, self.n_days - 1)
        local_hour = local % 24
        shape = 0.5 + 0.5 * np.exp(-(((local_hour - 15.0) / 3.0) ** 2))
        rain = np.zeros(self.n_hours)
        for d in range(self.n_days):
            if self.storm[d]:
                for h in range(13, 20):
                    rain[d * 24 + h + EDT_HOURS] = rng.uniform(0.04, 0.30)
            elif rng.random() < 0.12:
                start = d * 24 + int(rng.integers(8, 20)) + EDT_HOURS
                rain[start : start + 2] = rng.uniform(0.01, 0.08, 2)
        self.rain = rain[: self.n_hours]
        self.gust: dict[str, np.ndarray] = {}
        self.precip: dict[str, np.ndarray] = {}
        self.temp: dict[str, np.ndarray] = {}
        for code, info in STATIONS.items():
            noise = rng.normal(0.0, 1.0, self.n_hours)
            self.gust[code] = np.clip(peaks[day_idx] * shape * info["scale"] + noise, 3.0, None)
            self.precip[code] = np.round(self.rain * rng.uniform(0.7, 1.3), 2)
            diurnal = 72.0 + 9.0 * np.sin(2 * np.pi * (local_hour - 9) / 24.0)
            self.temp[code] = diurnal + rng.normal(0.0, 1.5, self.n_hours)
        # Day-level forecast error, shared by every station: (run date index, valid day index).
        self.bias = {
            (r, v): float(rng.normal(0.0, 0.12 + 0.07 * max(0, v - r - 1)))
            for r in range(self.n_days)
            for v in range(r, min(r + 4, self.n_days))
        }
        self.noise_rng = rng

    def utc(self, hour_index: int) -> datetime:
        return self.t0 + timedelta(hours=int(hour_index))

    def local_day_index(self, hour_index: int) -> int:
        return int(np.clip((hour_index - EDT_HOURS) // 24, 0, self.n_days - 1))


def asos_csv(wx: YearWeather, code: str) -> str:
    """One station-year of hourly METAR rows in the IEM ``asos.py`` CSV layout."""
    info = STATIONS[code]
    header = (
        "station,valid,lon,lat,tmpf,dwpf,relh,drct,sknt,gust,peak_wind_gust,p01i,wxcodes,"
        "ice_accretion_1hr,snowdepth"
    )
    lines = [header]
    first, last = 2 * 24, (MARGIN + N_DAYS + 1) * 24  # 31 May 00Z .. 11 July 23Z
    for j in range(first, last):
        gust = float(wx.gust[code][j])
        sknt = int(round(0.45 * gust))
        gust_txt = f"{gust:.2f}" if gust >= 18.0 else ""
        precip = float(wx.precip[code][j])
        if precip <= 0.0:
            p01i, wxcodes = "0.00", ""
        elif precip < 0.02:
            p01i, wxcodes = "T", "-RA"
        else:
            p01i, wxcodes = f"{precip:.2f}", "TSRA" if precip >= 0.1 else "-RA"
        tmp = float(wx.temp[code][j])
        lines.append(
            f"{code},{wx.utc(j):%Y-%m-%d %H}:53,{info['lon']:.4f},{info['lat']:.4f},"
            f"{tmp:.2f},{tmp - 12.0:.2f},65.00,230.00,{sknt:.2f},{gust_txt},,{p01i},{wxcodes},,"
        )
    return "\n".join(lines) + "\n"


NBS_HEADER = (
    "runtime,ftime,model,tmp,dpt,wdr,wsp,p06,p12,q06,q12,t06_1,t06_2,sky,gst,t03,pzr,psn,ppl,"
    "pra,s06,i06,station"
)


def nbs_csv(wx: YearWeather, code: str, rng: np.random.Generator) -> str:
    """One station-year of NBS runs (13 UTC daily, valid 5 to 71 h ahead, 3-hourly)."""
    lines = [NBS_HEADER]
    icao = f"K{code}"
    for r in range(wx.n_days - 1):
        run = wx.utc(r * 24 + 13)
        r_idx = wx.local_day_index(r * 24 + 13)
        for lead in range(5, 72, 3):
            j = r * 24 + 13 + lead
            if j >= wx.n_hours:
                break
            valid = run + timedelta(hours=lead)
            bias = wx.bias.get((r_idx, wx.local_day_index(j)), 0.0)
            gust = max(3.0, float(wx.gust[code][j]) * (1.0 + bias) + rng.normal(0.0, 1.5))
            tmp = float(wx.temp[code][j]) + rng.normal(0.0, 2.0)
            hour_of_day = valid.hour
            six_hourly = hour_of_day in (0, 6, 12, 18)
            rain6 = float(wx.precip[code][max(0, j - 5) : j + 1].sum()) * (1.0 + bias)
            q06 = f"{max(0.0, rain6) * 100.0:.0f}" if six_hourly else ""
            p06 = f"{min(100.0, 5.0 + rain6 * 120.0):.0f}" if six_hourly else ""
            t06 = f"{min(100.0, max(0.0, (gust - 20.0) * 4.0)):.1f}" if six_hourly else ""
            thunder3 = min(100.0, max(0.0, (gust - 18.0) * 4.0))
            rain_prob = 60 if rain6 > 0.02 else 10
            lines.append(
                f"{run:%Y-%m-%d %H:%M:%S},{valid:%Y-%m-%d %H:%M:%S},NBS,{tmp:.0f},{tmp - 12:.0f},"
                f"230,{0.45 * gust:.0f},{p06},,{q06},,,{t06},{50 + int(10 * bias)},{gust:.0f},"
                f"{thunder3:.0f},0,0,0,{rain_prob},,,{icao}"
            )
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- outages


def outage_series(wx: YearWeather, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """15-minute customers-out arrays per county from 1 June 00 UTC: blips plus storm curves."""
    n_int = (N_DAYS + 4) * 96
    out = {fips: np.zeros(n_int) for fips in COUNTIES}
    thresholds = {fips: max(50.0, 0.005 * info["customers"]) for fips, info in COUNTIES.items()}
    random_event = (rng.choice(list(COUNTIES)), int(rng.integers(0, N_DAYS)))
    for fips, info in COUNTIES.items():
        series = out[fips]
        for d in range(N_DAYS):
            peak_kt = float(wx.peaks[d + MARGIN])
            lam = 2.5 + 0.35 * max(0.0, peak_kt - 12.0)
            for _ in range(int(rng.poisson(lam))):
                start = d * 96 + int(rng.integers(0, 96))
                series[start : start + int(rng.integers(1, 4))] += int(rng.integers(1, 10))
            severity = max(0.0, (peak_kt - 28.0) / 16.0)
            peak = info["scale"] * severity * float(rng.lognormal(0.0, 0.45))
            if (fips, d) == random_event:
                peak = 1.6 * thresholds[fips]
            if peak < 1.0:
                continue
            onset = d * 96 + 18 * 4 + int(rng.integers(0, 6))  # 14:00 local
            tau = float(rng.uniform(1.5, 3.5))  # decay in hours
            for k in range(0, n_int - onset):
                value = peak * (k + 1) / 6.0 if k < 6 else peak * np.exp(-(k - 5) / (tau * 4.0))
                if value < 0.5:
                    break
                series[onset + k] += round(value)
    return out


def eaglei_csv(year: int, series: dict[str, np.ndarray], value_col: str, state_name: str) -> str:
    """Yearly EAGLE-I rows: only nonzero intervals, as in the real files."""
    start = datetime(year, 6, 1)
    lines = [f"fips_code,county,state,{value_col},run_start_time"]
    # Rows that must be ignored: another state, and a Michigan row with no customer count.
    lines.append(f"39095,Lucas,Ohio,12,{start:%Y-%m-%d %H:%M:%S}")
    lines.append(f"26163,Wayne,{state_name},,{start:%Y-%m-%d} 00:45:00")
    for k in range(len(next(iter(series.values())))):
        stamp = start + timedelta(minutes=15 * k)
        for fips, info in COUNTIES.items():
            value = int(series[fips][k])
            if value > 0:
                lines.append(
                    f"{fips},{info['name']},{state_name},{value},{stamp:%Y-%m-%d %H:%M:%S}"
                )
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- storm events


def storm_events_csv(year: int, wx: YearWeather, rng: np.random.Generator) -> str:
    header = (
        "EPISODE_ID,EVENT_ID,STATE,STATE_FIPS,CZ_TYPE,CZ_FIPS,CZ_NAME,EVENT_TYPE,"
        "BEGIN_DATE_TIME,END_DATE_TIME,CZ_TIMEZONE,MAGNITUDE,MAGNITUDE_TYPE,DAMAGE_PROPERTY"
    )
    lines = [header]
    event_id = 100000 * (year - 2020)
    for off in STORM_OFFSETS:
        day = wx.day0 + timedelta(days=off)
        for fips, info in COUNTIES.items():
            event_id += 1
            begin = datetime(day.year, day.month, day.day, 14, int(rng.integers(0, 50)))
            end = begin + timedelta(minutes=20)
            mph = int(round(wx.peaks[off + MARGIN] * KT_TO_MPH))
            lines.append(
                f"{event_id},{event_id},MICHIGAN,26,C,{int(fips[2:])},{info['name'].upper()},"
                f"Thunderstorm Wind,{_noaa_time(begin)},{_noaa_time(end)},EST-5,{mph}.00,EG,"
                f"{int(rng.integers(1, 30))}.00K"
            )
    day = wx.day0 + timedelta(days=BORDER_OFFSETS[0])
    begin = datetime(day.year, day.month, day.day, 15, 0)
    lines.append(
        f"1,9001,MICHIGAN,26,Z,5,SOUTHERN LOWER,Heavy Rain,{_noaa_time(begin)},"
        f"{_noaa_time(begin + timedelta(hours=3))},EST-5,,,0.00K"
    )
    lines.append(
        f"2,9002,OHIO,39,C,95,LUCAS,Hail,{_noaa_time(begin)},{_noaa_time(begin)},EST-5,1.00,,"
    )
    return "\n".join(lines) + "\n"


def _noaa_time(stamp: datetime) -> str:
    """``09-JUN-21 16:30:00`` (NOAA writes the month in capitals)."""
    return stamp.strftime("%d-%b-%y %H:%M:%S").upper()


# ----------------------------------------------------------------------------- census


def census_files(out: Path) -> None:
    rows = [("26", fips[2:], info["name"], info["center"]) for fips, info in COUNTIES.items()]
    county_txt = "STATEFP,COUNTYFP,COUNAME,STNAME,POPULATION,LATITUDE,LONGITUDE\n"
    for state, county, name, (lat, lon, pop) in rows:
        county_txt += f"{state},{county},{name},Michigan,{pop},{lat:+.6f},{lon:+.6f}\n"
    county_txt += "27,001,Aitkin,Minnesota,15000,+46.608,-93.409\n"
    write_text(out / "CenPop2020_Mean_CO.txt", county_txt, bom=True)

    tract_txt = "STATEFP,COUNTYFP,TRACTCE,POPULATION,LATITUDE,LONGITUDE\n"
    for fips, info in COUNTIES.items():
        lat0, lon0, _ = info["center"]
        for i, (dlat, dlon, pop) in enumerate(info["tracts"]):
            tract_txt += f"26,{fips[2:]},{500100 + 100 * i:06d},{pop},{lat0 + dlat:+.6f},"
            tract_txt += f"{lon0 + dlon:+.6f}\n"
    tract_txt += "27,001,000100,1000,+46.600000,-93.400000\n"
    write_text(out / "CenPop2020_Mean_TR26.txt", tract_txt, bom=True)

    states, county_codes, names, alands, geoms = [], [], [], [], []
    for fips, info in COUNTIES.items():
        states.append("26")
        county_codes.append(fips[2:])
        names.append(info["name"])
        alands.append(info["aland"])
        geoms.append(box(*info["box"]))
    states.append("27")
    county_codes.append("001")
    names.append("Aitkin")
    alands.append(1.0e9)
    geoms.append(box(-93.6, 46.4, -93.2, 46.8))
    gdf = gpd.GeoDataFrame(
        {
            "STATEFP": states,
            "COUNTYFP": county_codes,
            "NAME": names,
            "ALAND": alands,
            "geometry": geoms,
        },
        crs="EPSG:4269",
    )
    with tempfile.TemporaryDirectory() as tmp:
        stem = "cb_2023_us_county_500k"
        gdf.to_file(Path(tmp) / f"{stem}.shp")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for part in sorted(Path(tmp).glob(f"{stem}.*")):
                info = zipfile.ZipInfo(part.name, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, part.read_bytes())
    (out / f"{stem}.zip").write_bytes(buf.getvalue())


# ----------------------------------------------------------------------------- stations


def station_geojson(network: str, sid: str, name: str, lat: float, lon: float, state: str) -> str:
    props = {
        "elevation": 190.0,
        "sname": name,
        "archive_begin": "1973-01-01",
        "archive_end": None,
        "state": state,
        "country": "US",
        "tzname": "America/Detroit",
        "sid": sid,
        "network": network,
        "online": True,
    }
    return {
        "type": "Feature",
        "id": sid,
        "properties": props,
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
    }


def write_station_files(out: Path) -> None:
    mi = [
        station_geojson("MI_ASOS", c, i["name"], i["lat"], i["lon"], "MI")
        for c, i in STATIONS.items()
    ]
    # One retired station that the archive filter must drop.
    old = station_geojson("MI_ASOS", "OLD", "OLD RETIRED FIELD", 42.3, -83.4, "MI")
    old["properties"]["archive_end"] = "2015-06-30"
    mi.append(old)
    collections = {"MI_ASOS": mi}
    for network, (sid, name, lat, lon, state) in NEIGHBORS.items():
        collections[network] = [station_geojson(network, sid, name, lat, lon, state)]
    for network, features in collections.items():
        body = ",\n".join(json.dumps(feature) for feature in features)
        write_text(
            out / f"{network}.geojson",
            '{"type": "FeatureCollection", "features": [\n' + body + "\n]}\n",
        )


# ----------------------------------------------------------------------------- condition data


def mercator(lat, lon):
    """Spherical Web Mercator (EPSG:3857) x, y in metres, as the canopy step projects them."""
    x = EARTH_RADIUS_M * np.radians(np.asarray(lon, dtype=float))
    y = EARTH_RADIUS_M * np.log(np.tan(np.pi / 4.0 + np.radians(np.asarray(lat, dtype=float)) / 2))
    return x, y


def canopy_tiles() -> list[tuple[int, int]]:
    """Every tile (ix, iy) that meets a county box padded by CANOPY_PAD_M, sorted."""
    size = CANOPY_TILE_PX * CANOPY_PIXEL_M
    ox, oy = CANOPY_ORIGIN
    tiles: set[tuple[int, int]] = set()
    for info in COUNTIES.values():
        lon0, lat0, lon1, lat1 = info["box"]
        x0, y0 = mercator(lat0, lon0)
        x1, y1 = mercator(lat1, lon1)
        ix_min = int(np.floor((float(x0) - CANOPY_PAD_M - ox) / size))
        ix_max = int(np.floor((float(x1) + CANOPY_PAD_M - ox) / size))
        iy_min = int(np.floor((oy - (float(y1) + CANOPY_PAD_M)) / size))
        iy_max = int(np.floor((oy - (float(y0) - CANOPY_PAD_M)) / size))
        tiles.update(
            (ix, iy) for ix in range(ix_min, ix_max + 1) for iy in range(iy_min, iy_max + 1)
        )
    return sorted(tiles)


def tiff_bytes(pixels: np.ndarray) -> bytes:
    """An uncompressed 8-bit, single-strip, big-endian classic TIFF (the MRLC layout)."""
    height, width = pixels.shape
    data = np.ascontiguousarray(pixels, dtype=np.uint8).tobytes()
    # (tag, field type, value); type 3 = SHORT, 4 = LONG. StripOffsets is patched below.
    tags = [
        (256, 4, width),
        (257, 4, height),
        (258, 3, 8),
        (259, 3, 1),
        (262, 3, 1),
        (273, 4, 0),
        (277, 3, 1),
        (278, 4, height),
        (279, 4, len(data)),
    ]
    ifd_pos = 8
    data_pos = ifd_pos + 2 + 12 * len(tags) + 4
    ifd = struct.pack(">H", len(tags))
    for tag, ftype, value in tags:
        if tag == 273:
            value = data_pos
        field = struct.pack(">H2x", value) if ftype == 3 else struct.pack(">I", value)
        ifd += struct.pack(">HHI", tag, ftype, 1) + field
    ifd += struct.pack(">I", 0)
    return b"MM" + struct.pack(">HI", 42, ifd_pos) + ifd + data


def canopy_pixels(ix: int, iy: int) -> np.ndarray:
    """Canopy percent on one tile's pixel centres: a smooth field plus seeded noise."""
    size = CANOPY_TILE_PX
    ox, oy = CANOPY_ORIGIN
    cols = ix * size + np.arange(size) + 0.5
    rows = iy * size + np.arange(size) + 0.5
    xx, yy = np.meshgrid(ox + cols * CANOPY_PIXEL_M, oy - rows * CANOPY_PIXEL_M)
    rng = np.random.default_rng([CANOPY_YEAR, ix + 100, iy + 100])
    pct = 38.0 + 22.0 * np.sin(xx / 18_000.0) * np.cos(yy / 15_000.0)
    pct = pct + rng.normal(0.0, 4.0, size=(size, size))
    out = np.clip(np.round(pct), 0, 100).astype(np.uint8)
    out[:3, :3] = 255  # no-data codes, as the product uses for water and edges
    return out


def write_canopy(out: Path) -> None:
    for ix, iy in canopy_tiles():
        path = out / "canopy" / str(CANOPY_YEAR) / f"tcc_{ix}_{iy}.tif.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gz_bytes(tiff_bytes(canopy_pixels(ix, iy))))


def write_acs(out: Path) -> None:
    """The B25034 summary file: header, a national row, a Minnesota tract and the world's tracts."""
    rng = np.random.default_rng(4242)
    columns = ["GEO_ID", *(f"B25034_E{i:03d}" for i in range(1, 12))]
    lines = ["|".join(columns)]

    def row(geo_id: str, bins: np.ndarray) -> str:
        total = int(bins.sum())
        return "|".join([geo_id, str(total), *(str(int(v)) for v in bins)])

    lines.append(row("0100000US", rng.integers(0, 3_000_000, size=10)))
    lines.append(row("1400000US27001000100", rng.integers(0, 200, size=10)))
    for fips, info in COUNTIES.items():
        for i in range(len(info["tracts"])):
            geoid = fips + f"{500100 + 100 * i:06d}"
            lines.append(row(f"1400000US{geoid}", rng.integers(0, 400, size=10)))
    write_text(out / ACS_NAME, "\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- driver


def main() -> None:
    write_text(
        WORLD / "eaglei" / "MCC.csv",
        "County_FIPS,Customers\n"
        + "".join(f"{f},{i['customers']}\n" for f, i in COUNTIES.items())
        + "27001,8000\nGrand Total,48500\n",
        bom=True,
    )
    write_text(
        WORLD / "eaglei" / "coverage_history.csv",
        "year,state,total_customers,min_covered,max_covered,min_pct_covered,max_pct_covered\n"
        "1/1/21,AK,340543,229424,229424,0.67,0.67\n"
        "1/1/21,MI,4821758,4600000,4700000,0.95,0.97\n"
        "1/1/22,MI,4852974,4600000,4700000,0.95,0.97\n"
        "1/1/23,MI,4900000,4650000,4750000,0.96,0.97\n",
    )
    write_text(WORLD / "eaglei" / "DQI.csv", "year,dqi\n2023,0.9\n")
    census_files(WORLD / "census")
    write_station_files(WORLD / "stations")
    write_canopy(WORLD)
    write_acs(WORLD / "acs")

    listing = ["<html><body><pre>"]
    for year in YEARS:
        listing.append(
            f'<a href="StormEvents_details-ftp_v1.0_d{year}_c20240315.csv.gz">details {year}</a>'
        )
        listing.append(
            f'<a href="StormEvents_locations-ftp_v1.0_d{year}_c20240315.csv.gz">locations</a>'
        )
    listing.append('<a href="StormEvents_details-ftp_v1.0_d2022_c20230101.csv.gz">older 2022</a>')
    listing.append("</pre></body></html>")
    write_text(WORLD / "storm_events" / "listing.html", "\n".join(listing) + "\n")

    for year in YEARS:
        wx = YearWeather(year)
        rng = np.random.default_rng(5000 + year)
        series = outage_series(wx, rng)
        value_col, state_name = ("sum", "MI") if year == 2023 else ("customers_out", "Michigan")
        write_gz(
            WORLD / "eaglei" / f"eaglei_outages_{year}.csv.gz",
            eaglei_csv(year, series, value_col, state_name),
        )
        write_gz(
            WORLD / "storm_events" / f"StormEvents_details-ftp_v1.0_d{year}_c20240315.csv.gz",
            storm_events_csv(year, wx, rng),
        )
        for code in STATIONS:
            write_gz(WORLD / "asos" / f"{code}_{year}.csv.gz", asos_csv(wx, code))
            write_gz(WORLD / "nbm" / f"K{code}_{year}.csv.gz", nbs_csv(wx, code, rng))


if __name__ == "__main__":
    main()
