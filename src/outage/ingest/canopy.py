"""NLCD Tree Canopy Cover ingest: DTE-county tiles, a tile index and a point sampler.

Source: NLCD Tree Canopy Cover (USFS and MRLC, public domain), an annual 30 m product of percent
canopy (0-100) with 254 and 255 as no-data, served by the MRLC GeoServer.

Facts verified against the live server (2026-12-13):

* WCS **1.0.0** GetCoverage works. WCS 2.0.1 time subsetting is broken on that server, so it is
  not used. Each request asks for a ``tile_px`` x ``tile_px`` window whose bbox sits on the native
  grid (origin ``grid_origin_x/y``, pixel ``pixel_m``), so the server returns native pixels with
  no resampling.
* A WCS error comes back as HTTP 200 with an XML ServiceException body. ``download_file`` does not
  expose response headers, so the content-type cannot be inspected here; the TIFF magic check on
  the downloaded bytes catches the same case and the tile is logged as failed.
* The GeoTIFF is uncompressed, 8-bit, tiled, big-endian, with a palette we ignore: the stored
  values are the canopy percent itself.

Flow:

* :func:`tiles_for_counties` lists the native-grid tiles that intersect each DTE county's bounding
  box (``processed/county_shapes.geojson``), padded by 3 km.
* :func:`run` downloads every configured year x tile into
  ``raw/canopy/<year>/tcc_<ix>_<iy>.tif``. Valid files are skipped, invalid ones are replaced,
  and failures are logged and skipped. Then it indexes every tile file on disk into
  ``processed/canopy_tiles.parquet`` (contract ``canopy_tiles``), so earlier years are kept
  when a later run covers fewer years.
* :func:`sample_canopy` averages canopy within a ground radius of points, pixel by pixel, over
  the tiles of one year. Points near a tile edge use the neighbouring tiles too. A year that is
  not indexed uses the nearest earlier indexed year, else the nearest later one.

Projection: spherical Web Mercator (EPSG:3857, R = 6378137 m). Projected distances are stretched
by 1/cos(lat), so a ground radius r is r / cos(lat) projected metres.

:func:`read_tiff_uint8` is a minimal pure-numpy reader for uncompressed 8-bit single-band classic
TIFFs (tiled or stripped, either byte order). It is enough for these tiles and avoids a GDAL
dependency.
"""

from __future__ import annotations

import json
import logging
import re
import struct
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from outage.config import Config, parse_years
from outage.contracts import read_table, write_table
from outage.net import download_file, make_session, report_failure

log = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_378_137.0
PAD_M = 3_000.0
MAX_PERCENT = 100
TIMEOUT_S = 120.0
TIFF_MAGICS = (b"II*\x00", b"MM\x00*")
INDEX_NAME = "canopy_tiles.parquet"
SHAPES_NAME = "county_shapes.geojson"
TILE_RE = re.compile(r"tcc_(-?\d+)_(-?\d+)\.tif")
INDEX_COLUMNS = (
    "year",
    "tile_ix",
    "tile_iy",
    "x0",
    "y0",
    "x1",
    "y1",
    "path",
    "valid_share",
    "mean_canopy",
)

# TIFF tag numbers used by the reader.
_TAG_WIDTH, _TAG_LENGTH, _TAG_BPS, _TAG_COMPRESSION = 256, 257, 258, 259
_TAG_SPP, _TAG_STRIP_OFFSETS, _TAG_ROWS_PER_STRIP = 277, 273, 278
_TAG_STRIP_COUNTS, _TAG_TILE_W, _TAG_TILE_L = 279, 322, 323
_TAG_TILE_OFFSETS = 324
# Field types -> struct codes (classic TIFF); RATIONAL, ASCII and others are not needed.
_FIELD_CODE = {1: "B", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d"}


# --------------------------------------------------------------------------------------------
# TIFF reader
# --------------------------------------------------------------------------------------------


def read_tiff_uint8(path: Path) -> np.ndarray:
    """Read an uncompressed 8-bit single-band TIFF into a ``uint8`` array (rows, columns).

    Tiled or stripped, little or big endian. Edge tiles and strips are cropped to the image.
    Palette values are returned as stored (for this product, canopy percent). Raises
    ``ValueError`` for anything else: not TIFF, BigTIFF, compressed, not 8-bit, several bands,
    or a truncated tile/strip table.
    """
    data = Path(path).read_bytes()
    try:
        return _decode(data, path)
    except struct.error as exc:
        raise ValueError(f"{path}: truncated or corrupt TIFF ({exc})") from exc


def _decode(data: bytes, path: Path) -> np.ndarray:
    endian = _byte_order(data, path)
    magic = struct.unpack_from(endian + "H", data, 2)[0]
    if magic != 42:
        raise ValueError(f"{path}: not a classic TIFF (magic {magic}); BigTIFF is not supported")
    tags = _read_ifd(data, endian)
    if 256 not in tags or 257 not in tags:
        raise ValueError(f"{path}: missing ImageWidth or ImageLength")
    compression = tags.get(_TAG_COMPRESSION, (1,))[0]
    if compression != 1:
        raise ValueError(f"{path}: compression {compression} is not supported; need 1 (none)")
    if tags.get(_TAG_BPS, (1,))[0] != 8 or tags.get(_TAG_SPP, (1,))[0] != 1:
        raise ValueError(f"{path}: need 8-bit single-band data")
    width, height = tags[_TAG_WIDTH][0], tags[_TAG_LENGTH][0]
    if _TAG_TILE_W in tags:
        return _assemble_tiles(data, tags, width, height, path)
    if _TAG_STRIP_OFFSETS in tags:
        return _assemble_strips(data, tags, width, height, path)
    raise ValueError(f"{path}: neither tiled nor stripped")


def _byte_order(data: bytes, path: Path) -> str:
    head = data[:2]
    if head == b"II":
        return "<"
    if head == b"MM":
        return ">"
    raise ValueError(f"{path}: not a TIFF file (bad byte-order mark)")


def _read_ifd(data: bytes, endian: str) -> dict[int, tuple[int, ...]]:
    """Map each tag of the first image file directory to its values (empty if unsupported)."""
    ifd = struct.unpack_from(endian + "I", data, 4)[0]
    count = struct.unpack_from(endian + "H", data, ifd)[0]
    tags: dict[int, tuple[int, ...]] = {}
    for i in range(count):
        entry = ifd + 2 + 12 * i
        tag, ftype, n = struct.unpack_from(endian + "HHI", data, entry)
        tags[tag] = _field_values(data, endian, entry, ftype, n)
    return tags


def _field_values(data: bytes, endian: str, entry: int, ftype: int, n: int) -> tuple[int, ...]:
    code = _FIELD_CODE.get(ftype)
    if code is None:
        return ()
    size = struct.calcsize(code) * n
    # Values up to 4 bytes sit inline, left-justified in the field; larger ones are at an offset.
    pos = entry + 8 if size <= 4 else struct.unpack_from(endian + "I", data, entry + 8)[0]
    return struct.unpack_from(f"{endian}{n}{code}", data, pos)


def _assemble_tiles(
    data: bytes, tags: Mapping[int, tuple[int, ...]], width: int, height: int, path: Path
) -> np.ndarray:
    tile_w, tile_l = tags[_TAG_TILE_W][0], tags[_TAG_TILE_L][0]
    offsets = tags.get(_TAG_TILE_OFFSETS, ())
    across = -(-width // tile_w)
    down = -(-height // tile_l)
    if len(offsets) < across * down:
        raise ValueError(f"{path}: tile offset table is too short")
    out = np.empty((height, width), dtype=np.uint8)
    for idx in range(across * down):
        row, col = divmod(idx, across)
        tile = np.frombuffer(
            data, dtype=np.uint8, count=tile_w * tile_l, offset=offsets[idx]
        ).reshape(tile_l, tile_w)
        y0, x0 = row * tile_l, col * tile_w
        h, w = min(tile_l, height - y0), min(tile_w, width - x0)
        out[y0 : y0 + h, x0 : x0 + w] = tile[:h, :w]
    return out


def _assemble_strips(
    data: bytes, tags: Mapping[int, tuple[int, ...]], width: int, height: int, path: Path
) -> np.ndarray:
    rows_per = min(tags.get(_TAG_ROWS_PER_STRIP, (height,))[0], height)
    offsets = tags[_TAG_STRIP_OFFSETS]
    n_strips = -(-height // rows_per)
    if len(offsets) < n_strips:
        raise ValueError(f"{path}: strip offset table is too short")
    out = np.empty((height, width), dtype=np.uint8)
    for idx in range(n_strips):
        y0 = idx * rows_per
        h = min(rows_per, height - y0)
        out[y0 : y0 + h] = np.frombuffer(
            data, dtype=np.uint8, count=h * width, offset=offsets[idx]
        ).reshape(h, width)
    return out


# --------------------------------------------------------------------------------------------
# Projection and tile grid
# --------------------------------------------------------------------------------------------


def to_mercator(lat: Any, lon: Any) -> tuple[np.ndarray, np.ndarray]:
    """Spherical Web Mercator (EPSG:3857) x, y in metres. Vectorised; scalars give 0-d arrays."""
    lat_r = np.radians(np.asarray(lat, dtype=float))
    lon_r = np.radians(np.asarray(lon, dtype=float))
    x = EARTH_RADIUS_M * lon_r
    y = EARTH_RADIUS_M * np.log(np.tan(np.pi / 4.0 + lat_r / 2.0))
    return x, y


def _tile_metres(block: Mapping[str, Any]) -> float:
    return float(block["tile_px"]) * float(block["pixel_m"])


def tile_index(x: Any, y: Any, block: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Tile column and row (ix, iy) holding Web Mercator point(s) x, y on the native grid."""
    size = _tile_metres(block)
    origin_x, origin_y = float(block["grid_origin_x"]), float(block["grid_origin_y"])
    ix = np.floor((np.asarray(x, dtype=float) - origin_x) / size).astype(np.int64)
    iy = np.floor((origin_y - np.asarray(y, dtype=float)) / size).astype(np.int64)
    return ix, iy


def tile_bbox(ix: int, iy: int, block: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Web Mercator bbox (x0, y0, x1, y1) of tile (ix, iy); y0 is the south edge."""
    size = _tile_metres(block)
    x0 = float(block["grid_origin_x"]) + int(ix) * size
    y1 = float(block["grid_origin_y"]) - int(iy) * size
    return x0, y1 - size, x0 + size, y1


def tile_request_params(ix: int, iy: int, year: int, block: Mapping[str, Any]) -> dict[str, str]:
    """WCS 1.0.0 GetCoverage parameters for one tile of one year."""
    x0, y0, x1, y1 = tile_bbox(ix, iy, block)
    px = str(int(block["tile_px"]))
    return {
        "service": "WCS",
        "version": "1.0.0",
        "request": "GetCoverage",
        "coverage": str(block["coverage"]),
        "crs": "EPSG:3857",
        "bbox": f"{x0:.6f},{y0:.6f},{x1:.6f},{y1:.6f}",
        "width": px,
        "height": px,
        "time": f"{int(year)}-01-01T00:00:00.000Z",
        "format": "GeoTIFF",
    }


def _collect_lonlat(coords: Any, lons: list[float], lats: list[float]) -> None:
    """Append every (lon, lat) vertex of a GeoJSON coordinate tree (Polygon or MultiPolygon)."""
    if coords and isinstance(coords[0], (int, float)):
        lons.append(float(coords[0]))
        lats.append(float(coords[1]))
        return
    for part in coords:
        _collect_lonlat(part, lons, lats)


def _mercator_bbox(coords: Any) -> tuple[float, float, float, float]:
    lons: list[float] = []
    lats: list[float] = []
    _collect_lonlat(coords, lons, lats)
    x, y = to_mercator(np.array(lats), np.array(lons))
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def tiles_for_counties(cfg: Config) -> list[tuple[int, int]]:
    """Sorted, de-duplicated tiles intersecting each DTE county's bbox padded by 3 km."""
    block = cfg.get("condition_data.canopy")
    wanted = {str(code).zfill(5) for code in cfg.get("dte.counties")}
    shapes = json.loads((cfg.processed / SHAPES_NAME).read_text(encoding="utf-8"))
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for feature in shapes["features"]:
        fips = str(feature["properties"]["county_fips"])
        if fips in wanted:
            boxes[fips] = _mercator_bbox(feature["geometry"]["coordinates"])
    missing = sorted(wanted - boxes.keys())
    if missing:
        log.warning("no county shape for DTE counties %s; their tiles are not listed", missing)

    tiles: set[tuple[int, int]] = set()
    for x0, y0, x1, y1 in boxes.values():
        ix_min, iy_min = tile_index(x0 - PAD_M, y1 + PAD_M, block)  # north-west corner
        ix_max, iy_max = tile_index(x1 + PAD_M, y0 - PAD_M, block)  # south-east corner
        for ix in range(int(ix_min), int(ix_max) + 1):
            for iy in range(int(iy_min), int(iy_max) + 1):
                tiles.add((ix, iy))
    return sorted(tiles)


# --------------------------------------------------------------------------------------------
# Download and index
# --------------------------------------------------------------------------------------------


def _resolve_years(cfg: Config, years: Iterable[int] | str | None) -> list[int]:
    if years is None:
        years = cfg.get("condition_data.canopy.years")
    if isinstance(years, str):
        return parse_years(years)
    return sorted({int(y) for y in years})


def _tile_path(cfg: Config, year: int, ix: int, iy: int) -> Path:
    return cfg.raw / "canopy" / str(year) / f"tcc_{ix}_{iy}.tif"


def _has_tiff_magic(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(4) in TIFF_MAGICS


def _fetch_tile(
    session: requests.Session,
    url: str,
    params: Mapping[str, str],
    path: Path,
    failure_log: Path,
    retry: Mapping[str, float],
    sleep: Callable[[float], None],
) -> str:
    """Download one tile unless a valid copy exists. Returns "skipped", "downloaded" or "failed"."""
    if path.exists():
        if _has_tiff_magic(path):
            return "skipped"
        log.warning("replacing invalid canopy file %s", path)
        path.unlink()
    result = download_file(
        url,
        path,
        session=session,
        params=params,
        timeout=TIMEOUT_S,
        failure_log=failure_log,
        sleep=sleep,
        **retry,
    )
    if result.status == "failed":
        return "failed"
    if _has_tiff_magic(path):
        return "downloaded"
    with path.open("rb") as fh:
        snippet = fh.read(200).decode("utf-8", errors="replace").strip()
    path.unlink()
    full_url = requests.Request("GET", url, params=params).prepare().url or url
    report_failure(full_url, path.parent, f"response is not a TIFF: {snippet}", failure_log)
    return "failed"


def _tile_files(cfg: Config) -> list[tuple[int, int, int, Path]]:
    """Every tile file on disk as (year, ix, iy, path), sorted. Stray files are ignored."""
    found: list[tuple[int, int, int, Path]] = []
    for path in sorted((cfg.raw / "canopy").glob("*/tcc_*.tif")):
        match = TILE_RE.fullmatch(path.name)
        if match is None or not path.parent.name.isdigit():
            continue
        found.append((int(path.parent.name), int(match[1]), int(match[2]), path))
    return found


def _tile_stats(path: Path, nodata: np.ndarray, tile_px: int) -> tuple[float, float]:
    """(valid_share, mean_canopy) of one tile. Valid means 0-100 and not no-data.

    Raises ValueError when the tile is not ``tile_px`` x ``tile_px`` (sampling indexes tiles by
    global pixel, so a smaller tile would fail there instead of being skipped here).
    """
    arr = read_tiff_uint8(path)
    if arr.shape != (tile_px, tile_px):
        raise ValueError(f"tile is {arr.shape[0]}x{arr.shape[1]} px, expected {tile_px}x{tile_px}")
    valid = (arr <= MAX_PERCENT) & ~np.isin(arr, nodata)
    n_valid = int(valid.sum())
    mean = float(arr[valid].mean()) if n_valid else float("nan")
    return n_valid / arr.size, mean


def _index_frame(cfg: Config, block: Mapping[str, Any]) -> pd.DataFrame:
    nodata = np.asarray(block["nodata_values"])
    rows: list[dict[str, Any]] = []
    for year, ix, iy, path in _tile_files(cfg):
        try:
            valid_share, mean = _tile_stats(path, nodata, int(block["tile_px"]))
        except ValueError as exc:
            log.error("skipping unreadable canopy tile %s: %s", path, exc)
            continue
        x0, y0, x1, y1 = tile_bbox(ix, iy, block)
        rows.append(
            {
                "year": year,
                "tile_ix": ix,
                "tile_iy": iy,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "path": path.relative_to(cfg.raw).as_posix(),
                "valid_share": valid_share,
                "mean_canopy": mean,
            }
        )
    return pd.DataFrame(rows, columns=list(INDEX_COLUMNS))


def _summary(cfg: Config, index: pd.DataFrame, failed: int) -> dict[str, Any]:
    nbytes = sum((cfg.raw / rel).stat().st_size for rel in index["path"])
    return {
        "tiles": len(index),
        "years": sorted({int(y) for y in index["year"]}),
        "failed": failed,
        "bytes": int(nbytes),
    }


def run(
    cfg: Config,
    years: list[int] | str | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Download the canopy tiles for the configured years and index the tiles on disk.

    ``years`` takes a list or a string such as ``"2019-2021"``; default is
    ``condition_data.canopy.years``. Returns tiles (index rows), years, failed (downloads that
    failed in this call) and bytes.
    """
    block = cfg.get("condition_data.canopy")
    year_list = _resolve_years(cfg, years)
    tiles = tiles_for_counties(cfg)
    expected = [(y, ix, iy, _tile_path(cfg, y, ix, iy)) for y in year_list for ix, iy in tiles]
    index_path = cfg.processed / INDEX_NAME
    if index_path.exists() and all(path.exists() for *_, path in expected):
        log.info("canopy tiles already indexed: %s", index_path)
        return _summary(cfg, read_table(index_path, "canopy_tiles"), failed=0)

    retry = {
        "max_attempts": int(cfg.get("network.max_attempts", 6)),
        "backoff_base": float(cfg.get("network.backoff_base_s", 2.0)),
    }
    failure_log = cfg.logs_dir / "failed_downloads.tsv"
    url = str(block["wcs_url"])
    sleep_s = float(block["sleep_s"])
    failed = 0
    with make_session() as session:
        for year, ix, iy, path in expected:
            params = tile_request_params(ix, iy, year, block)
            status = _fetch_tile(session, url, params, path, failure_log, retry, sleep)
            if status == "skipped":
                continue
            if status == "failed":
                failed += 1
            sleep(sleep_s)
    log.info("canopy: %d tile downloads failed", failed)

    index = _index_frame(cfg, block)
    if index.empty:
        log.error("no canopy tiles on disk; index not written")
        return {"tiles": 0, "years": [], "failed": failed, "bytes": 0}
    write_table(index, index_path, "canopy_tiles")
    return _summary(cfg, index, failed)


# --------------------------------------------------------------------------------------------
# Point sampling
# --------------------------------------------------------------------------------------------


def pick_year(available: Iterable[int], year: int) -> int:
    """The year if indexed, else the nearest earlier indexed year, else the nearest later one."""
    years = sorted({int(y) for y in available})
    if not years:
        raise RuntimeError("no canopy tiles are indexed; run the canopy download step first")
    if int(year) in years:
        return int(year)
    earlier = [y for y in years if y < int(year)]
    return earlier[-1] if earlier else years[0]


def _load_index(cfg: Config) -> pd.DataFrame:
    path = cfg.processed / INDEX_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the canopy download step first")
    return read_table(path, "canopy_tiles")


def sample_canopy(
    cfg: Config, lat: Any, lon: Any, year: int, radius_m: float | None = None
) -> np.ndarray:
    """Mean canopy percent within ``radius_m`` ground metres of each point, for one year.

    Returns a 1-D float array (NaN where no valid pixel lies within the radius). Pixels are
    matched on the native grid, so a point near a tile edge also uses the neighbouring tiles.
    A year that is not indexed falls back to the nearest earlier indexed year, else the
    nearest later one (:func:`pick_year`). Tiles missing from disk are simply not used.
    """
    block = cfg.get("condition_data.canopy")
    radius = float(block["sample_radius_m"] if radius_m is None else radius_m)
    lat_a = np.asarray(lat, dtype=float).ravel()
    lon_a = np.asarray(lon, dtype=float).ravel()
    n = lat_a.size
    if n == 0:
        return np.empty(0)

    index = _load_index(cfg)
    use_year = pick_year(index["year"], year)
    if use_year != int(year):
        log.info("canopy %s is not indexed; using %s", year, use_year)
    paths = {
        (int(row.tile_ix), int(row.tile_iy)): cfg.raw / row.path
        for row in index[index["year"] == use_year].itertuples()
    }

    pixel = float(block["pixel_m"])
    tile_px = int(block["tile_px"])
    origin_x, origin_y = float(block["grid_origin_x"]), float(block["grid_origin_y"])
    nodata = np.asarray(block["nodata_values"])
    x, y = to_mercator(lat_a, lon_a)
    radius_proj = radius / np.cos(np.radians(lat_a))  # projected metres per point
    col_f = (x - origin_x) / pixel  # fractional global pixel column of each point
    row_f = (origin_y - y) / pixel
    half = int(np.ceil(radius_proj.max() / pixel)) + 1
    offsets = np.arange(-half, half + 1)
    d_col, d_row = np.meshgrid(offsets, offsets, indexing="xy")

    cand_c = np.floor(col_f).astype(np.int64)[:, None] + d_col.ravel()[None, :]
    cand_r = np.floor(row_f).astype(np.int64)[:, None] + d_row.ravel()[None, :]
    dist_x = (cand_c + 0.5 - col_f[:, None]) * pixel
    dist_y = (cand_r + 0.5 - row_f[:, None]) * pixel
    inside = dist_x**2 + dist_y**2 <= (radius_proj**2)[:, None]
    point_idx, _ = np.nonzero(inside)
    c = cand_c[inside]
    r = cand_r[inside]

    total = np.zeros(n)
    count = np.zeros(n)
    if point_idx.size:
        tile_col = np.floor_divide(c, tile_px)
        tile_row = np.floor_divide(r, tile_px)
        local_c = c - tile_col * tile_px
        local_r = r - tile_row * tile_px
        uniq, inverse = np.unique(
            np.stack([tile_col, tile_row], axis=1), axis=0, return_inverse=True
        )
        inverse = inverse.reshape(-1)
        for k, (ix, iy) in enumerate(uniq.tolist()):
            path = paths.get((ix, iy))
            if path is None:
                continue
            sel = inverse == k
            vals = read_tiff_uint8(path)[local_r[sel], local_c[sel]].astype(float)
            ok = (vals <= MAX_PERCENT) & ~np.isin(vals, nodata)
            idx = point_idx[sel][ok]
            total += np.bincount(idx, weights=vals[ok], minlength=n)
            count += np.bincount(idx, minlength=n)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)
