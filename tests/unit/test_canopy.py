"""Canopy ingest, offline: TIFF reader, tile math, DTE tiles, WCS download and point sampling."""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
import responses

from outage.contracts import read_table, write_table
from outage.ingest import canopy as cp

pytestmark = pytest.mark.unit

WCS_URL = "https://www.mrlc.gov/geoserver/wcs"
R = cp.EARTH_RADIUS_M
SERVICE_EXCEPTION = (
    '<?xml version="1.0"?><ServiceExceptionReport><ServiceException>'
    "Coverage not found</ServiceException></ServiceExceptionReport>"
)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def build_tiff(
    pixels: np.ndarray,
    *,
    endian: str = "<",
    tile: tuple[int, int] | None = None,
    rows_per_strip: int | None = None,
    compression: int = 1,
    bits: int = 8,
    spp: int = 1,
    drop: tuple[int, ...] = (),
    keep_chunks: int | None = None,
) -> bytes:
    """Minimal classic TIFF writer for tests: one band, tiled or stripped, either byte order."""
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    h, w = pixels.shape
    e = endian
    entries: dict[int, tuple[int, list[int]]] = {
        256: (3, [w]),
        257: (3, [h]),
        258: (3, [bits]),
        259: (3, [compression]),
        262: (3, [1]),
        277: (3, [spp]),
    }
    if tile is not None:
        tw, tl = tile
        across, down = -(-w // tw), -(-h // tl)
        padded = np.zeros((down * tl, across * tw), dtype=np.uint8)
        padded[:h, :w] = pixels
        chunks = [
            padded[r * tl : (r + 1) * tl, c * tw : (c + 1) * tw].tobytes()
            for r in range(down)
            for c in range(across)
        ]
        entries[322] = (3, [tw])
        entries[323] = (3, [tl])
        off_tag, cnt_tag = 324, 325
    else:
        rps = rows_per_strip or h
        chunks = [pixels[r : r + rps].tobytes() for r in range(0, h, rps)]
        if rows_per_strip is not None:
            entries[278] = (3, [rps])
        off_tag, cnt_tag = 273, 279
    if keep_chunks is not None:
        chunks = chunks[:keep_chunks]

    body = bytearray()
    offsets = []
    for chunk in chunks:
        offsets.append(8 + len(body))
        body += chunk
    entries[off_tag] = (4, offsets)
    entries[cnt_tag] = (4, [len(c) for c in chunks])
    for tag in drop:
        entries.pop(tag, None)

    if (8 + len(body)) % 2:
        body += b"\0"
    ifd_pos = 8 + len(body)
    items = sorted(entries.items())
    extra_base = ifd_pos + 2 + 12 * len(items) + 4
    ifd = bytearray(struct.pack(e + "H", len(items)))
    extra = bytearray()
    for tag, (ftype, vals) in items:
        code = {3: "H", 4: "I"}[ftype]
        packed = struct.pack(f"{e}{len(vals)}{code}", *vals)
        if len(packed) <= 4:
            field = packed.ljust(4, b"\0")
        else:
            field = struct.pack(e + "I", extra_base + len(extra))
            extra += packed
            if len(extra) % 2:
                extra += b"\0"
        ifd += struct.pack(e + "HHI", tag, ftype, len(vals)) + field
    ifd += struct.pack(e + "I", 0)
    header = (b"II" if e == "<" else b"MM") + struct.pack(e + "HI", 42, ifd_pos)
    return header + bytes(body) + bytes(ifd) + bytes(extra)


def write_tile(path: Path, pixels: np.ndarray, endian: str = ">") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_tiff(pixels, endian=endian, tile=(128, 128)))
    return path


def _write_shapes(cfg, features: list[dict]) -> None:
    cfg.processed.mkdir(parents=True, exist_ok=True)
    payload = {"type": "FeatureCollection", "name": "test", "features": features}
    (cfg.processed / cp.SHAPES_NAME).write_text(json.dumps(payload), encoding="utf-8")


def _square(fips: str, lon0: float, lon1: float, lat0: float, lat1: float) -> dict:
    ring = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
    return {
        "type": "Feature",
        "properties": {"county_fips": fips, "county": fips},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


DETROIT_BOX = (-83.12, -83.08, 42.30, 42.32)  # Wayne County (26163) sample, small


def _wayne_only(cfg) -> None:
    _write_shapes(cfg, [_square("26163", *DETROIT_BOX)])


def _wcs_server(mode=lambda params: "ok"):
    """Callback for the WCS endpoint. ``mode`` picks "ok", "xml" (ServiceException) or "500"."""

    def callback(request):
        params = {k: v[0] for k, v in parse_qs(urlparse(request.url).query).items()}
        kind = mode(params)
        if kind == "xml":
            return (200, {"Content-Type": "application/vnd.ogc.se_xml"}, SERVICE_EXCEPTION)
        if kind == "500":
            return (500, {}, "server error")
        px = int(params["width"])
        pixels = np.full((px, px), 20, dtype=np.uint8)
        pixels[:, : px // 4] = 255  # a quarter of each tile is no-data
        body = build_tiff(pixels, endian=">", tile=(px // 2, px // 2))
        return (200, {"Content-Type": "image/tiff"}, body)

    return callback


class _Sleeps(list):
    """Records the sleep calls so tests can count real requests without waiting."""

    def __call__(self, seconds: float) -> None:
        self.append(seconds)


def _lon_of(x: float) -> float:
    return float(np.degrees(x / R))


def _lat_of(y: float) -> float:
    return float(np.degrees(2.0 * np.arctan(np.exp(y / R)) - np.pi / 2.0))


def _grid(cfg) -> dict:
    return dict(cfg.get("condition_data.canopy"))


# --------------------------------------------------------------------------------------------
# TIFF reader
# --------------------------------------------------------------------------------------------


def test_reads_tiled_big_endian_with_partial_edge_tiles(tmp_path):
    # Arrange
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 101, size=(13, 21), dtype=np.uint8)
    path = tmp_path / "tiled_be.tif"
    path.write_bytes(build_tiff(pixels, endian=">", tile=(8, 8)))

    # Act
    arr = cp.read_tiff_uint8(path)

    # Assert
    np.testing.assert_array_equal(arr, pixels)
    assert arr.dtype == np.uint8


def test_reads_tiled_little_endian(tmp_path):
    # Arrange
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 256, size=(16, 12), dtype=np.uint8)
    path = tmp_path / "tiled_le.tif"
    path.write_bytes(build_tiff(pixels, endian="<", tile=(4, 16)))

    # Act
    arr = cp.read_tiff_uint8(path)

    # Assert
    np.testing.assert_array_equal(arr, pixels)


def test_reads_stripped_little_endian_with_short_last_strip(tmp_path):
    # Arrange
    pixels = np.arange(13 * 5, dtype=np.uint8).reshape(13, 5)
    path = tmp_path / "strips_le.tif"
    path.write_bytes(build_tiff(pixels, endian="<", rows_per_strip=4))

    # Act
    arr = cp.read_tiff_uint8(path)

    # Assert
    np.testing.assert_array_equal(arr, pixels)


def test_reads_single_strip_without_rows_per_strip_tag(tmp_path):
    # Arrange
    pixels = np.full((6, 7), 42, dtype=np.uint8)
    path = tmp_path / "one_strip_be.tif"
    path.write_bytes(build_tiff(pixels, endian=">"))

    # Act
    arr = cp.read_tiff_uint8(path)

    # Assert
    np.testing.assert_array_equal(arr, pixels)


def test_reads_real_fixture_like_pillow_does(fixtures_dir):
    # Arrange
    path = fixtures_dir / "canopy" / "detroit_52px_2023.tif"

    # Act
    arr = cp.read_tiff_uint8(path)

    # Assert: value counts agree with an independent decoder (Pillow) on the same file
    assert arr.shape == (52, 52)
    assert arr.dtype == np.uint8
    values, counts = np.unique(arr, return_counts=True)
    counted = dict(zip(values.tolist(), counts.tolist(), strict=True))
    assert counted[0] == 2578
    assert counted[254] == 5
    assert counted[255] == 6
    assert counted[10] == 30


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"compression": 5}, "compression 5 is not supported"),
        ({"bits": 16}, "need 8-bit single-band"),
        ({"spp": 3}, "need 8-bit single-band"),
    ],
)
def test_rejects_unsupported_layouts(tmp_path, kwargs, message):
    # Arrange
    path = tmp_path / "bad.tif"
    path.write_bytes(build_tiff(np.zeros((8, 8), dtype=np.uint8), tile=(8, 8), **kwargs))

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        cp.read_tiff_uint8(path)


def test_rejects_bad_byte_order_mark(tmp_path):
    # Arrange
    path = tmp_path / "not_tiff.tif"
    path.write_bytes(b"PK\x03\x04" + b"\x00" * 40)

    # Act / Assert
    with pytest.raises(ValueError, match="bad byte-order mark"):
        cp.read_tiff_uint8(path)


def test_rejects_bigtiff(tmp_path):
    # Arrange
    path = tmp_path / "big.tif"
    path.write_bytes(b"II" + struct.pack("<HI", 43, 8) + b"\x00" * 16)

    # Act / Assert
    with pytest.raises(ValueError, match="BigTIFF is not supported"):
        cp.read_tiff_uint8(path)


def test_rejects_missing_image_width(tmp_path):
    # Arrange
    path = tmp_path / "no_width.tif"
    path.write_bytes(build_tiff(np.zeros((8, 8), dtype=np.uint8), tile=(8, 8), drop=(256,)))

    # Act / Assert
    with pytest.raises(ValueError, match="missing ImageWidth"):
        cp.read_tiff_uint8(path)


def test_rejects_image_that_is_neither_tiled_nor_stripped(tmp_path):
    # Arrange
    path = tmp_path / "neither.tif"
    path.write_bytes(build_tiff(np.zeros((8, 8), dtype=np.uint8), tile=(8, 8), drop=(322, 323)))

    # Act / Assert
    with pytest.raises(ValueError, match="neither tiled nor stripped"):
        cp.read_tiff_uint8(path)


def test_rejects_short_tile_offset_table(tmp_path):
    # Arrange: 13x21 with 8x8 tiles needs 2x3 = 6 tiles; only 5 offsets are written
    path = tmp_path / "short_tiles.tif"
    path.write_bytes(build_tiff(np.zeros((13, 21), dtype=np.uint8), tile=(8, 8), keep_chunks=5))

    # Act / Assert
    with pytest.raises(ValueError, match="tile offset table is too short"):
        cp.read_tiff_uint8(path)


def test_rejects_short_strip_offset_table(tmp_path):
    # Arrange: 13 rows in strips of 4 rows needs 4 strips; only 1 is written
    path = tmp_path / "short_strips.tif"
    path.write_bytes(build_tiff(np.zeros((13, 5), dtype=np.uint8), rows_per_strip=4, keep_chunks=1))

    # Act / Assert
    with pytest.raises(ValueError, match="strip offset table is too short"):
        cp.read_tiff_uint8(path)


def test_truncated_file_raises_value_error(tmp_path):
    # Arrange: valid magic, but the directory points past the end of the file
    path = tmp_path / "truncated.tif"
    path.write_bytes(b"II*\x00" + b"\x00" * 4)

    # Act / Assert
    with pytest.raises(ValueError, match="truncated or corrupt TIFF"):
        cp.read_tiff_uint8(path)


# --------------------------------------------------------------------------------------------
# Projection and tile grid
# --------------------------------------------------------------------------------------------


def test_to_mercator_known_values():
    # Arrange / Act
    x0, y0 = cp.to_mercator(0.0, 0.0)
    x180, _ = cp.to_mercator(0.0, 180.0)
    _, y45 = cp.to_mercator(45.0, 0.0)

    # Assert
    assert float(x0) == pytest.approx(0.0, abs=1e-6)
    assert float(y0) == pytest.approx(0.0, abs=1e-6)
    assert float(x180) == pytest.approx(np.pi * R, rel=1e-12)
    assert float(y45) == pytest.approx(5_621_521.486192066, rel=1e-9)


def test_to_mercator_is_vectorised():
    # Arrange
    lat = np.array([42.0, 42.5, 43.0])
    lon = np.array([-83.0, -83.5, -84.0])

    # Act
    x, y = cp.to_mercator(lat, lon)

    # Assert
    assert x.shape == y.shape == (3,)
    assert x[0] == pytest.approx(R * np.radians(-83.0))
    assert np.all(np.diff(y) > 0)


def test_tile_index_and_bbox_agree():
    # Arrange: a 10 px tile of 2 m pixels is 20 m wide, origin (100, 200)
    block = {"grid_origin_x": 100.0, "grid_origin_y": 200.0, "pixel_m": 2.0, "tile_px": 10}

    # Act
    ix, iy = cp.tile_index(125.0, 170.0, block)
    bbox = cp.tile_bbox(int(ix), int(iy), block)

    # Assert
    assert (int(ix), int(iy)) == (1, 1)
    assert bbox == (120.0, 160.0, 140.0, 180.0)
    assert bbox[0] <= 125.0 <= bbox[2] and bbox[1] <= 170.0 <= bbox[3]


def test_tile_index_vectorised_and_edges_belong_to_the_tile_on_the_right():
    # Arrange
    block = {"grid_origin_x": 0.0, "grid_origin_y": 0.0, "pixel_m": 1.0, "tile_px": 10}
    x = np.array([0.0, 9.9, 10.0, -0.1])
    y = np.array([0.0, -9.9, -10.0, 5.0])

    # Act
    ix, iy = cp.tile_index(x, y, block)

    # Assert
    assert ix.tolist() == [0, 0, 1, -1]
    assert iy.tolist() == [0, 0, 1, -1]


def test_tile_request_params_are_aligned_to_the_native_grid(cfg):
    # Arrange
    block = _grid(cfg)

    # Act
    params = cp.tile_request_params(3, -2, 2023, block)

    # Assert
    assert params["service"] == "WCS" and params["version"] == "1.0.0"
    assert params["request"] == "GetCoverage" and params["crs"] == "EPSG:3857"
    assert params["coverage"] == block["coverage"]
    assert params["width"] == params["height"] == str(block["tile_px"])
    assert params["time"] == "2023-01-01T00:00:00.000Z"
    assert params["format"] == "GeoTIFF"
    x0, y0, x1, y1 = (float(v) for v in params["bbox"].split(","))
    size = block["tile_px"] * block["pixel_m"]
    assert x1 - x0 == pytest.approx(size, abs=1e-5)
    assert y1 - y0 == pytest.approx(size, abs=1e-5)
    assert x0 == pytest.approx(block["grid_origin_x"] + 3 * size, abs=1e-5)


# --------------------------------------------------------------------------------------------
# DTE county tiles
# --------------------------------------------------------------------------------------------


def test_tiles_cover_padded_county_and_ignore_other_counties(cfg):
    # Arrange
    _write_shapes(
        cfg,
        [
            _square("26163", *DETROIT_BOX),
            _square("26001", -84.5, -84.4, 44.5, 44.6),  # not a DTE county
        ],
    )
    lon0, lon1, lat0, lat1 = DETROIT_BOX
    x0, y0 = cp.to_mercator(lat0, lon0)
    x1, y1 = cp.to_mercator(lat1, lon1)
    block = _grid(cfg)
    ix_a, iy_a = cp.tile_index(float(x0) - cp.PAD_M, float(y1) + cp.PAD_M, block)
    ix_b, iy_b = cp.tile_index(float(x1) + cp.PAD_M, float(y0) - cp.PAD_M, block)
    expected = sorted(
        (ix, iy) for ix in range(int(ix_a), int(ix_b) + 1) for iy in range(int(iy_a), int(iy_b) + 1)
    )

    # Act
    tiles = cp.tiles_for_counties(cfg)

    # Assert
    assert tiles == expected
    assert len(tiles) == len(set(tiles))
    assert all(isinstance(ix, int) and isinstance(iy, int) for ix, iy in tiles)


def test_padding_pulls_in_the_neighbouring_tile(cfg):
    # Arrange: the county's east edge sits 1 km west of tile 5's west edge; the 3 km pad reaches it
    block = _grid(cfg)
    size = float(block["tile_px"]) * float(block["pixel_m"])
    boundary = float(block["grid_origin_x"]) + 5 * size
    lon_east = _lon_of(boundary - 1_000.0)
    lon_west = _lon_of(boundary - 2_000.0)
    _write_shapes(cfg, [_square("26163", lon_west, lon_east, 42.30, 42.32)])
    ix_in, iy_in = (
        int(v) for v in cp.tile_index(boundary - 1_500.0, cp.to_mercator(42.31, 0)[1], block)
    )

    # Act
    tiles = cp.tiles_for_counties(cfg)

    # Assert
    assert (ix_in, iy_in) in tiles
    assert (ix_in + 1, iy_in) in tiles
    assert all(ix <= ix_in + 1 for ix, _ in tiles)


def test_multipolygon_geometry_is_read(cfg):
    # Arrange
    lon0, lon1, lat0, lat1 = DETROIT_BOX
    feature = _square("26163", lon0, lon1, lat0, lat1)
    feature["geometry"] = {
        "type": "MultiPolygon",
        "coordinates": [
            feature["geometry"]["coordinates"],
            [[[lon0, lat0], [lon0, lat0 + 0.001], [lon0 + 0.001, lat0], [lon0, lat0]]],
        ],
    }
    _write_shapes(cfg, [feature])

    # Act
    tiles = cp.tiles_for_counties(cfg)

    # Assert
    assert tiles and tiles == sorted(set(tiles))


def test_no_warning_when_every_dte_county_has_a_shape(cfg, caplog):
    # Arrange: one small box per configured DTE county, all placed around Detroit
    features = [_square(str(code).zfill(5), *DETROIT_BOX) for code in cfg.get("dte.counties")]
    _write_shapes(cfg, features)

    # Act
    with caplog.at_level(logging.WARNING, logger="outage.ingest.canopy"):
        tiles = cp.tiles_for_counties(cfg)

    # Assert
    assert tiles
    assert "no county shape" not in caplog.text


def test_missing_dte_county_shapes_are_logged(cfg, caplog):
    # Arrange
    _wayne_only(cfg)

    # Act
    with caplog.at_level(logging.WARNING, logger="outage.ingest.canopy"):
        tiles = cp.tiles_for_counties(cfg)

    # Assert
    assert tiles
    assert "no county shape for DTE counties" in caplog.text
    assert "26063" in caplog.text


# --------------------------------------------------------------------------------------------
# Years, paths and tile file discovery
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        (None, [2018]),  # config default: one pre-test vintage
        ("2019-2020", [2019, 2020]),
        ([2024, 2022], [2022, 2024]),
    ],
)
def test_resolve_years_accepts_config_string_and_list(cfg, years, expected):
    # Arrange / Act
    resolved = cp._resolve_years(cfg, years)

    # Assert
    assert resolved == expected


def test_tile_files_ignores_stray_files(cfg):
    # Arrange
    good = cp._tile_path(cfg, 2023, 4, -7)
    good.parent.mkdir(parents=True)
    good.write_bytes(b"")
    (good.parent / "tcc_1_2_3.tif").write_bytes(b"")  # wrong name shape
    (good.parent / "notes.tif").write_bytes(b"")
    (cfg.raw / "canopy" / "scratch").mkdir(parents=True)
    (cfg.raw / "canopy" / "scratch" / "tcc_1_2.tif").write_bytes(b"")  # folder is not a year

    # Act
    found = cp._tile_files(cfg)

    # Assert
    assert found == [(2023, 4, -7, good)]


# --------------------------------------------------------------------------------------------
# Download (WCS, responses-mocked) and index
# --------------------------------------------------------------------------------------------


@responses.activate
def test_run_downloads_indexes_and_records_tile_stats(cfg):
    # Arrange
    _wayne_only(cfg)
    responses.add_callback(responses.GET, WCS_URL, callback=_wcs_server())
    tiles = cp.tiles_for_counties(cfg)
    sleeps = _Sleeps()

    # Act
    summary = cp.run(cfg, years="2023-2024", sleep=sleeps)

    # Assert
    index = read_table(cfg.processed / cp.INDEX_NAME, "canopy_tiles")
    assert {k: v for k, v in summary.items() if k != "bytes"} == {
        "tiles": 2 * len(tiles),
        "years": [2023, 2024],
        "failed": 0,
    }
    assert summary["bytes"] > 0
    assert len(index) == 2 * len(tiles)
    assert set(index["valid_share"]) == {0.75}
    assert set(index["mean_canopy"]) == {20.0}
    first = index.iloc[0]
    assert first["path"] == f"canopy/{first['year']}/tcc_{first['tile_ix']}_{first['tile_iy']}.tif"
    assert (cfg.raw / first["path"]).is_file()
    assert len(responses.calls) == 2 * len(tiles)
    assert len(sleeps) == 2 * len(tiles)  # one pause after each real request


@responses.activate
def test_run_skips_failed_xml_response_and_logs_it(cfg):
    # Arrange
    _wayne_only(cfg)
    responses.add_callback(
        responses.GET,
        WCS_URL,
        callback=_wcs_server(lambda p: "xml" if p["time"].startswith("2024") else "ok"),
    )
    tiles = cp.tiles_for_counties(cfg)

    # Act
    summary = cp.run(cfg, years="2023-2024", sleep=_Sleeps())

    # Assert
    index = read_table(cfg.processed / cp.INDEX_NAME, "canopy_tiles")
    assert summary["failed"] == len(tiles)
    assert summary["years"] == [2023]
    assert set(index["year"]) == {2023}
    assert not any(cfg.raw.joinpath("canopy", "2024").glob("*.tif"))
    failures = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert "response is not a TIFF" in failures and "ServiceException" in failures


@responses.activate
def test_run_http_500_is_retried_then_logged_and_index_not_written(cfg):
    # Arrange
    _wayne_only(cfg)
    responses.add_callback(responses.GET, WCS_URL, callback=_wcs_server(lambda p: "500"))
    tiles = cp.tiles_for_counties(cfg)

    # Act
    summary = cp.run(cfg, years="2023", sleep=_Sleeps())

    # Assert
    assert summary == {"tiles": 0, "years": [], "failed": len(tiles), "bytes": 0}
    assert len(responses.calls) == len(tiles) * int(cfg.get("network.max_attempts"))
    assert not (cfg.processed / cp.INDEX_NAME).exists()
    failures = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert failures.count(WCS_URL) == len(tiles)


@responses.activate
def test_run_skips_tiles_already_on_disk(cfg):
    # Arrange
    _wayne_only(cfg)
    responses.add_callback(responses.GET, WCS_URL, callback=_wcs_server())
    cp.run(cfg, years="2023", sleep=_Sleeps())
    calls_before = len(responses.calls)
    sleeps = _Sleeps()

    # Act
    summary = cp.run(cfg, years="2023", sleep=sleeps)

    # Assert
    assert len(responses.calls) == calls_before
    assert sleeps == []
    assert summary["failed"] == 0 and summary["tiles"] > 0


@responses.activate
def test_run_replaces_invalid_file_on_disk(cfg):
    # Arrange
    _wayne_only(cfg)
    responses.add_callback(responses.GET, WCS_URL, callback=_wcs_server())
    tiles = cp.tiles_for_counties(cfg)
    ix, iy = tiles[0]
    junk = cp._tile_path(cfg, 2023, ix, iy)
    junk.parent.mkdir(parents=True, exist_ok=True)
    junk.write_bytes(b"<html>missing key</html>")

    # Act
    summary = cp.run(cfg, years="2023", sleep=_Sleeps())

    # Assert
    assert junk.read_bytes()[:4] in cp.TIFF_MAGICS
    assert summary["tiles"] == len(tiles)
    assert len(responses.calls) == len(tiles)


@responses.activate
def test_index_drops_unreadable_tile_and_keeps_others(cfg, caplog):
    # Arrange: a successful run, then one tile is corrupted and the index is removed
    _wayne_only(cfg)
    responses.add_callback(responses.GET, WCS_URL, callback=_wcs_server())
    tiles = cp.tiles_for_counties(cfg)
    cp.run(cfg, years="2023", sleep=_Sleeps())
    corrupt = cp._tile_path(cfg, 2023, *tiles[0])
    corrupt.write_bytes(b"II*\x00" + b"\x00" * 4)
    (cfg.processed / cp.INDEX_NAME).unlink()

    # Act
    with caplog.at_level(logging.ERROR, logger="outage.ingest.canopy"):
        summary = cp.run(cfg, years="2023", sleep=_Sleeps())

    # Assert
    index = read_table(cfg.processed / cp.INDEX_NAME, "canopy_tiles")
    assert summary["tiles"] == len(tiles) - 1
    assert (2023, tiles[0][0], tiles[0][1]) not in set(
        zip(index["year"], index["tile_ix"], index["tile_iy"], strict=True)
    )
    assert "skipping unreadable canopy tile" in caplog.text


@responses.activate
def test_index_drops_a_tile_of_the_wrong_size(cfg, caplog):
    # Arrange: a successful run, then one tile is replaced by a smaller valid TIFF
    _wayne_only(cfg)
    responses.add_callback(responses.GET, WCS_URL, callback=_wcs_server())
    tiles = cp.tiles_for_counties(cfg)
    cp.run(cfg, years="2023", sleep=_Sleeps())
    small = cp._tile_path(cfg, 2023, *tiles[0])
    small.write_bytes(build_tiff(np.full((8, 8), 30, dtype=np.uint8), endian=">", tile=(8, 8)))
    (cfg.processed / cp.INDEX_NAME).unlink()

    # Act
    with caplog.at_level(logging.ERROR, logger="outage.ingest.canopy"):
        summary = cp.run(cfg, years="2023", sleep=_Sleeps())

    # Assert
    assert summary["tiles"] == len(tiles) - 1
    assert "8x8 px, expected" in caplog.text


def test_index_frame_is_empty_when_no_tiles_are_on_disk(cfg):
    # Arrange / Act
    index = cp._index_frame(cfg, _grid(cfg))

    # Assert
    assert index.empty
    assert list(index.columns) == list(cp.INDEX_COLUMNS)


# --------------------------------------------------------------------------------------------
# Point sampling
# --------------------------------------------------------------------------------------------

NODATA = np.array([254, 255])


def _tile_pixels() -> np.ndarray:
    """Test pattern: 10 valid, a no-data strip in the west, and some values above 100."""
    arr = np.full((512, 512), 10, dtype=np.uint8)
    arr[:, :50] = 255
    arr[100:110, 200:260] = 150  # above the 0-100 range: not valid
    return arr


def _write_index(cfg, rows: list[tuple[int, int, int, str]]) -> None:
    frame = pd.DataFrame(
        [
            {
                "year": year,
                "tile_ix": ix,
                "tile_iy": iy,
                "x0": 0.0,
                "y0": 0.0,
                "x1": 0.0,
                "y1": 0.0,
                "path": path,
                "valid_share": 1.0,
                "mean_canopy": 1.0,
            }
            for year, ix, iy, path in rows
        ]
    )
    write_table(frame, cfg.processed / cp.INDEX_NAME, "canopy_tiles")


@pytest.fixture
def two_tiles(cfg):
    """Two neighbouring indexed tiles for 2023 near Detroit, with their pixel arrays."""
    block = _grid(cfg)
    ix, iy = (int(v) for v in cp.tile_index(*cp.to_mercator(42.3, -83.1), block))
    arrays = {(ix, iy): _tile_pixels(), (ix + 1, iy): np.full((512, 512), 50, np.uint8)}
    arrays[(ix + 1, iy)][:20, :] = 150
    rows = []
    for (tx, ty), arr in arrays.items():
        rel = f"canopy/2023/tcc_{tx}_{ty}.tif"
        write_tile(cfg.raw / rel, arr)
        rows.append((2023, tx, ty, rel))
    _write_index(cfg, rows)
    return arrays


def _reference_mean(cfg, arrays, lat, lon, radius_m):
    """Brute-force mean over pixel centres of the indexed tiles that lie within the radius."""
    block = _grid(cfg)
    pixel, tile_px = float(block["pixel_m"]), int(block["tile_px"])
    ox, oy = float(block["grid_origin_x"]), float(block["grid_origin_y"])
    xp, yp = (float(v) for v in cp.to_mercator(lat, lon))
    r = radius_m / np.cos(np.radians(lat))
    values = []
    for (ix, iy), arr in arrays.items():
        cols = ix * tile_px + np.arange(tile_px)
        rows = iy * tile_px + np.arange(tile_px)
        cx = ox + (cols + 0.5) * pixel
        cy = oy - (rows + 0.5) * pixel
        inside = (cx[None, :] - xp) ** 2 + (cy[:, None] - yp) ** 2 <= r**2
        vals = arr[inside].astype(float)
        values.append(vals[(vals <= 100) & ~np.isin(vals, NODATA)])
    allv = np.concatenate(values)
    return float(allv.mean()) if allv.size else float("nan")


def test_sample_matches_brute_force_across_a_tile_edge(cfg, two_tiles):
    # Arrange: tile A is the west tile (indexed), tile B the east one (indexed). Points straddle
    # the A/B edge; others sit near A's west edge, whose west neighbour is not indexed.
    block = _grid(cfg)
    ix, iy = next(iter(two_tiles))
    size = 512 * float(block["pixel_m"])
    boundary = float(block["grid_origin_x"]) + (ix + 1) * size
    west_edge = boundary - size
    rng = np.random.default_rng(7)
    xs = np.concatenate(
        [
            boundary + rng.uniform(-600.0, 600.0, 40),
            [boundary - 1.0, boundary + 1.0, west_edge - 100.0, west_edge + 100.0],
        ]
    )
    y_mid = float(block["grid_origin_y"]) - (iy + 0.5) * size
    lat = np.full(xs.size, _lat_of(y_mid))
    lon = np.array([_lon_of(x) for x in xs])

    # Act
    got = cp.sample_canopy(cfg, lat, lon, 2023, radius_m=400.0)

    # Assert
    expected = np.array(
        [_reference_mean(cfg, two_tiles, la, lo, 400.0) for la, lo in zip(lat, lon, strict=True)]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-9, equal_nan=True)
    assert np.isfinite(got).sum() > 40
    # The point 1 m east of the edge draws on both tiles, so it differs from the west tile alone
    west_only = {k: v for k, v in two_tiles.items() if k[0] == ix}
    assert got[-3] != pytest.approx(_reference_mean(cfg, west_only, lat[-3], lon[-3], 400.0))


def test_sample_radius_is_a_ground_distance_stretched_by_latitude(cfg, two_tiles):
    # Arrange: a point at a tile centre; a ground radius of 300 m covers 300 / cos(lat) projected m
    block = _grid(cfg)
    ix, iy = next(iter(two_tiles))
    size = 512 * float(block["pixel_m"])
    x_c = float(block["grid_origin_x"]) + (ix + 0.5) * size
    y_c = float(block["grid_origin_y"]) - (iy + 0.5) * size
    lat = np.array([_lat_of(y_c)])
    lon = np.array([_lon_of(x_c)])

    # Act
    got = cp.sample_canopy(cfg, lat, lon, 2023, radius_m=300.0)

    # Assert
    expected = _reference_mean(cfg, two_tiles, float(lat[0]), float(lon[0]), 300.0)
    assert got[0] == pytest.approx(expected, rel=1e-9)


def test_sample_nodata_only_area_is_nan(cfg, two_tiles):
    # Arrange: a point 300 m inside the west tile's no-data strip (columns 0-49 are 255)
    block = _grid(cfg)
    ix, iy = next(iter(two_tiles))
    x_strip = float(block["grid_origin_x"]) + ix * 512 * float(block["pixel_m"]) + 300.0
    y_mid = float(block["grid_origin_y"]) - (iy + 0.5) * 512 * float(block["pixel_m"])
    lat = np.array([_lat_of(y_mid)])
    lon = np.array([_lon_of(x_strip)])

    # Act
    got = cp.sample_canopy(cfg, lat, lon, 2023, radius_m=400.0)

    # Assert
    assert np.isnan(got[0])


def test_sample_outside_indexed_tiles_is_nan_and_zero_radius_is_nan(cfg, two_tiles):
    # Arrange
    lat = np.array([10.0, 42.3])
    lon = np.array([-100.0, -83.1])

    # Act
    far = cp.sample_canopy(cfg, lat[:1], lon[:1], 2023)
    zero = cp.sample_canopy(cfg, lat[1:], lon[1:], 2023, radius_m=0.0)

    # Assert
    assert np.isnan(far).all()
    assert np.isnan(zero).all()


def test_sample_accepts_lists_and_empty_input(cfg, two_tiles):
    # Arrange / Act
    empty = cp.sample_canopy(cfg, [], [], 2023)
    listed = cp.sample_canopy(cfg, [42.3], [-83.1], 2023, radius_m=50.0)

    # Assert
    assert empty.shape == (0,)
    assert listed.shape == (1,)


def test_sample_year_fallback_uses_nearest_earlier_then_later(cfg):
    # Arrange: 2019 is all 10, 2022 is all 50 (one tile); the point sits inside the tile
    block = _grid(cfg)
    ix, iy = (int(v) for v in cp.tile_index(*cp.to_mercator(42.3, -83.1), block))
    rows = []
    for year, value in ((2019, 10), (2022, 50)):
        rel = f"canopy/{year}/tcc_{ix}_{iy}.tif"
        write_tile(cfg.raw / rel, np.full((512, 512), value, np.uint8))
        rows.append((year, ix, iy, rel))
    _write_index(cfg, rows)
    lat, lon = np.array([42.3]), np.array([-83.1])

    # Act
    got = {
        year: float(cp.sample_canopy(cfg, lat, lon, year, radius_m=100.0)[0])
        for year in (2018, 2019, 2020, 2022, 2023)
    }

    # Assert
    assert got == {2018: 10.0, 2019: 10.0, 2020: 10.0, 2022: 50.0, 2023: 50.0}


def test_sample_without_index_raises(cfg):
    # Arrange / Act / Assert
    with pytest.raises(FileNotFoundError, match="canopy download step"):
        cp.sample_canopy(cfg, [42.3], [-83.1], 2023)


def test_pick_year_rules():
    # Arrange / Act / Assert
    assert cp.pick_year([2019, 2022], 2022) == 2022
    assert cp.pick_year([2019, 2022], 2021) == 2019
    assert cp.pick_year([2019, 2022], 2015) == 2019
    with pytest.raises(RuntimeError, match="no canopy tiles"):
        cp.pick_year([], 2020)
