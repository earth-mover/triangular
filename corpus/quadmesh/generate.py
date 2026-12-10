"""Record datashader's ``Canvas.quadmesh`` mean as ground truth for ``triangular.quadmesh_mean``.

Run from the repository root:

    uv run --with datashader==0.19.1 --with pytest --with hypothesis python corpus/quadmesh/generate.py

Set XPUBLISH_TILES_CHECKOUT to a synced xpublish-tiles checkout to harvest its tests too.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import datashader as ds
import numpy as np
import numpy.typing as npt
import xarray as xr

DATASHADER_VERSION: str = "0.19.1"
SEED: int = 20250106
ROOT: Path = Path(__file__).resolve().parent
CASES_DIR: Path = ROOT / "cases"
MANIFEST_PATH: Path = ROOT / "manifest.json"
EARTH_RADIUS: float = 6378137.0
MAX_CELLS: int = 250_000
MAX_PER_TEST: int = 2

# Loaded into each harvested test run, so every quadmesh input those tests build is kept.
# It checks size and count before it copies, because a lazy source loads whole when copied.
_CAPTURE: str = """
import collections
import itertools
import os
import pickle

import datashader as ds
import numpy as np

_original = ds.Canvas.quadmesh
_counter = itertools.count()
_per_test = collections.Counter()
_max_cells = int(os.environ["QUADMESH_CAPTURE_MAX_CELLS"])
_max_per_test = int(os.environ["QUADMESH_CAPTURE_MAX_PER_TEST"])


def _recording(self, source, x=None, y=None, agg=None):
    try:
        test = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
        if getattr(source, "ndim", 0) != 2 or source.size > _max_cells:
            raise ValueError
        if _per_test[test.split("[")[0]] >= _max_per_test:
            raise ValueError
        _per_test[test.split("[")[0]] += 1
        data = source.copy(data=np.asarray(source.data))
        record = {
            "test": test,
            "width": self.plot_width,
            "height": self.plot_height,
            "x_range": self.x_range,
            "y_range": self.y_range,
            "x": x,
            "y": y,
            "source": data,
        }
        name = f"{os.getpid()}-{next(_counter):06d}.pkl"
        path = os.path.join(os.environ["QUADMESH_CAPTURE_DIR"], name)
        with open(path, "wb") as f:
            pickle.dump(record, f)
    except Exception:
        pass
    return _original(self, source, x, y, agg)


ds.Canvas.quadmesh = _recording
"""

Range = tuple[float, float]


@dataclass
class Case:
    name: str
    category: str
    values: npt.NDArray[np.generic]
    x: npt.NDArray[np.generic]
    y: npt.NDArray[np.generic]
    width: int
    height: int
    x_range: Range | None = None
    y_range: Range | None = None
    notes: str = ""


def _fingerprint(case: Case) -> str:
    digest = hashlib.sha256()
    for arr in (case.values, case.x, case.y):
        digest.update(str((arr.dtype, arr.shape)).encode())
        digest.update(np.ascontiguousarray(arr).tobytes())
    digest.update(str((case.width, case.height, case.x_range, case.y_range)).encode())
    return digest.hexdigest()


def _as_range(r: object) -> Range | None:
    if r is None:
        return None
    lo, hi = r  # type: ignore[misc]
    return (float(lo), float(hi))


@dataclass(frozen=True)
class Source:
    """A test suite that calls ``Canvas.quadmesh``; its inputs become corpus cases."""

    prefix: str
    label: str
    args: tuple[str, ...]
    python: str = sys.executable
    cwd: str | None = None
    required: bool = False


def _sources() -> list[Source]:
    sources = [
        Source(
            "ds",
            f"datashader {DATASHADER_VERSION}",
            ("--pyargs", "datashader.tests.test_quadmesh"),
            required=True,
        ),
    ]
    # xpublish-tiles tests are not in its wheel, so a checkout with its own environment supplies them.
    if checkout := os.environ.get("XPUBLISH_TILES_CHECKOUT"):
        sha = subprocess.run(
            ["git", "-C", checkout, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        sources.append(
            Source(
                "xpt",
                f"xpublish-tiles {sha}",
                ("tests", "-n", "2"),
                python=str(Path(checkout) / ".venv" / "bin" / "python"),
                cwd=checkout,
            )
        )
    return sources


def _from_record(record: dict[str, object], source: Source) -> Case | None:
    da = record["source"]
    if not isinstance(da, xr.DataArray) or da.ndim != 2 or da.size > MAX_CELLS:
        return None
    xc, yc = da[record["x"]], da[record["y"]]
    if xc.ndim != 1 or yc.ndim != 1 or xc.size < 2 or yc.size < 2:
        return None
    if {xc.dims[0], yc.dims[0]} != set(da.dims):
        return None
    da = da.transpose(yc.dims[0], xc.dims[0])
    x, y, values = np.asarray(xc.values), np.asarray(yc.values), np.asarray(da.values)
    if (
        values.dtype.kind not in "iuf"
        or x.dtype.kind not in "iuf"
        or y.dtype.kind not in "iuf"
    ):
        return None
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None
    test = str(record["test"])
    return Case(
        name=test.split("::")[-1],
        category=source.prefix,
        values=values,
        x=x,
        y=y,
        width=int(record["width"]),  # type: ignore[arg-type]
        height=int(record["height"]),  # type: ignore[arg-type]
        x_range=_as_range(record["x_range"]),
        y_range=_as_range(record["y_range"]),
        notes=f"input of {source.label} {test}",
    )


def _harvest(source: Source) -> list[Case]:
    with tempfile.TemporaryDirectory() as tmp:
        records = Path(tmp) / "records"
        records.mkdir()
        (Path(tmp) / "quadmesh_capture.py").write_text(_CAPTURE)
        env = {
            **os.environ,
            "PYTHONPATH": tmp,
            "QUADMESH_CAPTURE_DIR": str(records),
            "QUADMESH_CAPTURE_MAX_CELLS": str(MAX_CELLS),
            "QUADMESH_CAPTURE_MAX_PER_TEST": str(MAX_PER_TEST),
        }
        args = [
            "-m",
            "pytest",
            *source.args,
            "-p",
            "quadmesh_capture",
            "-p",
            "no:cacheprovider",
            "-q",
        ]
        subprocess.run(
            [source.python, *args], env=env, cwd=source.cwd or tmp, check=False
        )
        found = [
            _from_record(pickle.loads(p.read_bytes()), source)
            for p in sorted(records.iterdir())
        ]
    if source.required and not any(found):
        raise SystemExit(
            f"{source.label} recorded no quadmesh inputs; see the pytest output above."
        )
    cases: list[Case] = []
    per_test: dict[str, int] = {}
    for case in found:
        if case is None:
            continue
        base = case.name.removeprefix("test_").split("[")[0]
        if per_test.get(base, -1) + 1 >= MAX_PER_TEST:
            continue
        k = per_test[base] = per_test.get(base, -1) + 1
        case.name = f"{source.prefix}_{base}_{k}"
        cases.append(case)
    return cases


def _harvested_cases() -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for source in _sources():
        for case in _harvest(source):
            if (key := _fingerprint(case)) not in seen:
                seen.add(key)
                cases.append(case)
    return cases


def _field(
    lon: npt.NDArray[np.float64], lat: npt.NDArray[np.float64]
) -> npt.NDArray[np.float32]:
    lon2, lat2 = np.meshgrid(lon, lat)
    wave = 20 * np.sin(np.radians(3 * lon2)) * np.cos(np.radians(2 * lat2)) + lat2 / 4
    values = np.round(wave, 1).astype(np.float32)
    land = (lon2 - 20) ** 2 + (lat2 - 10) ** 2 < 900
    values[land] = np.nan
    return values


def _mercator(
    lon: npt.NDArray[np.float64], lat: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    x = EARTH_RADIUS * np.radians(lon)
    y = EARTH_RADIUS * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


def _tile(z: int, tx: int, ty: int) -> tuple[Range, Range]:
    world = np.pi * EARTH_RADIUS
    size = 2 * world / 2**z
    x0, y1 = -world + tx * size, world - ty * size
    return (x0, x0 + size), (y1 - size, y1)


def _crop(case_x: npt.NDArray[np.float64], r: Range, pad: int = 1) -> slice:
    lo, hi = min(r), max(r)
    inside = np.nonzero((case_x >= lo) & (case_x <= hi))[0]
    if inside.size == 0:
        return slice(0, 0)
    return slice(max(int(inside[0]) - pad, 0), int(inside[-1]) + pad + 1)


def _tile_cases() -> list[Case]:
    lon = np.arange(-179.5, 180.0, 1.0)
    lat = np.arange(-84.5, 85.0, 1.0)
    values = _field(lon, lat)
    x, y = _mercator(lon, lat)
    cases: list[Case] = []
    for z, tx, ty, size in [
        (0, 0, 0, 256),
        (1, 1, 0, 256),
        (2, 1, 1, 256),
        (3, 4, 3, 256),
        (5, 17, 11, 256),
        (7, 70, 50, 256),
    ]:
        xr_, yr_ = _tile(z, tx, ty)
        cols, rows = _crop(x, xr_), _crop(y, yr_)
        if cols.stop - cols.start < 2 or rows.stop - rows.start < 2:
            continue
        cases.append(
            Case(
                name=f"tile_3857_z{z}_{tx}_{ty}",
                category="tiles",
                values=values[rows, cols],
                x=x[cols],
                y=y[rows],
                width=size,
                height=size,
                x_range=xr_,
                y_range=yr_,
                notes="1-degree global grid in EPSG:3857 metres: x even, y uneven",
            )
        )
    xr_, yr_ = _tile(2, 1, 1)
    cols, rows = _crop(x, xr_), _crop(y, yr_)
    cases.append(
        Case(
            name="tile_3857_z2_1_1_float32_coords",
            category="tiles",
            values=values[rows, cols],
            x=x[cols].astype(np.float32),
            y=y[rows].astype(np.float32),
            width=256,
            height=256,
            x_range=xr_,
            y_range=yr_,
            notes="float32 projected coordinates round in float32",
        )
    )
    cases.append(
        Case(
            name="tile_3857_z0_descending_lat",
            category="tiles",
            values=values[::-1],
            x=x,
            y=y[::-1].copy(),
            width=256,
            height=256,
            x_range=_tile(0, 0, 0)[0],
            y_range=_tile(0, 0, 0)[1],
            notes="north-to-south rows, as ERA5 stores them",
        )
    )
    fine_lon = np.arange(-30.0, 20.0, 0.25) + 0.125
    fine_lat = np.arange(30.0, 70.0, 0.25) + 0.125
    fine = _field(fine_lon, fine_lat)
    for name, xs, ys, size, xr_, yr_ in [
        (
            "lonlat_quarter_degree_downsample",
            fine_lon,
            fine_lat,
            64,
            (-30.0, 20.0),
            (30.0, 70.0),
        ),
        (
            "lonlat_quarter_degree_upsample",
            fine_lon,
            fine_lat,
            512,
            (-5.0, 0.0),
            (50.0, 55.0),
        ),
        (
            "lonlat_quarter_degree_float32",
            fine_lon.astype(np.float32),
            fine_lat.astype(np.float32),
            256,
            (-12.5, 2.5),
            (45.0, 60.0),
        ),
        (
            "lonlat_quarter_degree_descending_lat",
            fine_lon,
            fine_lat[::-1].copy(),
            256,
            (-30.0, 20.0),
            (30.0, 70.0),
        ),
    ]:
        vals = fine if ys[0] < ys[-1] else fine[::-1]
        cases.append(
            Case(
                name=name,
                category="tiles",
                values=vals,
                x=xs,
                y=ys,
                width=size,
                height=size,
                x_range=xr_,
                y_range=yr_,
                notes="even lon/lat grid on a lon/lat canvas",
            )
        )
    return cases


def _gaussian_latitudes(n: int) -> npt.NDArray[np.float64]:
    roots, _ = np.polynomial.legendre.leggauss(n)
    return np.degrees(np.arcsin(roots))


def _layout_cases(rng: np.random.Generator) -> list[Case]:
    def grid(
        ny: int, nx: int, dtype: type[np.generic] = np.float32
    ) -> npt.NDArray[np.generic]:
        values = rng.integers(-40, 40, size=(ny, nx)).astype(dtype)
        if values.dtype.kind == "f":
            values[rng.random(values.shape) < 0.1] = np.nan
        return values

    even = np.linspace
    jitter = np.linspace(0.0, 10.0, 100)
    near_even = jitter + rng.uniform(-1, 1, 100) * 1e-7
    nearly_uneven = jitter + rng.uniform(-1, 1, 100) * 1e-3
    gauss = _gaussian_latitudes(96)
    log_spaced = np.geomspace(1.0, 1000.0, 80)
    metres = 5.0e6 + np.arange(101) * 100.0
    cases = [
        Case(
            "raster_upsample_2x2",
            "layouts",
            grid(2, 2),
            even(0.5, 1.5, 2),
            even(0.5, 1.5, 2),
            64,
            64,
            (0.0, 2.0),
            (0.0, 2.0),
        ),
        Case(
            "raster_downsample_8x",
            "layouts",
            grid(512, 512),
            even(0, 1, 512),
            even(0, 1, 512),
            64,
            64,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "raster_downsample_3x_uneven_fit",
            "layouts",
            grid(200, 301),
            even(0, 3, 301),
            even(0, 2, 200),
            100,
            67,
            (0.0, 3.0),
            (0.0, 2.0),
        ),
        Case(
            "raster_downsample_descending_y",
            "layouts",
            grid(120, 120),
            even(0, 1, 120),
            even(1, 0, 120),
            40,
            40,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "raster_downsample_descending_x",
            "layouts",
            grid(120, 120),
            even(1, 0, 120),
            even(0, 1, 120),
            40,
            40,
            (0.0, 1.0),
            (0.0, 1.0),
            "datashader orders span ends on y only",
        ),
        Case(
            "raster_upsample_descending_both",
            "layouts",
            grid(20, 30),
            even(3, 0, 30),
            even(2, 0, 20),
            128,
            96,
            (0.0, 3.0),
            (0.0, 2.0),
        ),
        Case(
            "mixed_upsample_x_downsample_y",
            "layouts",
            grid(400, 10),
            even(0, 1, 10),
            even(0, 1, 400),
            128,
            32,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "mixed_heavy_downsample_x",
            "layouts",
            grid(24, 1536),
            even(0, 1, 1536),
            even(0, 1, 24),
            48,
            96,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "rect_gaussian_latitudes",
            "layouts",
            grid(96, 192),
            even(-179.0625, 179.0625, 192),
            gauss,
            256,
            128,
            (-180.0, 180.0),
            (-90.0, 90.0),
        ),
        Case(
            "rect_gaussian_latitudes_float32",
            "layouts",
            grid(96, 192),
            even(-179.0625, 179.0625, 192).astype(np.float32),
            gauss.astype(np.float32),
            256,
            128,
            (-180.0, 180.0),
            (-90.0, 90.0),
        ),
        Case(
            "rect_log_spaced_downsample",
            "layouts",
            grid(80, 80),
            log_spaced,
            log_spaced,
            32,
            32,
            (1.0, 1000.0),
            (1.0, 1000.0),
        ),
        Case(
            "rect_log_spaced_upsample",
            "layouts",
            grid(80, 80),
            log_spaced,
            log_spaced,
            300,
            300,
            (1.0, 1000.0),
            (1.0, 1000.0),
        ),
        Case(
            "rect_subpixel_quads",
            "layouts",
            grid(30, 30),
            np.sort(rng.uniform(0, 100, 30)),
            np.sort(rng.uniform(0, 100, 30)),
            16,
            16,
            (0.0, 100.0),
            (0.0, 100.0),
            "many quads narrower than a pixel",
        ),
        Case(
            "even_jitter_1e-7",
            "layouts",
            grid(100, 100),
            near_even,
            near_even,
            40,
            40,
            (0.0, 10.0),
            (0.0, 10.0),
            "allclose still finds these even",
        ),
        Case(
            "even_jitter_1e-7_float32",
            "layouts",
            grid(100, 100),
            near_even.astype(np.float32),
            near_even.astype(np.float32),
            40,
            40,
            (0.0, 10.0),
            (0.0, 10.0),
        ),
        Case(
            "uneven_jitter_1e-3",
            "layouts",
            grid(100, 100),
            nearly_uneven,
            nearly_uneven,
            40,
            40,
            (0.0, 10.0),
            (0.0, 10.0),
            "past allclose: the rectilinear path",
        ),
        Case(
            "large_magnitude_metres",
            "layouts",
            grid(101, 101),
            metres,
            metres,
            256,
            256,
            (5.0e6, 5.01e6),
            (5.0e6, 5.01e6),
            "100 m cells at 5000 km",
        ),
        Case(
            "large_magnitude_metres_float32",
            "layouts",
            grid(101, 101),
            metres.astype(np.float32),
            metres.astype(np.float32),
            256,
            256,
            (5.0e6, 5.01e6),
            (5.0e6, 5.01e6),
        ),
        Case(
            "int16_values",
            "layouts",
            grid(64, 64, np.int16),
            even(0, 1, 64),
            even(0, 1, 64),
            16,
            16,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "float64_values",
            "layouts",
            grid(64, 64, np.float64),
            even(0, 1, 64),
            even(0, 1, 64),
            16,
            16,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
    ]
    all_nan = grid(64, 64)
    all_nan[16:40] = np.nan
    cases += [
        Case(
            "nan_band",
            "edge",
            all_nan,
            even(0, 1, 64),
            even(0, 1, 64),
            8,
            8,
            (0.0, 1.0),
            (0.0, 1.0),
            "pixels over only NaN cells are NaN",
        ),
        Case(
            "canvas_1x1",
            "edge",
            grid(50, 50),
            even(0, 1, 50),
            even(0, 1, 50),
            1,
            1,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "canvas_1_wide",
            "edge",
            grid(50, 50),
            even(0, 1, 50),
            even(0, 1, 50),
            1,
            300,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "canvas_1_tall",
            "edge",
            grid(50, 50),
            even(0, 1, 50),
            even(0, 1, 50),
            300,
            1,
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        Case(
            "range_outside_grid",
            "edge",
            grid(20, 20),
            even(0, 1, 20),
            even(0, 1, 20),
            32,
            32,
            (5.0, 6.0),
            (0.0, 1.0),
        ),
        Case(
            "range_overlaps_edge",
            "edge",
            grid(20, 20),
            even(0, 1, 20),
            even(0, 1, 20),
            32,
            32,
            (0.7, 1.7),
            (-0.4, 0.6),
        ),
        Case(
            "range_overlaps_edge_uneven",
            "edge",
            grid(20, 20),
            np.sort(rng.uniform(0, 1, 20)),
            even(0, 1, 20),
            32,
            32,
            (0.7, 1.7),
            (-0.4, 0.6),
        ),
        Case(
            "range_inside_one_cell",
            "edge",
            grid(4, 4),
            even(0, 3, 4),
            even(0, 3, 4),
            16,
            16,
            (1.1, 1.3),
            (1.6, 1.9),
        ),
        Case(
            "two_coordinates_each",
            "edge",
            grid(2, 2),
            np.array([0.0, 10.0]),
            np.array([0.0, 1.0]),
            7,
            5,
            (-1.0, 11.0),
            (-1.0, 2.0),
        ),
    ]
    return cases


def _render(case: Case) -> tuple[npt.NDArray[np.generic], Range, Range]:
    da = xr.DataArray(
        case.values, dims=("y", "x"), coords={"y": case.y, "x": case.x}, name="v"
    )
    x_range, y_range = case.x_range, case.y_range
    if x_range is None or y_range is None:
        auto = ds.Canvas(
            plot_width=case.width,
            plot_height=case.height,
            x_range=x_range,
            y_range=y_range,
        ).quadmesh(da, x="x", y="y")
        x_range = x_range or _as_range(auto.attrs["x_range"])
        y_range = y_range or _as_range(auto.attrs["y_range"])
    assert x_range is not None and y_range is not None
    canvas = ds.Canvas(
        plot_width=case.width, plot_height=case.height, x_range=x_range, y_range=y_range
    )
    return np.asarray(canvas.quadmesh(da, x="x", y="y").values), x_range, y_range


def _process(case: Case) -> dict[str, object]:
    expected, x_range, y_range = _render(case)
    rel = f"cases/{case.name}.npz"
    # Nearest-cell canvases copy float32 cells, so float32 holds them exactly at half the size.
    narrow = expected.astype(np.float32)
    if np.array_equal(narrow, expected, equal_nan=True):
        expected = narrow
    np.savez_compressed(
        ROOT / rel, values=case.values, x=case.x, y=case.y, expected=expected
    )
    return {
        "name": case.name,
        "category": case.category,
        "file": rel,
        "shape": list(case.values.shape),
        "values_dtype": str(case.values.dtype),
        "coords_dtype": [str(case.x.dtype), str(case.y.dtype)],
        "width": case.width,
        "height": case.height,
        "x_range": list(x_range),
        "y_range": list(y_range),
        "nan_pixels": int(np.isnan(expected).sum()),
        "notes": case.notes,
    }


def generate() -> dict[str, object]:
    if ds.__version__ != DATASHADER_VERSION:
        raise SystemExit(
            f"Install datashader=={DATASHADER_VERSION}; found {ds.__version__}."
        )
    shutil.rmtree(CASES_DIR, ignore_errors=True)
    CASES_DIR.mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    cases = _harvested_cases() + _tile_cases() + _layout_cases(rng)
    names = [c.name for c in cases]
    assert len(names) == len(set(names)), "case names must be unique"
    manifest = {
        "datashader_version": DATASHADER_VERSION,
        "seed": SEED,
        "cases": [_process(c) for c in cases],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    result = generate()
    counts: dict[str, int] = {}
    for entry in result["cases"]:  # type: ignore[union-attr]
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1  # type: ignore[index]
    print(f"{sum(counts.values())} cases: {counts}")
