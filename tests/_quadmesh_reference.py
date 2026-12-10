"""datashader's 1-D coordinate quadmesh mean in numpy, checked against datashader pixel for pixel."""

import math

import numpy as np


def _interval_breaks(centers: np.ndarray) -> np.ndarray:
    deltas = 0.5 * np.diff(centers)
    return np.concatenate(
        [centers[:1] - deltas[:1], centers[:-1] + deltas, centers[-1:] + deltas[-1:]]
    )


def _bounds_from_centers(vals: np.ndarray) -> tuple:
    v0, v1, v_nm1, v_n = (vals[i] for i in (0, 1, -2, -1))
    if v_n < v0:
        v0, v1, v_nm1, v_n = v_n, v_nm1, v1, v0
        return v_n + 0.5 * (v_n - v_nm1), v0 - 0.5 * (v1 - v0)
    return v0 - 0.5 * (v1 - v0), v_n + 0.5 * (v_n - v_nm1)


def _scale_translate(out_size, out0, out1, src_size, src0, src1) -> tuple:
    # Datashader runs this in numba, which types Python ints and floats as int64 and float64.
    out_size, src_size, out0, out1 = (
        np.int64(out_size),
        np.int64(src_size),
        np.float64(out0),
        np.float64(out1),
    )
    translate = src_size * (out0 - src0) / (src1 - src0)
    scale = (src_size * (out1 - out0)) / (out_size * (src1 - src0))
    return scale, translate


def _is_even(vals: np.ndarray) -> bool:
    return bool(np.allclose(vals, np.linspace(vals[0], vals[-1], len(vals))))


def _accumulate_mean(
    values: np.ndarray,
    first_y: np.ndarray,
    count_y: np.ndarray,
    first_x: np.ndarray,
    count_x: np.ndarray,
    *,
    x_major: bool,
) -> np.ndarray | None:
    ky, kx = int(count_y.max(initial=0)), int(count_x.max(initial=0))
    height, width = len(first_y), len(first_x)
    sums = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.uint32)
    if ky == 0 or kx == 0:
        return np.full((height, width), np.nan)
    src_h, src_w = values.shape
    offsets = (
        [(b, a) for a in range(kx) for b in range(ky)]
        if x_major
        else [(b, a) for b in range(ky) for a in range(kx)]
    )
    for b, a in offsets:
        rows = np.minimum(first_y + b, src_h - 1)
        cols = np.minimum(first_x + a, src_w - 1)
        cell = values[np.ix_(rows, cols)]
        ok = (b < count_y)[:, None] & (a < count_x)[None, :] & ~np.isnan(cell)
        sums[ok] += cell[ok]
        counts[ok] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def _raster_upsample(
    values: np.ndarray, sy: tuple, sx: tuple, height: int, width: int
) -> np.ndarray:
    src_h, src_w = values.shape
    rows = np.floor(sy[0] * (np.arange(height) + 0.5) + sy[1]).astype(np.int64)
    cols = np.floor(sx[0] * (np.arange(width) + 0.5) + sx[1]).astype(np.int64)
    inside = ((rows >= 0) & (rows < src_h))[:, None] & ((cols >= 0) & (cols < src_w))[
        None, :
    ]
    picked = values[np.ix_(np.clip(rows, 0, src_h - 1), np.clip(cols, 0, src_w - 1))]
    return np.where(inside, picked.astype(np.float64), np.nan)


def _raster_downsample(
    values: np.ndarray, sy: tuple, sx: tuple, height: int, width: int
) -> np.ndarray | None:
    src_h, src_w = values.shape
    j0 = np.floor(sy[0] * (np.arange(height) + 0.0) + sy[1]).astype(np.int64)
    j1 = np.floor(sy[0] * (np.arange(height) + 1.0) + sy[1]).astype(np.int64)
    if sy[0] < 0:
        j0, j1 = np.minimum(j0, j1), np.maximum(j0, j1)
    j0, j1 = np.maximum(j0, 0), np.minimum(j1, src_h)
    i0 = np.maximum(
        np.floor(sx[0] * (np.arange(width) + 0.0) + sx[1]).astype(np.int64), 0
    )
    i1 = np.minimum(
        np.floor(sx[0] * (np.arange(width) + 1.0) + sx[1]).astype(np.int64), src_w
    )
    return _accumulate_mean(
        values, j0, np.maximum(j1 - j0, 0), i0, np.maximum(i1 - i0, 0), x_major=False
    )


def _pixel_cells(
    breaks: np.ndarray, lo: float, hi: float, n: int
) -> tuple[np.ndarray, np.ndarray, int, int, bool] | None:
    scaled = breaks - lo
    scaled /= hi - lo
    reverse = bool(scaled[0] > scaled[1])
    if reverse:
        scaled = scaled[::-1]
    m0 = max(int(np.searchsorted(scaled, 0, "right")) - 1, 0)
    m1 = int(np.searchsorted(scaled, 1, "left"))
    if m0 == m1:
        return None
    edges = np.clip((scaled[m0 : m1 + 1] * n).astype(int), 0, n)
    start, stop = edges[:-1], edges[1:].copy()
    # A quad narrower than a pixel still covers one, unless it sits on the far edge.
    widen = (start == stop) & (stop != n)
    stop[widen] += 1
    pixels = np.arange(n)
    first = np.searchsorted(stop, pixels, "right")
    count = np.searchsorted(start, pixels, "right") - first
    return first, np.maximum(count, 0), m0, m1, reverse


def _rectilinear(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_range: tuple,
    y_range: tuple,
    width: int,
    height: int,
) -> np.ndarray | None:
    px = _pixel_cells(_interval_breaks(x), x_range[0], x_range[1], width)
    py = _pixel_cells(_interval_breaks(y), y_range[0], y_range[1], height)
    if px is None or py is None:
        return np.full((height, width), np.nan)
    first_x, count_x, xm0, xm1, reverse_x = px
    first_y, count_y, ym0, ym1, reverse_y = py
    if reverse_x:
        values = values[:, ::-1]
    if reverse_y:
        values = values[::-1, :]
    return _accumulate_mean(
        values[ym0:ym1, xm0:xm1], first_y, count_y, first_x, count_x, x_major=True
    )


def quadmesh_mean(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_range: tuple,
    y_range: tuple,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Mean of a (y, x) grid with 1D coordinates on a canvas, as ``Canvas.quadmesh`` computes it.

    Row 0 is ``y_range[0]``. Returns None for a layout this does not handle, so the caller can use datashader.
    """
    if values.ndim != 2 or len(x) < 2 or len(y) < 2:
        return None
    if not (_is_even(x) and _is_even(y)):
        return _rectilinear(values, x, y, x_range, y_range, width, height)
    src_x0, src_x1 = _bounds_from_centers(x)
    src_y0, src_y1 = _bounds_from_centers(y)
    src_h, src_w = values.shape
    up_x = math.fabs((src_x1 - src_x0) / src_w) >= math.fabs(
        (x_range[1] - x_range[0]) / width
    )
    up_y = math.fabs((src_y1 - src_y0) / src_h) >= math.fabs(
        (y_range[1] - y_range[0]) / height
    )
    if up_x != up_y:
        return _rectilinear(values, x, y, x_range, y_range, width, height)
    sx = _scale_translate(width, x_range[0], x_range[1], src_w, src_x0, src_x1)
    sy = _scale_translate(height, y_range[0], y_range[1], src_h, src_y0, src_y1)
    if up_x:
        return _raster_upsample(values, sy, sx, height, width)
    return _raster_downsample(values, sy, sx, height, width)
