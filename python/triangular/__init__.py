from __future__ import annotations

import numpy as np
import numpy.typing as npt

try:
    from . import _triangular
except ImportError:
    _triangular = None

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "convex_hull",
    "delaunay",
    "encode_png_rgba",
    "quadmesh_first",
    "quadmesh_mean",
    "shade_linear",
]

_MIN_VERTICES_MSG = "Input must have at least three vertices."
_NOT_BUILT_MSG = (
    "triangular._triangular extension is not built; "
    "run 'maturin develop' (or 'maturin build')."
)


def _as_points(points: npt.ArrayLike) -> npt.NDArray[np.float64]:
    arr = np.ascontiguousarray(points, dtype=np.float64)
    if arr.size == 0:
        arr = arr.reshape((0, 2))
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"Input points must be coercible to shape (N, 2); got shape {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Input points must be finite (no NaN or infinity).")
    return arr


def _as_output(result: npt.ArrayLike, width: int) -> npt.NDArray[np.int32]:
    arr = np.ascontiguousarray(result, dtype=np.int32)
    if arr.size == 0:
        return arr.reshape((0, width))
    return arr.reshape((-1, width))


def delaunay(points: npt.ArrayLike) -> npt.NDArray[np.int32]:
    """Compute the Delaunay triangulation of a set of 2-D points.

    Parameters
    ----------
    points
        Anything coercible to a float64 array of shape ``(N, 2)`` (lists,
        int64/float32 arrays, etc.).

    Returns
    -------
    numpy.ndarray
        An ``int32`` array of shape ``(M, 3)`` of 0-based vertex-index triples,
        one row per triangle.

    Raises
    ------
    ValueError
        If ``points`` cannot be shaped to ``(N, 2)``, or if fewer than three
        vertices are supplied.
    RuntimeError
        If the compiled ``_triangular`` extension is not available.
    """
    pts = _as_points(points)
    if pts.shape[0] < 3:
        raise ValueError(_MIN_VERTICES_MSG)
    if _triangular is None:
        raise RuntimeError(_NOT_BUILT_MSG)
    return _as_output(_triangular.delaunay(pts), 3)


def convex_hull(points: npt.ArrayLike) -> npt.NDArray[np.int32]:
    """Compute the convex hull of a set of 2-D points as boundary edges.

    Parameters
    ----------
    points
        Anything coercible to a float64 array of shape ``(N, 2)`` (lists,
        int64/float32 arrays, etc.).

    Returns
    -------
    numpy.ndarray
        An ``int32`` array of shape ``(K, 2)`` of 0-based vertex-index pairs,
        one row per hull edge. Collinear boundary points are kept as separate
        edges rather than merged.

    Raises
    ------
    ValueError
        If ``points`` cannot be shaped to ``(N, 2)``, or if fewer than three
        vertices are supplied.
    RuntimeError
        If the compiled ``_triangular`` extension is not available.
    """
    pts = _as_points(points)
    if pts.shape[0] < 3:
        raise ValueError(_MIN_VERTICES_MSG)
    if _triangular is None:
        raise RuntimeError(_NOT_BUILT_MSG)
    return _as_output(_triangular.convex_hull(pts), 2)


def _as_float(array: npt.ArrayLike) -> npt.NDArray[np.float32 | np.float64]:
    arr = np.asarray(array)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64)
    return arr


def _as_coords(
    coords: npt.ArrayLike, name: str
) -> npt.NDArray[np.float32 | np.float64]:
    arr = np.ascontiguousarray(_as_float(coords))
    if arr.ndim != 1 or arr.shape[0] < 2:
        raise ValueError(
            f"{name} must be 1-D with at least two coordinates; got shape {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} coordinates must be finite (no NaN or infinity).")
    return arr


Ranges = tuple[tuple[float, float], tuple[float, float]]


def _check_canvas(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError(f"The canvas must be at least 1x1; got {width}x{height}.")


def _as_ranges(x_range: tuple[float, float], y_range: tuple[float, float]) -> Ranges:
    return (
        (float(x_range[0]), float(x_range[1])),
        (float(y_range[0]), float(y_range[1])),
    )


def _curvilinear(
    grid: npt.NDArray[np.float32 | np.float64],
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    ranges: Ranges,
    width: int,
    height: int,
    *,
    first: bool,
) -> npt.NDArray[np.float64]:
    xs = np.ascontiguousarray(_as_float(x))
    ys = np.ascontiguousarray(_as_float(y))
    if grid.ndim != 2 or xs.shape != grid.shape or ys.shape != grid.shape:
        raise ValueError(
            "2-D x and y must both have the shape of values;"
            f" got x {xs.shape}, y {ys.shape}, values {grid.shape}."
        )
    if min(grid.shape) < 2:
        raise ValueError(f"A curvilinear grid must be at least 2x2; got {grid.shape}.")
    if _triangular is None:
        raise RuntimeError(_NOT_BUILT_MSG)
    return _triangular.quadmesh_curvilinear(
        np.ascontiguousarray(grid), xs, ys, *ranges, int(width), int(height), first
    )


def quadmesh_first(
    values: npt.ArrayLike,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    width: int,
    height: int,
) -> npt.NDArray[np.float64]:
    """Regrid a curvilinear grid onto a canvas, as datashader's
    ``Canvas.quadmesh`` with ``agg=first`` does, bit for bit.

    Parameters
    ----------
    values
        A 2-D array. float32 and float64 are read in place; other dtypes are
        cast to float64.
    x, y
        2-D cell-center coordinates with the shape of ``values``, at least 2x2.
    x_range, y_range
        The canvas extent in coordinate units.
    width, height
        The canvas size in pixels.

    Returns
    -------
    numpy.ndarray
        A float64 ``(height, width)`` array; row 0 is ``y_range[0]``. Each pixel
        is the first non-NaN cell, in row-major order, whose quad covers its
        corner point; a quad with a non-finite corner covers no pixel. NaN where
        no cell contributes.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` are not 2-D with the shape of ``values``, the grid
        is smaller than 2x2, or the canvas is empty.
    RuntimeError
        If the compiled ``_triangular`` extension is not available.
    """
    _check_canvas(width, height)
    return _curvilinear(
        _as_float(values),
        x,
        y,
        _as_ranges(x_range, y_range),
        width,
        height,
        first=True,
    )


def quadmesh_mean(
    values: npt.ArrayLike,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    width: int,
    height: int,
) -> npt.NDArray[np.float64]:
    """Regrid a 2-D grid onto a canvas, as datashader's ``Canvas.quadmesh``
    mean does, bit for bit.

    Parameters
    ----------
    values
        A 2-D array. float32 and float64 are read in place; other dtypes are
        cast to float64.
    x, y
        Cell-center coordinates. Either both 1-D, with ``values`` of shape
        ``(len(y), len(x))``, at least two each, finite, ascending or
        descending; or both 2-D with the shape of ``values``, at least 2x2, for
        a curvilinear grid. Arithmetic runs in their dtype, as it does in
        datashader.
    x_range, y_range
        The canvas extent in coordinate units.
    width, height
        The canvas size in pixels.

    Returns
    -------
    numpy.ndarray
        A float64 ``(height, width)`` array; row 0 is ``y_range[0]``. With 1-D
        coordinates each pixel is the nearest cell when the canvas is finer than
        the grid, and the mean of the non-NaN cells under it otherwise. With 2-D
        coordinates each pixel is the mean of the non-NaN cells whose quad
        covers its corner point; a quad with a non-finite corner covers no
        pixel. NaN where no cell contributes.

    Raises
    ------
    ValueError
        If the shapes disagree, a 1-D coordinate is not finite, or the canvas
        is empty.
    RuntimeError
        If the compiled ``_triangular`` extension is not available.
    """
    grid = _as_float(values)
    _check_canvas(width, height)
    ranges = _as_ranges(x_range, y_range)
    if np.ndim(x) == 2 or np.ndim(y) == 2:
        return _curvilinear(grid, x, y, ranges, width, height, first=False)
    xs, ys = _as_coords(x, "x"), _as_coords(y, "y")
    if grid.shape != (ys.shape[0], xs.shape[0]):
        raise ValueError(
            f"values must have shape (len(y), len(x)) = {(ys.shape[0], xs.shape[0])};"
            f" got {grid.shape}."
        )
    if _triangular is None:
        raise RuntimeError(_NOT_BUILT_MSG)
    return _triangular.quadmesh_mean(grid, xs, ys, *ranges, int(width), int(height))


def shade_linear(
    values: npt.ArrayLike,
    lut: npt.ArrayLike,
    span: tuple[float, float],
    *,
    under: tuple[int, int, int, int] | None = None,
    over: tuple[int, int, int, int] | None = None,
    flip: bool = False,
) -> npt.NDArray[np.uint8]:
    """Colour a 2-D aggregate as datashader's ``shade(how="linear", span=span)``
    does with a matplotlib colormap, bit for bit.

    Parameters
    ----------
    values
        A 2-D array. float32 and float64 are read in place; other dtypes are
        cast to float64. The clip and the span comparisons run in this dtype.
    lut
        ``(N + 3, 4)`` uint8 rows: the ``N`` colours, then the under, over and
        bad colours, as matplotlib's ``Colormap.__call__(..., bytes=True)``
        reads them.
    span
        The values that map to the first and the last colour.
    under, over
        RGBA colours for finite values below or above ``span``. ``None`` keeps
        the clipped colormap colour.
    flip
        Emit the rows bottom to top.

    Returns
    -------
    numpy.ndarray
        A uint8 ``(height, width, 4)`` array. NaN takes the bad colour with
        alpha 0, every other value alpha 255; an all-NaN input is all zeros.

    Raises
    ------
    ValueError
        If ``values`` is not 2-D or ``lut`` does not have shape ``(N + 3, 4)``.
    RuntimeError
        If the compiled ``_triangular`` extension is not available.
    """
    grid = _as_float(values)
    if grid.ndim != 2:
        raise ValueError(f"values must be 2-D; got shape {grid.shape}.")
    colors = np.ascontiguousarray(lut, dtype=np.uint8)
    if colors.ndim != 2 or colors.shape[0] < 4 or colors.shape[1] != 4:
        raise ValueError(
            f"lut must have shape (N + 3, 4) with N >= 1; got {colors.shape}."
        )
    if _triangular is None:
        raise RuntimeError(_NOT_BUILT_MSG)
    return _triangular.shade_linear(
        grid,
        colors,
        (float(span[0]), float(span[1])),
        under,
        over,
        bool(flip),
    )


def encode_png_rgba(rgba: npt.ArrayLike) -> bytes:
    """Encode an RGBA image as PNG bytes that decode to exactly ``rgba``.

    An image with at most 256 distinct colours is written as an 8-bit palette
    with a tRNS chunk, any other as 8-bit RGBA. The GIL is released while it
    encodes.

    Parameters
    ----------
    rgba
        A uint8 ``(height, width, 4)`` array, rows top to bottom.

    Returns
    -------
    bytes
        The PNG file.

    Raises
    ------
    ValueError
        If ``rgba`` is not uint8 with shape ``(height, width, 4)``, or is empty.
    RuntimeError
        If the compiled ``_triangular`` extension is not available.
    """
    image = np.ascontiguousarray(rgba)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(
            "rgba must be uint8 with shape (height, width, 4); "
            f"got {image.dtype} {image.shape}."
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"rgba must not be empty; got shape {image.shape}.")
    if _triangular is None:
        raise RuntimeError(_NOT_BUILT_MSG)
    return _triangular.encode_png_rgba(image)
