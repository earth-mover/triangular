# Contract: the `triangular._triangular` native core

The behavioral spec for the Rust geometry core. The validation corpus under `corpus/` and
the test suite under `tests/` are the source of truth; if this document and the tests ever
disagree, the tests win.

## Division of labor

The Python wrapper (`python/triangular/__init__.py`) owns everything *around* the geometry;
the Rust core owns *only* the geometry. Before calling into the native module, the Python
layer has already coerced the input to a contiguous float64 array of shape `(N, 2)`,
rejected non-finite values, and validated `N >= 3` (raising
`ValueError("Input must have at least three vertices.")` otherwise).

So the core receives a clean `(N, 2)` `f64` array with `N >= 3` and returns 0-based `int32`
index arrays. It does not parse options, validate point count, or format Python exceptions.

The native module is `triangular._triangular` (crate `triangular`, `[lib] name =
"_triangular"`, cdylib, maturin build backend with `python-source = "python"`) and exports
the two geometry functions below and two raster regrids, `quadmesh_mean` and
`quadmesh_first`.

## `delaunay(points) -> int32 (M, 3)`

The Delaunay triangulation as 0-based vertex-index triples, one row per triangle.

- Winding and row order are not significant: tests compare triangulations as unordered
  sets of unordered index triples.
- Co-circular ambiguity is allowed: when four or more points are co-circular, any valid
  choice of diagonals is accepted, as long as the result is a valid Delaunay triangulation
  with the expected triangle count.
- Duplicate input points may be left unreferenced; not every input index has to appear in
  the output.

```
delaunay([[0,0],[0,1],[0.5,0.5],[1,1],[1,0]])  -> (4, 3)
delaunay([[0,0],[1,0],[0,1]])                  -> (1, 3)  [[0,1,2]]
delaunay([[0,0],[0,1],[1,1],[1,0]])            -> (2, 3)  either diagonal
```

## `convex_hull(points) -> int32 (K, 2)`

The convex hull as 0-based vertex-index edge pairs, one row per hull edge; the edges form
a single closed cycle around the hull.

- Edge direction and row order are not significant: tests compare the undirected edge set
  and the boundary vertex set.
- Collinear boundary points are kept: a point lying on a hull edge splits it into separate
  consecutive edges rather than being merged out (matching `triangle`).
- Duplicate points may be left unreferenced.

```
convex_hull([[0,0],[0,1],[1,1],[1,0]]) -> (4, 2)
convex_hull([[0,0],[1,0],[0,1]])       -> (3, 2)
```

## `quadmesh_mean(values, x, y, x_range, y_range, width, height) -> float64 (height, width)`

The mean of a 2-D grid on a `height` x `width` canvas, equal bit for bit to datashader's
`Canvas.quadmesh` with its default mean reduction. Row 0 is `y_range[0]`. The Python layer
has already checked the shapes, cast `values`, `x` and `y` to float32 or float64, and made
the canvas at least 1x1. `x` and `y` are either both 1-D, contiguous and finite with at
least two entries each, or both 2-D with the shape of `values`, at least 2x2.

With 1-D coordinates:

- Evenly spaced `x` and `y` (`numpy.allclose` to a `linspace`) on a canvas finer than the
  grid on both axes take the nearest cell. Coarser on both axes, a pixel takes the mean of
  the cells in its block, summed row by row.
- Any other layout (uneven spacing, or finer on one axis and coarser on the other) gives
  each cell the pixels its bounds cover, at least one each unless it sits on the far edge,
  and sums each pixel's cells column by column.
- Coordinate arithmetic runs in the coordinate dtype, as numpy runs it, so float32
  coordinates round as they do in datashader. Each mean is a float64 sum over a `u32`
  count. NaN cells are skipped; a pixel with no cells, or only NaN cells, is NaN.
- The core releases the GIL and splits large canvases by row across threads. Each pixel
  sums on one thread, so the result does not depend on the thread count.

With 2-D coordinates (a curvilinear grid):

- Cell corners are the mean of the four surrounding centers, extrapolated at the edges, as
  datashader's `infer_interval_breaks_2d` makes them; `2 * c` and `0.25 * s` run in
  float64 and round to the coordinate dtype, as numba runs them.
- Corners shift and scale to the canvas in the coordinate dtype and truncate to int32.
  Each cell adds to the pixels whose corner point falls inside its quad by datashader's
  crossing test, and a quad less than a pixel wide or tall still adds to one pixel.
- Cells sum in row-major order. A quad with a non-finite corner adds nothing; datashader
  casts such a corner to an arbitrary integer, so it has no defined output there.
- The core releases the GIL and splits large canvases by row across threads, as above.

The tests compare against `tests/_quadmesh_reference.py`, a numpy port that matches
datashader pixel for pixel on 1-D coordinates, and against datashader's own output in
`corpus/quadmesh/`.

```
quadmesh_mean([[1, 2], [3, 4]], [0.5, 1.5], [0.5, 1.5], (0, 2), (0, 2), 1, 1) -> [[2.5]]
```

## `quadmesh_first(values, x, y, x_range, y_range, width, height) -> float64 (height, width)`

datashader's curvilinear `Canvas.quadmesh` with `agg=first`, bit for bit. `x` and `y` are
2-D with the shape of `values`, at least 2x2. Corners, pixels and the crossing test are as
for `quadmesh_mean` with 2-D coordinates; each pixel keeps the first non-NaN cell, in
row-major order, whose quad covers its corner point. A pixel no cell covers is NaN.

## Degenerate input

When no triangulation or hull exists (all points collinear, or all coincident), both
functions return an empty array of the correct shape: `(0, 3)` for `delaunay`, `(0, 2)`
for `convex_hull`. The core never crashes or panics on any input the Python layer
forwards, including collinear, near-collinear, and duplicate-heavy sets.

This intentionally differs from `triangle`, which crashes with a segfault
(`convex_hull`) or raises `KeyError('trianglelist')` (`delaunay`) on collinear input.
Tests covering the divergence are marked `improvement` and skip when the suite runs
against the reference library.

## Robustness

Orientation and in-circle predicates are adaptive-precision (the
[`robust`](https://docs.rs/robust) crate), so near-collinear and near-co-circular inputs
get correct topology rather than floating-point misclassifications.

## Performance

The benchmark suite measures `triangular` against the reference timings recorded in
`corpus/manifest.json` (`reference_timings_ms`) and asserts the time ratio stays within
`TRIANGULAR_BENCH_TOLERANCE` (default `1.5`), skipping cases larger than
`TRIANGULAR_BENCH_MAX_N` (default `100000`).

## Verification

```bash
uv sync
uv run pytest                              # equivalence + invariant + degenerate + api
uv run pytest -m benchmark                 # time ratio vs. the reference timings
TRIANGULAR_IMPL=triangle uv run pytest     # same suite against the real library
```

The last command checks the harness itself against the reference implementation: it must
be green, with the `improvement` tests skipped.
