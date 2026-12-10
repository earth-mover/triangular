from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest

import triangular


def _reference(
    values: npt.NDArray[np.floating],
    rows: tuple[list[int], list[int]],
    cols: tuple[list[int], list[int]],
    *,
    column_major: bool,
) -> npt.NDArray[np.float64]:
    out = np.full((len(rows[0]), len(cols[0])), np.nan)
    for j, (r0, nr) in enumerate(zip(*rows, strict=True)):
        for i, (c0, nc) in enumerate(zip(*cols, strict=True)):
            cells = [(r, c) for r in range(r0, r0 + nr) for c in range(c0, c0 + nc)]
            if column_major:
                cells.sort(key=lambda rc: (rc[1], rc[0]))
            total, count = 0.0, 0
            for r, c in cells:
                v = float(values[r, c])
                if not math.isnan(v):
                    total += v
                    count += 1
            if count:
                out[j, i] = total / count
    return out


def _spans(rng: np.random.Generator, size: int, n: int) -> tuple[list[int], list[int]]:
    first = rng.integers(0, size, n).tolist()
    count = [int(rng.integers(0, size - f + 1)) for f in first]
    return first, count


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_matches_ordered_reference_bit_for_bit(
    dtype: type[np.floating], column_major: bool, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    h, w = (int(n) for n in rng.integers(1, 40, 2))
    values = (rng.normal(size=(h, w)) * 10.0 ** rng.integers(-3, 6)).astype(dtype)
    values[rng.random(values.shape) < 0.2] = np.nan
    rows, cols = (
        _spans(rng, h, int(rng.integers(1, 30))),
        _spans(rng, w, int(rng.integers(1, 30))),
    )

    got = triangular.span_mean(values, rows, cols, column_major=column_major)

    want = _reference(values, rows, cols, column_major=column_major)
    np.testing.assert_array_equal(got, want)


def test_reads_strided_and_reversed_views() -> None:
    values = np.arange(48, dtype=np.float32).reshape(6, 8)
    view = values[::-1, 1::2]
    rows, cols = ([0, 2], [2, 4]), ([0, 1, 3], [1, 2, 1])

    got = triangular.span_mean(view, rows, cols)

    np.testing.assert_array_equal(got, _reference(view, rows, cols, column_major=False))


def test_casts_integer_grids() -> None:
    got = triangular.span_mean(np.array([[1, 2], [3, 4]]), ([0], [2]), ([0], [2]))

    np.testing.assert_array_equal(got, [[2.5]])


def test_empty_blocks_and_all_nan_blocks_are_nan() -> None:
    values = np.array([[np.nan, 1.0]])

    got = triangular.span_mean(values, ([0], [1]), ([0, 1, 0], [1, 0, 2]))

    np.testing.assert_array_equal(got, [[np.nan, np.nan, 1.0]])


def test_large_grids_match_reference() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(600, 600)).astype(np.float32)
    starts = np.arange(300) * 2
    spans = (starts, np.full(300, 2))

    got = triangular.span_mean(values, spans, spans)

    want = values.astype(np.float64).reshape(300, 2, 300, 2)
    want = ((want[:, 0, :, 0] + want[:, 0, :, 1]) + want[:, 1, :, 0]) + want[:, 1, :, 1]
    np.testing.assert_array_equal(got, want / 4)


@pytest.mark.parametrize(
    ("rows", "cols"),
    [
        (([0], [3]), ([0], [1])),
        (([-1], [1]), ([0], [1])),
        (([0], [-1]), ([0], [1])),
        (([0], [1]), ([0, 1], [1])),
    ],
)
def test_rejects_spans_outside_the_grid(
    rows: tuple[list[int], list[int]], cols: tuple[list[int], list[int]]
) -> None:
    with pytest.raises(ValueError, match=r"span|differ"):
        triangular.span_mean(np.zeros((2, 2)), rows, cols)


def test_rejects_non_2d_values() -> None:
    with pytest.raises(ValueError, match="2-D"):
        triangular.span_mean(np.zeros(3), ([0], [1]), ([0], [1]))
