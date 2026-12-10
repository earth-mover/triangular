from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from _quadmesh_reference import quadmesh_mean as reference

import triangular

Case = tuple[
    npt.NDArray[np.generic],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    tuple[float, float],
    tuple[float, float],
    int,
    int,
]


def _coords(
    rng: np.random.Generator, n: int, lo: float, hi: float
) -> npt.NDArray[np.floating]:
    if rng.random() < 0.6:
        coords = np.linspace(lo, hi, n)
    else:
        steps = rng.uniform(0.5, 1.5, n)
        coords = lo + (hi - lo) * np.cumsum(steps) / steps.sum()
    coords = coords.astype(np.float32 if rng.random() < 0.5 else np.float64)
    return coords[::-1].copy() if rng.random() < 0.3 else coords


def _case(seed: int) -> Case:
    rng = np.random.default_rng(seed)
    most = 2000 if rng.random() < 0.2 else 300
    ny, nx = (int(v) for v in rng.integers(2, most, size=2))
    x = _coords(rng, nx, -180.0, 180.0)
    y = _coords(rng, ny, -60.0, 85.0)
    values = rng.normal(size=(ny, nx)).astype(
        np.float32 if rng.random() < 0.5 else np.float64
    )
    values[rng.random(values.shape) < 0.1] = np.nan
    width, height = (int(v) for v in rng.choice([1, 17, 64, 256, 512], size=2))
    x0 = float(rng.uniform(-200, 150))
    y0 = float(rng.uniform(-70, 60))
    x_range = (x0, x0 + float(rng.uniform(0.5, 400)))
    y_range = (y0, y0 + float(rng.uniform(0.2, 160)))
    return values, x, y, x_range, y_range, width, height


@pytest.mark.parametrize("seed", range(400))
def test_matches_reference_bit_for_bit(seed: int) -> None:
    case = _case(seed)

    got = triangular.quadmesh_mean(*case)

    np.testing.assert_array_equal(got, reference(*case))


def test_reads_strided_values_and_casts_integers() -> None:
    values = np.arange(48).reshape(6, 8)
    x, y = np.arange(8.0), np.arange(6.0)
    args = (x[::2].copy(), y[::-1].copy(), (-1.0, 8.0), (-1.0, 6.0), 3, 5)

    got = triangular.quadmesh_mean(values[::-1, ::2], *args)

    np.testing.assert_array_equal(got, reference(values[::-1, ::2], *args))


def test_canvas_outside_the_grid_is_nan() -> None:
    got = triangular.quadmesh_mean(
        np.ones((2, 2)), [0.0, 1.0], [0.0, 1.0], (10.0, 11.0), (0.0, 1.0), 4, 4
    )

    assert np.isnan(got).all()


@pytest.mark.parametrize(
    ("values", "x", "y", "size", "match"),
    [
        (np.ones((2, 3)), [0.0, 1.0], [0.0, 1.0], (4, 4), "shape"),
        (np.ones((2, 1)), [0.0], [0.0, 1.0], (4, 4), "at least two"),
        (np.ones((2, 2)), [0.0, np.nan], [0.0, 1.0], (4, 4), "finite"),
        (np.ones((2, 2)), [0.0, 1.0], [0.0, 1.0], (0, 4), "1x1"),
    ],
)
def test_rejects_bad_input(
    values: npt.NDArray[np.float64],
    x: list[float],
    y: list[float],
    size: tuple[int, int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        triangular.quadmesh_mean(values, x, y, (0.0, 1.0), (0.0, 1.0), *size)


def _curvilinear(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    u, v = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    return u + 0.01 * v, v - 0.01 * u


def test_curvilinear_quad_with_a_non_finite_corner_adds_nothing() -> None:
    x, y = _curvilinear(20)
    values = np.random.default_rng(0).normal(size=x.shape)
    args = ((0.0, 20.0), (0.0, 20.0), 20, 20)
    clean = triangular.quadmesh_mean(values, x, y, *args)
    x[10, 10] = np.nan

    got = triangular.quadmesh_mean(values, x, y, *args)

    far = np.ones(got.shape, dtype=bool)
    far[6:15, 6:15] = False
    np.testing.assert_array_equal(got[far], clean[far])
    assert np.isnan(got[10, 10])


def test_curvilinear_reads_strided_values_and_casts_integers() -> None:
    x, y = _curvilinear(12)
    values = np.arange(24 * 12).reshape(24, 12)
    args = ((0.0, 12.0), (0.0, 12.0), 7, 9)

    got = triangular.quadmesh_mean(values[::2], x, y, *args)

    expected = triangular.quadmesh_mean(values[::2].astype(np.float64), x, y, *args)
    np.testing.assert_array_equal(got, expected)


def test_first_keeps_the_earliest_non_nan_cell() -> None:
    x, y = _curvilinear(4)
    values = np.arange(16.0).reshape(4, 4)
    values[0, 0] = np.nan
    args = ((0.0, 4.0), (0.0, 4.0), 1, 1)

    got = triangular.quadmesh_first(values, x, y, *args)

    np.testing.assert_array_equal(got, [[1.0]])


def test_first_rejects_one_dimensional_coordinates() -> None:
    with pytest.raises(ValueError, match="shape of values"):
        triangular.quadmesh_first(
            np.ones((2, 2)), [0.0, 1.0], [0.0, 1.0], (0.0, 1.0), (0.0, 1.0), 4, 4
        )


@pytest.mark.parametrize(
    ("x", "y", "match"),
    [
        (np.zeros((3, 3)), np.zeros((3, 4)), "shape of values"),
        (np.zeros((3, 4)), np.zeros(3), "shape of values"),
        (np.zeros((1, 4)), np.zeros((1, 4)), "at least 2x2"),
    ],
)
def test_curvilinear_rejects_bad_input(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        triangular.quadmesh_mean(np.ones(x.shape), x, y, (0.0, 1.0), (0.0, 1.0), 4, 4)
