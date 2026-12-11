import itertools

import numpy as np
import numpy.typing as npt
import pytest

import triangular

pytestmark = pytest.mark.equivalence

Color = tuple[int, int, int, int] | None


def _lookup(
    lut: npt.NDArray[np.uint8], scaled: npt.NDArray[np.float64]
) -> npt.NDArray[np.uint8]:
    """matplotlib's ``Colormap._get_rgba_and_mask`` with ``bytes=True``."""
    n = lut.shape[0] - 3
    xa = np.array(scaled, copy=True)
    xa *= n
    xa[xa == n] = n - 1
    mask_under, mask_over, mask_bad = xa < 0, xa >= n, np.isnan(xa)
    with np.errstate(invalid="ignore"):
        index = xa.astype(int)
    index[mask_under] = n
    index[mask_over] = n + 1
    index[mask_bad] = n + 2
    return lut.take(index, axis=0, mode="clip")


def _reference(
    values: npt.NDArray[np.floating],
    lut: npt.NDArray[np.uint8],
    span: tuple[float, float],
    under: Color,
    over: Color,
    flip: bool,
) -> npt.NDArray[np.uint8]:
    """datashader's ``shade(how="linear")``, then the under/over colours on finite values."""
    data = values.copy()
    mask = np.isnan(data)
    if mask.all():
        rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
    else:
        offset = np.array(span, dtype=data.dtype)[0]
        np.clip(data, span[0], span[1], out=data, where=~mask)
        data -= offset
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            data = np.where(mask, np.nan, data)
            lo, hi = np.where(0, np.nan, [0, span[1] - span[0]])
            scaled = (data - lo) / (hi - lo)
            rgba = _lookup(lut, scaled)
        rgba[..., 3] = np.where(np.isnan(scaled), 0, 255).astype(np.uint8)
    finite = np.isfinite(values)
    if under is not None:
        rgba[finite & (values < span[0])] = under
    if over is not None:
        rgba[finite & (values > span[1])] = over
    return rgba[::-1] if flip else rgba


def _lut(n: int, seed: int) -> npt.NDArray[np.uint8]:
    return np.random.default_rng(seed).integers(0, 256, (n + 3, 4), dtype=np.uint8)


def _values(
    rng: np.random.Generator,
    dtype: type[np.floating],
    span: tuple[float, float],
    shape: tuple[int, int],
) -> npt.NDArray[np.floating]:
    lo, hi = min(span), max(span)
    pad = max(hi - lo, 1.0)
    edges = np.array([lo, hi], dtype=dtype)
    near = np.concatenate(
        [np.nextafter(edges, edges - 1), edges, np.nextafter(edges, edges + 1)]
    )
    special = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0], dtype=dtype)
    pool = np.concatenate(
        [
            rng.uniform(lo - pad, hi + pad, 64).astype(dtype),
            near,
            special,
            np.array(span, dtype=dtype),
        ]
    )
    out = rng.choice(pool, size=shape).astype(dtype)
    out[rng.random(shape) < 0.5] = np.nan
    return out


SPANS = [
    (0.1, 2.0),
    (0.0, 1.0),
    (-5.5, 3.25),
    (0.0999999950, 2.0000001),
    (1.0, 1.0),
    (2.0, 0.1),
    (0.0, 1e-300),
    (-1e30, 1e30),
]
COLORS: list[Color] = [None, (0, 0, 0, 0), (255, 0, 0, 255), (12, 34, 56, 78)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("span", SPANS)
@pytest.mark.parametrize("n", [1, 7, 256])
def test_matches_reference(
    dtype: type[np.floating], span: tuple[float, float], n: int
) -> None:
    rng = np.random.default_rng(n)
    lut = _lut(n, seed=n)
    values = _values(rng, dtype, span, (37, 23))
    for under, over, flip in itertools.product(COLORS, COLORS, [False, True]):
        ours = triangular.shade_linear(
            values, lut, span, under=under, over=over, flip=flip
        )
        np.testing.assert_array_equal(
            ours, _reference(values, lut, span, under, over, flip)
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "fill", [np.nan, 0.5, 0.1, 2.0, -1.0, 5.0, np.inf, -np.inf], ids=repr
)
def test_constant_tiles(dtype: type[np.floating], fill: float) -> None:
    lut = _lut(256, seed=1)
    values = np.full((8, 9), fill, dtype=dtype)
    for under, over in itertools.product(COLORS, COLORS):
        ours = triangular.shade_linear(
            values, lut, (0.1, 2.0), under=under, over=over, flip=True
        )
        np.testing.assert_array_equal(
            ours, _reference(values, lut, (0.1, 2.0), under, over, True)
        )


def test_all_nan_is_zero_even_with_a_bad_colour() -> None:
    lut = np.full((259, 4), 200, dtype=np.uint8)
    out = triangular.shade_linear(np.full((3, 4), np.nan), lut, (0.0, 1.0))
    assert out.shape == (3, 4, 4)
    assert not out.any()


def test_strided_and_other_dtypes() -> None:
    rng = np.random.default_rng(3)
    lut = _lut(256, seed=3)
    base = _values(rng, np.float64, (0.1, 2.0), (40, 30))
    for values in (
        base.T,
        base[::3, 1::2],
        base.astype(np.float16),
        base.astype(">f8"),
    ):
        expected = _reference(
            values.astype(np.float64), lut, (0.1, 2.0), None, (1, 2, 3, 4), True
        )
        ours = triangular.shade_linear(
            values, lut, (0.1, 2.0), over=(1, 2, 3, 4), flip=True
        )
        np.testing.assert_array_equal(ours, expected)


def test_empty() -> None:
    out = triangular.shade_linear(np.empty((0, 5)), _lut(4, seed=0), (0.0, 1.0))
    assert out.shape == (0, 5, 4)


@pytest.mark.parametrize("shape", [(3, 4), (259, 3), (259,)])
def test_rejects_a_malformed_lut(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="lut"):
        triangular.shade_linear(
            np.zeros((2, 2)), np.zeros(shape, dtype=np.uint8), (0.0, 1.0)
        )


def test_rejects_values_that_are_not_2d() -> None:
    with pytest.raises(ValueError, match="2-D"):
        triangular.shade_linear(np.zeros((2, 2, 2)), _lut(4, seed=0), (0.0, 1.0))
