import io

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import triangular


def _decode(png: bytes) -> npt.NDArray[np.uint8]:
    with Image.open(io.BytesIO(png)) as im:
        return np.asarray(im.convert("RGBA"))


def _image(height: int, width: int, colors: int, seed: int) -> npt.NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 256, size=(colors, 4), dtype=np.uint8)
    palette[: colors // 3, 3] = 0
    return palette[rng.integers(0, colors, size=(height, width))]


@pytest.mark.parametrize("colors", [1, 2, 17, 255, 256, 257, 5000])
@pytest.mark.parametrize("shape", [(1, 1), (3, 700), (256, 256), (512, 512)])
def test_decodes_to_the_input(colors: int, shape: tuple[int, int]) -> None:
    rgba = _image(*shape, colors, seed=colors)
    np.testing.assert_array_equal(_decode(triangular.encode_png_rgba(rgba)), rgba)


@pytest.mark.parametrize(("colors", "mode"), [(256, "P"), (257, "RGBA")])
def test_uses_a_palette_up_to_256_colours(colors: int, mode: str) -> None:
    rgba = _image(64, 64, colors, seed=0)
    assert len(np.unique(rgba.reshape(-1, 4), axis=0)) == colors
    with Image.open(io.BytesIO(triangular.encode_png_rgba(rgba))) as im:
        assert im.mode == mode


def test_keeps_rgb_of_transparent_pixels() -> None:
    rgba = np.array([[[0, 0, 0, 0], [9, 8, 7, 0], [9, 8, 7, 255], [1, 2, 3, 128]]])
    rgba = rgba.astype(np.uint8)
    np.testing.assert_array_equal(_decode(triangular.encode_png_rgba(rgba)), rgba)


def test_reads_a_non_contiguous_view() -> None:
    rgba = _image(40, 30, 50, seed=1)
    np.testing.assert_array_equal(
        _decode(triangular.encode_png_rgba(rgba[::-1, ::2])), rgba[::-1, ::2]
    )


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 4, 3), np.uint8),
        np.zeros((4, 4, 4), np.float32),
        np.zeros((16, 4), np.uint8),
        np.zeros((0, 4, 4), np.uint8),
    ],
)
def test_rejects_bad_input(bad: npt.NDArray[np.generic]) -> None:
    with pytest.raises(ValueError):
        triangular.encode_png_rgba(bad)
