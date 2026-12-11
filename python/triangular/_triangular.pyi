import numpy as np
import numpy.typing as npt

def delaunay(points: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]: ...
def convex_hull(points: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]: ...
def quadmesh_mean(
    values: npt.NDArray[np.float32 | np.float64],
    x: npt.NDArray[np.float32 | np.float64],
    y: npt.NDArray[np.float32 | np.float64],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    width: int,
    height: int,
) -> npt.NDArray[np.float64]: ...
def quadmesh_curvilinear(
    values: npt.NDArray[np.float32 | np.float64],
    x: npt.NDArray[np.float32 | np.float64],
    y: npt.NDArray[np.float32 | np.float64],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    width: int,
    height: int,
    first: bool,
) -> npt.NDArray[np.float64]: ...
def encode_png_rgba(rgba: npt.NDArray[np.uint8]) -> bytes: ...
