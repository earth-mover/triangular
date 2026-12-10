import numpy as np
import numpy.typing as npt

def delaunay(points: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]: ...
def convex_hull(points: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]: ...
def span_mean(
    values: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    row_first: npt.NDArray[np.int64],
    row_count: npt.NDArray[np.int64],
    col_first: npt.NDArray[np.int64],
    col_count: npt.NDArray[np.int64],
    column_major: bool,
) -> npt.NDArray[np.float64]: ...
