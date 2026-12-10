from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import CORPUS_DIR, IS_REFERENCE

import triangular

QUADMESH_DIR = CORPUS_DIR / "quadmesh"

pytestmark = [
    pytest.mark.equivalence,
    pytest.mark.skipif(IS_REFERENCE, reason="triangle has no quadmesh_mean"),
]


def _cases() -> list[dict[str, object]]:
    manifest = QUADMESH_DIR / "manifest.json"
    if not manifest.exists():
        return []
    return json.loads(manifest.read_text())["cases"]


@pytest.mark.parametrize("case", _cases(), ids=lambda case: str(case["name"]))
def test_matches_datashader(case: dict[str, object]) -> None:
    with np.load(QUADMESH_DIR / str(case["file"])) as data:
        values, x, y, expected = (data[k] for k in ("values", "x", "y", "expected"))
    x_range, y_range = case["x_range"], case["y_range"]
    assert isinstance(x_range, list) and isinstance(y_range, list)

    regrid = {"mean": triangular.quadmesh_mean, "first": triangular.quadmesh_first}
    got = regrid[str(case.get("reduction", "mean"))](
        values,
        x,
        y,
        (x_range[0], x_range[1]),
        (y_range[0], y_range[1]),
        int(str(case["width"])),
        int(str(case["height"])),
    )

    np.testing.assert_array_equal(got, expected)
