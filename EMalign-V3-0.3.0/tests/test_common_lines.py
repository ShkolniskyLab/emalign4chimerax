"""Compare batched common-line indices with the scalar reference."""
import importlib
from pathlib import Path
import sys
from types import ModuleType

import numpy as np


def test_common_lines_match_scalar():
    package = ModuleType("emalignv2_test_core")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "src")]
    sys.modules[package.__name__] = package
    projection = importlib.import_module(package.__name__ + ".align_projection_2d")
    assert hasattr(projection, "common_lines_batched"), "Missing variant B"
    rotations = projection.genRotationsGrid(12)
    for dtype in (np.float64, np.float32):
        candidates = rotations.astype(dtype)[:, :, ::2]
        for reference in (np.eye(3, dtype=dtype), candidates[:, :, 2].T):
            expected = projection.compute_commonlines_aux(reference, candidates, 360)
            result = projection.common_lines_batched(reference, candidates, 360)
            for actual, original in zip(result, expected):
                np.testing.assert_array_equal(actual, original)
                assert actual.dtype == original.dtype


if __name__ == "__main__":
    test_common_lines_match_scalar()
