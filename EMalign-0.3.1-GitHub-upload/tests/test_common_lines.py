"""Compare batched common-line indices with the scalar reference."""
import importlib
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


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


def test_rotation_scores_ignore_unsupported_and_nonfinite_rotations():
    from src.align_projection_2d import _rotation_scores

    # The first of two tied valid rotations should win, as in the original search.
    matrix = np.array([[0., 0.], [np.nan, 1.], [.6, 0.], [.6, .6], [.8, .2], [np.inf, .8]])
    with np.errstate(all="raise"):
        best, peak, mean = _rotation_scores(matrix)
    assert best == 2
    np.testing.assert_allclose([peak, mean], [.6, (.6 + .6 + .5) / 3])


def test_rotation_scores_report_an_unusable_projection():
    from src.align_projection_2d import _rotation_scores

    with np.errstate(all="raise"), pytest.raises(ValueError, match="no rotation"):
        _rotation_scores(np.array([[0., 0.], [np.nan, .9]]))


def test_dc_retry_normalizes_signal_and_leaves_empty_rays_at_zero():
    from src.align_projection_2d import _without_dc

    rays = np.zeros((3, 2, 1), dtype=complex)
    rays[0] = -10
    rays[1:, 0, 0] = [3., 4j]
    with np.errstate(all="raise"):
        ac = _without_dc(rays)
    np.testing.assert_allclose(ac[:, 0, 0], [0., .6, .8j])
    np.testing.assert_array_equal(ac[:, 1, 0], 0.)
    np.testing.assert_array_equal(rays[0], -10.)


@pytest.mark.parametrize("query_dc,signal,expected_retries", [(10., 1., 0), (-10., 1., 1), (-10., 0., 1)])
def test_projection_retries_only_when_unsupported(monkeypatch, query_dc, signal, expected_retries):
    from types import SimpleNamespace
    from src import align_projection_2d as projection

    volume = np.zeros((8, 8, 8))
    image = np.zeros((8, 8, 1))
    rotations = np.eye(3)[:, :, None]
    dc_values = iter([query_dc, 10.])
    def pft(*args):
        rays = np.zeros((4, 360, 1), dtype=complex)
        rays[0], rays[1] = next(dc_values), signal
        return rays, None

    calls = []
    original = projection._without_dc
    def without_dc(rays):
        calls.append(1)
        return original(rays)

    monkeypatch.setattr(projection, "_without_dc", without_dc)
    monkeypatch.setattr(projection, "cryo_pft", pft)
    monkeypatch.setattr(projection, "cryo_project", lambda *args: image)
    monkeypatch.setattr(projection, "common_lines_batched",
                        lambda *args: (np.array([0]), np.array([0]), np.array([1])))
    opts = SimpleNamespace(Nprojs=1, Rots=rotations)
    with np.errstate(all="raise"):
        if signal:
            estimated, _, scores = projection.align_projection(image, volume, [0], 0, opts)
            np.testing.assert_array_equal(estimated, rotations)
            np.testing.assert_allclose(scores, 1.)
        else:
            with pytest.raises(ValueError, match="no rotation"):
                projection.align_projection(image, volume, [0], 0, opts)
    assert len(calls) == 2 * expected_retries


if __name__ == "__main__":
    test_common_lines_match_scalar()
