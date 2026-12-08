"""Regression checks for carrying both EMalign estimates between grids."""
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

experiment = Path(__file__).resolve().parents[1] / 'experiments/v3-200'
with patch.object(sys, 'path', [str(experiment), *sys.path]):
    from solver import v3
volumes = importlib.import_module(f'{v3.__package__}.align_volumes_3d')
solver = importlib.import_module(f'{v3.__package__}.v3_solver')


def test_keeps_best_of_each_hand_across_existing_retries(monkeypatch):
    # A different attempt supplies the best reflected seed and the legacy winner.
    monkeypatch.setattr(volumes, 'calculate_chimerax_correlation', lambda *a, **k: 1.)
    monkeypatch.setattr(volumes, 'genRotationsGrid', lambda n: np.zeros((3, 3, 10)))
    monkeypatch.setattr(volumes, 'fast_alignment_3d', lambda *a, **k: (None, None))
    scores = [(.5, .4), (.3, .8), (.9, .6), (.7, .7)]

    def run(both):
        attempts = iter(enumerate(scores))

        def candidates(*args):
            index, pair = next(attempts)
            return [(np.eye(3), [index, 0, 0], hand, s) for hand, s in enumerate(pair)]

        monkeypatch.setattr(volumes, '_alignment_candidates', candidates)
        return volumes.align_ds_volumes(None, None, return_both=both)

    first, second = run(True)
    assert first[1:] == ([2, 0, 0], 0, .9)
    assert second[1:] == ([1, 0, 0], 1, .8)
    assert run(False)[1:] == first[1:]


def test_losing_coarse_hand_can_win_fine_grid_without_reseed(monkeypatch):
    calls = []
    direct, mirrored = np.eye(3), np.eye(3)
    shifts = ([2, -1, 3], [-1, 3, -2])

    def estimate(ref, query, **kwargs):
        calls.append(ref.shape)
        assert ref.shape == query.shape == (64,) * 3 and kwargs['return_both']
        return [(direct, shifts[0], 0, .9), (mirrored, shifts[1], 1, .8)]

    monkeypatch.setattr(volumes, 'align_ds_volumes', estimate)
    seen = {}

    def score(query, qo, qs, pts, target, pose):
        side = len(query)
        seen.setdefault(side, []).append(pose.copy())
        sign = np.linalg.det(pose[:3, :3])
        return pose, sign if side == 100 else -sign

    monkeypatch.setattr(solver, '_refine', score)
    # Isolate both EMalign seeds and make the fresh, final ranking prefer the reflection.
    monkeypatch.setattr(v3, 'extra_starts', lambda *args: ([], 0, {}))
    monkeypatch.setattr(solver, '_coefficient', lambda q, qo, qs, pts, target, pose:
                        -np.linalg.det(pose[:3, :3]))
    # Exclude competing axes starts to isolate the two EMalign candidates.
    def no_axes(*args):
        raise ValueError('axes disabled for this test')

    monkeypatch.setattr(solver, '_moments', no_axes)
    side = 128
    ref = np.indices((side,) * 3, dtype=np.float32)[0]
    ref_grid = ref, np.array([3., -2., 1.]), np.ones(3)
    query_grid = ref, np.array([-1., 2., 3.]), np.ones(3)
    winner, _ = v3.coarse_pose(ref_grid, query_grid, None, {})
    center = (side - 1) / 2
    expected = []
    for rotation, shift in zip((direct, np.diag([1., 1., -1.])), shifts):
        translation = ref_grid[1] + center - rotation @ (query_grid[1] + center) - 2*np.array(shift)
        expected.append(solver._pose(rotation, translation))
    assert calls == [(64,) * 3]
    for visited in seen.values():
        for candidate in expected:
            assert any(np.allclose(p, candidate) for p in visited)
    assert set(seen) == {100, 128}
    np.testing.assert_allclose(winner, expected[1])
