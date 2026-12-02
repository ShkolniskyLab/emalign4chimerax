"""Physical grids and data-derived refinement in the portable V3 path."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

EXPERIMENT = Path(__file__).resolve().parents[1] / 'experiments/v3-200'
with patch.object(sys, 'path', [str(EXPERIMENT), *sys.path]):
    from render import GPU
    from solver import v3


def test_reduction_preserves_physical_cell_edges_and_mass():
    xyz = np.arange(11**3, dtype=np.float32).reshape((11,) * 3)
    origin, step = np.array([3., 10., -7.]), np.array([.5, 1., 2.])
    with ThreadPoolExecutor(2) as pool:
        reduced, ro, rs = v3.working_grid((xyz, origin, step), 7, pool)
    assert reduced.shape == (7,) * 3
    np.testing.assert_allclose(reduced.mean(), xyz.mean(), rtol=1e-6)
    np.testing.assert_allclose(ro - rs / 2, origin - step / 2)
    np.testing.assert_allclose(ro + 6.5 * rs, origin + 10.5 * step)


def test_render_uses_both_grids_and_original_density():
    n = 14
    xyz = np.indices((n,) * 3)
    q = (xyz[0] + 2 * xyz[1] + 3 * xyz[2]).astype(np.float32)
    r = np.zeros_like(q)
    qs = np.array([1., 2., 3.])
    rs = qs / 2
    qo, ro = np.array([5., 8., 3.]), np.array([-6., 2., 9.])
    p = np.eye(4)
    p[:3, 3] = ro - qo
    with ThreadPoolExecutor(2) as pool:
        out = v3.render_array((q, qo, qs), (r, ro, rs), p, pool)
    np.testing.assert_allclose(out.T, q / 2)
    assert out.dtype == np.float32


def test_smooth_fit_uses_actual_query_level_and_composes_correction(monkeypatch):
    rng = np.random.default_rng(419)
    r = rng.normal(size=(24,) * 3).astype(np.float32)
    q = (10 + r * 3).astype(np.float32)
    ro, qo, step = np.array([.2, 2., -1.]), np.array([-3., 1., 4.]), np.array([.9, 1.7, 2.1])
    initial = np.eye(4)
    initial[:3, 3] = ro - qo + [1., 0., 0.]
    fix = np.eye(4)
    fix[:2, :2] = [[0., -1.], [1., 0.]]
    monkeypatch.setattr(v3, 'solve', lambda *a, **k: [dict(start='identity', score=.8, pose=initial, warnings=[])])
    smooth_ref, smooth_q = [gaussian_filter(v, 4 / step) for v in (r, q)]
    with ThreadPoolExecutor(2) as pool:
        def fit(ref_grid, moved, levels, session):
            np.testing.assert_array_equal(ref_grid[0], smooth_ref)
            np.testing.assert_allclose(levels, [np.quantile(v, .985) for v in (smooth_ref, smooth_q)])
            expected = v3.render_array((smooth_q, qo, step), ref_grid, initial, pool)
            np.testing.assert_allclose(moved, expected)
            return fix, dict(correlation=.9)
        monkeypatch.setattr(v3, 'fit_on_grid', fit)
        pose, messages = v3.align_pose((r, ro, step), (q, qo, step), pool)
    np.testing.assert_array_equal(pose, fix @ initial)
    assert any("120" in m for m in messages)


@pytest.mark.parametrize('issue', ['constant', 'nan', 'step', 'unequal', 'rectangular'])
def test_invalid_data_fails_before_solving(issue):
    r = np.arange(8**3, dtype=np.float32).reshape((8,) * 3)
    q = r.copy()
    step = np.ones(3)
    if issue == 'constant':
        q.fill(1.)
    elif issue == 'nan':
        q[0, 0, 0] = np.nan
    elif issue == 'step':
        step[1] = 0.
    elif issue == 'unequal':
        q = q[1:, 1:, 1:]
    else:
        q = q[1:]
    with ThreadPoolExecutor(1) as pool, pytest.raises(ValueError):
        v3.align_pose((r, np.zeros(3), np.ones(3)), (q, np.zeros(3), step), pool)


def test_cli_exposes_exclusive_smooth_fit_mode():
    script = EXPERIMENT / 'align.py'
    result = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--smooth-fit' in result.stdout
    conflict = subprocess.run([sys.executable, str(script), 'r', 'q', 'out', '--fit', '1', '2', '--smooth-fit'],
                              capture_output=True, text=True)
    assert conflict.returncode == 2
    assert 'not allowed' in conflict.stderr


def test_reports_top_two_sampled_ncc_scores(monkeypatch):
    xyz = np.arange(9**3, dtype=np.float32).reshape((9,) * 3)
    grid = xyz, np.zeros(3), np.ones(3)
    monkeypatch.setattr(v3, 'solve', lambda *a, **k: [
        dict(start='axes1', score=.97, pose=np.eye(4), warnings=[]),
        dict(start='identity', score=.82, pose=np.eye(4), warnings=[])])
    with ThreadPoolExecutor(1) as pool:
        _, messages = v3.align_pose(grid, grid, pool, refine=False)
    assert any('axes1' in m and '0.970' in m and '0.150' in m for m in messages)


@pytest.mark.parametrize('kwargs,reason', [
    ({'extensions': ''}, 'double'),
    ({'global_mem_size': 1500}, 'memory'),
])
def test_gpu_checks_device_limits_before_allocating(kwargs, reason, monkeypatch):
    from types import SimpleNamespace
    specs = dict(name='GPU', vendor='NVIDIA', type=4, extensions='cl_khr_fp64',
                 max_mem_alloc_size=10000, global_mem_size=20000)
    specs.update(kwargs)
    device = SimpleNamespace(**specs)
    cl = SimpleNamespace(device_type=SimpleNamespace(GPU=4), Context=Mock(),
                         get_platforms=lambda: [SimpleNamespace(get_devices=lambda: [device])])
    monkeypatch.setitem(sys.modules, 'pyopencl', cl)
    with pytest.raises(ValueError, match=reason):
        GPU(np.zeros((8,) * 3, np.float32), 4)
    cl.Context.assert_not_called()


def test_private_fit_preserves_chimerax_fit_history(session):
    from chimerax.map_fit.move import position_history

    xyz = np.indices((16,) * 3, dtype=float)
    density = np.exp(-np.sum((xyz - np.array([7., 8., 9.])[:, None, None, None])**2, axis=0)/6).astype(np.float32)
    history = list(position_history.positions)
    before = position_history.cur_position
    pose, stats = v3.fit_on_grid((density, np.zeros(3), np.ones(3)), density.T, [.2, .2], session)
    assert stats['correlation'] > .999
    np.testing.assert_allclose(pose, np.eye(4), atol=1e-5)
    assert position_history.positions == history and position_history.cur_position == before

@pytest.mark.parametrize('allocation_fails', [False, True])
def test_opencl_driver_decides_single_allocation_limit(monkeypatch, allocation_fails):
    from types import SimpleNamespace

    cl = MagicMock()
    device = SimpleNamespace(name='GPU', vendor='NVIDIA', type=4, extensions='cl_khr_fp64',
                             max_mem_alloc_size=1024, global_mem_size=10000)
    cl.device_type.GPU = 4
    cl.get_platforms.return_value = [SimpleNamespace(get_devices=lambda: [device])]
    cl.Error = RuntimeError
    monkeypatch.setitem(sys.modules, 'pyopencl', cl)
    if allocation_fails:
        cl.Buffer.side_effect = RuntimeError('allocation failed')
        with pytest.raises(RuntimeError, match='1024'):
            GPU(np.zeros((8,) * 3, np.float32), 4)
    else:
        assert GPU(np.zeros((8,) * 3, np.float32), 4).name == 'GPU'
    assert cl.Buffer.called


def test_cli_fit_needs_no_chimerax_session(monkeypatch):
    import chimerax.core
    monkeypatch.setattr(chimerax.core, 'get_minimal_test_session',
                        Mock(side_effect=AssertionError('CLI started a ChimeraX test session')))
    xyz = np.zeros((8, 8, 8), np.float32)
    xyz[2:5, 3:5, 1:5] = 2.
    pose, stats = v3.fit_on_grid((xyz, np.ones(3), np.ones(3)), xyz.T, [1., 1.], None)
    assert stats['correlation'] > .999
    np.testing.assert_allclose(pose, np.eye(4), atol=1e-5)
