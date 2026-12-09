"""Exercise the registered command with real ChimeraX models and ordinary MRC save."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from chimerax.core.commands import run
from chimerax.core.errors import UserError
from chimerax.geometry import Place, rotation, translation
from chimerax.map import volume_from_grid_data
from chimerax.map_data import ArrayGridData

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from src import emalign_cmd


@pytest.fixture(scope='module', autouse=True)
def register_command(session):
    emalign_cmd.register_emalign_command(session.logger)


def model(session, values, origin=(0., 0., 0.), step=(1., 1., 1.), **kw):
    grid = ArrayGridData(values, origin=origin, step=step, **kw)
    return volume_from_grid_data(grid, session, show_dialog=False)


@pytest.mark.parametrize('refine', [False, True])
def test_v3_saved_reflected_density(session, tmp_path, refine):
    # Four different-sized peaks in a handed arrangement, with a displaced query header.
    n = 40
    k, j, i = np.indices((n,) * 3)
    peaks = [(10, 12, 16), (26, 15, 8), (18, 28, 26), (13, 8, 31)]
    ref_values = sum((a+1) * np.exp(-((i-x)**2/8 + (j-y)**2/6 + (k-z)**2/11))
                     for a, (x, y, z) in enumerate(peaks)).astype(np.float32)
    step = (1.25, 1.5, 1.75)
    ref = model(session, ref_values, (-7., 11., 5.), step,
                rotation=tuple(map(tuple, rotation((1, 2, 3), 21).matrix[:, :3])))
    query = model(session, ref_values[:, :, ::-1].copy(), (130., -240., 13.), step,
                  rotation=tuple(map(tuple, rotation((0, 1, 1), -32).matrix[:, :3])))
    reopened = None
    try:
        ref.position = translation((5., -3., 11.)) * rotation((2, 1, 2), 37.)
        query.position = translation((-4., 22., 5.)) * rotation((1, 3, 2), 51.)
        # A cropped, strided display must still save the entire native grid.
        query.rendering_options.limit_voxel_count = False
        query.new_region((3, 5, 12), (n-2, n-3, 12), (2, 2, 2), adjust_step=False)
        ref_scene = ref.scene_position.matrix.copy()
        option = '' if refine else ' refine false'
        run(session, f'volume emalign #{ref.id_string} queryMap #{query.id_string}{option}')
        path = tmp_path / 'aligned.mrc'
        run(session, f'save "{path}" models #{query.id_string} format mrc')
        reopened = run(session, f'open "{path}" format mrc')[0]
        assert reopened.data.size == ref.data.size
        assert tuple(query.region[2]) == (2, 2, 2)
        ref_grid = ref.scene_position * ref.data.ijk_to_xyz_transform
        points = ref_grid * np.asarray(peaks, dtype=float)
        for vol in (query, reopened):
            grid = vol.scene_position * vol.data.ijk_to_xyz_transform
            np.testing.assert_allclose(grid.matrix, ref_grid.matrix, atol=1e-5)
            np.testing.assert_allclose(vol.interpolated_values(points, point_xform=Place(), step=1),
                                       np.arange(1, 5), atol=.15)
        np.testing.assert_array_equal(query.full_matrix(), reopened.full_matrix())
        np.testing.assert_array_equal(ref.full_matrix(), ref_values)
        np.testing.assert_array_equal(ref.scene_position.matrix, ref_scene)
    finally:
        session.models.close([v for v in (ref, query, reopened) if v is not None])


@pytest.mark.parametrize('refine', [False, True])
@pytest.mark.parametrize('variant', ['smaller box', 'larger box', 'coarser voxels'])
def test_different_box_and_voxel_sizes(session, tmp_path, refine, variant):
    # 0.1.3 aligned maps with different grid and voxel sizes; V3 must too.
    peaks = [(10, 12, 16), (26, 15, 8), (18, 28, 26), (13, 8, 31)]
    n, ref_step = 40, np.array([1., 1., 1.])

    def density(m, step, origin):
        k, j, i = np.indices((m,) * 3)
        x, y, z = (origin[a] + step * idx for a, idx in enumerate((i, j, k)))
        return sum((a + 1) * np.exp(-((x-px)**2/8 + (y-py)**2/6 + (z-pz)**2/11))
                   for a, (px, py, pz) in enumerate(peaks)).astype(np.float32)
    m, q_step, q_origin = {'smaller box': (32, 1., np.array([4., 4., 4.])),
                           'larger box': (52, 1., np.array([-6., -6., -6.])),
                           'coarser voxels': (30, 4 / 3, np.zeros(3))}[variant]
    ref_values = density(n, 1., np.zeros(3))
    ref = model(session, ref_values, (0., 0., 0.), tuple(ref_step))
    q_values = density(m, q_step, q_origin)
    query = model(session, q_values[:, :, ::-1].copy(), tuple(q_origin), (q_step,) * 3)
    try:
        query.position = translation((-4., 6., 3.)) * rotation((1, 3, 2), 41.)
        # A displayed surface contour, as in the GUI: Fit in Map uses it as the envelope.
        run(session, f'volume #{query.id_string} style surface level 0.5')
        option = '' if refine else ' refine false'
        run(session, f'volume emalign #{ref.id_string} queryMap #{query.id_string}{option}')
        assert query.data.size == ref.data.size
        grid = query.scene_position * query.data.ijk_to_xyz_transform
        ref_grid = ref.scene_position * ref.data.ijk_to_xyz_transform
        np.testing.assert_allclose(grid.matrix, ref_grid.matrix, atol=1e-5)
        # A perfect alignment returns the query's own trilinear values at the reference peaks.
        from scipy.ndimage import map_coordinates
        points = np.asarray(peaks, dtype=float)
        expected = map_coordinates(q_values, ((points - q_origin) / q_step)[:, ::-1].T, order=1)
        np.testing.assert_allclose(query.interpolated_values(points, point_xform=Place(), step=1),
                                   expected, atol=.15)
        path = tmp_path / 'aligned.mrc'
        run(session, f'save "{path}" models #{query.id_string} format mrc')
        reopened = run(session, f'open "{path}" format mrc')[0]
        np.testing.assert_array_equal(query.full_matrix(), reopened.full_matrix())
        session.models.close([reopened])
        np.testing.assert_array_equal(ref.full_matrix(), ref_values)
    finally:
        session.models.close([ref, query])


@pytest.mark.parametrize('method', ['fitmap', 'smooth'])
def test_refinement_calls_chimerax_fit_in_map(session, method):
    # As in 0.1.x, "Refine with Fit in Map" (the default) runs ChimeraX Fit in Map with the same options;
    # the hidden refineMethod smooth keeps the reduced-grid refinement and must not call it.
    from chimerax.map_fit import fitcmd
    peaks = [(10, 12, 16), (26, 15, 8), (18, 28, 26), (13, 8, 31)]
    k, j, i = np.indices((40,) * 3)
    values = sum((a + 1) * np.exp(-((i-x)**2/8 + (j-y)**2/6 + (k-z)**2/11))
                 for a, (x, y, z) in enumerate(peaks)).astype(np.float32)
    ref = model(session, values)
    query = model(session, values[:, :, ::-1].copy(), (3., -2., 5.))
    try:
        query.position = translation((-4., 6., 3.)) * rotation((1, 3, 2), 41.)
        run(session, f'volume #{query.id_string} style surface level 0.5')
        option = '' if method == 'fitmap' else ' refineMethod smooth'
        with patch.object(fitcmd, 'fit_map_in_map', wraps=fitcmd.fit_map_in_map) as fit:
            run(session, f'volume emalign #{ref.id_string} queryMap #{query.id_string}{option}')
        if method == 'fitmap':
            assert fit.call_count == 1
            kw = fit.call_args.kwargs
            assert (kw['metric'], kw['envelope'], kw['max_steps']) == ('correlation', True, 2000)
        else:
            fit.assert_not_called()
        np.testing.assert_allclose(query.scene_position.matrix, Place().matrix, atol=1e-12)
        grid = query.scene_position * query.data.ijk_to_xyz_transform
        np.testing.assert_allclose(grid.matrix, (ref.scene_position * ref.data.ijk_to_xyz_transform).matrix,
                                   atol=1e-5)
        np.testing.assert_allclose(query.interpolated_values(np.asarray(peaks, float), point_xform=Place(), step=1),
                                   np.arange(1, 5), atol=.15)
    finally:
        session.models.close([ref, query])


@pytest.mark.parametrize('bad', ['shape', 'nan', 'constant', 'skew'])
def test_reject_invalid_before_replacing_query(session, bad):
    ref_data = np.arange(32**3, dtype=np.float32).reshape((32,) * 3)
    query_data = ref_data.copy()
    if bad == 'shape':
        query_data = query_data[:24]
    elif bad == 'nan':
        query_data[5, 5, 5] = np.nan
    elif bad == 'constant':
        query_data.fill(0)
    angles = (90., 90., 75.) if bad == 'skew' else (90., 90., 90.)
    ref = model(session, ref_data)
    query = model(session, query_data, cell_angles=angles)
    try:
        query.position = translation((1., 2., 3.))
        original_grid = query.data
        original_pose = query.scene_position.matrix.copy()
        with pytest.raises(UserError):
            run(session, f'volume emalign #{ref.id_string} queryMap #{query.id_string}')
        assert query.data is original_grid
        np.testing.assert_array_equal(query.scene_position.matrix, original_pose)
    finally:
        session.models.close([ref, query])


def test_command_defaults_and_migration(session):
    values = np.arange(16**3, dtype=np.float32).reshape((16,) * 3)
    ref, query = (model(session, values.copy()) for _ in range(2))
    original = query.data
    query.position = translation((1., 2., 3.))
    original_pose = query.scene_position.matrix.copy()
    command = f'volume emalign #{ref.id_string} queryMap #{query.id_string}'
    try:
        with patch.object(emalign_cmd, '_emalign_v3') as solve:
            run(session, command)
            assert solve.call_args.args[-1] is True
            run(session, command + ' refine false')
            assert solve.call_args.args[-1] is False
            run(session, command + ' refine true')
            assert solve.call_args.args[-1] is True
            solve.reset_mock()
            for suffix in ('method v2', 'method v3', 'downsample 64', 'projections 25',
                           'mask false', 'mask true'):
                with pytest.raises(UserError, match='volume emalign #1 queryMap #2'):
                    run(session, command + ' ' + suffix)
            with pytest.raises(UserError, match='volume emalign #1 queryMap #2'):
                run(session, f'volume emalign #{ref.id_string} none 25 queryMap #{query.id_string}')
            solve.assert_not_called()
        assert query.data is original
        np.testing.assert_array_equal(query.scene_position.matrix, original_pose)
    finally:
        session.models.close([ref, query])


def test_gui_dispatches_fit_checkbox(session, monkeypatch):
    from Qt.QtWidgets import QApplication, QFrame, QPushButton
    from src import emalign_gui
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    values = np.arange(16**3, dtype=np.float32).reshape((16,) * 3)
    ref, query = (model(session, values.copy()) for _ in range(2))
    ref.display = query.display = False
    try:
        with patch.object(emalign_gui, 'MainToolWindow') as window:
            parent = QFrame()
            window.return_value.ui_area = parent
            dialog = emalign_gui.EMalignDialog(session, 'EMalign')
            assert dialog._ref_map() is ref
            assert dialog._query_map() is query
            align = next(b for b in parent.findChildren(QPushButton) if b.text() == 'align')
            with patch.object(emalign_gui, 'emalign') as dispatch:
                assert not hasattr(dialog, '_method')
                assert not hasattr(dialog, '_masking')
                assert dialog._use_fit_map.value
                align.click()
                dispatch.assert_called_once_with(session, ref, query, refine=True, show_log=False)
                dialog._use_fit_map.value = False
                align.click()
                dispatch.assert_called_with(session, ref, query, refine=False, show_log=False)
            dialog.delete()
    finally:
        session.models.close([ref, query])


@pytest.mark.parametrize('n_maps', [0, 1])
def test_gui_requires_two_different_maps(session, monkeypatch, n_maps):
    from Qt.QtWidgets import QApplication, QFrame
    from src import emalign_gui
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    volumes = [model(session, np.zeros((4, 4, 4), np.float32)) for _ in range(n_maps)]
    try:
        with patch.object(emalign_gui, 'MainToolWindow') as window:
            window.return_value.ui_area = QFrame()
            dialog = emalign_gui.EMalignDialog(session, 'EMalign')
            with patch.object(emalign_gui, 'emalign') as dispatch:
                dialog._emalign()
                dispatch.assert_not_called()
                expected = ('The reference map must be different from the query map.' if n_maps
                            else 'Choose map to align to the reference map.')
                assert dialog._status_label.text() == expected
            dialog.delete()
    finally:
        session.models.close(volumes)
