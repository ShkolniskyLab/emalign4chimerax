"""Check display and actual ChimeraX MRC save/open in physical coordinates."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from chimerax.core.commands import run
from chimerax.geometry import Place, rotation, translation
from chimerax.map import volume_from_grid_data
from chimerax.map_data import ArrayGridData

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from src import emalign_cmd, v3


@pytest.mark.parametrize("refine", [False, True])
@pytest.mark.parametrize("moved_ref,moved_query", [(False, False), (True, False),
                                                    (False, True), (True, True)])
def test_saved_alignment_matches_reference_scene(session, tmp_path, refine, moved_ref, moved_query):
    n = 32
    step = (1.4,) * 3
    origin = (-8., 3., 15.)
    k, j, i = np.indices((n,) * 3)
    peaks = np.array([[8, 12, 16], [21, 15, 8], [18, 21, 22]])
    ref_values = sum(w * np.exp(-((i-x)**2 + (j-y)**2 + (k-z)**2) / 6)
                     for w, (x, y, z) in enumerate(peaks, 1)).astype(np.float32)
    query_values = np.roll(ref_values, 2, axis=2) if refine else ref_values.copy()
    def model(values, start):
        grid = ArrayGridData(values, origin=start, step=step)
        volume = volume_from_grid_data(grid, session, show_dialog=False)
        volume.set_parameters(surface_levels=[0.2])
        return volume

    ref = model(ref_values, origin)
    qry = model(query_values, (2., -4., 7.))
    reopened = None
    try:
        if moved_ref:
            ref.position = translation((4., -6., 2.)) * rotation((1., 2., 3.), 29.)
        if moved_query:
            qry.position = translation((-12., 5., 9.)) * rotation((2., -1., 2.), 42.)
        ref_pose = ref.scene_position.matrix.copy()
        # A known coarse alignment leaves two voxels for the real Fit in Map to recover.
        pose = np.eye(4)
        pose[:3, 3] = np.asarray(ref.data.origin) - qry.data.origin
        with patch.object(v3, 'coarse_pose', return_value=(pose, [])):
            emalign_cmd.emalign(session, ref, qry, refine=refine, show_log=False)

        path = tmp_path / "aligned.mrc"
        run(session, f'save "{path}" models #{qry.id_string} format mrc', log=False)
        reopened = run(session, f'open "{path}" format mrc', log=False)[0]
        points = ref.scene_position * (ref.data.ijk_to_xyz_transform * peaks.astype(float))
        expected = np.arange(1, 4)
        shown = qry.interpolated_values(points, point_xform=Place())
        saved = reopened.interpolated_values(points, point_xform=Place())
        np.testing.assert_allclose(shown, expected, atol=.06)
        np.testing.assert_allclose(saved, shown, atol=1e-5)
        np.testing.assert_array_equal(reopened.full_matrix(), qry.full_matrix())
        shown_grid = qry.scene_position * qry.data.ijk_to_xyz_transform
        saved_grid = reopened.scene_position * reopened.data.ijk_to_xyz_transform
        np.testing.assert_allclose(saved_grid.matrix, shown_grid.matrix, atol=1e-5)
        np.testing.assert_array_equal(ref.scene_position.matrix, ref_pose)
        np.testing.assert_array_equal(ref.full_matrix(), ref_values)
    finally:
        session.models.close([v for v in (reopened, qry, ref) if v is not None])
