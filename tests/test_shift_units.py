"""Check physical translation and sampling when equal-size maps have different voxel sizes."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from chimerax.map import volume_from_grid_data
from chimerax.map_data import ArrayGridData

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from src import emalign_cmd, v3


@pytest.mark.parametrize("query_step", [(1., 1., 1.), (1.5, 1., .75), (.8, 1.4, 1.1)])
def test_query_shift_in_angstroms(session, query_step):
    # A linear ramp has an analytic trilinear interpolation at any interior physical point.
    k, j, i = np.indices((32, 32, 32))
    source = (i + 10*j + 100*k).astype(np.float32)
    query_origin = np.array([-1., 2., -4.])
    shift = np.array([1., -2., 3.])
    ref_origin = np.array([2., -1., 1.])
    ref_step = np.array([.9, 1.2, 1.1])
    ref = volume_from_grid_data(ArrayGridData(source.copy(), origin=ref_origin, step=ref_step),
                                session, show_dialog=False)
    query = volume_from_grid_data(ArrayGridData(source, origin=query_origin, step=query_step),
                                  session, show_dialog=False)
    try:
        pose = np.eye(4)
        pose[:3, 3] = shift
        with patch.object(v3, 'coarse_pose', return_value=(pose, [])):
            emalign_cmd.emalign(session, ref, query, refine=False, show_log=False)
        ijk = np.array([[5, 7, 9], [13, 16, 11], [17, 15, 14]])
        query_ijk = (ref_origin + ijk * ref_step - shift - query_origin) / query_step
        expected = query_ijk @ [1., 10., 100.]
        np.testing.assert_allclose(query.full_matrix()[tuple(ijk.T[::-1])], expected, atol=2e-4)
    finally:
        session.models.close([query, ref])
