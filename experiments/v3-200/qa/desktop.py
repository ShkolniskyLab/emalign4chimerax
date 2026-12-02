"""With the bundle installed, use 'runscript /path/to/qa/desktop.py' in a fresh GUI session."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import map_coordinates
from chimerax.core.commands import run
from chimerax.core.logger import PlainTextLog
from chimerax.geometry import Place, rotation, translation
from Qt.QtWidgets import QApplication, QPushButton


def check(session, data):
    from importlib.metadata import version
    from chimerax.emalign.emalign_gui import EMalignDialog

    assert session.ui.is_gui and session.ui.main_window.isVisible()
    original_scene = translation((-15, 1, -2)) * rotation((1, 3, 2), 48)
    observations = {}

    class MatrixLog(PlainTextLog):
        pose = None

        def log(self, level, msg):
            if msg.startswith('V3 query scene to reference scene'):
                values = np.fromstring(msg.split('\n', 1)[1].replace('[', '').replace(']', ''), sep=' ')
                self.pose = Place(matrix=values.reshape(3, 4))
            return False

    with TemporaryDirectory() as work:
        for entry, refine in [('button', True), ('command', True), ('button', False), ('command', False)]:
            ref = run(session, f'open "{data}/map_ref_2660.mrc"')[0]
            query = run(session, f'open "{data}/map_transformed_2660.mrc"')[0]
            ref.position = translation((4, -9, 2)) * rotation((2, 1, 4), 27)
            query.position = original_scene
            ref_values = ref.full_matrix().copy()
            ref_scene = ref.scene_position.matrix.copy()
            original = query.full_matrix()
            orig_frame = query.scene_position * query.data.ijk_to_xyz_transform
            ref_frame = ref.scene_position * ref.data.ijk_to_xyz_transform
            query.new_region((3, 5, 12), (102, 110, 12), (2, 2, 2), adjust_step=False)
            assert query.region[0][2] == query.region[1][2]
            log = MatrixLog()
            session.logger.add_log(log)
            try:
                if entry == 'button':
                    menu = next(a.menu() for a in session.ui.main_window.tools_menu.actions()
                                if a.text() == 'Volume Data')
                    next(a for a in menu.actions() if a.text() == 'EMalign').trigger()
                    QApplication.processEvents()
                    dialog = EMalignDialog.get_singleton(session, create=False)
                    assert dialog and dialog.tool_window.ui_area.isVisible() and dialog._use_fit_map.value
                    button = next(b for b in dialog.tool_window.ui_area.findChildren(QPushButton)
                                  if b.text().lower() == 'align')
                    assert button.isVisible()
                    assert dialog._ref_map() is ref and dialog._query_map() is query
                    if not refine:
                        dialog._use_fit_map.value = False
                    button.click()
                    dialog.delete()
                else:
                    options = '' if refine else ' refine false'
                    run(session, f'volume emalign #{ref.id_string} queryMap #{query.id_string}{options}')
            finally:
                session.logger.remove_log(log)
            assert log.pose is not None
            np.testing.assert_array_equal(ref.full_matrix(), ref_values)
            np.testing.assert_array_equal(ref.scene_position.matrix, ref_scene)
            path = Path(work) / f'{entry}-{refine}.mrc'
            run(session, f'save "{path}" models #{query.id_string} format mrc')
            reopened = run(session, f'open "{path}"')[0]
            out = reopened.full_matrix()
            assert reopened.data.size == ref.data.size == (128, 128, 128)
            np.testing.assert_allclose(reopened.data.ijk_to_xyz_transform.matrix, ref_frame.matrix, atol=1e-5)
            np.testing.assert_array_equal(out, query.full_matrix())
            pts = np.random.default_rng(114).integers(0, 128, (16_000, 3))
            source = ((log.pose * orig_frame).inverse() * ref_frame) * pts.astype(float)
            expected = map_coordinates(original, source.T[::-1], order=1, prefilter=False)
            error = np.abs(out[tuple(pts.T[::-1])] - expected).max() / np.abs(expected).max()
            assert error < 1e-4, error
            key = f'{entry}-{refine}'
            observations[key] = dict(sha256=hashlib.sha256(out.tobytes()).hexdigest(),
                                     pose=log.pose.matrix.tolist(),
                                     relative_density_error=float(error),
                                     correlation=float(np.corrcoef(out.ravel(), ref.full_matrix().ravel())[0, 1]))
            session.models.close([reopened, query, ref])
    for refine in (True, False):
        assert observations[f'button-{refine}']['pose'] == observations[f'command-{refine}']['pose']
        assert observations[f'button-{refine}']['sha256'] == observations[f'command-{refine}']['sha256']
    assert observations['button-True']['sha256'] != observations['button-False']['sha256']
    assert observations['button-True']['correlation'] > .88
    return dict(bundle=version('ChimeraX-EMalign'), qt=QApplication.platformName(), runs=observations)


if 'session' in globals():
    data_dir = Path(__file__).resolve().parents[3] / 'tests/test_data'
    session.logger.info(json.dumps(check(session, data_dir), indent=2))
