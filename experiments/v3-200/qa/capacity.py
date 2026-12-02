"""1,000³ desktop capacity check on a centered, zero-padded EMD-75687-large pair.

Prepare two uncompressed MRC inputs in a new directory on a disk with 14 GB free:
  python capacity.py REFERENCE_800 QUERY_800 NEW_DIRECTORY
Use the EMD-75687 deposited first half and transformed second half ('large',
XYZ Euler -48,27,-66 degrees and shift 16.25,-11.5,-20.75 original voxels).
In the isolated ChimeraX containing the candidate bundle, run:
  runscript /absolute/path/capacity.py /absolute/path/NEW_DIRECTORY
The run writes aligned.mrc and capacity.json in that directory.
"""
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation


def prepare(inputs, directory):
    import mrcfile
    directory.mkdir(exist_ok=False, parents=True)
    for name, source in zip(('ref', 'query'), inputs):
        with mrcfile.mmap(source) as src, mrcfile.new_mmap(
                directory / f'{name}.mrc', shape=(1000,)*3, mrc_mode=2, fill=0) as dest:
            assert src.data.shape == (800,)*3
            assert tuple(src.header[field] for field in ('mapc', 'mapr', 'maps')) == (1, 2, 3)
            assert tuple(src.header[field] for field in ('nxstart', 'nystart', 'nzstart')) == (0, 0, 0)
            assert not any(bytes(label).startswith(b'Chimera rotation:') for label in src.header.label)
            assert np.allclose(src.header.cellb.tolist(), 90)
            step = np.array(src.voxel_size.tolist())
            dest.voxel_size = tuple(step)
            dest.header.origin = tuple(np.array(src.header.origin.tolist()) - 100*step)
            for z in range(0, 800, 8):
                dest.data[z+100:z+108, 100:900, 100:900] = src.data[z:z+8]


def check(session, directory):
    import gc
    from importlib.metadata import version
    from unittest.mock import patch
    from Qt.QtWidgets import QPushButton
    from chimerax.core.commands import run
    from chimerax.emalign import emalign_gui

    def peak_gib():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    aligned_file = directory / 'aligned.mrc'
    results_file = directory / 'capacity.json'
    if aligned_file.exists() or results_file.exists():
        raise FileExistsError('Use fresh output paths')
    ref, query = [run(session, f'open "{directory / name}.mrc"', log=False)[0]
                  for name in ('ref', 'query')]
    assert ref.data.size == query.data.size == (1000,)*3
    dialog = emalign_gui.show_emalign_dialog(session)
    dialog._ref_map_menu.value = ref
    dialog._query_map_menu.value = query
    assert dialog._use_fit_map.value and not hasattr(dialog, '_method')
    button = next(b for b in dialog.tool_window.ui_area.findChildren(QPushButton)
                  if b.text().lower() == 'align')
    step = np.array(ref.data.step)
    origin = np.array(ref.data.origin)
    geometry = ref.data.ijk_to_xyz_transform.matrix.copy()
    before = query.region
    t = time.monotonic()
    with patch.object(session.logger, 'info', wraps=session.logger.info) as logger:
        button.click()
        msg = next(str(call.args[0]) for call in logger.call_args_list
                   if 'V3 query scene to reference scene' in str(call.args[0]))
    alignment_seconds = time.monotonic()-t
    first_frame_seconds = None
    if session.ui.is_gui:
        session.main_view.redraw_needed = True
        if session.update_loop.draw_new_frame():
            first_frame_seconds = time.monotonic()-t
    alignment_peak = peak_gib()
    assert tuple(query.region[0]) == (0, 0, 0) and tuple(query.region[1]) == (999, 999, 999)
    a = np.fromstring(msg.split('\n', 1)[1].replace('[',' ').replace(']',' '),
                      sep=' ').reshape(3, 4)

    t = time.monotonic()
    run(session, f'save "{aligned_file}" models #{query.id_string} format mrc', log=False)
    save_seconds = time.monotonic()-t
    assert aligned_file.stat().st_size == 4 * 1000**3 + 1024
    rng = np.random.default_rng(2991)
    # Half the samples cover the full padded volume, half the original observations.
    idx = np.vstack((rng.integers(0,1000,(8000,3)), rng.integers(100,900,(8000,3))))
    displayed = query.full_matrix()[tuple(idx.T[::-1])].copy()
    session.models.close([query, ref])
    del query, ref
    gc.collect()
    t = time.monotonic()
    reopened = run(session, f'open "{aligned_file}" format mrc', log=False)[0]
    assert reopened.data.size == (1000,)*3
    np.testing.assert_allclose(reopened.data.ijk_to_xyz_transform.matrix, geometry, atol=1e-5)
    data = reopened.full_matrix()[tuple(idx.T[::-1])].copy()
    reopen_seconds = time.monotonic()-t
    np.testing.assert_array_equal(data, displayed)
    session.models.close([reopened])
    del reopened
    gc.collect()
    # prepare() emits standard float32 MRC with a 1024-byte header and no extension.
    original = np.memmap(directory/'query.mrc', mode='r', dtype=np.float32, offset=1024,
                         shape=(1000,)*3)
    points = (idx*step+origin-a[:,3]) @ a[:,:3]
    expected = map_coordinates(original, ((points-origin)/step).T[::-1], order=1, prefilter=False)
    del original
    rel = float(np.max(np.abs(data-expected)) / np.max(np.abs(expected)))
    assert rel < 1e-4, rel
    pivot = origin + 499.5*step
    offsets = np.stack(np.meshgrid(*([np.linspace(-.25,.25,9)]*3), indexing='ij'),axis=-1).reshape(-1,3)
    ref_pts = pivot + offsets[np.linalg.norm(offsets,axis=1)<=.25]*800*step
    rot = Rotation.from_euler('xyz',[-48,27,-66],degrees=True).as_matrix()
    qry_pts = (ref_pts-pivot) @ rot.T+pivot+np.array([16.25,-11.5,-20.75])*step
    rms = float(np.sqrt(np.mean(np.sum((qry_pts@a[:,:3].T+a[:,3]-ref_pts)**2,axis=1))))
    assert rms <= 3 and np.linalg.det(a[:,:3])>0, rms
    row = dict(case='EMD-75687-large padded from 800 to 1000', shape=[1000]*3,
               bundle_version=version('ChimeraX-EMalign'), query_to_reference_xyz_A=a.tolist(),
               initial_display_region=[list(v) for v in before], alignment_seconds=alignment_seconds,
               first_aligned_frame_seconds=first_frame_seconds,
               save_seconds=save_seconds, reopen_and_read_seconds=reopen_seconds,
               peak_through_alignment_GiB=alignment_peak, peak_through_check_GiB=peak_gib(),
               file_bytes=aligned_file.stat().st_size, rmsd_A=rms, correct_hand=True,
               landmarks=len(ref_pts), bit_identical_reopened_samples=len(idx),
               max_relative_density_error=rel, affinity_cpus=sorted(os.sched_getaffinity(0)))
    results_file.write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row), flush=True)


if 'session' in globals():
    check(session, Path(sys.argv[1]).resolve())
elif __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    prepare([Path(arg) for arg in sys.argv[1:3]], Path(sys.argv[3]))
