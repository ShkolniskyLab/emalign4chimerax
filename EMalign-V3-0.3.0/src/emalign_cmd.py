from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from chimerax.map_data import arraygrid
from chimerax.core.errors import UserError
from chimerax.geometry import Place, Places

_UNSPECIFIED = object()


def register_emalign_command(logger):
    from chimerax.core.commands import BoolArg, CmdDesc, StringArg, IntArg, NoneArg, Or, register
    from chimerax.map.mapargs import MapArg

    desc = CmdDesc(
        required=[('ref_map', MapArg)],
        optional=[('downsample', Or(IntArg, NoneArg)), ('projections', IntArg)],
        keyword=[('query_map', MapArg), ('method', StringArg),
                 ('mask', BoolArg), ('refine', BoolArg), ('show_log', BoolArg),
                 ('show_param', BoolArg)],
        hidden=('method', 'downsample', 'projections', 'mask'),
        required_arguments=['query_map'],
        synopsis='Align a query density map to a reference map')
    register('volume emalign', desc, emalign, logger=logger)


def emalign(session, ref_map, query_map, downsample=_UNSPECIFIED, projections=None, mask=None,
            show_log=True, show_param=True, refine=True, method=None):
    # Parse obsolete options only to explain the migration before touching either input.
    if method is not None or downsample is not _UNSPECIFIED or projections is not None or mask is not None:
        raise UserError('EMalign now uses V3. Remove method, downsample, projections and mask. '
                        'Use: volume emalign #1 queryMap #2')
    if ref_map is query_map:
        raise UserError('Choose two different volumes')
    for volume in (ref_map, query_map):
        data = volume.data
        if not np.allclose(data.cell_angles, 90, rtol=0, atol=1e-5):
            raise UserError('EMalign requires orthogonal grid cells')
        if not np.isfinite(data.origin).all() or not np.isfinite(data.step).all() or min(data.step) <= 0:
            raise UserError('EMalign requires finite origins and positive, finite voxel sizes')
        for axes in (np.asarray(data.rotation), volume.scene_position.matrix[:, :3]):
            if not (np.allclose(axes.T @ axes, np.eye(3), atol=1e-5)
                    and np.isclose(np.linalg.det(axes), 1)):
                raise UserError('EMalign requires proper rotations for native and scene axes')
        if not np.isfinite(volume.scene_position.origin()).all():
            raise UserError('EMalign requires finite scene coordinates')

    return _emalign_v3(session, ref_map, query_map, show_log, show_param, refine)


def _scene_grid(ref_map, values, step, name, symmetries):
    # Solvers work along array axes. Bake native rotation and scene placement into the grid header.
    ref = ref_map.data
    scene = ref_map.scene_position
    axes = scene.matrix[:, :3] @ np.asarray(ref.rotation)
    return arraygrid.ArrayGridData(values, origin=tuple(scene * ref.origin), step=step,
                                   cell_angles=ref.cell_angles, rotation=tuple(map(tuple, axes)),
                                   name=name, symmetries=symmetries)


def _emalign_v3(session, ref_map, query_map, show_log, show_param, refine):
    from .v3 import align_pose, render_array

    started = time.perf_counter()
    ref_grid, query_grid = [(v.full_matrix().T, np.asarray(v.data.origin), np.asarray(v.data.step))
                            for v in (ref_map, query_map)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        try:
            pose, diagnostics = align_pose(ref_grid, query_grid, pool, session=session, refine=refine)
            aligned = render_array(query_grid, ref_grid, pose, pool)
        except ValueError as error:
            raise UserError(str(error)) from error
    for message in diagnostics:
        if message.startswith(('emalign:', 'axes:')):
            session.logger.warning(message)
        elif show_log:
            session.logger.info(message)
    # Convert the axis-aligned solver coordinates to the maps' original scene coordinates.
    scene_pose = _solver_frame(ref_map) * Place(matrix=pose[:3]) * _solver_frame(query_map).inverse()
    if show_param:
        session.logger.info(f'V3 query scene to reference scene (XYZ, angstroms):\n{scene_pose.matrix}')
    query_to_scene = scene_pose * query_map.scene_position
    symmetries = query_map.data.symmetries
    if symmetries:
        symmetries = Places([query_to_scene * s * query_to_scene.inverse() for s in symmetries])
    output = _scene_grid(ref_map, aligned, ref_map.data.step, query_map.data.name, symmetries)
    query_map.replace_data(output)
    query_map.scene_position = Place()
    # Ordinary MRC save uses displayed bounds and native sampling. Keep display sampling automatic.
    query_map.new_region(*query_map.full_region()[:2])
    if show_log:
        session.logger.info(f'EMalign V3 completed in {time.perf_counter() - started:.2f} s')


def _solver_frame(volume):
    from chimerax.geometry import translation
    origin = np.asarray(volume.data.origin)
    rotation = Place(axes=np.asarray(volume.data.rotation).T)
    return volume.scene_position * translation(origin) * rotation * translation(-origin)
