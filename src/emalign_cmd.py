from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from chimerax.map_data import arraygrid
from chimerax.core.errors import UserError
from chimerax.geometry import Place, Places

_UNSPECIFIED = object()
# 'fitmap' (default): ChimeraX Fit in Map on the maps as displayed, as in EMalign 0.1.x.
# 'smooth': the reduced-grid (<=120^3, sigma 4 A) refinement; kept as a hidden option for comparison.
REFINE_METHODS = ('fitmap', 'smooth')


def register_emalign_command(logger):
    from chimerax.core.commands import BoolArg, CmdDesc, EnumOf, StringArg, IntArg, NoneArg, Or, register
    from chimerax.map.mapargs import MapArg

    desc = CmdDesc(
        required=[('ref_map', MapArg)],
        optional=[('downsample', Or(IntArg, NoneArg)), ('projections', IntArg)],
        keyword=[('query_map', MapArg), ('method', StringArg),
                 ('mask', BoolArg), ('refine', BoolArg), ('show_log', BoolArg),
                 ('show_param', BoolArg), ('refine_method', EnumOf(REFINE_METHODS))],
        hidden=('method', 'downsample', 'projections', 'mask', 'refine_method'),
        required_arguments=['query_map'],
        synopsis='Align a query density map to a reference map')
    register('volume emalign', desc, emalign, logger=logger)


def emalign(session, ref_map, query_map, downsample=_UNSPECIFIED, projections=None, mask=None,
            show_log=True, show_param=True, refine=True, method=None, refine_method='fitmap'):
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

    if refine_method not in REFINE_METHODS:
        raise UserError(f'refineMethod must be one of: {", ".join(REFINE_METHODS)}')
    return _emalign_v3(session, ref_map, query_map, show_log, show_param, refine, refine_method=refine_method)


def _scene_grid(ref_map, values, step, name, symmetries):
    # Solvers work along array axes. Bake native rotation and scene placement into the grid header.
    ref = ref_map.data
    scene = ref_map.scene_position
    axes = scene.matrix[:, :3] @ np.asarray(ref.rotation)
    return arraygrid.ArrayGridData(values, origin=tuple(scene * ref.origin), step=step,
                                   cell_angles=ref.cell_angles, rotation=tuple(map(tuple, axes)),
                                   name=name, symmetries=symmetries)


def _emalign_v3(session, ref_map, query_map, show_log, show_param, refine, refine_method='fitmap'):
    from .v3 import align_pose, render_array

    started = time.perf_counter()
    ref_grid, query_grid = [(v.full_matrix().T, np.asarray(v.data.origin), np.asarray(v.data.step))
                            for v in (ref_map, query_map)]
    # Frames and metadata of the input query, taken before its data is replaced.
    ref_frame, query_frame = _solver_frame(ref_map), _solver_frame(query_map)
    query_scene, query_name = query_map.scene_position, query_map.data.name
    query_symmetries = query_map.data.symmetries
    smooth = refine and refine_method == 'smooth'

    def place(pose, aligned):
        # Convert the axis-aligned solver pose to scene coordinates and show the output on the reference grid.
        scene_pose = ref_frame * Place(matrix=pose[:3]) * query_frame.inverse()
        query_to_scene = scene_pose * query_scene
        symmetries = query_symmetries
        if symmetries:
            symmetries = Places([query_to_scene * s * query_to_scene.inverse() for s in symmetries])
        query_map.replace_data(_scene_grid(ref_map, aligned, ref_map.data.step, query_name, symmetries))
        query_map.scene_position = Place()
        # Ordinary MRC save uses displayed bounds and native sampling. Keep display sampling automatic.
        query_map.new_region(*query_map.full_region()[:2])
        return scene_pose

    with ThreadPoolExecutor(max_workers=10) as pool:
        try:
            pose, diagnostics = align_pose(ref_grid, query_grid, pool, session=session, refine=smooth)
            aligned = render_array(query_grid, ref_grid, pose, pool)
        except ValueError as error:
            raise UserError(str(error)) from error
        for message in diagnostics:
            if message.startswith(('emalign:', 'axes:')):
                session.logger.warning(message)
            elif show_log:
                session.logger.info(message)
        scene_pose = place(pose, aligned)
        if refine and not smooth and query_map.minimum_surface_level is None:
            # Fit in Map's envelope is the query's surface contour; a map shown only as an image has none.
            session.logger.warning('EMalign: the query has no surface contour for Fit in Map; '
                                   'using the reduced-grid refinement instead')
            try:
                pose, _ = align_pose(ref_grid, query_grid, pool, session=session, refine=True)
                aligned = render_array(query_grid, ref_grid, pose, pool)
            except ValueError as error:
                raise UserError(str(error)) from error
            scene_pose = place(pose, aligned)
        elif refine and not smooth:
            # Refine with ChimeraX Fit in Map exactly as EMalign 0.1.x did (same options), on the
            # aligned query as displayed. Then fold Fit in Map's move into the pose and sample the
            # original query once more, so the saved map matches the display.
            from chimerax.map_fit import fitcmd
            fit_started = time.perf_counter()
            fitcmd.fit_map_in_map(query_map, ref_map, metric='correlation', envelope=True, zeros=False,
                                  shift=True, rotate=True, move_whole_molecules=True, map_atoms=None,
                                  max_steps=2000, grid_step_min=0.01, grid_step_max=0.5,
                                  log=session.logger if show_log else None)
            correction = ref_frame.inverse() * query_map.scene_position * ref_frame
            pose = np.vstack([correction.matrix, [0., 0., 0., 1.]]) @ pose
            aligned = render_array(query_grid, ref_grid, pose, pool)
            scene_pose = place(pose, aligned)
            if show_log:
                session.logger.info(f'Fit in Map refinement took {time.perf_counter() - fit_started:.2f} s')
    if show_param:
        session.logger.info(f'V3 query scene to reference scene (XYZ, angstroms):\n{scene_pose.matrix}')
    if show_log:
        session.logger.info(f'EMalign V3 completed in {time.perf_counter() - started:.2f} s')


def _solver_frame(volume):
    from chimerax.geometry import translation
    origin = np.asarray(volume.data.origin)
    rotation = Place(axes=np.asarray(volume.data.rotation).T)
    return volume.scene_position * translation(origin) * rotation * translation(-origin)
