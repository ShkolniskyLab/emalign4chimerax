"""V3 pose search and reduced-grid fitting. Native arrays and poses are XYZ in Å."""
from time import perf_counter

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix

from .v3_solver import solve
from .v3_extra import extra_starts, refit_rank


def _validate_pair(reference, query):
    for label, (xyz, origin, step) in (('reference', reference), ('query', query)):
        if xyz.ndim != 3 or len(set(xyz.shape)) != 1 or xyz.shape[0] < 3:
            raise ValueError(f'{label} must be cubic with at least 3 voxels on each axis')
        if xyz.dtype.kind not in 'iuf':
            raise ValueError(f'{label} must contain real densities')
        if (np.shape(origin) != (3,) or np.shape(step) != (3,) or
                not np.isfinite(origin).all() or not np.isfinite(step).all() or np.any(np.asarray(step) <= 0)):
            raise ValueError(f'{label} needs a finite XYZ origin and finite positive XYZ voxel spacings')
        low, high = float(xyz.min()), float(xyz.max())
        if not np.isfinite([low, high]).all() or max(abs(low), abs(high)) > np.finfo(np.float32).max:
            raise ValueError(f'{label} densities must be finite and representable in float32')
        if low == high:
            raise ValueError(f'{label} is constant')
    # The two maps may differ in box size and voxel size: each is reduced to its own working
    # grid, the solver keeps separate origins and steps, and the output samples the query
    # on the reference grid.


def _area_weights(src, dst):
    edges = np.arange(dst + 1, dtype=float) * src / dst
    left, right = np.floor(edges[:-1]).astype(int), np.ceil(edges[1:]).astype(int)
    indices = np.concatenate([np.arange(i, j) for i, j in zip(left, right)])
    rows = np.repeat(np.arange(dst), right - left)
    overlap = np.minimum(edges[rows + 1], indices + 1) - np.maximum(edges[rows], indices)
    return csr_matrix(((overlap * dst / src).astype(np.float32), (rows, indices)), shape=(dst, src))


def working_grid(grid, cap, pool=None):
    """Average voxel cells in slabs and retain the physical center of each new cell."""
    xyz, origin, step = grid
    src, dst = len(xyz), min(cap, len(xyz))
    origin, step = np.asarray(origin, dtype=float), np.asarray(step, dtype=float)
    if src == dst:
        return xyz.astype(np.float32, copy=False), origin, step
    zyx = xyz.T
    out = np.empty((dst,) * 3, np.float32)
    factor, remainder = divmod(src, dst)
    weights = _area_weights(src, dst) if remainder else None

    def reduce_slab(start):
        stop = min(start + 4, dst)
        if weights is None:
            view = zyx[start*factor:stop*factor].reshape(stop-start, factor, dst, factor, dst, factor)
            out[start:stop] = np.mean(view, axis=(1, 3, 5), dtype=np.float32)
        else:
            wz = weights[start:stop]
            lo, hi = int(wz.indices.min()), int(wz.indices.max()) + 1
            planes = (wz[:, lo:hi] @ zyx[lo:hi].reshape(hi-lo, -1)).reshape(-1, src, src)
            for i, plane in enumerate(planes):
                out[start+i] = (weights @ (weights @ plane).T).T

    mapper = pool.map if pool is not None else map
    list(mapper(reduce_slab, range(0, dst, 4)))
    scale = src / dst
    return out.T, origin + (scale - 1) * step / 2, step * scale


def coarse_pose(ref_grid, query_grid, pool, stages, report_scores=False):
    _validate_pair(ref_grid, query_grid)
    starts = None
    diagnostics = []
    sizes = tuple(dict.fromkeys(min(len(ref_grid[0]), cap) for cap in (100, 200)))
    for n in sizes:
        t = perf_counter()
        r, ro, rs = working_grid(ref_grid, n, pool)
        q, qo, qs = working_grid(query_grid, n, pool)
        stages[f'grid_{n}_s'] = perf_counter() - t
        t = perf_counter()
        first = starts is None
        starts = solve(r, q, ro, rs, qo, qs, starts=starts, seed=114)
        if first:
            extra, count, timings = extra_starts((r, ro, rs), (q, qo, qs), starts)
            stages.update(timings)
            stages['screened_orientations'] = count
            if extra:
                added = solve(r, q, ro, rs, qo, qs, starts=extra, seed=114)
                starts = sorted(starts + added, key=lambda row: -row['score'])
        if n == sizes[-1]:
            t_rank = perf_counter()
            starts = refit_rank((r, ro, rs), (q, qo, qs), starts)
            stages['fresh_rank_s'] = perf_counter() - t_rank
        stages[f'solve_{n}_s'] = perf_counter() - t
        winner = starts[0]
        diagnostics.extend(winner['warnings'])
        if report_scores:
            gap = (f"{winner['score'] - starts[1]['score']:.6f}" if len(starts) > 1
                   else 'unavailable (single candidate)')
            diagnostics.append(f"V3 {n}³: {winner['start']} sampled NCC {winner['score']:.6f}, "
                               f"runner-up gap {gap}")
    return starts[0]['pose'], diagnostics


def render_geometry(query_grid, ref_grid, pose):
    """Inverse transform from reference ZYX indices to original query ZYX indices."""
    _, ro, rs = ref_grid
    _, qo, qs = query_grid
    inverse = pose[:3, :3].T
    matrix = inverse * np.asarray(rs) / np.asarray(qs)[:, None]
    offset = (inverse @ (np.asarray(ro) - pose[:3, 3]) - qo) / qs
    return matrix[::-1, ::-1], offset[::-1]


def render_tiles(query_zyx, shape, matrix, offset, start, stop, pool):
    def tile(z):
        return ndimage.affine_transform(query_zyx, matrix, offset + matrix[:, 0] * z,
                                        output_shape=(min(4, stop - z), *shape[1:]),
                                        output=np.float32, order=1, prefilter=False)
    return pool.map(tile, range(start, stop, 4))


def render_array(query_grid, ref_grid, pose, pool):
    """Sample the original query once into a new float32 ZYX array on the reference grid."""
    mat, off = render_geometry(query_grid, ref_grid, pose)
    out = np.empty(ref_grid[0].T.shape, dtype=np.float32)
    for start in range(0, len(out), 40):
        stop = min(len(out), start + 40)
        tiles = render_tiles(query_grid[0].T, out.shape, mat, off, start, stop, pool)
        for z, tile in zip(range(start, stop, 4), tiles):
            out[z:z+len(tile)] = tile
    return out


def fit_on_grid(ref_grid, moved_zyx, levels, session):
    """Apply ChimeraX Fit in Map's envelope selection and correlation optimizer to arrays."""
    from chimerax.map import high_indices
    from chimerax.map_data import ArrayGridData
    from chimerax.map_fit.fitmap import locate_maximum

    ref, origin, step = ref_grid
    grid = ArrayGridData(ref.T, origin=tuple(origin), step=tuple(step))
    # Fit in Map's envelope selects moving-map voxels using its surface level.
    indices = high_indices(moved_zyx, levels[1])
    if len(indices) == 0:
        raise ValueError('No query voxels above the Fit in Map threshold')
    weights = moved_zyx[tuple(indices.T[::-1])]
    points = indices.astype(np.float32)
    grid.ijk_to_xyz_transform.transform_points(points, in_place=True)
    motion, stats = locate_maximum(points, weights, ref.T, grid.xyz_to_ijk_transform,
                                   metric='correlation', max_steps=2000, ijk_step_size_min=.01,
                                   ijk_step_size_max=.5, optimize_translation=True, optimize_rotation=True)
    correction = np.eye(4)
    correction[:3] = motion.matrix
    info = {k: float(stats[k]) for k in ('steps', 'angle', 'shift', 'correlation')}
    info['contours'] = levels
    return correction, info


def _smooth_grid(grid, pool):
    xyz, origin, step = working_grid(grid, 120, pool)
    return ndimage.gaussian_filter(xyz, 4.0 / step), origin, step


def align_pose(ref_grid, query_grid, pool, session=None, refine=True):
    """Estimate the physical query-to-reference pose and optionally refine at σ=4 Å."""
    pose, diagnostics = coarse_pose(ref_grid, query_grid, pool, {}, report_scores=True)
    if refine:
        ref = _smooth_grid(ref_grid, pool)
        query = _smooth_grid(query_grid, pool)
        levels = [float(np.quantile(grid[0], .985)) for grid in (ref, query)]
        moved = render_array(query, ref, pose, pool)
        correction, stats = fit_on_grid(ref, moved, levels, session)
        pose = correction @ pose
        diagnostics.append(f"Smooth120 Fit: {len(ref[0])}³, σ=4 Å, levels {levels}, "
                           f"correlation {stats['correlation']:.6f}")
    return pose, diagnostics
