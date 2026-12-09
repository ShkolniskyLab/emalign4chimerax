"""Experimental multistart rigid alignment of XYZ arrays in Cartesian angstroms."""
import itertools
import time

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


def _unit(x):
    x = x - x.mean()
    n = np.linalg.norm(x)
    if n < np.finfo(float).tiny:
        return x * 0
    return x / n


def _pose(rot, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rot
    matrix[:3, 3] = translation
    return matrix


def _sample(volume, origin, step, rng, n=8192):
    # Balance signal and background so an empty corner cannot dominate NCC.
    ids = rng.integers(0, volume.size, n*18)
    xyz = np.column_stack(np.unravel_index(ids, volume.shape))
    values = volume[tuple(xyz.T)].astype(float)
    hi = np.flatnonzero(values > np.quantile(values, .85))
    if len(hi):
        select = np.r_[rng.choice(hi, n//2, replace=len(hi)<n//2), np.arange(n//2)]
    else:
        select = np.arange(n)
    return xyz[select]*step + origin, values[select]


def _moments(volume, origin, step):
    # Evaluate on a regular lattice; use squared excess density to weight the object.
    stride = max(1, max(volume.shape)//60)
    data = volume[::stride, ::stride, ::stride]
    threshold = np.quantile(data, .85)
    xyz = np.column_stack(np.nonzero(data > threshold))
    if len(xyz) < 4:
        raise ValueError("insufficient foreground variation for principal-axis initialization")
    weights = (data[tuple(xyz.T)].astype(float)-threshold)**2
    points = origin + (xyz*stride)*step
    center = np.average(points, axis=0, weights=weights)
    offsets = points-center
    _, axes = np.linalg.eigh((offsets.T*weights)@offsets/weights.sum())
    return center, axes


def _emalign(ref, query, ro, rs, qo, qs, seed):
    # Isotropically resample both maps at their own centers with a common physical FOV.
    n = 64
    spacing = max(np.max(rs*np.array(ref.shape)), np.max(qs*np.array(query.shape)))/n
    def coarse(vol, step):
        scale = spacing / step
        offset = (np.array(vol.shape)-1)/2 - scale*(n-1)/2
        return ndimage.affine_transform(vol, np.diag(scale), offset=offset,
                                        output_shape=(n,)*3, order=1, prefilter=False)
    from .align_volumes_3d import align_ds_volumes
    candidates = align_ds_volumes(coarse(ref, rs), coarse(query, qs), Nprojs=25,
                                  starting_t=time.perf_counter(), show_log=False,
                                  rng=np.random.RandomState(seed), return_both=True)
    P = np.eye(3)[[1,0,2]]
    rc = ro+(np.array(ref.shape)-1)*rs/2
    qc = qo+(np.array(query.shape)-1)*qs/2
    seeds = []
    for name, (rot, dx, hand, _) in zip(('emalign', 'emalign-other-hand'), candidates):
        rot = P @ rot @ P @ np.diag([1.,1.,(-1.)**int(hand)])
        # Sub-voxel differences in the library's rotation pivot are refined by NCC.
        seeds.append((name, _pose(rot, rc-rot@qc-spacing*np.asarray(dx))))
    return seeds


def _interpolate(volume, coords, step):
    """Trilinear values and exact piecewise gradients in physical XYZ coordinates."""
    inside = np.all((coords >= 0) & (coords <= np.array(volume.shape)-1), axis=1)
    index = np.floor(coords).astype(int)
    index = np.clip(index, 0, np.array(volume.shape)-2)
    frac = np.clip(coords-index, 0, 1)
    values = np.zeros(len(index))
    gradient = np.zeros((len(index),3))
    for corner in itertools.product((0,1), repeat=3):
        f = np.where(corner, frac, 1-frac)
        sign = 2*np.array(corner)-1
        v = volume[tuple((index+corner).T)]
        values += v*f[:,0]*f[:,1]*f[:,2]
        gradient[:,0] += v*f[:,1]*f[:,2]*sign[0]
        gradient[:,1] += v*f[:,0]*f[:,2]*sign[1]
        gradient[:,2] += v*f[:,0]*f[:,1]*sign[2]
    values[~inside] = 0
    gradient[~inside] = 0
    return values, gradient / step


def _coefficient(query, qo, qs, points, target, pose):
    moving = (points-pose[:3,3])@pose[:3,:3]
    density = ndimage.map_coordinates(query, ((moving-qo)/qs).T, order=1,
                                      prefilter=False, mode='constant').astype(float)
    return float(target@_unit(density))


def _refine(query, qo, qs, points, target, pose):
    score = _coefficient(query, qo, qs, points, target, pose)
    for _ in range(24):
        moving = (points-pose[:3,3])@pose[:3,:3]
        pivot = moving.mean(axis=0)
        v, grad = _interpolate(query, (moving-qo)/qs, qs)
        v -= v.mean()
        scale = np.linalg.norm(v)
        if scale == 0: break
        v /= scale
        jac = np.column_stack((np.cross(moving-pivot,grad), grad))
        jac -= jac.mean(axis=0)
        jac = (jac - np.outer(v, v@jac))/scale
        delta = np.linalg.lstsq(jac, target-v, rcond=1e-8)[0]
        delta /= max(1., np.linalg.norm(delta[:3])/.16, np.linalg.norm(delta[3:])/(2*min(qs)))
        for factor in (1., .5, .25, .125):
            rot = Rotation.from_rotvec(factor*delta[:3]).as_matrix()
            local_t = pivot - rot@pivot + factor*delta[3:]
            candidate = pose @ _pose(rot.T, -rot.T@local_t)
            new_score = _coefficient(query, qo, qs, points, target, candidate)
            if new_score > score+1e-8:
                score, pose = new_score, candidate
                break
        else:
            break
    return pose, score


def solve(ref, query, ref_origin, ref_step, query_origin, query_step, starts=None, seed=114):
    """Refine physical query→reference poses. Arrays use XYZ; all geometry is in Å."""
    ro, rs, qo, qs = [np.broadcast_to(np.asarray(x, dtype=float), (3,)) for x in
                      (ref_origin, ref_step, query_origin, query_step)]
    if any(a.ndim!=3 or min(a.shape)<3 for a in (ref,query)) or min(*rs,*qs)<=0:
        raise ValueError("expected 3D volumes and positive voxel spacings")
    pts, values = _sample(ref, ro, rs, np.random.default_rng(seed))
    target = _unit(values)
    if not np.any(target): raise ValueError("constant reference sample")
    warnings = []
    if starts is None:
        seeds = [('identity', np.eye(4))]
        try:
            seeds.extend(_emalign(ref, query, ro, rs, qo, qs, seed))
        except (ArithmeticError, RuntimeError, ValueError, AssertionError, np.linalg.LinAlgError) as exc:
            warnings.append('emalign: '+repr(exc))
        try:
            rc, ra = _moments(ref, ro, rs)
            qc, qa = _moments(query, qo, qs)
            alternatives = []
            for sign in itertools.product((-1,1), repeat=3):
                rot = (ra*np.array(sign)) @ qa.T
                pose = _pose(rot, rc-rot@qc)
                s = _coefficient(query, qo, qs, pts, target, pose)
                alternatives.append((s, 'axes'+str(sign), pose))
            for _, name, pose in sorted(alternatives, key=lambda row: -row[0])[:2]:
                seeds.append((name, pose))
        except (ValueError, np.linalg.LinAlgError) as exc:
            warnings.append('axes: '+repr(exc))
    else:
        seeds = [(s['start'], np.asarray(s['pose'])) for s in starts]
    results = []
    for name, pose in seeds:
        pose, score = _refine(query, qo, qs, pts, target, pose)
        results.append(dict(start=name, pose=pose, score=score, warnings=warnings))
    return sorted(results, key=lambda row: -row['score'])


if __name__=='__main__':
    # A subvoxel translation in anisotropic pixels with unequal origins.
    ijk = np.indices((38,)*3)
    step = np.array([.9,1.2,1.7])
    offsets = np.array([.7,-1.35,1.2])
    def phantom(shift):
        return sum(np.exp(-np.sum(((ijk.T-p-shift)/3)**2, axis=-1)).transpose()
                   for p in ([12,14,16],[22,14,21],[17,25,19],[18,12,12])).astype('f4')
    r, q = phantom(0), phantom(offsets)
    qo = np.array([.2,1.,-.4])
    guess = [dict(start='test',pose=np.eye(4))]
    result = solve(r,q,np.zeros(3),step,qo,step,starts=guess)[0]
    center = (np.array([17,17,17])+offsets)*step+qo
    assert np.linalg.norm(result['pose'][:3,:3]@center + result['pose'][:3,3] - np.array([17,17,17])*step)<.1
    assert result['score']>.995
    print('Synthetic translation self-check passed.', result['score'])
