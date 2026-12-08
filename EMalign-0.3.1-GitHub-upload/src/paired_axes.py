"""Screen rigid orientations in physical XYZ, retaining both handedness choices."""
import itertools
import numpy as np
from scipy import ndimage
from . import v3_solver as solver

RULE = dict(n_axes=384, azimuth_samples=60, latitudes=8, keep_axes=12,
            anchor_pairs=6, pair_tolerance_deg=7, screen_points=1024, keep_per_hand=2)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tangent(u):
    cardinal = np.eye(3)[np.abs(u).argmin(axis=-1)]
    a = unit(np.cross(u, cardinal))
    return a, np.cross(u, a)


def angular_scores(grid, center, radii, axes):
    """Score all cyclic azimuth shifts on coaxial latitude circles at several radii."""
    vol, origin, step = grid
    phi = 2 * np.pi * np.arange(RULE['azimuth_samples']) / RULE['azimuth_samples']
    z = np.linspace(-.875, .875, RULE['latitudes'])
    a, b = tangent(axes)
    plane = a[:, None, :] * np.cos(phi)[None, :, None] + b[:, None, :] * np.sin(phi)[None, :, None]
    dirs = axes[:, None, None, :] * z[None, :, None, None] + plane[:, None, :, :] * np.sqrt(1-z*z)[None, :, None, None]
    coords = (center-origin + dirs[:, None] * radii[None, :, None, None, None]) / step
    rings = ndimage.map_coordinates(vol, coords.reshape(-1, 3).T, order=1, prefilter=False).reshape(coords.shape[:-1])
    rings -= rings.mean(axis=-1, keepdims=True)
    power = (np.abs(np.fft.rfft(rings)) ** 2).sum(axis=(1, 2))
    corr = np.fft.irfft(power)
    corr /= np.maximum(corr[:, :1], 1e-20)
    # Ignore the compulsory peak at zero. Retain separated rotational peaks, including 180 degrees.
    ix = np.arange(6, RULE['azimuth_samples']//2 + 1)
    peaks = (corr[:, ix] >= corr[:, ix-1]) & (corr[:, ix] >= corr[:, ix+1]-1e-10)
    masked = np.where(peaks, corr[:, ix], -2)
    index = masked.argmax(axis=1)
    return masked[np.arange(len(axes)), index], ix[index] * 360 / len(phi)


def foreground(raw):
    from .v3 import working_grid
    grid = working_grid(raw, 64)
    vol, origin, step = grid
    smooth = ndimage.gaussian_filter(vol, 1)
    lo, hi = np.quantile(smooth, [.50, .997])
    threshold = lo + .3 * (hi-lo)
    idx = np.column_stack(np.nonzero(smooth > threshold))
    if len(idx) < 25:
        raise ValueError('insufficient signal to estimate a symmetry center')
    weights = smooth[tuple(idx.T)] - threshold
    center = origin + np.average(idx, weights=weights, axis=0)*step
    return grid, idx, center


def detect(raw):
    grid, idx, center = foreground(raw)
    _, origin, step = grid
    radii = np.quantile(np.linalg.norm(idx*step + origin-center, axis=1), [.12, .27, .43, .59, .75, .91])
    j = np.arange(RULE['n_axes']) + .5
    z = j / len(j)
    p = j * np.pi * (3-np.sqrt(5))
    directions = np.column_stack((np.sqrt(1-z*z)*np.cos(p), np.sqrt(1-z*z)*np.sin(p), z))
    def scan(dirs):
        batches = [angular_scores(grid, center, radii, dirs[i:i+24]) for i in range(0, len(dirs), 24)]
        return tuple(np.concatenate(v) for v in zip(*batches))
    quality, _ = scan(directions)
    indices = []
    for k in np.argsort(-quality):
        if quality[k] <= -1:
            break
        if not indices or np.max(np.abs(directions[indices] @ directions[k])) < np.cos(np.deg2rad(13)):
            indices.append(k)
        if len(indices) == RULE['keep_axes']:
            break
    axes = directions[indices]
    if len(axes) < 2:
        return center, axes, quality[indices], np.zeros(len(axes))
    for degrees in (2.6, .9):
        a, b = tangent(axes)
        offsets = np.array(list(itertools.product((-1, 0, 1), repeat=2))) * np.tan(np.deg2rad(degrees))
        probes = unit(axes[:,None] + offsets[None,:,0,None]*a[:,None] + offsets[None,:,1,None]*b[:,None])
        scores, angles = scan(probes.reshape(-1,3))
        scores, angles = scores.reshape(len(axes),-1), angles.reshape(len(axes),-1)
        best = scores.argmax(axis=1)
        rows = np.arange(len(axes))
        axes, quality, angle = probes[rows,best], scores[rows,best], angles[rows,best]
    order = np.argsort(-quality)
    return center, axes[order], quality[order], angle[order]


def frame(a, b):
    u = unit(b - (a @ b) * a)
    return np.column_stack((a, u, np.cross(a, u)))


def propose(reference, query):
    _, ra, _, _ = reference
    _, qa, strength, _ = query
    pairs = []
    for i,j in itertools.combinations(range(len(qa)),2):
        dot = qa[i] @ qa[j]
        if abs(dot) < .87:
            pairs.append((min(strength[i],strength[j]) * np.sqrt(1-dot*dot), i, j))
    mats = []
    for _, i, j in sorted(pairs,reverse=True)[:RULE['anchor_pairs']]:
        qframe = frame(qa[i],qa[j])
        qangle = np.arccos(np.clip(qa[i] @ qa[j],-1,1))
        for a,b in itertools.permutations(ra,2):
            for sign in (-1,1):
                angle = np.arccos(np.clip(a @ b * sign,-1,1))
                if abs(angle-qangle) > np.deg2rad(RULE['pair_tolerance_deg']):
                    continue
                rframe = frame(a,sign*b)
                for flip in (-1,1):
                    for hand in (-1,1):
                        mats.append((rframe * [flip,flip,hand]) @ qframe.T)
    return np.array(mats).reshape(-1,3,3)


def screen(mats, rc, qc, ref, qry, prefix):
    if len(mats) == 0:
        return []
    points, values = solver._sample(*ref, np.random.default_rng(932), n=RULE['screen_points'])
    target = solver._unit(values)
    scores = []
    for i in range(0,len(mats),48):
        xyz = (points-rc) @ mats[i:i+48] + qc
        coords = (xyz-qry[1])/qry[2]
        v = ndimage.map_coordinates(qry[0], coords.reshape(-1,3).T, order=1,prefilter=False)
        v = v.reshape(len(xyz),-1).astype(float)
        v -= v.mean(axis=1,keepdims=True)
        scores.extend((v @ target) / np.maximum(np.linalg.norm(v,axis=1),1e-15))
    ids = []
    det = np.linalg.det(mats)
    for h in (-1,1):
        chosen = []
        for ix in np.argsort(-np.array(scores)):
            if h * det[ix] < 0:
                continue
            if any(np.sum(mats[k]*mats[ix]) > 1+2*np.cos(np.deg2rad(6)) for k in chosen):
                continue
            chosen.append(ix)
            if len(chosen) == RULE['keep_per_hand']:
                break
        ids.extend(chosen)
    poses = [dict(start=f'{prefix}-{i}',pose=solver._pose(mats[k],rc-mats[k]@qc)) for i,k in enumerate(ids)]
    return poses

def additional(ref, query):
    try:
        reference = detect(ref)
        moving = detect(query)
    except (ValueError, np.linalg.LinAlgError):
        return [], 0
    matrices = propose(reference, moving)
    return screen(matrices, reference[0], moving[0], ref, query, 'paired'), len(matrices)
