"""Propose additional rigid poses and independently rank the final, fixed transforms."""
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from . import v3_solver as solver

def rotation_about(axis, angle, center):
    r = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix()
    return solver._pose(r, center - r @ center)


def separated(a, b, angle=18):
    rel = a.T @ b
    cosine = np.clip((np.trace(rel) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine)) >= angle


def self_candidates(grids, current):
    ref, _, ro, rs, _, _ = grids
    center, axes = solver._moments(ref, ro, rs)
    pts, values = solver._sample(ref, ro, rs, np.random.default_rng(114), n=4096)
    target = solver._unit(values)
    peaks = []
    for axis in axes.T:
        angles = np.arange(0, 181, 3)
        turns = [rotation_about(axis, angle, center) for angle in angles]
        scores = [solver._coefficient(ref, ro, rs, pts, target, pose) for pose in turns]
        for j in range(8, len(angles)):
            if scores[j] <= scores[j-1] or (j+1 < len(angles) and scores[j] < scores[j+1]):
                continue
            for sign in (1, -1):
                peaks.append((scores[j], rotation_about(axis, sign*angles[j], center)))
    turns = []
    for _, pose in sorted(peaks, key=lambda p: -p[0]):
        if all(separated(pose[:3,:3], other[:3,:3]) for other in turns):
            turns.append(pose)
        if len(turns) == 4:
            break
    sources = {}
    for row in current:
        hand = round(np.linalg.det(row['pose'][:3,:3]))
        sources.setdefault(hand, row['pose'])
    return [(f'self_{hand}_{i}', t @ p) for hand, p in sources.items() for i, t in enumerate(turns)]



def refit_rank(ref, query, rows):
    scores = np.zeros(len(rows))
    for seed in range(900, 908):
        points, values = solver._sample(*ref, np.random.default_rng(seed))
        target = solver._unit(values)
        for i, row in enumerate(rows):
            scores[i] += solver._coefficient(*query, points, target, row['pose'])
    ranked = [dict(row, fit_score=row['score'], score=float(score/8))
              for row, score in zip(rows, scores)]
    return sorted(ranked, key=lambda row: -row['score'])


def extra_starts(ref, query, rows):
    t = perf_counter()
    args = (ref[0], query[0], ref[1], ref[2], query[1], query[2])
    try:
        poses = self_candidates(args, rows)
    except (ValueError, np.linalg.LinAlgError):
        poses = []
    starts = [dict(start=name, pose=pose) for name, pose in poses]
    timings = {'self_proposals_s': perf_counter() - t}
    count = 0

    from . import paired_axes
    t = perf_counter()
    more, count = paired_axes.additional(ref, query)
    starts.extend(more)
    timings['additional_proposals_s'] = perf_counter() - t
    return starts, count, timings
