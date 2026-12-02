"""Paired MRC volumes and independent pose truth. All public coordinates are XYZ Å."""
import os
from pathlib import Path

import mrcfile
import numpy as np
from scipy.ndimage import map_coordinates
from solver import v3
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('V3_DATA', HERE / 'data')).resolve()
# Transform from the independent half-map in the deposited pose into the moving half-map.
# Euler XYZ in degrees; XYZ shift in native voxels. Order must match full-v2 fixture generator.
NATIVE_POSES = {
    '37679': {'small': ([3, -4, 6], [2.5, -3.25, 1.75]),
              'large': ([31, -51, 73], [-13.3, 18.75, 9.5])},
    '75687': {'small': ([-5, 2, 4], [-3.5, 2.25, 4.75]),
              'large': ([-48, 27, -66], [16.25, -11.5, -20.75])},
}
CASE_IDS = tuple(f'EMD-{entry}-{pose}' for entry in NATIVE_POSES
                                     for pose in ('identity', 'small', 'large'))


class MapPair:
    """Two independent real-valued MRC inputs. Coordinates refer to physical voxel centers."""
    def __init__(self, ref_path, query_path):
        self.paths = {'ref': Path(ref_path), 'query': Path(query_path)}
        self._maps = {}

    def native_grid(self, half):
        if half not in self.paths:
            raise ValueError("half must be 'ref' or 'query'")
        if half not in self._maps:
            path = self.paths[half]
            m = mrcfile.mmap(path, mode='r', permissive=False)
            try:
                h, data = m.header, m.data
                if data is None or data.ndim != 3 or len(set(data.shape)) != 1 or data.shape[0] < 3:
                    raise ValueError(f'{path}: expected a cubic 3-D volume with at least three voxels on each axis')
                if int(h.mode) not in (0, 1, 2, 6):
                    raise ValueError(f'{path}: use a real int8, int16, uint16, or float32 density MRC')
                if tuple(int(h[k]) for k in ('mapc', 'mapr', 'maps')) != (1, 2, 3):
                    raise ValueError(f'{path}: expected MRC MAPC/MAPR/MAPS = 1/2/3')
                if not np.allclose(h.cellb.tolist(), 90, rtol=0, atol=1e-3):
                    raise ValueError(f'{path}: only orthogonal MRC cell angles are supported')
                if any(bytes(label).startswith(b'Chimera rotation:') for label in h.label):
                    raise ValueError(f'{path}: resample rotated ChimeraX grids to Cartesian axes before running V3–200')
                step = np.asarray(m.voxel_size.tolist(), dtype=float)
                origin = np.asarray(h.origin.tolist(), dtype=float)
                if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(step) & (step > 0)):
                    raise ValueError(f'{path}: voxel sizes must be finite and positive and origin finite')
                starts = np.array([h.nxstart, h.nystart, h.nzstart], dtype=float)
                if np.any(starts):
                    if np.any(origin) and not np.allclose(origin, starts * step, rtol=0, atol=1e-4):
                        raise ValueError(f'{path}: conflicting nonzero MRC origin and voxel start fields')
                    origin = starts * step if not np.any(origin) else origin
                self._maps[half] = (m, origin, step)
            except Exception:
                m.close()
                raise
        m, origin, step = self._maps[half]
        return m.data.T, origin.copy(), step.copy()

    def grid(self, n, half):
        if int(n) < 1:
            raise ValueError('grid dimension must be positive')
        return v3.working_grid(self.native_grid(half), int(n))

    def sample(self, half, points_xyz):
        data, orig, step = self.native_grid(half)
        coords = (np.asarray(points_xyz) - orig) / step
        return map_coordinates(data, coords.T, output=np.float32, order=1, mode='constant', cval=0, prefilter=False)

    def close(self):
        for m, _, _ in self._maps.values():
            m.close()
        self._maps.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Case(MapPair):
    def __init__(self, case_id):
        if case_id not in CASE_IDS:
            raise ValueError(case_id)
        self.case_id = case_id
        _, self.entry, self.pose = case_id.split('-')
        query = (DATA / f'{self.entry}-2.map' if self.pose == 'identity'
                 else DATA / f'{case_id}-query.mrc')
        super().__init__(DATA / f'{self.entry}-1.map', query)

    def _truth(self):
        coords, orig, step = self.native_grid('ref')
        n = coords.shape[0]
        center = orig + (n-1)*step/2
        angles, dx = NATIVE_POSES[self.entry].get(self.pose, ([0]*3, [0]*3))
        forward = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
        delta = np.array(dx)*step
        # A fixed geometric test lattice spanning the central half of the FOV.
        offsets = np.stack(np.meshgrid(*([np.linspace(-.25, .25, 9)]*3), indexing='ij'), axis=-1).reshape(-1,3)
        ref = center + offsets[np.linalg.norm(offsets, axis=1) <= .25] * n * step
        query = (ref-center) @ forward.T + center + delta
        # EMD-37679 imposed C34 about Z, with rotation centre at index 400 (native density verified).
        group = (Rotation.from_euler('z', np.arange(34)*360/34, degrees=True).as_matrix()
                 if self.entry == '37679' else np.eye(3)[None])
        return ref, query, forward, center, delta, center, orig + n*step/2, group

    def score(self, transform):
        ref, query, forward, pivot, delta, center, sym_center, group = self._truth()
        t = np.asarray(transform, dtype=float)
        if t.shape != (4,4) or not np.allclose(t[3], [0,0,0,1]):
            raise ValueError('Expected homogeneous query-to-reference transform')
        hand_ok = bool(np.linalg.det(t[:3,:3]) * np.linalg.det(forward) > 0)
        qcenter = (center-pivot) @ forward.T + pivot + delta
        actual = np.vstack([query, qcenter]) @ t[:3,:3].T + t[:3,3]
        expected = (np.vstack([ref, center])-sym_center) @ group.transpose(0,2,1) + sym_center
        errors = np.linalg.norm(expected-actual, axis=2)
        rms = np.sqrt(np.mean(errors[:,:-1]**2, axis=1))
        b = int(np.argmin(rms))
        residual = group[b].T @ t[:3,:3] @ forward
        return dict(rmsd_A=float(rms[b]), strict_rmsd_A=float(rms[0]),
                    shift_A=float(errors[b,-1]),
                    angle_deg=float(np.rad2deg(Rotation.from_matrix(residual).magnitude())) if hand_ok else None,
                    pass_3A=bool(hand_ok and rms[b] <= 3), hand_ok=hand_ok,
                    points_pct=float(np.mean(errors[b,:-1] <= 3) * 100),
                    landmarks=len(ref), symmetry_index=b)
