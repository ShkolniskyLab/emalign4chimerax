"""Fetch the four native half-maps and construct the historical 800³ fixtures."""
import gzip
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import mrcfile
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from cases import CASE_IDS, DATA, NATIVE_POSES


def fetch(entry, half):
    target = DATA / f'{entry}-{half}.map'
    if target.exists():
        with mrcfile.mmap(target, mode='r') as m:
            assert m.data.shape == (800,)*3 and m.data.dtype == np.float32
        return
    name = f'emd_{entry}_half_map_{half}.map.gz'
    url = f'https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{entry}/other/{name}'
    with NamedTemporaryFile(dir=DATA, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with urlopen(url, timeout=120) as response, gzip.GzipFile(fileobj=response) as src, pending.open('wb') as out:
            shutil.copyfileobj(src, out, length=2**20)
        with mrcfile.mmap(pending, mode='r') as m:
            assert m.data.shape == (800,)*3 and m.data.dtype == np.float32
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def materialize(case):
    accession = case.split('-')[1]
    source = DATA / f'{accession}-2.map'
    target = DATA / f'{case}-query.mrc'
    angles, shift = NATIVE_POSES[accession][case.split('-')[2]]
    rotation = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    center = np.full(3, 399.5)
    with mrcfile.mmap(source, mode='r') as inp:
        assert inp.data.shape == (800,)*3
        assert np.array_equal(inp.header.origin.tolist(), [0.,0.,0.])
        if target.exists():
            with mrcfile.mmap(target, mode='r') as ready:
                assert ready.data.shape == inp.data.shape
            return
        with NamedTemporaryFile(dir=DATA, suffix='.mrc', delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with mrcfile.new_mmap(pending, shape=inp.data.shape, mrc_mode=2, overwrite=True) as out:
                out.voxel_size = inp.voxel_size
                matrix = rotation.T[::-1,::-1]
                offset = center - matrix @ (center + np.asarray(shift)[::-1])
                for z in range(0,800,8):
                    ndimage.affine_transform(inp.data, matrix, offset + matrix[:,0]*z,
                                             output=out.data[z:z+8], order=1,
                                             mode='constant', cval=0., prefilter=False)
                # Independent inverse physical landmark sampling, using XYZ row vectors.
                dst_xyz = np.random.default_rng(333).integers(180,620,size=(200,3))
                src_xyz = (dst_xyz - center - shift) @ rotation + center
                expected = ndimage.map_coordinates(inp.data,src_xyz[:,::-1].T,order=1,prefilter=False)
                actual = out.data[tuple(dst_xyz[:,::-1].T)]
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
                out.update_header_stats()
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    print('ready',case,flush=True)


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    for entry in NATIVE_POSES:
        for half in (1, 2):
            fetch(entry, half)
    for case in CASE_IDS:
        if not case.endswith('-identity'):
            materialize(case)
