"""Run fixed-grid V3-200 on two MRC maps and write a full-size aligned MRC."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import mrcfile
from solver import v3
from cases import MapPair
from render import GPU, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('query', type=Path)
    parser.add_argument('output', type=Path, help='New MRC file on the reference grid')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--threads', type=int, default=10)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smooth-fit', action='store_true',
                       help='Refine V3 on reduced maps (up to 120^3) smoothed at sigma=4 A')
    modes.add_argument('--fit', type=float, nargs=2, metavar=('REF_CONTOUR', 'QUERY_CONTOUR'),
                        help='Run ChimeraX Fit in Map with the supplied density levels')
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists() or not args.output.parent.is_dir():
        parser.error('Choose a new output file in an existing directory and a positive thread count.')
    if args.fit is not None and not np.isfinite(args.fit).all():
        parser.error('Both contour levels must be finite.')
    with MapPair(args.reference, args.query) as pair, ThreadPoolExecutor(args.threads) as pool:
        ref_grid, query_grid = pair.native_grid('ref'), pair.native_grid('query')
        ref, query = ref_grid[0], query_grid[0]
        if ref.shape != query.shape or any(a.dtype != np.float32 for a in (ref,query)):
            parser.error('This experimental renderer requires equally sized cubic float32 maps.')
        gpu = None
        if args.device == 'gpu':
            try:
                gpu = GPU(query.T, min(40, len(query)))
            except Exception as exc:
                parser.error(f'GPU setup failed: {exc}')
        pose, warnings = v3.align_pose(ref_grid, query_grid, pool, refine=args.smooth_fit)
        for warning in warnings:
            print(warning)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            aligned = Path(tmp) / 'coarse.mrc'
            render(pair, pose, aligned, pool, gpu)
            if args.fit is not None:
                with mrcfile.mmap(aligned, mode='r') as coarse:
                    correction, _ = v3.fit_on_grid(ref_grid, coarse.data, args.fit, session=None)
                pose = correction @ pose
                aligned.unlink()
                aligned = Path(tmp) / 'final.mrc'
                render(pair, pose, aligned, pool, gpu)
            os.link(aligned, args.output)
        print(f"Saved {args.output} using {gpu.name if gpu else 'CPU'}.")
        print('Query-to-reference transform (XYZ, angstroms):')
        print(pose)


if __name__ == '__main__':
    main()
