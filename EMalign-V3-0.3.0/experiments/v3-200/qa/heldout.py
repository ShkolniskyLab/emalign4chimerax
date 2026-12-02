"""Score one frozen pair through the installed bundle. Arguments: entry half1.map half2.map output.json."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import mrcfile
import numpy as np
from scipy.ndimage import affine_transform, map_coordinates
from scipy.spatial.transform import Rotation

from chimerax.core import get_minimal_test_session
from chimerax.core.commands import run, StringArg
from chimerax.emalign import bundle_api


PANEL = json.loads(Path(__file__).with_name("heldout-panel.json").read_text())


def prepare(moving, path, spec, ref_data):
    """Generate the moving query from half 2. Origin is the physical centre of voxel zero."""
    data = moving.full_matrix()
    n = data.shape[0]
    origin, step = np.array(moving.data.origin), np.array(moving.data.step)
    center = origin + (n-1)*step/2
    shift = np.array(spec["shift_voxels"]) * step
    rot = Rotation.from_euler("xyz", spec["euler_xyz_deg"], degrees=True).as_matrix()
    # Inverse map from output to source indexes, conjugated into storage order ZYX.
    matrix = ((rot.T * step) / step[:, None])
    offset = (rot.T @ (origin-center-shift) + center - origin) / step
    noise_effect = None
    with mrcfile.new_mmap(path, shape=data.shape, mrc_mode=2) as output:
        output.voxel_size = tuple(step)
        output.header.origin = tuple(origin)
        affine_transform(data, matrix[::-1, ::-1], offset=offset[::-1], order=1,
                         output=output.data, prefilter=False)
        if spec["added_noise_sd_ratio"]:
            points = np.random.default_rng(PANEL["sampling_seed"]).integers(n//4, 3*n//4, (16000, 3))
            idx = tuple(points.T[::-1])
            reference = map_coordinates(ref_data, (points @ matrix.T + offset).T[::-1],
                                        order=1, prefilter=False)
            before = float(np.corrcoef(reference, output.data[idx])[0, 1])
            scale = float(data[::4, ::4, ::4].std()) * spec["added_noise_sd_ratio"]
            rng = np.random.default_rng(PANEL["noise_seed"])
            for plane in output.data:
                plane += rng.standard_normal(plane.shape, dtype=np.float32) * scale
            after = float(np.corrcoef(reference, output.data[idx])[0, 1])
            noise_effect = dict(noise_std=scale, half_ncc_before=before, half_ncc_after=after)
        output.update_header_stats()
    return (rot, center, shift), noise_effect


def score_pose(pose, truth, origin, step, n, spec, ref):
    rot, center, shift = truth
    offsets = np.stack(np.meshgrid(*([np.linspace(-.25, .25, 9)]*3), indexing="ij"), axis=-1).reshape(-1, 3)
    ref_points = center + offsets[np.linalg.norm(offsets, axis=1) <= .25] * n * step
    assert len(ref_points) == PANEL["acceptance"]["landmarks"]
    query_points = (ref_points-center) @ rot.T + center + shift
    got = query_points @ pose[:, :3].T + pose[:, 3]
    def rms(expected):
        return float(np.sqrt(np.mean(np.sum((got-expected)**2, axis=1))))
    strict = equiv = rms(ref_points)
    sym = None
    if spec["group"] == "C2":
        # Determine the deposited twofold axes/centre from the reference alone.
        # A single symmetry operation applies to all landmarks.
        points = np.random.default_rng(PANEL["sampling_seed"]).integers(n//4, 3*n//4, (16000, 3))
        sample = ref[tuple(points.T[::-1])]
        alternatives = []
        for axis in range(3):
            signs = -np.ones(3, dtype=int)
            signs[axis] = 1
            for index in [(n-1)/2, n/2]:
                flip = ((points-index)*signs + index).astype(int)
                cc = np.corrcoef(sample, ref[tuple(flip.T[::-1])])[0, 1]
                alternatives.append((float(cc), axis, index))
        cc, axis, index = max(alternatives)
        sym = dict(axis="xyz"[axis], center_index=index, reference_self_ncc=cc)
        if cc > 0.5:
            signs = -np.ones(3)
            signs[axis] = 1
            pivot = origin + index*step
            equiv = min(strict, rms((ref_points-pivot)*signs+pivot))
    hand = bool(np.linalg.det(pose[:, :3]) > 0)
    return dict(rmsd_A=equiv, strict_rmsd_A=strict, correct_handedness=hand, symmetry=sym,
                pose_pass=hand and equiv <= PANEL["acceptance"]["rmsd_A_max"])


def check(entry, half1, half2, directory):
    spec = PANEL["cases"][entry]
    session = get_minimal_test_session()
    bundle_api.register_command("volume emalign", session.logger)
    def open_map(path):
        return run(session, f"open {StringArg.unparse(str(path.resolve()))} format mrc", log=False)[0]
    ref, original = open_map(half1), open_map(half2)
    n = ref.data.size[0]
    origin, step = np.array(ref.data.origin), np.array(ref.data.step)
    assert ref.data.size == original.data.size == (n,)*3
    np.testing.assert_allclose(original.data.ijk_to_xyz_transform.matrix, ref.data.ijk_to_xyz_transform.matrix)
    np.testing.assert_allclose(ref.data.rotation, np.eye(3))
    np.testing.assert_allclose(ref.data.cell_angles, [90]*3)
    ref_data = ref.full_matrix()
    rng = np.random.default_rng(PANEL["sampling_seed"])
    sample = rng.integers(2, n-2, (PANEL["acceptance"]["reopened_voxels"], 3))
    idx = tuple(sample.T[::-1])
    raw_ncc = float(np.corrcoef(ref_data[idx], original.full_matrix()[idx])[0, 1])
    qp, out = directory / "moving.mrc", directory / "aligned.mrc"
    truth, noise_effect = prepare(original, qp, spec, ref_data)
    session.models.close([original])
    qry = open_map(qp)
    start = time.monotonic()
    with patch.object(session.logger, "info", wraps=session.logger.info) as log:
        run(session, f"volume emalign #{ref.id_string} queryMap #{qry.id_string} refine true", log=False)
    elapsed = time.monotonic()-start
    msg = next(str(c.args[0]) for c in log.call_args_list if "V3 query scene to reference scene" in str(c.args[0]))
    pose = np.fromstring(msg.split("\n", 1)[1].replace("[", " ").replace("]", " "), sep=" ").reshape(3, 4)
    scores = score_pose(pose, truth, origin, step, n, spec, ref_data)
    run(session, f"save {StringArg.unparse(str(out))} models #{qry.id_string} format mrc", log=False)
    expected_scene = ref.data.ijk_to_xyz_transform.matrix.copy()
    displayed = qry.full_matrix()[idx].copy()
    session.models.close([qry, ref])
    reopened = open_map(out)
    assert reopened.data.size == (n, n, n)
    np.testing.assert_allclose(reopened.data.ijk_to_xyz_transform.matrix, expected_scene, atol=1e-5)
    written = reopened.full_matrix()[idx]
    np.testing.assert_array_equal(written, displayed)
    xyz = origin + sample*step
    src_ijk = ((xyz-pose[:, 3]) @ pose[:, :3] - origin) / step
    with mrcfile.mmap(qp) as m:
        expected = map_coordinates(m.data, src_ijk.T[::-1], order=1, prefilter=False)
    density_error = float(np.max(abs(written-expected)) / np.max(abs(expected)))
    session.models.close([reopened])
    hashes = {}
    for filename in (half1, half2):
        with filename.open("rb") as file:
            hashes[filename.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(entry=entry, shape=[n]*3, input_sha256=hashes, original_half_ncc=raw_ncc, noise_effect=noise_effect, alignment_s=elapsed,
                pose=pose.tolist(), **scores, reopened_voxels=len(written),
                relative_density_error=density_error,
                passed=scores["pose_pass"] and density_error < PANEL["acceptance"]["max_relative_density_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", choices=PANEL["cases"])
    parser.add_argument("half1", type=Path)
    parser.add_argument("half2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        result = check(args.entry, args.half1, args.half2, Path(scratch))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
