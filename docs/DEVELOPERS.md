# EMalign for ChimeraX: information for developers

This page is for people who change or test the code. User instructions are in the [README](../README.md).

## How the alignment works

EMalign 0.3 aligns the query to the reference in three steps. Internally the method is called **V3** (also "V3–200", after the largest working grid).

1. **First estimate.** Both maps are reduced to 64³, and the original EMalign method (Harpaz and Shkolnisky, 2023) estimates the rotation from common lines between 25 projections of each map. Both handedness options (the map and its mirror image) are kept.
2. **Search.** Starting from these estimates, and from extra starting orientations taken from the maps' own symmetry axes and from matching pairs of axes in the two maps, a correlation search refines the pose on working grids of at most 100³ and then 200³ (or the maps' own size if smaller). The candidates are then ranked again on 8 fresh sets of sampled points, and the best one is kept.
3. **Refinement.** By default, ChimeraX Fit in Map refines the result on the full maps, with the same settings as EMalign 0.1.x (correlation, envelope at the query's surface level). The final transformation is applied once to the original query, and the result is written on the reference map's grid. If the query has no surface level (for example a very large map shown as a single slice), EMalign uses its own refinement on a reduced, smoothed grid instead and writes a warning to the log.

The working sizes are fixed. The 0.1.x options `downsample`, `projections`, `method` and `mask` were removed; the command refuses them with a message.

The 0.3.0 pipeline and its measurements are described in [pipeline-and-performance.md](pipeline-and-performance.md).

## Source files

| File | Contents |
|---|---|
| `src/__init__.py` | ChimeraX bundle registration (command and tool). |
| `src/emalign_cmd.py` | The `volume emalign` command: checks the input, runs the alignment, runs Fit in Map, writes the result on the reference grid. |
| `src/emalign_gui.py` | The EMalign panel (map menus, align button, options, help). |
| `src/v3.py` | Step 2 and the reduced-grid refinement: working grids, pose search, rendering the aligned map. |
| `src/v3_solver.py` | The multi-start correlation search. |
| `src/v3_extra.py` | Extra starting orientations from the maps' own symmetry, and the final ranking on fresh samples. |
| `src/paired_axes.py` | Extra starting orientations from matching pairs of axes in the two maps. |
| `src/align_volumes_3d.py`, `src/align_projection_2d.py`, `src/commonline_R2.py`, `src/genRotationsGrid.py`, `src/cryo_project_itay_finufft.py`, `src/common_finufft.py`, `src/fastrotate3d.py`, `src/register_translations_3d.py`, `src/reshift_vol.py`, `src/utils.py` | The original EMalign method used in step 1: projections, common lines, rotation grid, translations. |

## Build and install from source

In the ChimeraX command line, where `PATH` is the folder that contains `bundle_info.xml`:

```
devel build PATH
devel install PATH
devel clean PATH
```

`devel build` writes the wheel under `dist/`. To install a wheel directly:

```
toolshed install "PATH/dist/chimerax_emalign-0.3.1-py3-none-any.whl"
```

Restart ChimeraX after installing. A clean installation needs network access to download FINUFFT from PyPI. The bundle declares FINUFFT, SciPy, NumPy and the required ChimeraX modules as dependencies (see `bundle_info.xml`).

Versions used in the 0.3.1 tests: ChimeraX 1.12, FINUFFT 2.5.0, NumPy 1.26.4.

## Run the tests

The unit tests need a Python environment with the ChimeraX 1.12 modules and their compiled libraries, Qt, FINUFFT, NumPy, SciPy, mrcfile and pytest. From the repository root:

```
python -m pytest -q tests
```

Test data: `tests/test_data/map_ref_2660.mrc` and `tests/test_data/map_transformed_2660.mrc` (the README example).

## Benchmark and experiments

- [experiments/v3-200/README.md](../experiments/v3-200/README.md): a standalone command-line version of the alignment (Linux; optional NVIDIA OpenCL rendering) and the benchmark scripts.
- [v3-only-acceptance.md](v3-only-acceptance.md): acceptance checks for 0.3.0.
- [v3-release-validation.md](v3-release-validation.md): earlier V3 measurements.
- [scene-save-validation.md](scene-save-validation.md): checks that saved maps line up with the reference.

### Release test results for 0.3.1 (ChimeraX 1.12, Windows 11)

- 855 test cases from five EMDB structures (EMD-11713, EMD-21375, EMD-4415, EMD-52282, EMD-52522), covering random poses with and without mirroring, noise, blur, warping, and different box and voxel sizes: 845 correct (error at most 3 Å with the correct hand), and never mirrored.
- Five pairs of independently deposited maps (EMD-10101/11638, EMD-19687/45079, EMD-21457/22221, EMD-52296/56072, EMD-7770/72471), both directions: 10 of 10 correct, error 0.13–1.41 Å.
- Manual tests of the panel and the command: all passed.

## Known limitations

- Maps must be cubes. Non-cubic maps are refused with a message.
- When the query has no surface level, the fallback refinement repeats the whole search, so very large maps take about 4 times longer than with Fit in Map.
- The map menus in the panel are not updated when maps are opened while the panel is open.
- If the reference was moved in the scene before aligning, the saved map stores that move in a ChimeraX-specific header label, which other programs ignore.

## Making a release

1. Set the version in `bundle_info.xml`.
2. Run the unit tests and the benchmark smoke tier.
3. Build the wheel with `devel build`, and install and try it in a clean ChimeraX.
4. Update the README and the description in `bundle_info.xml` (this text appears on the Toolshed page).
5. Merge the release branch into `main` and tag it (for example `v0.3.1`).
6. Upload the wheel to the ChimeraX Toolshed.
