# EMalign for ChimeraX

EMalign 0.3.1 uses V3–200 to align two density maps of the same structure. The maps must be finite real volumes with cubic arrays, orthogonal grid axes and positive voxel spacings. The reference and query may differ in box size and voxel size; the aligned query is placed on the reference grid. Each grid may have its own origin, per-axis spacing and rotation. The models may have independent positions in the scene.

## Install in ChimeraX

The release checks use ChimeraX 1.12 on Linux x86_64. A clean installation needs network access to download FINUFFT from PyPI. The 0.3.1 benchmark used FINUFFT 2.5.0 and NumPy 1.26.4. For a local wheel, enter the following in the ChimeraX command line, substituting the wheel's path, then restart ChimeraX.

```text
toolshed install "/path/to/chimerax_emalign-0.3.1-py3-none-any.whl"
```

To build the wheel from a clean source checkout, use the directory containing `bundle_info.xml`. The wheel is written under `dist/`. The bundle declares FINUFFT, SciPy, NumPy and the required ChimeraX modules as dependencies.

```text
devel build "/path/to/emalign4chimerax-github-upload"
```

## Try the included maps

1. Open `tests/test_data/map_ref_2660.mrc` and then `tests/test_data/map_transformed_2660.mrc`.
2. Open **Tools → Volume Data → EMalign**. With the maps opened in this order, the new tool selects the first as the reference and the second as the query. Check these selections if other maps are open. Click **Align**.
3. To save the aligned query, use the commands below with the model ID shown for your query. Open the saved file and check that its density overlays the displayed aligned map.

```text
save "/path/to/aligned-2660.mrc" models #2 format mrc
open "/path/to/aligned-2660.mrc"
```

**Align** and the basic command both enable **Refine with Fit in Map**, which, as in EMalign 0.1.x, runs ChimeraX Fit in Map (correlation, envelope at the query's contour) after the EMalign alignment. Use the first command for a final alignment. The second requests the alignment without Fit in Map, which can have a larger positional error.

```text
volume emalign #1 queryMap #2
volume emalign #1 queryMap #2 refine false
```

Run each comparison from the original query. Successful alignment replaces the open query's data and places it on the full reference grid in scene coordinates. To reopen the result alongside the original reference file in a new session, leave the reference model in its original scene position before aligning. For a rotated reference frame, ChimeraX encodes rotation in an MRC label. Readers must recognize that label to reproduce the orientation verified here with ChimeraX. For an old command that includes `method`, `downsample`, `projections` or `mask`, remove those options and choose the refinement setting explicitly.

## What V3 computes

[Earlier 0.3.0 pipeline diagram and performance measurements](docs/pipeline-and-performance.md)

The CPU search uses working grids capped at 100³ and 200³. Its 64³ projection estimate supplies reflected and unreflected poses. The solver also tests orientations derived from axes in the reference and query, then ranks candidates on fresh density samples at the finest working grid. By default, ChimeraX Fit in Map refines the selected pose using the displayed query contour. EMalign applies the final transform to the original query and writes its density on the reference grid. If the query has no surface contour, the command reports a warning and uses reduced-grid refinement. On symmetric maps, several poses can give the same density fit.

The ChimeraX tool uses CPU rendering. The Linux experiment CLI also offers NVIDIA OpenCL rendering. [Standalone CLI and benchmark](experiments/v3-200/README.md) · [0.3.0 acceptance checks](docs/v3-only-acceptance.md) · [Earlier V3 measurements](docs/v3-release-validation.md)

To run the tests, use a Python environment with ChimeraX 1.12 modules and their compiled libraries, Qt, FINUFFT, NumPy, SciPy, mrcfile and pytest. From the checkout run `python -m pytest -q tests`.
