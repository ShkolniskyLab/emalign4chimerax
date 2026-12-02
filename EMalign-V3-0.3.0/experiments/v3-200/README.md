# V3–200 map alignment experiment

Run these examples from the repository root on Linux. The CLI and the ChimeraX **Align** button share the V3–200 solver. The basic CLI command runs the coarse alignment. Use `--smooth-fit` for the refinement enabled by default by the Align button. Its fixed search uses two grids capped at 100³ and 200³, 8,192 sampled points per level, and seed 114. A full-size MRC is produced on the reference grid. With GPU rendering selected, the pose search and optional ChimeraX refinement still run on the CPU.

## Run on the included example maps

Use Python 3.11. A CPU alignment without Fit in Map uses NumPy, SciPy, FINUFFT and mrcfile. The following versions were used for the packaging check.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.14.0 finufft==2.5.0 mrcfile==1.5.4
export PYTHON="$(command -v python)"
EXP=experiments/v3-200
bash "$EXP/run.sh" align tests/test_data/map_ref_2660.mrc \
    tests/test_data/map_transformed_2660.mrc aligned-2660.mrc --threads 2
```

Replace the two input paths to align your own maps. The output path must be new. The tested renderer accepts two equally sized cubic float32 MRC volumes with orthogonal axes in standard MAPC/MAPR/MAPS order and Cartesian grid orientations. It reads voxel spacing and origin from the headers. The reported 4×4 transform maps query XYZ coordinates to reference XYZ coordinates in angstroms.

For GPU output, install PyOpenCL in the experiment environment with `"$PYTHON" -m pip install pyopencl==2026.1.5`, then add `--device gpu`. This requires an NVIDIA OpenCL runtime with double-precision support, PyOpenCL and enough device memory for the source map and an output slab. CPU is the default. For the original full-resolution refinement add `--fit REF_CONTOUR QUERY_CONTOUR`, replacing both values with the density levels used for those maps in ChimeraX. Refined output is sampled from the original query with the combined transform.

### Reproduce the plugin refinement on two files

With the ChimeraX Python libraries available as described below:

```bash
bash experiments/v3-200/run.sh align tests/test_data/map_ref_2660.mrc \
    tests/test_data/map_transformed_2660.mrc aligned-2660-smooth.mrc --smooth-fit --threads 6
```

`--smooth-fit` computes the coarse pose from the two supplied files. It averages the maps to at most 120³, smooths each with σ = 4 Å, and derives its envelope level from the processed incoming query before placing it on the reference working grid. After fitting, it renders the combined pose directly from the original query. The Gaussian is applied only to the refinement copies. The original `--fit REF_CONTOUR QUERY_CONTOUR` option uses the native grid and a user-supplied query envelope. Choose one refinement mode per invocation.

Use a new output name on a filesystem that supports hard links. The smoothed mode needs space for one full float32 output (about 1.91 GiB at 800³), plus filesystem headroom. With the native Fit option, the coarse map is released before the final render. GPU rendering requires fp64, enough memory for the native query in one allocation plus a slab, and at most 2,147,483,647 source voxels. Use `--device cpu` on machines without a compatible GPU.

The original comparison over 32 poses of eight map pairs found 29/32 passes after coarse search and 28/32 after native Fit. A later replay using saved poses and frozen contours found 32/32 after reduced-grid refinement, with and without smoothing. For the smoothed replay, 26/32 matched the exact symmetry copy. These counts apply to estimated matrices. The current implementation uses the actual supplied query for its threshold. [End-to-end measurements for the current implementation](../../docs/v3-release-validation.md)

## Reproduce the 800³ CPU/GPU comparison

Use a Linux Python environment that can import the **ChimeraX 1.12 Python modules and their compiled libraries** as well as the four numerical packages above. A plain PyPI environment alone supports the CPU example; the benchmark calls ChimeraX Fit in Map. A Linux ChimeraX distribution can supply the interpreter or libraries. Set `PYTHON` to that interpreter and verify imports before starting. Both benchmark arms use NVML to measure GPU memory. Use a host with one visible NVIDIA GPU, an OpenCL driver for that device and ten available physical cores.

```bash
# Linux example for a ChimeraX distribution with lib/python3.11/site-packages.
# In a Python 3.11 environment with the four numerical packages installed:
export CHIMERAX_ROOT=/path/to/ChimeraX
export LD_LIBRARY_PATH="$CHIMERAX_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$CHIMERAX_ROOT/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
# Omit those two library-path changes if the selected interpreter already sees ChimeraX.
"$PYTHON" -m pip install pyopencl==2026.1.5 nvidia-ml-py==13.615.71
"$PYTHON" -c 'import numpy, scipy, mrcfile, finufft, pyopencl, pynvml; from chimerax.map_fit.fitcmd import fit_map_in_map'
```

1. Select a disk with space for eight float32 800³ maps (about 15.3 GiB), plus two temporary output maps (about 3.8 GiB) and filesystem headroom. Preparation streams four compressed half-maps from EMDB, verifies the MRC geometry, and generates four known-pose maps locally. Existing correctly named maps can be reused. The `-1.map` and `-2.map` files correspond to the deposited half-map numbers 1 and 2, respectively.
2. Use `lscpu -e=CPU,CORE,SOCKET,ONLINE` and `taskset -pc $$` to select ten allowed logical CPU IDs on **distinct physical cores**. Change the example list to match your machine.
3. Use a fresh results directory for a new comparison. The study resumes completed cases in the same directory. Keep inputs, code, affinity and hardware consistent within that directory.

```bash
EXP=experiments/v3-200
export V3_DATA="$PWD/$EXP/data"
export V3_RUN="$PWD/$EXP/runs/replication-01"
export CPU_IDS=0,1,3,6,8,10,12,13,14,15  # example from the published laptop
bash "$EXP/run.sh" prepare
bash "$EXP/run.sh" study
"$PYTHON" "$EXP/summary.py" "$V3_RUN" > "$V3_RUN/summary.csv"
```

For a shorter check after preparation, run `bash "$EXP/run.sh" worker EMD-75687-large cpu 1` and then the same command with `gpu`. The JSON for each trial is written under `$V3_RUN/raw/`. The full study validates CPU/GPU interpolation, then runs the six cases three times per backend, one process at a time. It measures time through both MRC writes, peak process RSS, sampled process VRAM and landmark accuracy before and after Fit in Map. The benchmark removes temporary aligned volumes after checking them; use `align` to keep a map.

The inputs are the two half-maps of EMD-37679 (1.10 Å) and EMD-75687 (0.83 Å). Each pair has the deposited pose and two known perturbations. The transform parameters are in [cases.py](cases.py) and the frozen fitting contours are in [contours.json](contours.json).

## Recorded results

Across the six case medians, total time on 10 CPU cores averaged **35.35 s**, and on those same cores plus the RTX 4060 Laptop GPU **27.97 s**. Peak process RAM was **6.28 / 6.13 GiB** and peak process VRAM **0 / 2.10 GiB**. Both arms passed the 3 Å criterion in all six cases after accounting for C34 symmetry in EMD-37679. When the exact deposited copy is required, four of six cases passed. The 20.9% time reduction compares two hardware configurations of this experiment.

[Full benchmark report (Hebrew)](published/report.md) · [36 measurements](published/measurements.csv) · [Raw poses and trial data](published/raw/) · [Interpolation check](published/preflight.json)

To summarize the archived data without downloading maps or running alignment, use `python3 experiments/v3-200/summary.py experiments/v3-200/published`.


### Upload-folder checks

The packaged launcher aligned the included 128³ example on the CPU and reopened the float32 output. Its voxel-density correlation with the reference increased from 0.135 to 0.891. On the EMD-75687 large-transform 800³ case, one fresh CPU run and one GPU run produced the same landmark RMSD, **0.516675 Å before Fit** and **0.098936 Å after Fit**. Both matched their archived case results within 0.000001 Å. The generated EMD-75687 small-transform fixture also matched the historical fixture at all 512,000,000 voxels. These spot checks used the cached native half-maps. The 36-row report above records the original study.
