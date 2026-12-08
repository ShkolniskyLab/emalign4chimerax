# EMalign 0.3.0 pipeline and performance

EMalign estimates a transform from the query density map to the reference. It searches for the pose on reduced grids, then samples the original query once to produce the full-size output.

```mermaid
flowchart TD
    A["Reference and query maps"] --> B["Validate densities and grid geometry"]
    B --> C["Search up to 100³ from several starting poses"]
    C --> D["Refine candidates up to 200³ and select by sampled normalized correlation"]
    D -->|Default| E["Fit in Map on smoothed grids up to 120³"]
    D -->|refine false| F["Sample the original query once on the full reference grid"]
    E --> F
    F --> G["Replace the displayed query with the aligned volume"]
    G -->|Save| H["Full-size MRC in the reference scene frame"]
```

Starting poses include the identity, principal-axis candidates that allow a change of handedness, and both handedness candidates from one EMalign estimate using 25 projections on a 64³ grid. Fit smooths each reduced map with a Gaussian of σ = 4 Å and selects query voxels using the 98.5th percentile of the smoothed query. The final sampling uses trilinear interpolation. [Pose search](../src/v3_solver.py) · [Refinement and sampling](../src/v3.py)

## Large-map measurements

Each case ran in a fresh ChimeraX 1.12 process on Linux x86_64 using six CPU cores. RMSD is the independently verified positional error across 257 landmarks. Times are individual observations. Peak memory is process RSS through alignment, including the first drawn frame for the GUI measurements.

| EMDB entry | Grid | Entry point | RMSD (Å) | Align (s) | Save (s) | Peak memory (GiB) |
|---|---|---|---:|---:|---:|---:|
| EMD-75687 | 800³ native | Align button | 0.097 | 24.24 | 2.01 | 6.33 |
| EMD-29782 | 896³ native | Basic command | 0.152 | 30.81 | 2.48 | 8.43 |
| EMD-37903 | 960³ native | Basic command | 0.125 | 38.30 | 2.88 | 10.32 |
| EMD-75687 | 1,000³ padded | Align button | 0.258 | 38.96 | 3.18 | 11.82 |

The 1,000³ test uses the 800³ pair with 100 voxels of padding on each face. All four cases recovered the correct handedness, met the 3 Å acceptance threshold and reopened on the full reference grid. All 16,000 sampled densities per case matched the displayed output exactly. On a separate native 480³ case, EMD-74030, default Fit gave an RMSD of 0.165 Å. Explicit coarse alignment gave 12.818 Å. [Full acceptance report](v3-only-acceptance.md) · [Large-map measurements](../experiments/v3-200/qa/large-maps-0.3.0.json) · [Fit comparison](../experiments/v3-200/qa/74030-defaults-0.3.0.json)
