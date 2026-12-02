# EMalign 0.3.0 acceptance checks

The release candidate passed the installation, desktop and pose-accuracy checks on Linux x86_64 with ChimeraX 1.12. **Align** and the basic command enable reduced-grid Fit. The command accepts `refine false` for a coarse alignment.

## Package and installation

| Check | Result |
|---|---|
| Local wheel | `chimerax_emalign-0.3.0-py3-none-any.whl`, SHA-256 `ba50951803fdbdfb9950eb3342b28278cbcb32b04e18d504574974a790e821e3` |
| Build | ChimeraX `devel build` produced the wheel from a clean copy of the packaging inputs. All 15 packaged Python modules matched the release source and the installed bundle byte for byte. Only the command module, GUI module and wheel record changed from candidate `c85f4469…`. |
| Install | `toolshed install` installed the local wheel and downloaded FINUFFT 2.5.1 into a new, isolated profile with network access. Restarted ChimeraX loaded both from that profile. NumPy 1.26.4 and SciPy 1.14.0 came from ChimeraX. |
| Automated suite | 42 tests passed. Coverage includes registered commands, migration errors, GUI defaults, empty and single-map sessions, invalid input, physical coordinates and MRC save/reopen. |

## Desktop alignment and MRC save

In a separate fresh GUI session, following the README with the original model positions and untouched map selectors produced the refined density hash below. The saved and reopened query matched the full 128³ reference grid, and the reference was preserved.

Each of four additional EMD-2660 runs opened the bundled reference and query afresh, moved both models independently and cropped the query display to one plane. The two button runs opened the tool from the menu after loading the maps. Both used the preselected maps. The default button used the initial Fit checkbox value. The coarse button run explicitly unchecked it.

| Pair compared | Logged scene matrices | SHA-256 of the full reopened 128³ density |
|---|---|---|
| Default Align and basic command | Identical | `058d0c96c57e25df16fe3c2c51cd4ef757608940b3c3aaa10b0934183062e63e` |
| Align with Fit unchecked and command with `refine false` | Identical | `07d5dc983b6debed2558acf085450dfc70349ae225a4958e5bc3530624e2e074` |

All four outputs matched the reference scene grid and the displayed query density after an ordinary MRC save and reopen. Reference densities and positions were preserved. On 16,000 sampled voxels per output the maximum discrepancy from independent trilinear interpolation was below 1.6 × 10⁻⁷ of the peak sampled density. The density hashes also match the earlier measurements on this host. [Desktop results](../experiments/v3-200/qa/desktop-0.3.0.json) · [Desktop check](../experiments/v3-200/qa/desktop.py)

## EMD-74030 default-command regression

An independent QA run opened the 480³ reference and query afresh for each command. It used the same known large rotation and translation in each case, scored the logged pose at 257 physical landmarks and hashed the entire output array. The acceptance threshold for the default command was correct handedness and RMSD ≤3 Å.

| Command setting | Landmark RMSD (Å) | Correct handedness | Fit diagnostic |
|---|---:|---|---|
| Default | 0.164804 | Yes | Present |
| `refine true` | 0.164804 | Yes | Present |
| `refine false` | 12.817975 | Yes | Absent |

The default and explicit Fit returned identical logged matrices and density hashes. This is a regression check on a previously studied structure. [Input hashes, full matrices and measurements](../experiments/v3-200/qa/74030-defaults-0.3.0.json)

## Large maps on the final wheel

All four cases passed the predeclared 3 Å limit on 257 physical landmarks, recovered the correct handedness, and saved and reopened at the full reference grid size. The two EMD-75687 rows use the same physical input pair and pose. The 896³ and 960³ cases each use two independently deposited half maps, with a fixed rigid transform applied to half 2 before alignment.

| EMDB entry | Input grid | Entry point | Independent RMSD (Å) | Align (s) | First drawn frame (s) | Save (s) | Reopen and sample (s) | Peak through alignment (GiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| EMD-75687 | 800³ native | Align button | 0.097 | 24.24 | 24.37 | 2.01 | 0.43 | 6.33 |
| EMD-75687 | 1,000³ padded | Align button | 0.258 | 38.96 | 39.12 | 3.18 | 0.85 | 11.82 |
| EMD-29782 | 896³ native | Basic command | 0.152 | 30.81 | — | 2.48 | 0.60 | 8.43 |
| EMD-37903 | 960³ native | Basic command | 0.125 | 38.30 | — | 2.88 | 1.96 | 10.32 |

All cases used fresh ChimeraX 1.12 processes on the same six CPU cores with the final wheel identified above. The 800³ row uses the repeat that measured the first displayed frame. The initial run took 25.07 s and returned the same logged pose. The 1,000³ measurement reproduced the preceding candidate’s RMSD of 0.258 Å. The two desktop cases ran during input downloads. The single-run timings include the effects of host load and filesystem caching.

QA independently read each saved MRC. All 16,000 displayed density samples per case matched the reopened file exactly. Across an additional 16,000 independently sampled voxels per case, the largest relative interpolation error was 2.60 × 10⁻⁵ against the 10⁻⁴ limit. For the 960³ carboxysome, the 60 icosahedral operators were validated on half 1 before alignment. The best operator was the identity, so the exact-copy and symmetry-equivalent errors agree. The 1,000³ test adds 100 voxels of padding at each face of the original 800³ grid. [Measurements, poses, hashes and independent QA](../experiments/v3-200/qa/large-maps-0.3.0.json) · [EMD-29782](https://www.ebi.ac.uk/emdb/EMD-29782) · [EMD-37903](https://www.ebi.ac.uk/emdb/EMD-37903)

## Historical measurements

The following capacity and held-out measurements used the preceding 0.3.0 wheel, SHA-256 `c85f44691ab227847da9c56180c496e80a203cd60c7b4fcf6063f714cb4d4a0f`.

### 1,000³ capacity on the desktop

On six physical CPU cores, the installed 0.3.0 Align button processed the asymmetric EMD-75687 pair padded from 800³ to 1,000³. Padding 100 voxels on each face and adjusting the origin kept the deposited physical coordinates. The query initially displayed only plane 500.

| Measurement | Result |
|---|---:|
| Align click to completed alignment | 31.45 s |
| Align click to first displayed aligned frame | 31.66 s |
| Ordinary MRC save | 2.58 s |
| Reopen and read the full array | 2.35 s |
| Process peak memory through alignment | 11.84 GiB |
| Output size | 4,000,001,024 bytes |
| Landmark RMSD over 257 points | 0.258 Å, correct handedness |

The reopened grid matched the reference geometry. All 16,000 sampled reopened values agreed exactly with the displayed result. The maximum discrepancy against independent inverse interpolation of the input was 6.05 × 10⁻⁷ of the peak sampled density. This is one CPU capacity measurement on a padded input. Data content, display settings, hardware and storage affect timings. [Capacity measurements](../experiments/v3-200/qa/capacity-0.3.0.json) · [Repeat the capacity check](../experiments/v3-200/qa/capacity.py)

### Independent EMDB half-map pairs

Each pair below was scored once against the frozen test plan. The 0.3.0 wheel's registered command aligned half 1 and an independently transformed half 2 with `refine true`. The solver received only those two input maps. The applied pose was used to score handedness and RMSD on 257 physical landmarks. Each MRC file was saved normally, reopened and checked against the grid, the displayed density and an independent inverse interpolation of the input.

| EMDB entry | Challenge | RMSD (Å) | Exact-copy RMSD (Å) | Maximum relative density error | Result |
|---|---|---:|---:|---:|---|
| EMD-83051 | asymmetric | 0.048 | 0.048 | 1.22e-06 | Pass |
| EMD-55628 | symmetric | 0.058 | 0.058 | 3.18e-07 | Pass |
| EMD-66879 | controlled lower signal | 0.110 | 0.110 | 5.99e-07 | Pass |

3/3 passed the predeclared criteria, including correct handedness and RMSD ≤3 Å. The lower-signal case used a predeclared addition of independent Gaussian noise. These are three poses on three previously unused structures. [Protocol and reproduction](../experiments/v3-200/qa/README.md) · [Results, matrices and input hashes](../experiments/v3-200/qa/heldout-0.3.0.json)

The current validation covers Linux x86_64 and ChimeraX 1.12. Native 1,000³ acquisitions and other platforms remain outside the measured scope.
