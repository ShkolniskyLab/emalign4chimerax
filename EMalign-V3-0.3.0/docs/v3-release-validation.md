# EMalign 0.2.0 release checks

The local release candidate defaults to V3–200 with reduced-grid Fit in Map. These checks used ChimeraX 1.12 on Linux, existing maps, and a wheel built from the upload tree. The wheel was unpacked into an isolated environment. The desktop installation and external repositories were unchanged.

## Two-input file alignment

Each `align --smooth-fit` invocation estimated its own starting pose and computed the query contour from the incoming smoothed query. Ground truth was used after alignment. Passing required the expected handedness and at most 3 Å RMSD over 257 physical landmarks. Each full-sized output was reopened. At 16,000 fixed-seed voxel positions, the written densities agreed with independent trilinear sampling of the original query under the reported transform, and with the reopened ChimeraX values. The maximum discrepancy in each check was below 0.0001 times the peak absolute sampled expected density.

| Map, pose and renderer | Native grid | Symmetry-aware RMSD (Å) | Exact-copy RMSD (Å) |
|---|---:|---:|---:|
| 37679-small-cpu | 800³ | 0.262 | 25.271 |
| 55222-large-cpu | 480³ | 0.071 | 0.071 |
| 74030-identity-cpu | 480³ | 0.207 | 0.207 |
| 74030-large-cpu | 480³ | 0.165 | 0.165 |
| 74030-large2-cpu | 480³ | 0.185 | 0.185 |
| 74030-small-cpu | 480³ | 0.182 | 0.182 |
| 75687-large-gpu | 800³ | 0.097 | 0.097 |

For 74030-large the actual reduced-query threshold was 0.0224616. The archived replay used 0.0225267 from the deposited half-map. EMD-37679 has C34 symmetry. Its density can align accurately while a named subunit lands at a different symmetry copy.

## Paired comparison with the V2 GUI settings

Each arm received the same two densities and grid geometry. V2 used 64³, 25 projections, masking at ChimeraX's initial displayed contours, final native Fit and seed 114 in the test harness. V3 used its default seed 114 and reduced-grid Fit. Both arms passed the 3 Å and handedness criteria in all four cases. Each aligned model was saved and reopened, and its complete density array and grid geometry were compared with the displayed output.

| Input | Paired grid | V2 final RMSD (Å) | V3 final RMSD (Å) |
|---|---:|---:|---:|
| 61220-small | 128³ | 0.402 | 0.245 |
| 2660-oblique | 128³ | 0.038 | 0.045 |
| 74030-large | 160³ | 0.685 | 0.176 |
| phantom | 80³ | 0.160 | 0.099 |

EMD-2660 used a known oblique perturbation of a ribosome map. The mirrored phantom used 24 analytic landmarks. For the paired 74030 run, both native 480³ inputs were averaged in 3×3×3 blocks to 160³, with the origin shifted to the center of each first block. The native-size V3 results appear separately above. This targeted panel uses one seed and includes previously studied structures. It does not establish a population-wide improvement or repeat all 32 historical poses.

## Bundle, GUI and resource checks

- **47 automated tests passed.** Coverage includes method selection, V2 compatibility, invalid-input preservation, current-input threshold selection, combined-transform interpolation, different axis spacings, reflections, independent scene movements, rotated grids and ordinary MRC save/reopen. In the host test environment run `python -m pytest -q tests` from the checkout.
- **The real Qt Align button executed V3 from the unpacked wheel** on the bundled 128³ example with both models moved independently. A headless Qt container supplied the tool window. The reopened array matched the aligned array exactly, the grid matched the reference scene, and full-map density correlation was 0.891629. This check did not exercise tool-window docking in a desktop session.
- **The registered command from the wheel** aligned native EMD-75687-large on CPU with six allowed physical cores. Alignment took 24.7 s, with a process high-water mark of 6.06 GiB through alignment. Ordinary save produced a full 800³ MRC, including when the initially opened query displayed a single plane. All 16,000 sampled reopened voxels exactly matched the displayed output. The landmark RMSD was 0.097 Å.
- **The CLI GPU run** on the same 800³ input rendered the full map on an RTX 4060 Laptop GPU using six CPU cores for the host process. The pose search and reduced-grid fit used the CPU. Timings in the companion JSON are single observations. The CLI timing includes its disk write, and the plugin alignment timing ends before file save.

[Measured values, poses, package versions and wheel checksum](v3-release-results.json)
