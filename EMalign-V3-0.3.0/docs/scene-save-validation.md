# Historical validation of the V2 plugin (0.1.4)

The alignment runs on the density arrays and places the result in the reference scene frame. When Fit in Map runs, the plugin samples the fitted density on the output grid before saving. The MRC therefore reopens in the fitted position in ChimeraX.

## Regression tests

The following command was run against the historical 0.1.4 source tree in an environment with ChimeraX, pytest and the bundle dependencies.

```sh
python -m pytest -q tests/test_scene_output.py tests/test_shift_units.py tests/test_translation_buffers.py tests/test_common_lines.py
```

All **19 regression cases** passed on the packaged 0.1.4 source under ChimeraX 1.12. Coverage includes batched common-line geometry, working-grid shift units, translation buffer reuse for different input types, and scene/save behavior. The historical `tests/test_emalign.py` is a legacy standalone script and was outside this run.

The eight scene/save cases produced seven failures and one pass on upstream commit `e32eb80`. All eight passed with the fix. The test supplies a known coarse pose and exercises the real Fit in Map, MRC save and MRC open operations. The bundle also built successfully as a wheel.

## Full alignment check

In a separate end-to-end check, the real coarse solver aligned two synthetic 64³ maps containing eight asymmetric landmarks at a voxel spacing of 1.5 Å. Each scene setup was run with seed 114, with and without final refinement. Each output was saved as MRC and reopened in ChimeraX 1.12. RMSD is measured in scene coordinates against the known landmark positions.

| Scene setup | Fit in Map | Displayed RMSD (Å) | Reopened RMSD (Å) |
| --- | --- | ---: | ---: |
| Original model positions | Off | 2.8784 | 2.8784 |
| Original model positions | On | 0.3357 | 0.3357 |
| Query rotated and translated | Off | 2.1728 | 2.1728 |
| Query rotated and translated | On | 0.3384 | 0.3384 |
| Reference rotated and translated | Off | 1.2176 | 1.2176 |
| Reference rotated and translated | On | 0.3850 | 0.3850 |
| Both models moved independently | Off | 0.6809 | 0.6809 |
| Both models moved independently | On | 0.3801 | 0.3801 |

In all eight runs the reopened voxel array matched the displayed array bit for bit. The difference between displayed and reopened landmark RMSD stayed below 0.000001 Å. Input file hashes were unchanged. These measurements cover matched box sizes.

[Recorded end-to-end landmark results](scene-save-results.json). The JSON records the tested local V2 module hash; these measurements describe the earlier V2 distribution.
