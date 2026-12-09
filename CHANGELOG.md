# Changes

## 0.3.1 (December 2026)

- New alignment method: a first estimate from the original EMalign method, followed by a correlation search and refinement with ChimeraX Fit in Map. It also handles highly symmetric maps such as virus capsids, including their handedness.
- The two maps may have different box sizes and voxel sizes.
- The aligned map is placed on the reference map's grid, so it can be saved and compared directly with the reference file.
- The NumPy requirement no longer limits EMalign to NumPy 1.x.
- The options `downsample`, `projections`, `method` and `mask` were removed; EMalign now chooses its working sizes itself. The options panel has two settings: Refine with Fit in Map, and Display detailed log.
- Both maps must be cubes; the command checks this and says so.

## 0.1.3 (February 2025)

- Previous Toolshed release.
