# EMalign for ChimeraX

EMalign aligns two density maps of the same structure automatically. It finds the rotation, shift and handedness (mirror image or not) that bring the second map (the *query*) onto the first (the *reference*). It needs no starting position and no information about the symmetry of the maps.

Typical uses are aligning two half maps, or two maps of the same molecule from different datasets, before comparing them.

EMalign is meant for two maps of the same structure. To fit a small part into a larger map, use ChimeraX **Fit in Map** instead.

The two maps may have different box sizes and voxel sizes. Each map must be a cube (the same number of voxels along x, y and z).

## Install

### From the ChimeraX Toolshed

In ChimeraX, open **Tools → More Tools…**, search for EMalign and click **Install**. Or type in the ChimeraX command line:

```
toolshed install EMalign
```

Then restart ChimeraX. The first installation needs an internet connection, because ChimeraX also downloads the FINUFFT package that EMalign uses.

### From the source code

Download or clone this repository. In the ChimeraX command line, run the following, where `PATH` is the folder that contains `bundle_info.xml`:

```
devel build PATH
devel install PATH
devel clean PATH
```

Then restart ChimeraX. The EMalign tool appears under **Tools → Volume Data**:

<img src="images/img.png" width="600" alt="EMalign in the Tools, Volume Data menu"/>

EMalign 0.3.1 was tested with ChimeraX 1.12 on Windows 11 and on Linux. It has not yet been tested on macOS.

## User guide

1. **Open the two maps**: first the reference, then the query.

2. **Open the EMalign tool**: **Tools → Volume Data → EMalign**, or **Volume → EMalign**.

   <img src="images/step 1.png" width="600" alt="Opening EMalign from the Volume menu"/>

3. **Choose the maps**: pick the query map and the reference map in the two menus. If you open the tool after opening the maps, it picks them for you. If you open maps while the tool is already open, check the menus and pick the maps yourself.

   <img src="images/step 2.png" width="600" alt="Choosing the reference map"/>

4. **Options** (optional): click **options** to see two settings.
   - **Refine with Fit in Map** (on by default): after EMalign finds the alignment, ChimeraX Fit in Map polishes it. Leave this on for the most accurate result.
   - **Display detailed log**: writes more information to the log, including how long the run took.

   <img src="images/step 3.png" width="600" alt="EMalign options"/>

5. **Align**: click **align**. ChimeraX does not respond while EMalign runs, which takes from several seconds to a few minutes depending on the map size (see below).

   <img src="images/step 4.png" width="600" alt="The align button"/>

6. **The result**: the query map now overlaps the reference. Its data are replaced by the aligned map, placed on the reference map's grid (same box, voxel size and origin). The log shows the transformation that was applied.

   <img src="images/step 5.png" width="600" alt="The aligned maps"/>

7. **Save the aligned map**: use **File → Save**, or the command below (use the model number of your query). The saved map has the reference's box, voxel size and origin, so other programs can compare it directly with the reference file.

   ```
   save C:/path/to/aligned.mrc models #2 format mrc
   ```

## Command line

```
volume emalign #1 queryMap #2
```

`#1` is the reference and `#2` is the query. Options:

| Option | Default | Meaning |
|---|---|---|
| `refine true/false` | `true` | Refine the result with ChimeraX Fit in Map. |
| `showLog true/false` | `true` | Write details of the run to the log. |
| `showParam true/false` | `true` | Write the applied transformation to the log. |

For example, `volume emalign #1 queryMap #2 refine false` aligns without the Fit in Map step.

**Scripts written for EMalign 0.1.x**: the options `downsample`, `projections`, `method` and `mask` no longer exist. EMalign now chooses its working sizes itself. Remove these options, or the command stops with an error.

## Good to know

- **The query is changed.** After aligning, the query's data are the aligned map. To align again from the start, open the query file again. The aligned map keeps the query's name, so save it under a new name to avoid mixing it up with the original.
- **Keep the reference where it is.** If you move the reference with the mouse before aligning, ChimeraX stores that move in the saved file's header in a form that only ChimeraX reads. Other programs would then see the saved map shifted relative to the reference file. Moving the query is fine.
- **Symmetric maps.** For a map with symmetry, several alignments fit equally well, and EMalign returns one of them. All of them are correct.
- **Very large maps.** ChimeraX shows very large maps (such as 800³) as a single slice. Fit in Map cannot run on a slice, so EMalign uses its own refinement instead and says so in the log. The result is still accurate.
- **Time and memory.** Measured on a Windows laptop with 32 GB of memory:

  | Map size | Time | Memory |
  |---|---|---|
  | up to 128³ | 15–45 s | under 1 GB |
  | 256³ | 20–70 s | about 2 GB |
  | 512³ | 30–70 s | up to 9 GB |
  | 800³ | 1–5 min | up to 23 GB |

  The memory is for the whole ChimeraX program, including the two maps.

## How well it works

EMalign 0.3.1 was tested on 855 alignment problems made from five structures in the EMDB (EMD-11713, EMD-21375, EMD-4415, EMD-52282 and EMD-52522), with random rotations, shifts and mirror images, added noise, blurring, and different box and voxel sizes. It found the correct alignment in 845 of them, and it never returned a mirror image of the correct answer. On five pairs of independently deposited maps of the same molecule, it aligned all ten directions correctly.

## Citing EMalign

If you use EMalign, please cite:

Harpaz Y, Shkolnisky Y. Three-dimensional alignment of density maps in cryo-electron microscopy. *Biological Imaging* 3, e8 (2023). https://doi.org/10.1017/S2633903X23000089

## Authors

Yoel Shkolnisky (Tel Aviv University).

Contributors:
- Yuval Abeles: the first ChimeraX version of EMalign (0.1).
- Liran Raanan Cohen: EMalign 0.3.

The original EMalign algorithm is by Yael Harpaz and Yoel Shkolnisky (see the paper above).

Information for developers, including how the method works and how to run the tests, is in [docs/DEVELOPERS.md](docs/DEVELOPERS.md).

## License

GNU General Public License v3. See [LICENSE](LICENSE).
