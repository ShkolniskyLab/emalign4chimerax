# Independent 0.3.0 half-map panel

The three entries, rotations, translations, scoring thresholds and random seeds in [the frozen panel](heldout-panel.json) were selected before alignment. Each uses deposited half 1 as reference and a transformed copy of half 2 as the query. The three entries are EMD-83051 (yeast replisome, C1), EMD-55628 (human mTOR complex, C2) and EMD-66879 (archaeal 50S ribosomal subunit, scored against its exact copy). The last challenge adds seeded independent Gaussian noise to its transformed moving half. The report records its measured effect. Each native half is a 480³ float32 MRC.

Use a Python environment with the 0.3.0 ChimeraX bundle, SciPy and mrcfile. Obtain the two named half maps per accession from its EMDB page and decompress them. The scorer does not download anything. With an existing writable output directory and approximately 1 GB of temporary space per case, run the example below in this directory. Repeat it with the other two entry numbers and their files.

```sh
python heldout.py 83051 emd_83051_half_map_1.map emd_83051_half_map_2.map results/83051.json
```

The installed bundle receives only the reference and moving map. Its registered command runs with `refine true`, the setting used by the checked Align checkbox. Ground truth is used to synthesize the query and to score the resulting pose. A pass requires correct handedness, RMSD ≤3 Å over 257 geometric landmarks, matching full MRC grid geometry, exact agreement between 16,000 displayed and reopened density samples, and independent inverse-transform interpolation within a relative peak error of 0.0001. The scorer derives the native C2 axis and centre from the reference density alone; it checks symmetry-equivalent and exact-copy errors separately. A failing accuracy result is written before the command returns a nonzero exit code. A file/geometry verification exception is reported separately.

[EMD-83051](https://www.ebi.ac.uk/emdb/EMD-83051) · [EMD-55628](https://www.ebi.ac.uk/emdb/EMD-55628) · [EMD-66879](https://www.ebi.ac.uk/emdb/EMD-66879)
