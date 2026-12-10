# Meristem micro-CT cell segmentation pipeline

CPU-only Python scripts that turn one reconstructed micro-CT stack of plant tissue (8-bit TIFF) into a cell label volume, a per-cell table and label stacks for MorphoGraphX. Three napari tools cover the manual steps: cropping, organ selection and clean-up of the cells. No neural network and no GPU are used.

## Setup

One conda environment, `meristem`, runs everything: `run_all.sh`, every stage script and the three window tools.

```
git clone https://github.com/ItsReallyMe2/Micro-CT-Cell-Segmentation-Pipeline.git
cd Micro-CT-Cell-Segmentation-Pipeline
conda env create -f environment.yml
conda activate meristem
```

Input is one single-channel TIFF stack with isotropic voxels, 8-bit. Use a new work folder for each segmentation setting.

## The run, in order

A full run is five steps; only steps 2 and 3 compute, the others are done at the screen. `SCAN.tif` is the scan and `WORK` a new work folder.

1. **Crop (optional).** Drag a box over the part of the scan to process. Ctrl+S prints the `--crop` option for the next commands.

   ```
   python crop_napari.py SCAN.tif
   ```

2. **Masks, then mark the organs.** The first command takes minutes and stops after the tissue masks. In the window, paint one short stroke per organ, name it, add one stroke named `other` for the remaining tissue, press Grow, then Save.

   ```
   bash run_all.sh SCAN.tif WORK --tight-mask --stop-after-masks --crop Z0:Z1,Y0:Y1,X0:X1
   python organs_napari.py WORK/organs
   ```

3. **Segmentation.** The same command with `--organs` in place of `--stop-after-masks`. It segments, measures, exports and ends by writing one clean-up package per named organ into `WORK/proofread/`.

   ```
   bash run_all.sh SCAN.tif WORK --tight-mask --organs WORK/organs --mask-signal --crop Z0:Z1,Y0:Y1,X0:X1
   ```

4. **Clean-up, one organ at a time.** Correct the cells in the window and save, then import. Repeat for each organ you want to clean; `SAM` stands for the organ's name.

   ```
   python proofread_napari.py WORK/proofread/SAM
   python s07_proofread.py import --pkg WORK/proofread/SAM
   ```

5. **Quantification of all named organs.** Cleaned organs are measured from the corrected cells, the others from the automatic cells.

   ```
   python s09_all_organs.py --work WORK
   ```

Without the organ step, one command runs the whole segmentation with the automatic organ pieces: `bash run_all.sh SCAN.tif WORK --tight-mask`.

## Flags of `run_all.sh`

Every optional behaviour is off unless its flag is given; without flags the pipeline segments the whole file with the automatic organ pieces.

```
bash run_all.sh SCAN.tif WORK [CONFIG.json] [flags]
```

| Flag | What it does | Default |
| --- | --- | --- |
| `--crop z0:z1,y0:y1,x0:x1` | Process only this box (slices, rows, columns). Positions in the outputs count from the corner of the box; calibration still uses the whole file. | whole file |
| `--stop-after-masks` | Stop after the masks and write `WORK/organs` for the organ tool. | off |
| `--organs WORK/organs` | Full run that uses the organs you marked in the cell table, the stacks and QC. No stacks for `other`. | automatic pieces |
| `--proofread` | Write a clean-up package per automatic piece of at least 200 cells, in a run without `--organs`. | off |
| `--no-proofread` | Write no clean-up packages. | packages are written with `--organs` |
| `--mask-signal` | Each organ's signal stack shows that organ only; the rest of its box is black. | whole box |
| `--skip-volumes` | Leave out the three whole-volume TIFFs (about 6 times the input size). | written |
| `--tight-mask` | Tighter tissue mask: opens narrow dark gaps between organs and trims the halo. | off |
| `--tight-mask-level F` | Strength of the tight mask; switches it on. Higher is more aggressive; 0.6 and above floods lumens. | 0.4 |
| `--tight-mask-trim N` | Depth in voxels to which dark voxels are removed at the surface. | 4 |
| `--tight-mask-width W` | Minimum width in voxels of a channel the outside may enter. | 4 |
| `--drop-dark-cells` | Leave cells flagged `dark_cell` out of the exported stacks. | kept |
| `--dark-cell-share S` | Bright share below which a cell reaching the outside is flagged `dark_cell`. | 0.2 |
| `--cellpose dense` | Cellpose cells replace the classical ones in dense tissue, wherever Cellpose finds cells. `unresolved` adds the transition tissue, `all` is everything. See "Cellpose" below. | off |
| `--cellpose-validate` | Keep the classical cells and score each one against Cellpose, instead of replacing them. | replace |
| `--cellpose-scale S` | Enlargement of the image before Cellpose: 1, 2 or 3. Cost grows with S cubed. | 2 |
| `--cellpose-max-blocks N` | Trial run of Cellpose on the N blocks with most candidate tissue; the rest stays classical. | all blocks |
| `--cellpose-norm local` or `bright` | Image normalisation for Cellpose. | `local` for dense and unresolved, `bright` for all |
| `--cellpose-invert` | Give Cellpose the inverted image (lumens bright). | off |
| `--cellpose-model NAME` | Cellpose model name or path. | default of the installed Cellpose |
| `--cellpose-cpu` | Run Cellpose on the CPU even if a GPU is found. | GPU if found |
| `--peel-mode layers` with `--peel N` | Leave the N outermost cell layers out of the stacks (whole cells). | no peeling |
| `--peel-mode depth` with `--peel N` | Leave out cells whose centre is closer than N voxels to the surface. | no peeling |
| `--peel-mode erode` with `--peel N` | Erode the tissue by N voxels before segmentation; cells at the new rim are cut. Needs its own work folder. | no peeling |
| `--peel-air` | Count enclosed air spaces as outside too. With `erode` the segmentation runs twice. | outer surface only |
| `--peel-class objects_only` or `unresolved` | Peel only above low-confidence tissue. | all |
| `--peel-max-tier K` | `layers` and `depth` only: peel only cells with evidence tier K or lower. | off |

`CONFIG.json` is an optional third argument that overrides parameters, for example the file the crop tool saves or `{"voxel_size_um": VALUE}`. `bash run_all.sh --help` prints the flags.

## Cellpose (optional, on this branch)

`--cellpose` hands part of the tissue to [Cellpose](https://github.com/MouseLand/cellpose) after the classical segmentation. The classical cells stay everywhere except where Cellpose is asked to take over and finds cells. The column `method` in `cells.csv` records which method made each cell.

Cellpose and PyTorch are part of `environment.yml` on this branch and come from conda-forge with everything else, so there is still one environment. Cellpose needs a GPU to be practical (CUDA on Linux, the Apple GPU on a Mac). It downloads its model on first use, so that machine needs internet access then.

Do not `pip install` Cellpose or PyTorch into the environment on a Mac. The pip build of PyTorch brings its own copy of the OpenMP library, a second one next to the copy the rest of the environment uses, and Python stops with `OMP: Error #15`. If that happened, build the environment again:

```
conda deactivate
conda env remove -n meristem
conda env create -f environment.yml
conda activate meristem
```

How it handles scale:

- **Scan size.** Cellpose runs only on blocks that contain the chosen tissue (128 voxels wide plus a 24-voxel overlap), one block at a time, so memory does not grow with the scan. `--estimate` prints how much there is to compute; the first finished block gives the time left.
- **Cell size.** Dense cells are about 8 to 12 voxels across. Each block is enlarged `--cellpose-scale` times before Cellpose and the result is sampled back to the voxels of the scan. Scale 2 costs 8 times as much as scale 1.
- **Contrast.** Outside the tissue the image is set to zero. With `local` normalisation the weak texture of dense tissue is stretched to the full range.

A classical cell is replaced only if Cellpose cells cover at least half of it; otherwise it stays, so tissue where Cellpose finds nothing keeps its classical cells. Voxels of replaced cells that Cellpose left empty go to the nearest Cellpose cell. Cellpose cells get the same evidence tiers as classical cells; the thresholds were calibrated on classical cells and are conservative for Cellpose cells.

Try it on a finished run first, on a few blocks:

```
python s02b_cellpose.py --work WORK --estimate
python s02b_cellpose.py --work WORK --where dense --max-blocks 2
python s03_measure.py --work WORK
python s06_organs.py apply --work WORK --write-cells        # only if the run has named organs
python s04_export.py --work WORK --skip-volumes --mask-signal
python s05_qc.py --work WORK
python s07_proofread.py export-all --work WORK              # new clean-up packages; packages with corrections are kept
```

`WORK/qc/cellpose_compare.png` shows classical and Cellpose outlines side by side, and `WORK/qc/cellpose_compare.csv` the outline contrast of both with a shifted-label control. `python s02b_cellpose.py --work WORK --undo` puts the classical result back; running the stage again with other settings always starts from the classical result.

### Cellpose as a second opinion (`--validate`)

In validation mode nothing is replaced. Cellpose runs on the chosen tissue, and every classical cell there gets a verdict in the column `cp_agreement` of `cells.csv`:

| `cp_agreement` | Meaning |
| --- | --- |
| `match` | One Cellpose cell overlaps the classical cell with an IoU of at least 0.5 |
| `split` | Two or more Cellpose cells lie inside it, each at least a fifth of it |
| `merged` | One Cellpose cell holds most of it and most of another classical cell |
| `not_found` | Cellpose cells cover less than half of it |
| `partial` | None of the above |
| `not_tested` | Outside the chosen tissue, or outside the blocks of a trial run |

`cp_iou` is the best overlap, `cp_cover` the share of the cell covered by Cellpose cells, and `cp_n_cells` the number of Cellpose cells inside it. The log gives the shares per tissue class. Cells marked `split`, `merged` or `not_found` are put on the review list of the clean-up packages, so the clean-up tool takes you to them with `N`.

```
python s02b_cellpose.py --work WORK --where unresolved --validate
python s03_measure.py --work WORK
python s06_organs.py apply --work WORK --write-cells        # only if the run has named organs
python s07_proofread.py export-all --work WORK
```

The Cellpose cells are kept in `WORK/labels_cellpose.npy`, and `WORK/qc/cellpose_validate.png` shows both sets of outlines. Agreement is supporting evidence, not proof: both methods read the same image, so they can agree on a cell that is not there.

Further settings go into the config file: `cp_block`, `cp_halo`, `cp_batch` (tiles per batch, GPU memory), `cp_cellprob`, `cp_flow_smooth`, `cp_min_cover`.

## The three window tools

All three open a napari window and save with Ctrl+S.

### Crop: `python crop_napari.py SCAN.tif`

The scan is shown as a reduced overview; all numbers are voxels of the full scan. Options: `--factor K` (overview from every K-th voxel) and `--out FILE` (where the crop is saved; default `SCAN_crop.json` beside the scan).

| Control | Action |
| --- | --- |
| Drag a rectangle | Sets the box in the two directions on screen |
| Roll dimensions (napari button, or Ctrl+E) | Side view, to drag the box in the third direction |
| First slice = here, Last slice = here | Set the box ends from the slider position |
| Six number fields | Exact values |
| Fit to tissue | Box around everything brighter than the background, plus a margin |
| Reset (whole scan) | Box back to the whole scan, top view |
| Save (Ctrl+S) | Writes the crop file and prints the `--crop` option |
| Save cropped TIFF | Writes the box as its own file; the pipeline does not need it |

### Organs: `python organs_napari.py WORK/organs`

Paint on the layer `strokes` only. The keys `G` and `A` work while `strokes` is selected; the buttons always work.

| Control | Action |
| --- | --- |
| Paintbrush, with `label` = organ number | One short stroke inside each organ |
| Name current label | Gives the current number a name, for example `SAM` or `bud_3/sepal` |
| A stroke named `other` | Marks tissue you do not need; without it, organs spread into attached tissue |
| Grow (`G`) | Expands every stroke until it meets the others; result in the layer `organs` |
| `A` | Accepts the automatic piece under the mouse as the current organ |
| Save (Ctrl+S) | Saves strokes and names |

### Clean-up: `python proofread_napari.py WORK/proofread/NAME`

Pick cells with Shift + click, then press a button of the panel or its key. Picking and keys work whichever layer is selected.

| Button (key) | Use it for |
| --- | --- |
| Merge picked cells (`M`) | One real cell cut into pieces: pick every piece |
| Split (`S`) | Two real cells in one outline: pick two points, one in each |
| Delete picked cells (`D`) | An outline around something that is not a cell |
| Exclude / include picked (`X`) | A real cell whose outline you do not trust; it stays but is not measured |
| Clear picks (`C`), Undo (`U`) | Drop the picks; take back the last correction |
| Next / Previous suspicious cell (`N`, `P`) | Jump through the review list, most suspicious first |
| Outlines / filled (`O`) | Show cells as outlines or filled |
| Save (Ctrl+S) | Writes `labels_corrected.tif`, `edits.json`, `excluded.csv` into the package |

## Stage commands for a finished run

Each stage can be run on its own on an existing work folder, so exports, organs and analysis can change without segmenting again.

| Command | What it does | Options |
| --- | --- | --- |
| `python s02b_cellpose.py --work WORK` | Cellpose cells in place of classical ones in the chosen tissue; run `s03`, `s04`, `s05` afterwards | `--where dense/unresolved/all`, `--validate`, `--scale 1/2/3`, `--norm local/bright`, `--invert`, `--model NAME`, `--cpu`, `--max-blocks N`, `--estimate`, `--undo` |
| `python s04_export.py --work WORK` | Writes the stacks again, for example with another peel setting | `--skip-volumes`, `--mask-signal [N]`, `--min-cells 20`, `--peel-mode none/layers/depth`, `--peel N`, `--peel-air`, `--peel-class`, `--peel-max-tier K`, `--peeled-volume`, `--drop-dark-cells` |
| `python s06_organs.py prepare --work WORK` | Writes the organ kit `WORK/organs` for the organ tool | `--kit DIR` |
| `python s06_organs.py apply --work WORK` | Gives every cell the name of its organ | `--kit DIR`, `--write-cells` (also rewrites `cells.csv` with the names) |
| `python s07_proofread.py export-all --work WORK` | One clean-up package per organ; packages with corrections are left untouched | `--kit DIR`, `--out DIR`, `--pad 6`, `--min-cells 200` |
| `python s07_proofread.py export --work WORK --organ-name NAME` | One package for one organ, an automatic piece or a box | `--organ N` or `--box z0:z1,y0:y1,x0:x1` in place of `--organ-name`; `--name`, `--out DIR`, `--pad 6`, `--overwrite` (discards saved corrections) |
| `python s07_proofread.py import --pkg PACKAGE` | Measures the corrected cells and scores the automatic result against them | `--labels FILE` (a corrected stack from another program) |
| `python s08_analyze.py --pkg PACKAGE` | Cell sizes and directional lengths of one organ | `--use auto/corrected`, `--axis dz,dy,dx`, `--bin VOXELS`, `--min-n 5` |
| `python s09_all_organs.py --work WORK` | Analysis of every named organ, combined | `--kit DIR`, `--packages DIR`, `--use best/auto`, `--min-cells 50`, `--workers N` |

For a run that was segmented without organs, mark them afterwards with `s06_organs.py prepare`, the organ tool, then `s06_organs.py apply --work WORK --write-cells` and `s04_export.py --work WORK --skip-volumes --mask-signal`.

## Outputs

Everything is written into the work folder; the input scan is never changed.

| Output | Content |
| --- | --- |
| `cells.csv` | One row per cell: size, shape, neighbours, depth, layer, organ, evidence tier, flags |
| `labels_full.tif`, `class_map.tif`, `evidence_tier.tif` | Whole-volume label, class and evidence maps (not with `--skip-volumes`) |
| `mgx/` or `mgx_organs/` | Per organ: `..._labels.tif`, `..._signal.tif`, `..._cells.csv`, and `index.csv` |
| `proofread/NAME/` | Clean-up package of one organ: image, automatic labels, review list; later the corrected labels and accuracy scores |
| `analysis_all/` | `organs_overview.csv`, `cells_all_organs.csv`, `stats_by_organ_layer.csv`, `organs_compare.png` |
| `qc/`, `log.txt`, `config_used.json` | Checks, the log of every stage, and the parameters used |

All sizes are in voxels until `voxel_size_um` is set in a config file. The method, the parameters and the columns of `cells.csv` are described in [REFERENCE.md](REFERENCE.md).
