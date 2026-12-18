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

A full run is five steps, plus an optional validation; only steps 2 and 3 and the validation compute, the others are done at the screen. `SCAN.tif` is the scan and `WORK` a new work folder.

1. **Crop (optional).** Drag a box over the part of the scan to process. Ctrl+S prints the `--crop` option for the next commands. The box can be turned; a turned box is passed as its crop file instead (see [Crop](#crop-python-crop_naparipy-scantif)).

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

   **Validation (optional).** Add `--validate` to the command of step 3, or run it afterwards on the finished folder. Cellpose segments the larger cells a second time (transition tissue and tissue with resolved walls) and every cell there gets a verdict; the cells themselves are not changed. Cells the two methods disagree on are put on the review lists used in step 4. See "Validation with Cellpose" below.

   ```
   python s02b_validate.py --work WORK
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
| `--crop-margin N` or `--crop-margin full` | For a box that cuts through tissue, above all a thin one. Masks and segmentation work on the box enlarged by N voxels on every side (`full`: the whole file), and the cells whose centre lies inside the box are kept, whole. Without it, cells are cut at the box faces and dark space touching a face counts as outside air. Positions then count from the corner of the larger box; kept cells that touch a cell left out get `region_rim`. | 0 |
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
| `--validate` | Second opinion: Cellpose also segments the larger cells (transition tissue and tissue with resolved walls), and every cell there gets a verdict. Nothing is replaced. `--validate unresolved`, `--validate dense` or `--validate all` choose other tissue. See "Validation with Cellpose" below. | off |
| `--validate-scale S` | Enlargement of the image before Cellpose: 1, 2 or 3. Cost grows with S cubed. | 2 |
| `--validate-max-blocks N` | Trial: validate only the N blocks with most cells to test. | all blocks |
| `--peel-mode layers` with `--peel N` | Leave the N outermost cell layers out of the stacks (whole cells). | no peeling |
| `--peel-mode depth` with `--peel N` | Leave out cells whose centre is closer than N voxels to the surface. | no peeling |
| `--peel-mode erode` with `--peel N` | Erode the tissue by N voxels before segmentation; cells at the new rim are cut. Needs its own work folder. | no peeling |
| `--peel-air` | Count enclosed air spaces as outside too. With `erode` the segmentation runs twice. | outer surface only |
| `--peel-class objects_only` or `unresolved` | Peel only above low-confidence tissue. | all |
| `--peel-max-tier K` | `layers` and `depth` only: peel only cells with evidence tier K or lower. | off |

`CONFIG.json` is an optional third argument that overrides parameters, for example the file the crop tool saves or `{"voxel_size_um": VALUE}`. `bash run_all.sh --help` prints the flags.

## Validation with Cellpose

The validation step checks the pipeline's cells against a second segmentation made by [Cellpose](https://github.com/MouseLand/cellpose). Nothing is replaced: the labels stay as they are, and every tested cell gets a verdict. By default it covers the larger cells: transition tissue and tissue with resolved walls. This is the tissue Cellpose works well on, and where the watershed tends to cut one large cell into several (verdict `merged`). The dense tissue can be tested with `--where dense` or `--where unresolved`, but expect little there: its walls are barely above the noise for any method.

### Before the first run

- **Environment.** Cellpose and PyTorch are installed by `environment.yml`. An environment created before the validation step was added does not have them: remove it and create it again (`conda env remove -n meristem`, then `conda env create -f environment.yml`).
- **GPU.** A GPU is needed in practice: an NVIDIA GPU on Linux or the Apple GPU on a Mac. It is used automatically. On a CPU one block takes hours.
- **Model.** Cellpose downloads its model (about 1.2 GB) the first time it runs, so that machine needs internet access once. The model is kept in `~/.cellpose/models`.

### How to run it

1. **See how much there is to compute.** This prints the number of cells to test, blocks and network tiles, and stops.

   ```
   python s02b_validate.py --work WORK --estimate
   ```

2. **Trial on two blocks.** Check the third log line: `device cuda:0` is an NVIDIA GPU, `device mps` the Apple GPU. If it says `device cpu`, stop the run; no GPU was found. After the first block the log gives the time left, which tells you how long the full run will take.

   ```
   python s02b_validate.py --work WORK --max-blocks 2
   ```

3. **Full run.** All of the chosen tissue.

   ```
   python s02b_validate.py --work WORK
   ```

The command updates `WORK/cells.csv` itself and writes the clean-up packages again, so their review lists include the cells Cellpose disagrees with. Packages that hold your corrections are left untouched. Running it again replaces the earlier verdicts.

In a new run, the flag `--validate` of `run_all.sh` does the same after the segmentation:

```
bash run_all.sh SCAN.tif WORK --tight-mask --organs WORK/organs --mask-signal --validate
```

### What you get

Every method gives each tested cell a verdict, in the column `val_NAME` of `cells.csv` (`val_cellpose` for Cellpose). The verdicts are checked in the order of this table:

| Verdict | Meaning |
| --- | --- |
| `not_tested` | Outside the chosen tissue, or outside the blocks of a trial run |
| `not_found` | Cells of the method cover less than half of the cell |
| `merged` | One cell of the method holds most of it and most of another cell |
| `split` | Two or more cells of the method lie inside it, each at least a fifth of it |
| `match` | One cell of the method overlaps it with an IoU of at least 0.5 |
| `partial` | None of the above |

| Column | Content |
| --- | --- |
| `val_NAME` | Verdict of method NAME |
| `val_NAME_iou`, `val_NAME_cover`, `val_NAME_n_cells` | Best overlap with one cell of the method, share of the cell covered by the method, number of its cells inside |
| `val_methods` | How many methods tested the cell |
| `val_matches` | How many of them match |
| `val_agreement` | The most serious verdict among the methods (`not_found`, `merged`, `split`, `partial`, `match`); `match` means every method that tested the cell matches |
| `val_iou` | The lowest `val_NAME_iou` among the methods |

| Output | Content |
| --- | --- |
| End of the log, also in `WORK/log.txt` | Per method: share of each verdict for dense and for transition tissue, share matched per evidence tier, outline contrast with a shifted-label control |
| `WORK/qc/validation_NAME.png` | Three slices: image, pipeline outlines, outlines of the method |
| `WORK/qc/validation_NAME.csv` | The outline contrast per block |
| `WORK/labels_validation_NAME.npy` | The cells of the method (Cellpose: in the tested tissue only) |
| Clean-up packages in `WORK/proofread/NAME/` | The cells of each method, and a review list that names the cells a method disagrees with |

### Using the verdicts

- **In the clean-up tool.** Open a package as usual (`python proofread_napari.py WORK/proofread/NAME`). The tool loads the cells of every validation method itself and shows them as outlines, one colour and one layer per method; `V` hides and shows them. Press `N`: cells a method disagrees with come up with a reason such as "validation disagrees: cellpose split". When you pick a cell, the panel shows each method's verdict for it. Judge each by eye, then merge, split, exclude or leave it. Packages that already hold corrections get the outlines and the new review list too; their corrections are not touched.
- **In the analysis.** Filter `cells.csv` on `val_agreement == "match"` for cells every method supports, or on `val_matches` for a chosen number of methods, and compare results with and without the filter.
- **As a statement about the scan.** The match rate per tissue class shows where the scan resolves cells and where it does not.

Agreement is supporting evidence, not proof: all methods read the same image, so they can agree on a cell that is not there. A disagreement is a place to look, not a proven error.

### Options

| Option | What it does | Default |
| --- | --- | --- |
| `--where clear`, `unresolved`, `dense` or `all` | Tissue to test: transition and resolved walls, dense and transition, dense only, or every cell | `clear` |
| `--scale 1`, `2` or `3` | Enlargement of the image before Cellpose, so small cells reach the size Cellpose works at. Scale 2 costs 8 times as much as scale 1. | 2 |
| `--max-blocks N` | Trial on the N blocks with most cells to test | all blocks |
| `--estimate` | Print the workload and stop | off |
| `--norm local` or `bright` | `local` stretches the local texture to the full range; `bright` scales to the local bright level | `bright`, and `local` with `--where dense` or `unresolved` |
| `--invert` | Give Cellpose the inverted image (lumens bright) | off |
| `--cellprob X` | Cellpose cell-probability threshold. Lower values, for example -2, give more and larger cells; use it when Cellpose finds too few. | 0 |
| `--model NAME` | Cellpose model name or path | default of the installed Cellpose |
| `--cpu` | Do not use the GPU | GPU if found |
| `--name NAME` | Name of the Cellpose method, to keep two Cellpose runs with other settings side by side | `cellpose` |
| `--labels NAME=FILE` | Add the label volume of another tool as a method; can be given several times | none |
| `--cellpose` | Run Cellpose as well when `--labels` is given | Cellpose runs only without `--labels` |
| `--forget NAME` | Remove a method of an earlier run | none |
| `--no-update` | Leave `cells.csv` and the clean-up packages as they are | they are updated |

`run_all.sh` takes `--validate [clear|unresolved|dense|all]`, `--validate-scale S` and `--validate-max-blocks N`; the other settings go into the config file as `cp_norm`, `cp_invert`, `cp_model` and `cp_device`. Cellpose runs on blocks of 128 voxels plus a 24-voxel overlap, one at a time, so memory does not grow with the scan. Further config keys: `cp_block`, `cp_halo`, `cp_batch`, `cp_cellprob`, `cp_flow_smooth`.

### If something goes wrong

| What you see | What to do |
| --- | --- |
| `OMP: Error #15` and Python aborts (Mac) | PyTorch was installed with pip and brought a second OpenMP library. Remove the environment and create it again from `environment.yml`; do not `pip install` Cellpose or PyTorch into it. |
| `Cellpose is not installed in this environment` | The environment is older than the validation step. Remove it and create it again from `environment.yml`. |
| The log says `device cpu` | No GPU was found. Stop the run and use a machine with a GPU. |
| Out of GPU memory | Put `{"cp_batch": 4}` into the config file of the run, or use `--scale 1`. |
| A progress bar and no computation at the start | The one-time model download. |
| Many cells are `not_tested` | A trial run tests only cells that lie in its blocks; run without `--max-blocks`. |

### More than one method

Methods add up. Each run adds its methods to those already there; a run with the same name replaces that method, and `--forget NAME` removes one. The summary columns are then worked out over all of them.

A second Cellpose run with other settings is a method of its own when it gets its own name:

```
python s02b_validate.py --work WORK --name cellpose_inv --invert
```

Any tool that writes a label volume can be a method, for example PanSeg (the current PlantSeg) or Omnipose. Segment the same volume with it in its own environment, save the result as `.tif` or `.npy` (same shape as the processed volume, one integer per cell, 0 for no cell), and add it under a name:

```
python s02b_validate.py --work WORK --labels panseg=panseg_labels.tif --labels omnipose=omnipose_labels.tif
```

No Cellpose and no GPU are needed for that. With `--crop`, the other tool must be given the same box, for example the file that "Save cropped TIFF" of the crop tool writes. PanSeg cannot be installed into this environment, because it requires another napari version, so it has to run in an environment of its own.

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
| Turn (degrees) | Turns the box in the view on screen, about its centre; 0 makes it straight again |
| Round handle beside the box (napari's "select shapes" tool) | Turns the box by hand; dragging the box moves it |
| Fit to tissue | Box around everything brighter than the background, plus a margin |
| Reset (whole scan) | Box back to the whole scan, top view |
| 3D view on / off | The scan in 3D with the box, straight or turned, as a yellow frame |
| Show the cut (turned box) | Opens the turned box straightened in a second window: slider through its thickness, picture along its length |
| Save the cut as TIFF (viewing only) | Writes that straightened view; grey values are original, positions are re-arranged |
| Save (Ctrl+S) | Writes the crop file and prints the `--crop` option |
| Save cropped TIFF | Writes the box as its own file; the pipeline does not need it |

**A turned box.** Draw the box with the right length and width, turn it, then drag it into place. It can be turned in one view only and stays straight in the third direction. In the side views a turned box is drawn as the part of it that the slice on screen cuts through, so a thin box looks thin there too; where the slice misses it, the straight box around it is shown in grey. Save writes the outline into the crop file, and the pipeline takes that file in third place, where `--crop` would not fit:

```
bash run_all.sh SCAN.tif WORK SCAN_crop.json --tight-mask
```

A thin box, turned or straight, should be run with `--crop-margin` (flags table above), and always on the full scan: a thin cropped TIFF has no empty background for the calibration.

Nothing is resampled. The masks are made for the straight box around the turned one, and a cell is kept, whole, when its centre point lies inside the turned box. Cells that touch a cell left out are whole too, but have `region_rim` set in `cells.csv`: their neighbour count is incomplete, and the cell layer near the outline can come out too high. "Save cropped TIFF" writes the straight box around the turned one with unchanged voxels, and a crop file that fits that TIFF.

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
| Validation on / off (`V`) | Show or hide the cells of the validation methods (only in a validated run) |
| Save (Ctrl+S) | Writes `labels_corrected.tif`, `edits.json`, `excluded.csv` into the package |

Cells next to each other never get the same or a similar colour, so two cells are not mistaken for one. Only the display changes, not the cell numbers. `python proofread_napari.py WORK/proofread/NAME --napari-colours` shows napari's own colours instead.

## Stage commands for a finished run

Each stage can be run on its own on an existing work folder, so exports, organs and analysis can change without segmenting again.

| Command | What it does | Options |
| --- | --- | --- |
| `python s02b_validate.py --work WORK` | Scores the cells against Cellpose or another tool's labels; updates `cells.csv` and the review lists | `--where clear/unresolved/dense/all`, `--labels NAME=FILE`, `--cellpose`, `--name NAME`, `--forget NAME`, `--scale 1/2/3`, `--norm local/bright`, `--invert`, `--model NAME`, `--cpu`, `--max-blocks N`, `--estimate`, `--no-update` |
| `python s04_export.py --work WORK` | Writes the stacks again, for example with another peel setting | `--skip-volumes`, `--mask-signal [N]`, `--min-cells 20`, `--peel-mode none/layers/depth`, `--peel N`, `--peel-air`, `--peel-class`, `--peel-max-tier K`, `--peeled-volume`, `--drop-dark-cells` |
| `python s06_organs.py prepare --work WORK` | Writes the organ kit `WORK/organs` for the organ tool | `--kit DIR` |
| `python s06_organs.py apply --work WORK` | Gives every cell the name of its organ | `--kit DIR`, `--write-cells` (also rewrites `cells.csv` with the names) |
| `python s07_proofread.py export-all --work WORK` | One clean-up package per organ; packages with corrections are left untouched | `--kit DIR`, `--out DIR`, `--pad 6`, `--min-cells 200` |
| `python s07_proofread.py export --work WORK --organ-name NAME` | One package for one organ, an automatic piece or a box | `--organ N` or `--box z0:z1,y0:y1,x0:x1` in place of `--organ-name`; `--name`, `--out DIR`, `--pad 6`, `--overwrite` (discards saved corrections) |
| `python s07_proofread.py import --pkg PACKAGE` | Measures the corrected cells and scores the automatic result against them | `--labels FILE` (a corrected stack from another program) |
| `python s08_analyze.py --pkg PACKAGE` | Cell sizes and directional lengths of one organ | `--use auto/corrected`, `--axis dz,dy,dx`, `--bin VOXELS`, `--min-n 5` |
| `python s09_all_organs.py --work WORK` | Analysis of every named organ, combined | `--kit DIR`, `--packages DIR`, `--use best/auto`, `--min-cells 50`, `--workers N` |
| `python s10_regions.py --work WORK --name NAME --box z0:z1,y0:y1,x0:x1` | Cuts a named region of interest out of the run into `WORK/regions/NAME`: cell table, label stack and image stack. Every cell whose centroid lies in the box is taken, whole. Hand corrections that were imported are used. | `--turn DEG --turn-size A,B` or `--crop-file FILE` for a turned box, `--auto-only`, `--pad 2`, `--out DIR`, `--scan FILE`, `--no-signal` |

For a run that was segmented without organs, mark them afterwards with `s06_organs.py prepare`, the organ tool, then `s06_organs.py apply --work WORK --write-cells` and `s04_export.py --work WORK --skip-volumes --mask-signal`.

### Regions of interest after the run

A region is a box in voxels of the scan, with a name. Read the six numbers off the crop tool (`python crop_napari.py SCAN.tif`, drag the box, do not save), then:

```
python s10_regions.py --work WORK --name pedicel_L --box 537:761,323:599,425:790
```

`WORK/regions/pedicel_L` then holds `pedicel_L_cells.csv`, `pedicel_L_labels.tif`, `pedicel_L_signal.tif`, a `README.md` for whoever receives the folder and `COLUMNS.md` with the meaning of every column. `WORK/regions/cells_all_regions.csv` holds the tables of all regions together, with the column `region`. For a turned box, add the angle and the two sides from the panel, with the straight box around it as `--box`: `--turn -5.12 --turn-size 414,189`. Or save the box in the crop tool under its own name (`--out FILE.json`) and pass `--crop-file FILE.json` in place of `--box`. Regions do not change the run and may overlap. Cells are never cut at the box: the stacks are as large as the cells need.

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
