# Reference: method, options in detail, parameters and table columns

How to run the pipeline is described in [README.md](README.md); this file holds the details behind it.

CPU-only Python scripts that turn one reconstructed micro-CT stack (8-bit TIFF) into a cell label volume,
a per-cell table, and 16-bit label stacks for MorphoGraphX. No neural network and no GPU are used.

## Quick start

```
conda env create -f environment.yml
conda activate meristem
bash run_all.sh /data/scan.tif /data/work_scan         # optional third argument: a config .json
bash run_all.sh /data/scan.tif /data/work_scan --peel-mode layers --peel 2    # optional: peel the outer layers (see below)
bash run_all.sh /data/scan.tif /data/work_scan --tight-mask --peel-mode erode --peel 5 --drop-dark-cells   # optional flags combine
```

Every optional behaviour is switched on by a flag; without flags the pipeline runs as in the first release.
`bash run_all.sh --help` lists the flags.

Use a dedicated work folder per scan and per segmentation setting: every stage writes fixed-name files into it.

`run_all.sh` runs the six stages below in order. Each stage can also be run alone
(`python s02_segment.py --work /data/work_scan`); every stage reads what earlier stages wrote into the work
directory, so a stage can be repeated without repeating the ones before it.
To test on a part of the scan: `python s00_calibrate.py --input scan.tif --work w --crop 1000:1700,130:800,200:900`
(z, y, x ranges in voxels), then stages s01-s05 with `--work w`. Calibration always uses the whole stack.

## Machine use

* Every block stage starts one worker process per CPU core; numerical libraries are pinned to one thread each.
* The number of workers is reduced automatically if `workers x budgeted block memory` would exceed
  `ram_fraction` (default 0.75) of physical RAM. The budget for segmentation is 60 bytes per voxel of a block
  including its halo (3.2 GB per worker at the default 256-voxel core and 64-voxel halo; about 100 GB for
  32 workers). This is a planning figure, not a measured peak.
* Whole-volume steps (tissue mask, organ split, distance transform) work on a half-resolution copy held in memory.
* Set `"workers": N` in the config to use fewer cores.
* Disk: about 12 x the size of the input stack in the work directory (label volume twice, class and tier maps,
  MorphoGraphX stacks). `--skip-volumes` on `s04_export.py` leaves out the whole-volume TIFFs.

## Stages

| script | what it does | main outputs |
|---|---|---|
| `s00_calibrate.py` | Finds empty background cubes inside the tube; measures background mean, noise sigma, band-pass noise and the number of grey levels present. Runs the cell segmentation on the pure-noise cubes to get the **noise null** of the per-cell evidence. | `manifest.json`, `config_used.json` |
| `s01_masks.py` | Tissue mask (dark space connected to the stack border is outside; the sample tube is fitted as a circle per z-band and removed). Organ instances by a neck rule. Depth from the tissue surface. Wall-contrast response and local bright reference. | `tissue2.npy`, `organ4.npy`, `depth2.npy`, `resp4.npy`, `resp_in4.npy`, `bright4.npy`, `qc_masks.png` |
| `s02_segment.py` | Blockwise segmentation and stitching; texture null from dense tissue of this scan; evidence tiers; maps of enclosed air spaces. | `labels.npy`, `cells_seg.csv`, `air2.npy`, `depth_air2.npy` |
| `s03_measure.py` | Geometry of every cell from the stitched labels; cell contacts; cell-layer number counted from the surface. | `cells.csv`, `cell_adjacency.npy` |
| `s04_export.py` | Whole-volume TIFFs and per-organ MorphoGraphX stacks, optionally without the peeled outer layers. | `labels_full.tif`, `class_map.tif`, `evidence_tier.tif`, `mgx/` or `mgx_<setting>/` |
| `s05_qc.py` | Report without ground truth: size distributions, seam check, cross-band wall test, pictures. | `qc/` |
| `s06_organs.py` + `organs_napari.py` | Manual organ selection: you paint a stroke inside each organ on a quarter-resolution overview and name it; strokes are grown into organs and every cell is assigned as a whole. | `organs/organs_manual.csv` |
| `s07_proofread.py` + `proofread_napari.py` | Manual clean-up of one named organ: export a self-contained package, correct cells in napari or MorphoGraphX, import and score the automatic result against the corrections. | `proofread/<name>/` |
| `s08_analyze.py` | Cell morphology of one organ package in the organ's own coordinate system (after 3DCellAtlas, adapted to dome-shaped organs). | `proofread/<name>/analysis_*/` |
| `s09_all_organs.py` | All named organs in one go, from the cleaned labels where they exist: one combined cell table, statistics and comparison figure. | `analysis_all/` |

## Method

All intensities are used in **noise units**, `z = (grey - background mean) / background noise sigma`, measured per
scan. Scans with different grey scaling then agree, and no grey-level threshold has to be re-tuned.

One route is used for all tissue:

1. **Seeds.** Difference-of-Gaussians (sigma 1.5 / 3.5 voxels) on the locally flattened image; local maxima above
   1 x the band-pass noise are seeds. This is the method of `second_try_seg.py`.
2. **Pieces.** Seeded watershed on the smoothed flattened image. In dense tissue a piece is a cell.
3. **Lumen merge.** In clear tissue a large lumen yields several seeds, which is the over-segmentation of clear
   cells. Two touching pieces are joined if a lumen passes through their interface with a neck of at least
   `min_neck` (2) voxels and at least `tau` (0.7) times the smaller piece's lumen radius. A voxel counts as lumen
   if its smoothed intensity is below `lumen_cap_frac` (0.4) of the **local bright reference** of the tissue
   (local mean plus one local standard deviation, 16-voxel window). The level is relative because organs differ
   in overall brightness by up to a factor of two. Dense tissue lies above that level everywhere, so it has no
   lumen and is never merged: its result is exactly that of steps 1-2.
4. **Air spaces.** Enclosed air (inside closed buds, between touching organs) is lumen throughout, so it merges
   into single very large objects. Anything above `max_cell_volume` (40000 voxels) or with a lumen radius above
   `max_lumen_radius` (20 voxels) is flagged `oversize`, gets evidence tier 0 and is left out of the
   MorphoGraphX stacks. On the test scan 53 of 94 such objects were air (dark part at background level); the
   other 41 are long, narrow dark spaces whose nature is not established (gap between organs, or cells joined
   through wall openings).
5. **Stitching.** Blocks overlap by a halo. Each cell has a representative seed point; a block keeps exactly the
   cells whose point lies in its core. No label matching is needed and the result does not depend on worker count.

## Peeling the outer layers

The outermost cells of an organ are the least reliable: the organ edge is blurred, the outer one or two cell layers
of dense organs are not resolved, and the tissue mask can include faint material in narrow gaps between organs.
Three ways of removing them are built in. None is applied unless asked for.

| `--peel-mode` | `--peel N` | what is removed | acts in | cells cut? |
|---|---|---|---|---|
| `layers` | cell layers | all cells of layer 1 ... N. Layer 1 = cells touching the outside, layer 2 = cells touching a layer-1 cell, and so on | export (`s04`) | no |
| `depth` | voxels | all cells whose centroid is closer than N voxels to the surface | export (`s04`) | no |
| `erode` | voxels | nothing is segmented within N voxels of the surface | segmentation (`s02`) | yes, at the new rim |

`--peel-class` restricts any of the three modes to low-confidence tissue (default `all`):

| `--peel-class` | peeling / erosion applies where the tissue beneath the surface is |
|---|---|
| `objects_only` | dense tissue whose walls cannot be verified (wall response below 0.75) |
| `unresolved` | `objects_only` or `transition` (wall response up to 1.2) |

The class is judged **beneath** the surface, not at the surface cell itself: the tissue/air edge is a strong
contrast and raises the wall response of the outermost cells, so on the test scan one third of the surface cells
lying on `objects_only` tissue are not classed `objects_only` themselves. Closer than `peel_class_depth` (16)
voxels to the surface, the response is therefore read from the nearest interior point of the same organ
(`resp_in4.npy`; columns `wall_response_beneath`, `wall_class_beneath`, and `..._air` when air spaces count as
surface). For `layers` and `depth` the option selects cells; for `erode` it limits the erosion to those regions,
and everywhere else the surface is segmented as in a run without erosion (seed-free rim, cells grown to the surface).

`--peel-max-tier K` (modes `layers` and `depth` only) peels a cell only if its evidence tier is at most K. It cannot
be used with `erode`, because tiers exist only after segmentation. In the test crop the tier mix of the outer
layer equals that of deeper layers, so this option removes scattered single cells, not a closed rim.

```
bash run_all.sh scan.tif work_d --peel-mode erode --peel 5 --peel-class objects_only
python s04_export.py --work work_a --skip-volumes --peel-mode layers --peel 1 --peel-class unresolved
python s04_export.py --work work_a --skip-volumes --peel-mode layers --peel 1 --peel-max-tier 2
```

`--peel-air` changes what counts as "the surface". Without it, only the outer surface of the tissue counts. With
it, enclosed air spaces (the objects flagged `oversize`, for example the cavity of a closed bud) count as outside
as well, so organs inside a closed bud are peeled on their own surface. Only air spaces large enough to be flagged
are recognised, and the long narrow dark spaces of unknown nature that are also flagged `oversize` count too.

```
bash run_all.sh scan.tif work_a --peel-mode layers --peel 2             # two cell layers, outer surface only
bash run_all.sh scan.tif work_a --peel-mode layers --peel 2 --peel-air  # ... air spaces count as outside too
bash run_all.sh scan.tif work_a --peel-mode depth  --peel 10
bash run_all.sh scan.tif work_b --peel-mode erode  --peel 8             # use a separate work folder for erode
bash run_all.sh scan.tif work_c --peel-mode erode  --peel 8 --peel-air  # segments twice (first pass finds the air)
```

**`layers` and `depth` do not change the segmentation.** `cells.csv` always contains all cells with the columns
`layer`, `layer_air`, `depth`, `depth_air`, and the whole-volume TIFFs always hold all cells. Only the MorphoGraphX
stacks are peeled; they are written to their own folder (`mgx_layers2/`, `mgx_depth10_air/`, ...), so several
settings can be exported from one run without segmenting again (seconds to minutes):

```
python s04_export.py --work work_a --skip-volumes --peel-mode layers --peel 1
python s04_export.py --work work_a --skip-volumes --peel-mode layers --peel 3 --peel-air
python s04_export.py --work work_a --skip-volumes --peel-mode depth --peel 15 --peeled-volume
```

`--peeled-volume` additionally writes `labels_<setting>.tif`, the whole-volume 32-bit label TIFF without the peeled
cells (for napari / Fiji). `--no-peel-air` switches the air option off if the configuration has it on.

**`erode` changes the segmentation**, so it needs its own run and its own work folder. Cells are created only
where the depth below the surface is at least N voxels. The default seed-free rim of 4 voxels and the growing of
surface cells out to the tissue surface are switched off in this mode. Cells at the new rim are truncated, not
removed; they carry `surface_cell = True` and `layer = 1`, and their volume and shape are those of the cut cell.
In the test crop an erosion of 8 voxels cut 35 % of all cells, because 8 voxels is less than one cell diameter.
To leave the cut cells out of the MorphoGraphX stacks, peel one layer from the eroded run at export:
`python s04_export.py --work work_b --skip-volumes --peel-mode layers --peel 1` (writes `work_b/mgx_layers1/`).
In an eroded run, layer numbers count from the eroded boundary.

How the modes differ in practice:

* `layers` follows the cells, so it removes exactly the cells that touch the outside wherever cells are small or
  large. Small organs lose a large share of their cells: a primordium only five or six cells across consists
  mostly of its outer two layers.
* `depth` removes less than one layer where cells are large (a large surface cell has its centre deeper than N)
  and more than one layer where cells are small.
* `erode` is the only mode that cuts cells, and the only one in which the remaining cells are segmented without
  any influence of the blurred organ edge.
* Layer numbers are graph distances over cell contacts of at least `seg.min_contact` (5) voxel faces. They inherit
  segmentation errors, and in a crop, or where an organ leaves the field of view, the true surface may lie outside
  the data, so the layer number there is an upper bound. `layer = -1` marks cells not connected to any surface
  cell; they are never peeled. `layer = 0` marks objects that are not cells (`oversize`).

`qc/summary_by_layer.csv` lists cell size, shape and evidence per layer.

## Tight mask and dark-cell verification

**The problem.** The tissue mask is built on a 2x max-pooled copy so that thin walls survive, and calls a voxel dark
below `dark_t` (2.5 noise sigma). Max-pooling raises the background itself to about 1.4 sigma, so the threshold is
only about one sigma above it. Consequences: the mask lies a few voxels outside the real tissue edge (blur halo),
and narrow dark gaps between neighbouring organs stay inside the mask, where they are filled with "cells" that
bridge organs which are not connected.

**`--tight-mask`** (stage `s01`, off by default). After the first mask, the outside is allowed to advance into mask
voxels that are darker than `mask_refine_frac` (0.4) x the local bright level of the tissue (never below `dark_t`):

* without depth limit through channels at least `mask_refine_width` (4) voxels wide. This opens gaps between organs.
  The width limit keeps the lumen of a surface cell from being flooded through a thin or broken wall;
* through any opening, but at most `mask_refine_trim` (4) voxels deep. This removes the blur halo, which is a thin
  dark sheet around the tissue and not a channel. The depth limit bounds what a breach in an outer wall can cost.

Because the mask changes, depth, organ split, erosion and layers all follow from the tighter surface. An erosion
depth chosen with the loose mask partly removed halo; with the tight mask the same number removes that much real
tissue, so choose it again. Gaps narrower than the width limit are opened only to the trim depth, and pockets
with no opening to the outside are not opened.

Strength, by flag (each implies `--tight-mask`):

| flag | default | effect on the test crop |
|---|---|---|
| `--tight-mask-level F` | 0.4 | 0.4 removes 4.4 % of the mask and no bright tissue; 0.5 removes 8.3 % and starts to take real tissue (0.14 % of the bright voxels, 27 cells below the outer layer); 0.6 and above flood lumens (20 % of the mask, 1,535 cells below the outer layer lose more than half their volume) |
| `--tight-mask-trim N` | 4 | 0 leaves the halo (1.2 % of the mask removed instead of 4.4 %); 8 adds almost nothing to 4 |
| `--tight-mask-width W` | 4 | not swept; smaller values let the outside through narrower wall breaches |

**Dark-cell verification** (always computed, stage `s03`). `bright_share` is the share of a cell's voxels brighter
than `dark_cell_level` (0.5) x the local bright reference; `mean_z` is its mean intensity in noise units. A cell is
flagged `dark_cell` if its bright share is below `dark_cell_share` (0.2) **and** it reaches the outside directly or
through other such cells. Interior cells of the test crop almost never fall below 0.42 (1st percentile), so 0.2 is
less than half of what the dimmest real cells show; dim cells enclosed by tissue are not flagged. The flag only
marks cells. **`--drop-dark-cells`** leaves them out of the exported stacks (folder name gets `_nodark`); it can
also be given to `s04_export.py` alone, with or without a peel setting. Layer numbers are not recomputed after
dropping dark cells. `--dark-cell-share S` changes the threshold (stage `s00`; to change it later, edit
`dark_cell_share` in `config_used.json` and re-run `s03_measure.py` and `s04_export.py`).

## Per-cell evidence ("confidence")

`persistence` is the height, in noise sigmas, of the lowest pass out of the cell above the cell's darkest point:
the weakest wall. It is the graded score. Two reference distributions turn it into probabilities and a tier:

| column | meaning |
|---|---|
| `p_noise` | share of "cells" found in pure background noise of this scan that have a weakest wall at least this high |
| `p_texture` | the same for phase-randomised copies of this scan's dense tissue (same spatial spectrum, no cell structure) |
| `evidence_tier` | 3: above 99 % of texture cells. 2: above 99 % of noise cells but within the texture range. 1: not above noise. 0: oversize object |
| `seed_snr` | band-pass response at the seed in units of band-pass noise |
| `wall_class` | from the wall-contrast response of the surrounding tissue: `walls_resolved`, `transition`, `objects_only` |

How to read the tiers. Tier 3 cells are individually distinguishable from random texture. Tier 2 cells are real
intensity structure, well above noise, but random texture with the same spectrum produces objects just as strong;
most dense-tissue cells are tier 2. That does not mean they are wrong, it means this scan alone cannot confirm
them one by one. `wall_class = objects_only` marks tissue where wall positions could not be verified at all
(cross-band test in `qc/crossband_calibration_bins.csv`): there, treat volumes as territories and do not
over-interpret shape.

## Outputs for MorphoGraphX

`mgx/organXXX[_partY]_labels.tif` are 16-bit ImageJ-style TIFF stacks with labels renumbered from 1, one file per
organ. A 16-bit stack holds at most 65535 labels, so organs with more than 60000 cells are split into parts along
their longest axis (whole cells, equal counts). `..._signal.tif` is the raw crop of the same region scaled to
16 bit, and `..._cells.csv` maps `mgx_label` to the global `label` and all measurements. `mgx/index.csv` gives the
position of every stack in the scan. In MorphoGraphX: open the labels stack, switch labels on, then
`Mesh / Creation / Marching Cubes 3D`.

**Voxel size.** It is unknown for these scans. `voxel_size_um` defaults to 1.0, so stacks and tables are in voxel
units until you set it in the config and re-run `s03` and `s04`.

## `cells.csv` columns

`label`, `organ`, `wall_class`, `evidence_tier`, `persistence`, `p_noise`, `p_texture`, `seed_snr`,
`n_pieces` (pieces merged into the cell), `has_lumen`, `lumen_radius`, `lumen_frac`, `bright_ref`,
`volume_vox`, `eq_diameter`, `centroid_z/y/x` (+ `_stack` in coordinates of the full stack),
`axis_major/mid/minor` (full axes of the equivalent ellipsoid), `elongation`, `major_dir_z/y/x`,
`surface_area` (marching cubes), `sphericity`, `n_neighbours`, `contact_area_faces`, `depth` (centroid depth below the outer tissue
surface), `depth_air` (the same with enclosed air spaces counted as outside), `layer` and `layer_air` (cell-layer
number counted from the surface: 1 = outermost, 0 = not a cell, -1 = not connected to a surface),
`wall_response_beneath`, `wall_class_beneath` (and `..._air`: class of the tissue beneath the surface, equal to the
own class in the interior), `bright_share`, `mean_z`, `dark_cell` (dark space reaching the outside, not tissue), `bbox_*`, and the flags `surface_cell` (touches the tissue surface; includes the grown rim),
`near_surface`, `edge_cut` (cut by the stack or crop border), `region_rim` (only with a turned crop box: the cell touches a cell that was left out; it is whole, its neighbour count is not), `oversize` (too large to be a cell),
`halo_cut` / `measure_halo_cut` (larger than the block overlap), `written_frac` (< 1 if a seam conflict trimmed it).

## Parameters (`config_used.json`; override with `--config`)

| parameter | default | meaning | how it was set |
|---|---|---|---|
| `seg.dog_small`, `seg.dog_large` | 1.5, 3.5 | band-pass scales of the seeds | from the existing dense-tissue method |
| `seg.seed_k` | 1.0 | seed threshold in units of band-pass noise | from the existing dense-tissue method |
| `seg.tau` | 0.7 | neck / smaller lumen radius needed to merge | tested 0.6-0.8: cell count changes by at most 2.2 % in all three test regions |
| `seg.min_neck` | 2.0 | smallest lumen passage (voxels) that can join two pieces | tested 1.5-2.5: cell count changes by 7-8 % in the stem, 10-13 % in the dimly stained closed bud, 1-2 % in a normally stained young bud |
| `seg.lumen_cap_frac` | 0.4 | lumen must be darker than this x local bright reference | tested 0.3-0.5: cell count changes by 7-8 % in the stem, 8-11 % in the dimly stained closed bud, 1-2 % in a normally stained young bud |
| `seg.max_pass_rise` | null | optional stricter rule (lumen also within this many sigma of the piece's floor) | off: it over-split large stem cells and cut air spaces into false cells |
| `seg.peel` | 4 | voxels of fuzzy organ edge without seeds (not the peeling of outer layers) | from the existing method |
| `peel_mode`, `peel_n`, `peel_air` | none, 0, false | peeling of the outer layers; normally given on the command line (`--peel-mode`, `--peel`, `--peel-air`) | user's choice per analysis; no value is recommended by a test |
| `peel_class`, `peel_max_tier`, `peel_class_depth` | all, 0, 16 | restriction of the peeling to low-confidence tissue (`--peel-class`, `--peel-max-tier`); depth below which the class is read from the interior | 16 voxels = 2 x the window of the wall-response map |
| `mask_refine`, `mask_refine_frac`, `mask_refine_trim`, `mask_refine_width` | false, 0.4, 4, 4 | tight mask (`--tight-mask`, `--tight-mask-level`, `--tight-mask-trim`, `--tight-mask-width`): darkness level relative to the local bright level, trim depth and minimum channel width in voxels | level and trim swept on one crop (see table above): 0.4 is the highest level that removes no bright tissue; 0.4 is also the lumen level |
| `dark_cell_level`, `dark_cell_share`, `drop_dark_cells` | 0.5, 0.2, false | dark-cell verification and its export switch (`--drop-dark-cells`) | 0.2 is below half the 1st percentile of interior cells (0.42) on one crop |
| `class_thresholds` | 0.75, 1.2 | wall-contrast response limits of the three classes | cross-band calibration on two scans |
| `organ_tau` | 0.85 | neck ratio below which touching organs are split | by inspection of one scan |
| `block`, `halo` | 256, 64 | block core and overlap | halo must exceed two diameters of the largest cell |
| `max_cell_volume`, `max_lumen_radius` | 40000, 20 | size limits of a cell (voxels) | largest cells are about 35 voxels across |
| `dark_t`, `min_component_mean_z` | 2.5, 4.0 | tissue mask levels in noise units | by inspection of two scans |

## Assumptions and known limits

* There is no ground truth. Parameters were chosen from sensitivity tests and visual inspection of three regions
  of one scan (a normal bud, a dimly stained closed bud, the stem), not from accuracy scores. A small proofread
  reference set is still needed to fix `min_neck` and `lumen_cap_frac`: the cell count depends on them by 7-13 %
  per tested step in the stem and in the dimly stained closed bud (1-2 % in a normally stained young bud).
* An empty background region of at least 48 voxels across must exist inside the tube (calibration).
* Dense tissue: cell walls are not verifiable on these scans; boundaries there are watershed territories.
* Dimly stained organs have a weaker wall signal relative to noise; `bright_ref` in `cells.csv` and
  `qc/summary_by_organ.csv` shows which organs these are.
* Enclosed air spaces and gaps between touching organs are inside the tissue mask. Large ones come out as
  `oversize` objects; air pockets smaller than the size limits can remain as lumen-rich "cells". `depth` and
  `layer` are measured from the outer tissue surface only; `depth_air` and `layer_air` also from the flagged air spaces.
* Organ instances are a geometric split for bookkeeping and export, not an anatomical annotation.
* The outermost 4 voxels of every organ receive no seeds; surface cells are grown through this rim and flagged.
  The outermost cell layer is therefore the least reliable one; see "Peeling the outer layers".
* Input must be an uncompressed or compressed single-channel TIFF stack, isotropic voxels.

## Organs, clean-up, quantification

The intended order of work:

```
# 0. optional: choose the part of the scan to process by dragging a box
python crop_napari.py SCAN.tif                                      # Ctrl+S prints the --crop option for the lines below

# 1. masks, then mark your organs
bash run_all.sh SCAN.tif WORK --tight-mask --stop-after-masks
python organs_napari.py WORK/organs

# 2. segmentation; every output is organised by your organs
bash run_all.sh SCAN.tif WORK --tight-mask --organs WORK/organs --mask-signal

# 3. clean-up, one organ at a time (repeat for each organ you want to clean)
#    step 2 has already written one package per named organ into WORK/proofread/
python proofread_napari.py WORK/proofread/SAM
python s07_proofread.py import --pkg WORK/proofread/SAM

# 4. quantification of all named organs (cleaned labels where they exist, automatic ones otherwise)
python s09_all_organs.py --work WORK
```

The sections below describe each part, and the same steps for a run that is already finished.

With `--organs`, `run_all.sh` ends by writing one clean-up package per named organ (all names except `other`) into
`WORK/proofread/NAME`. A package that already holds your corrections is left untouched. `--proofread` does the same
for the automatic pieces (at least 200 cells) in a run without `--organs`; `--no-proofread` writes no packages.
`python s07_proofread.py export-all --work WORK` does this step on its own, for a run that is already finished.

The stages below can also be run by hand, one organ at a time. The window tools use napari, which is part of the
same environment.

```
# 1. organs: mark and name them
python s06_organs.py prepare --work WORK                  # writes the selection kit WORK/organs (copy it to your laptop if needed)
python organs_napari.py WORK/organs                       # paint strokes, name them, G = grow, Ctrl+S = save
python s06_organs.py apply --work WORK                    # every cell gets an organ name

# 2. clean-up of one organ
python s07_proofread.py export --work WORK --organ-name SAM       # package WORK/proofread/SAM (copy it to your laptop if needed)
python proofread_napari.py WORK/proofread/SAM                     # correct, Ctrl+S = save
python s07_proofread.py import --pkg WORK/proofread/SAM           # measure corrected cells, score the automatic result

# 3. analysis
python s08_analyze.py --pkg WORK/proofread/SAM                    # uses the corrected labels if they exist
```

### Choosing the crop (`crop_napari.py`)

`python crop_napari.py SCAN.tif` opens the scan as a light overview (every K-th voxel, K chosen so that the longest side
has about 500 voxels; `--factor K` sets it) and lets you drag the box to process. The file is not loaded: an uncompressed
TIFF is memory-mapped, and only every K-th slice is read. All numbers shown are voxels of the full scan.

* Drag a rectangle over what you want to keep. It replaces the box in the two directions on screen; the third stays.
* Third direction: napari's "roll dimensions" button (lower left, or Ctrl+E) shows the scan from the side; drag a
  rectangle there. Or stay in the top view, move the slider and press "First slice = here" / "Last slice = here".
* Fine adjustment: the six number fields on the right, or napari's "select shapes" tool and a drag on a corner.
* The box is yellow where the current slice lies inside it and grey where it lies outside.
* "Fit to tissue" puts the box around everything brighter than the background (Otsu threshold on the overview, specks
  ignored) plus 24 voxels. It is a starting point: a sample tube or holder in view is bright too and will be included.
* "Reset (whole scan)" starts again: the box becomes the whole scan and the window returns to the top view. The saved
  file changes only when you save.
* Ctrl+S or "Save" writes `SCAN_crop.json` beside the scan (`--out` for another place) and prints the command, for
  example `bash run_all.sh SCAN.tif WORKDIR --crop 276:1926,174:822,318:966`. The file can also be passed as the
  CONFIG argument of `run_all.sh`. Opening the tool again starts from the saved box.
* "Save cropped TIFF" also writes the box as a file of its own, slice by slice. The pipeline does not need it: with
  `--crop` it reads the box from the full scan and calibrates background and noise on the full scan. A cropped file
  that holds tissue only has no empty background to calibrate on.

The box is set on the overview, so it is exact to about K voxels by mouse and to the voxel by the number fields.
Tested without a window only: simulated mouse drags through napari's mouse handling, the buttons and fields, a
3 GB synthetic scan (opens in about 2 s), compressed and uncompressed TIFF. Not tested: a real window and mouse.

### Organs first: your organs in every output

The segmentation itself does not depend on organs: all tissue is segmented, and an organ is a name given to each cell
afterwards. Marking the organs needs only the masks, so it can be done before the long part of the run:

```
bash run_all.sh SCAN.tif WORK --tight-mask --stop-after-masks      # masks only, then stops
python organs_napari.py WORK/organs                                 # mark, name, Grow, Save
bash run_all.sh SCAN.tif WORK --tight-mask --organs WORK/organs     # the same command with --organs: full run
```

`--mask-signal` makes each organ's signal stack show that organ only (black beyond 3 voxels from its cells). Without it the signal stack is the whole box around the organ, with the neighbouring tissue in it, while the label stack holds only the organ's own cells. `--crop z0:z1,y0:y1,x0:x1` processes a box of the file only.

Give both `run_all.sh` commands the same settings. With `--organs`, column `organ` of `cells.csv` is your organ number,
`organ_name` its name and `organ_auto` the automatic piece; the MorphoGraphX stacks are written per organ of yours to
`mgx_organs/` (`organ001_SAM_labels.tif`, ...; none for the organ named `other`), and the QC tables are per organ of
yours. If the masks differ from the ones the organs were marked on, the run stops and says so.

For a run that is already finished, the same result without segmenting again:

```
python s06_organs.py prepare --work WORK        # then organs_napari.py WORK/organs
python s06_organs.py apply --work WORK --write-cells
python s04_export.py --work WORK --skip-volumes
python s05_qc.py --work WORK
```

Without these flags the pipeline uses the automatic pieces, as before.

### Organ selection (`s06`)

The automatic organ numbers of stage `s01` are a geometric split and carry no anatomical meaning. Here you define the
organs. On a quarter-resolution overview you paint a rough stroke inside each organ (one label number per organ) and give
it a name; hierarchical names such as `bud_3/sepal` are allowed, and `--organ-name bud_3` later selects everything
below `bud_3`. Each stroke then expands through the tissue until it meets the others; they meet at the narrowest
connection between them. Where there is no narrowing, put strokes on both sides close to the intended border. Finally
every cell is assigned as a whole to the organ at its representative point, so organ borders follow cell outlines.
Strokes and names are saved in scan coordinates (`strokes.npz`, `names.json`); `apply` can be repeated after a new
segmentation run of the same scan. Tissue that no stroke can reach stays unassigned.

### Clean-up (`s07`)

A package holds the image, the automatic labels and the maps of one organ plus a margin, so it can be moved between
computers. `review_list.csv` lists the cells to look at first (dark, oversize, very large, very small, irregular,
evidence tier 1). The image in a package is the scan at full resolution: every 8-bit value v is stored as v x 257 in
a 16-bit stack, which is undone exactly by dividing by 257 (scans of another bit depth are refused, not converted).

In `proofread_napari.py`, pick cells with Shift + click (a yellow dot marks each pick), then use the buttons of the
panel on the right or the keys. Picking and the keys work whichever layer is selected. The panel also shows what is
picked, the number of cells and corrections, and whether there are unsaved changes.

| key | action | use it for |
|---|---|---|
| `M` | merge the picked cells into the first | one cell cut into pieces |
| `S` | split one cell between two picked points | two cells joined into one |
| `D` | delete the picked cells | space that is not a cell. Neighbours of a deleted space become surface cells |
| `X` | exclude / re-include | a real cell that is too uncertain to measure. It stays in place and is left out of the statistics |
| `U`, `C` | undo, clear picks | |
| `N`, `P` | next / previous cell on the review list | |
| `O` | show the cells as outlines or filled | |
| `Ctrl+S` | save `labels_corrected.tif`, `edits.json`, `excluded.csv` | |

In MorphoGraphX, load `signal.tif` into Main and `labels_auto.tif` into Work, edit, and save the Work stack as
`labels_corrected.tif` in the package (or pass any corrected stack with `import --labels FILE`). Label numbers may
change; unchanged cells are recognised by their voxels.

Your corrections are protected: `export` refuses to write into a package that already holds corrections unless you add `--overwrite`. Excluded cells are stored by position, so they stay excluded when another program renumbers the labels.

`import` writes `cells_corrected.csv` and `accuracy.json`: how many automatic cells were left unchanged, merged with
others (`over_split`), divided (`under_split`), removed or reshaped by your corrections, plus the variation of
information (split and merge part) and the adapted Rand error. These are error rates of the automatic result relative
to your corrections, for that organ.

### Analysis (`s08`)

Directions are defined per cell from the organ: **outward** (through the nearest surface), **towards the tip** (along
the surface) and **around the axis**. The axis is the mean outward direction of the organ's free surface (its
`axis_confidence` in `frame.json` is near 0 for a closed, ball-shaped organ and larger for an open dome; pass
`--axis dz,dy,dx` if the automatic axis is wrong). The surface of an organ includes enclosed air spaces and spaces
deleted by hand. Per cell: volume, surface area, the three lengths (`len_*`: through the cell centre; `ext_*`: full
extent), anisotropy (`aniso_*` = each length / sum of the three), layer (`L1`, `L2`, `L3+`), depth, distance from the
tip. `stats_by_layer.csv` and `stats_by_layer_position.csv` give means with 95 % confidence intervals (geometric means
for sizes); `maps_section.png`, `profiles.png` and `clusters.png` show them. Cells cut by the package border, oversize
objects, dark cells and excluded cells are left out and counted in `frame.json`.

### All organs at once (`s09`)

`python s09_all_organs.py --work WORK` goes through every named organ except `other`: it makes the organ's package if
there is none (an existing package is never overwritten), scores the corrections if the package holds corrected labels,
and analyses the organ from the corrected labels if they exist, otherwise from the automatic ones. Results in
`WORK/analysis_all/`: `organs_overview.csv` (per organ: cells, valid cells, which labels were used, what the clean-up
changed, axis confidence), `cells_all_organs.csv` (every cell with `organ_name`, position in the scan and all measures),
`stats_by_organ_layer.csv` and `organs_compare.png`. Sizes, layers and neighbour counts do not depend on the organ's
shape; the three directional lengths do, so read them together with `axis_confidence`. `--use auto` ignores corrections.
An organ with more than 65,000 cells cannot be packaged and is reported as failed.

Limits: in dense tissue the cell outlines are watershed territories, so lengths and anisotropy there describe
territories; one organ gives no measure of variation between plants; all sizes are in voxels until `voxel_size_um` is set.
