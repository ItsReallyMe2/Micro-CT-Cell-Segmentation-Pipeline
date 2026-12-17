# Columns of `cells.csv`

One row per cell. A cell is the set of voxels that carry one label in the label volume.
All lengths are in voxels (the voxel size of the scan is not known yet). Coordinates are z, y, x.

Two conventions:

- **z-intensity**: (grey value − background mean) / noise SD, both measured in empty background cubes of the scan.
- **Representative point**: the seed the cell grew from. Map values (organ, wall response) are read there.

## Identity and position

| Column | Meaning |
|---|---|
| `label` | Cell number, the same as in the label volume |
| `rep_z`, `rep_y`, `rep_x` | Representative point |
| `centroid_z`, `centroid_y`, `centroid_x` | Mean voxel coordinate of the cell, in the processed box |
| `centroid_z_stack`, `centroid_y_stack`, `centroid_x_stack` | The same in coordinates of the full scan |
| `bbox_z0` … `bbox_x1` | Smallest and largest voxel coordinate per axis (upper end exclusive) |
| `organ` | Organ number at the representative point (automatic split of the tissue at narrow necks, unless organs were marked by hand) |

## Size and shape

| Column | Meaning |
|---|---|
| `volume_vox` | V = number of voxels |
| `eq_diameter` | (6V/π)^(1/3): diameter of a sphere of volume V |
| `axis_major`, `axis_mid`, `axis_minor` | 2·√(5λ) for the three eigenvalues λ of the covariance matrix of the voxel coordinates: full axes of the ellipsoid with the same second moments |
| `elongation` | `axis_major` / `axis_minor` |
| `major_dir_z`, `major_dir_y`, `major_dir_x` | Unit vector along the major axis (sign arbitrary) |
| `surface_area` | Area of the marching-cubes mesh of the cell's mask; the whole surface, including faces shared with neighbours |
| `sphericity` | π^(1/3)·(6V)^(2/3) / `surface_area`; 1 for a sphere |

## Neighbours and depth

| Column | Meaning |
|---|---|
| `contact_area_faces` | Voxel faces shared with any other label |
| `n_neighbours` | Number of other labels sharing at least 5 voxel faces (air spaces count as labels) |
| `surface_cell` | True if the cell touches the outside of the tissue mask |
| `layer` | 1 = surface cell, 2 = touches a layer-1 cell, and so on (shortest path over contacts of at least 5 faces); 0 = not a cell, −1 = no path to the surface |
| `layer_air` | As `layer`, with cells touching an enclosed air space also counted as layer 1 |
| `depth` | Distance from the centroid to the nearest voxel outside the tissue mask (exact to about 1 voxel) |
| `depth_air` | As `depth`, with enclosed air spaces counted as outside |
| `near_surface` | True if `depth` < 10 |

## Evidence that the cell is real

| Column | Meaning |
|---|---|
| `persistence` | Height of the cell's weakest border: lowest pass to any neighbour (at least 5 shared faces) minus the lowest point inside the cell, on the smoothed, locally flattened image; in noise SDs |
| `p_noise` | Share of "cells" found by the same method in empty background with a persistence at least this high |
| `confidence` | 1 − `p_noise` |
| `p_texture` | As `p_noise`, against phase-scrambled dense tissue of the same scan (texture without cells) |
| `evidence_tier` | 3 if `p_texture` < 0.01; else 2 if `p_noise` < 0.01; else 1; 0 for `oversize` |
| `seed_snr` | Band-pass value at the seed (Gaussian σ 3.5 minus σ 1.5) divided by its SD in empty background |
| `n_pieces` | Number of watershed pieces merged into this cell |

## Lumen and brightness

| Column | Meaning |
|---|---|
| `lumen_frac` | Share of the cell's voxels that are lumen (smoothed z-intensity below 0.4 × `bright_ref`) |
| `lumen_radius` | Radius of the largest sphere that fits into the cell's lumen |
| `has_lumen` | True if `lumen_radius` ≥ 1 |
| `bright_ref` | Local bright level of the tissue at the representative point: local mean + 1 local SD of the smoothed z-intensity, tissue voxels only, Gaussian window σ = 16 |
| `bright_share` | Share of the cell's voxels brighter than 0.5 × the local bright level |
| `mean_z` | Mean smoothed z-intensity of the cell |
| `dark_cell` | True if `bright_share` < 0.2 and the cell reaches the outside directly or through other such cells (space between organs, not tissue) |

## Tissue class

| Column | Meaning |
|---|---|
| `wall_response` | Wall contrast of the tissue at the representative point: at each voxel the largest of [G(1.35·s) − G(s)] / 0.35 on the z-intensity over 8 scales s = 1.2 … 9.8 voxels, negatives set to 0, then averaged over tissue with a Gaussian window (σ = 8) |
| `wall_class` | `objects_only` (dense tissue) if `wall_response` < 0.75; `walls_resolved` if > 1.2; `transition` between |
| `wall_response_beneath` | As `wall_response`, but for cells closer than 16 voxels to the surface the value of the nearest deeper point of the same organ (the tissue edge itself raises the response) |
| `wall_response_beneath_air` | The same, with enclosed air spaces counted as surface |
| `wall_class_beneath`, `wall_class_beneath_air` | Class from those two values, same thresholds |

## Flags to filter on

| Column | Meaning |
|---|---|
| `oversize` | True if `volume_seg` > 40,000 voxels or `lumen_radius` ≥ 20: an air space or false merge, not a cell |
| `edge_cut` | True if the cell touches a face of the processed box, so it may be cut |
| `region_rim` | True if the cell touches a cell that was left out by the crop: the cell is whole, its neighbour count is incomplete and its layer can be too high |

## Technical columns

| Column | Meaning |
|---|---|
| `block` | Number of the processing block that produced the cell |
| `volume_seg` | Voxel count at segmentation time, inside its block |
| `written_frac` | Share of the cell's voxels written to the final volume; below 0.9 = conflict with a cell of a neighbouring block |
| `halo_cut` | True if the cell touched the border of its segmentation block (it may be incomplete) |
| `measure_halo_cut` | The same check at measuring time |

## Extra columns in a region table (`regions/NAME/NAME_cells.csv`, from `s10_regions.py`)

| Column | Meaning |
|---|---|
| `local_label` | The cell's value in the region's label stack `NAME_labels.tif` |
| `region` | Name of the region |
| `label` | Cell number in the whole run; for a cell corrected by hand, a new number above those of the run |
| `source` | `automatic`, or `corrected` if the cell was split, merged or redrawn by hand. A corrected cell has its geometry measured again; columns that only the automatic segmentation produces are empty for it |
| `package` | Name of the clean-up package (hand-checked organ) the cell belongs to, if any |
| `excluded` | True if the cell was marked "leave out of the analysis" during the clean-up |
| `voxels_in_stack` | Number of voxels of the cell in the region's label stack; equal to `volume_vox` when the stack holds the whole cell |

## Suggested filter for analysis

Keep rows with `oversize` = False, `dark_cell` = False and `edge_cut` = False (in a region table also `excluded` = False).
Treat `evidence_tier` 1 as low confidence.
For neighbour counts and layers, also leave out `region_rim` = True.
